# Native Trainer 梯度累积与 Token 权重审计（2026-12-31）

## 范围

静态检查并通过云端单元测试验证：
- `adgi/native_training.py` 的 `train_native_transformer`
- `adgi/native_transformer.py` 的 next-token loss 与有效 target 计数
- `tests/test_native_training.py` 新增的不等长 batch 梯度加权回归测试

本报告只说明训练器的梯度计算规则，不代表已完成真实语料训练，也不推断模型能力。

## 代码路径与公式

模型 forward 中：
1. 对 logits 的 `[:, :-1]` 与 labels 的 `[:, 1:]` 做 next-token cross entropy。
2. `ignore_index=-100` 排除 padding / 非监督位置。
3. 若传入 attention mask，则先将无效 label 改为 `-100`。
4. `loss_token_count` 是 shifted labels 中非 `-100` 的数量。
5. `language_model_loss` 是有效目标 Token 的均值；`loss_sum` 为其乘有效目标数。

Trainer 对每个 microbatch 执行：
```python
(loss * target_tokens).backward()
pending_target_tokens += target_tokens
```
当累积到配置的 microbatch 数，或 epoch 结束剩余 microbatch 时：
```python
parameter.grad.div_(pending_target_tokens)
clip_grad_norm_(...)
optimizer.step()
```

因此，对于一个 optimizer update 内的语言模型交叉熵部分：
```
grad(update) = sum_b(target_tokens_b * grad(mean_loss_b))
               / sum_b(target_tokens_b)
```
这是按有效监督 Token 数加权，而不是按 microbatch 数平均。最后不足完整 accumulation group 的部分也使用该 group 自己的 target-token 总数归一化。

## 其他损失项

- MoE auxiliary loss 被加入每个 batch 的 `loss`，再与 batch 的 target-token 数一起加权。因此在一个 accumulation group 内，它按 batch target-token 数加权，而不是独立按 batch 数平均。对纯 Dense 基础模型，该项不存在。
- EWC penalty 在 batch loss 中加入后也乘 target-token 数；同一个 accumulation group 内参数尚未更新，因此同一模型状态上的 penalty 梯度在 token 归一化后保持同一 penalty 梯度尺度。
- replay batches 与当前训练 batches 进入同一累积序列，因而 replay 样本按其实际有效 target-token 数参与该 update 的梯度归一化。

## 云端回归测试

新增测试：`test_gradient_accumulation_weights_batches_by_valid_target_token_count`。

构造两个 microbatch：
- batch A：每 token mean-loss 梯度为 -2，有效 target 数为 1；
- batch B：每 token mean-loss 梯度为 +2，有效 target 数为 9。

正确的 token 加权梯度为：
```
(1 * -2 + 9 * +2) / (1 + 9) = +1.6
```
错误的 batch 等权平均会得到 0。测试用 AdamW 的确定性设置区分这两种行为，验证模型参数按 token 加权梯度方向更新。

GitHub Actions：
- Run [52940416632](https://github.com/hkm665/ADGI-1.0/actions/runs/52940416632)
- 分支：`research/oasst1-pair-aware-history-20261231`
- 测试提交：`c0d029b71a5d64efffeaeec4e75452dba8f3962f`
- PyTorch CPU 2.6.0 安装成功。
- compileall 成功。
- `python -m unittest tests.test_native_training -v`：76 tests，全部通过，1.771 秒。

## 对 OASST1 exposure 解释的修正

1. 不能把每条对话的窗口数直接当成梯度权重。batch 构造后，实际参与某个 update 的权重是有效监督目标 Token 数。
2. 即使某个 epoch 中每条对话累计的监督 Token 比例已知，也不能直接把该比例当作最终参数影响比例。
3. 固定 microbatch 数的 accumulation 意味着每个 update 的总 target-token 数会随 batch 内容变化。AdamW 对每个 update 做一次非线性状态更新；因此不同的 update 分组、shuffle 顺序、batch size、梯度裁剪和学习率 schedule 都可能改变最终参数轨迹。
4. 一个对话被拆成多个窗口本身不会在同一 update 内产生额外的“每窗口等权”奖励；但如果窗口在不同 optimizer updates 中出现，仍会通过更新顺序、AdamW 动量和梯度裁剪影响训练轨迹。
5. 当前审计还没有将 OASST1 的每个 window/dialogue ID 映射到每个实际 optimizer update。因此不能给出 per-dialogue optimizer-update exposure 或参数贡献排名。

## 下一步

下一步应检查实际训练入口如何：
- 从 pair-aware windows 生成 dataset / DataLoader；
- 设置 batch size、shuffle、drop_last、collate；
- 设定 gradient_accumulation_steps；
- 记录每个 update 的 source window/dialogue IDs 和有效 target-token counts。

建议先做只读、确定性 exposure trace（固定 seed 与数据顺序），记录每个 optimizer update 的 batch 成员、各对话 target-token 数、总 target-token 数、是否为 partial accumulation group，以及对应 global_step。先获得 trace，再讨论是否需要改变 sampler 或 accumulation 策略。

不应在本轮基于静态暴露统计直接更改 sampler。

## 资格与边界

- 本轮没有启动训练。
- 没有改变模型结构、优化器、sampler 或学习率策略。
- OASST1 仍仅限内部研究审计；正式训练资格仍为 `NOT_APPROVED`。


## 训练入口检查：当前 CLI 默认没有跨 microbatch 累积

进一步检查 `adgi/native_pretrain.py`：
- 默认 `--batch-size=8`。
- CLI 没有暴露 `--gradient-accumulation-steps` 参数。
- 构造 `NativeTrainingConfig` 时也没有传入 `gradient_accumulation_steps`，因此使用默认值 1。
- 所以当前该 CLI 每个 DataLoader batch 就执行一次 optimizer update；本轮验证的多-microbatch token-weighted accumulation 逻辑虽在 Trainer 中实现并有回归测试，但默认 Native pretraining CLI 并未启用跨 batch accumulation。

`build_stateful_text_dataloaders()` 的实际采样/组批设置：
- 默认 `language_sampling="none"`，即 PyTorch RandomSampler 随机打乱、无放回覆盖。
- `batch_size` 来自 CLI，默认 8。
- `drop_last=False`，最后一个 batch 可能小于 batch_size。
- `num_workers=0`。
- collator 对当前 batch 内样本右侧 padding，padding labels 为 `-100`，attention mask 对应屏蔽。
- `TokenBlockDataset` 每个 document 先编码，再以 `max_seq_len-1` 为步长生成重叠一个 token 的固定长度 block。

这进一步限定了前述梯度累积结论的实际适用范围：Trainer 通用 API 的累积归一化已验证；但默认预训练 CLI 当前是单 batch 一个 optimizer update，且使用固定步长 token blocks。


## Epoch 辅助损失日志口径修正（2026-12-31）

后续逐行检查发现，梯度本身的 token weighting 正确，但 epoch history 的两个辅助指标原先使用了不一致的聚合口径：
- `moe_aux_loss`：原先将每个 batch 的标量直接相加后除以 batch_count。
- `ewc_penalty`：原先也按 batch_count 做算术平均。
- 与之相对，`train_loss` / `language_model_loss` 是按有效 target tokens 加权平均。

当 batch 的有效监督 Token 数不相等时，原来的辅助指标不能与主 loss 直接比较。现已修正为：
```python
epoch_moe_aux_loss += moe_aux_loss.item() * target_tokens
epoch_ewc_penalty += penalty.item() * target_tokens
# epoch record: divide both by epoch_target_tokens
```
该修正只改变 epoch 指标聚合，不改变 loss、反向传播、梯度裁剪或 optimizer update。

新增回归测试 `test_epoch_auxiliary_loss_metrics_use_valid_target_token_weighting`：两个 batch 分别有 1 和 9 个有效目标，MoE 辅助损失分别为 10 和 0，正确 epoch 加权值为 1.0；旧 batch 等权值为 5.0。

## Native CLI 梯度累积可配置性

静态检查还确认 `NativeTrainingConfig` 支持 gradient accumulation，但 `native_pretrain.py` CLI 原先没有暴露参数，因此实际 CLI 始终使用默认值 1。现已增加 `--gradient-accumulation-steps`（默认仍为 1），并传入 `NativeTrainingConfig`。pair-aware CLI 集成测试使用值 2，并从 checkpoint 的 training_config 验证该值被保存。

注意：gradient accumulation 仅增加每次 optimizer update 聚合的 microbatch 数，不等价于扩大单个 microbatch 的显存占用，也不保证吞吐提升；应按硬件与有效 Token 数做实测。默认值保持 1，不改变既有训练行为。

### 本轮变更提交

- `d00beb1012fe79ce96b865aaf13351b465c2b340`：修正 epoch auxiliary metrics token weighting。
- `7fa3db4d30023604d403b22a3cab16a8fbbe609a`：新增加权指标回归测试。
- `888c3304e118090b340382f7621ecf75cd511e86`：Native CLI 暴露 gradient accumulation。
- `fda8c4cf07fe983b6d1b7193e91b095724514e21`：CLI checkpoint 配置持久化测试。

- Native trainer workflow Run `52945251287`：success（该运行覆盖 trainer 修改与测试）。
- Pair-aware / Native CLI workflow Run `52945333770`：success；compile 检查通过，`tests.test_dialogue_windows`、pair-aware、native data 与 CLI 等模块共 71 tests 全部通过（3.812 秒），包含 `--gradient-accumulation-steps=2` 的 CLI 训练及 checkpoint 配置断言。


## Optimizer update telemetry（2026-12-31）

为避免仅凭 epoch loss 推断优化过程，Native trainer 新增可选更新级遥测，默认关闭（`track_update_telemetry=False`），CLI 可通过 `--track-update-telemetry` 显式启用。该开关不改变 loss、反向传播、裁剪阈值、学习率或 optimizer 更新公式。

启用后，每个 optimizer update 的 epoch history 记录：
- `global_step`、`effective_target_tokens`、`microbatch_count` 与是否为不足 accumulation steps 的尾部 partial group；
- 当前学习率、梯度裁剪前总范数、裁剪后总范数；
- 参数更新幅度的低开销抽样估计：对每个可训练参数固定取前最多 16 个元素，记录抽样参数更新 L2 范数、更新前参数 L2 范数及其比值。

**解释限制：** sampled update magnitude 不是全模型精确参数 delta；它是跨参数张量的固定位置抽样估计，不能替代完整参数差分。遥测默认关闭，避免为普通训练引入逐更新抽样、额外计算和 checkpoint history 增长。启用后遥测保存在 epoch history/checkpoint 中，便于恢复后追溯。

新增回归测试覆盖：尾部 partial accumulation group 的 target-token 数、microbatch 数、step、梯度裁剪前后范数、参数抽样更新非零，以及默认关闭时不写遥测字段。

### Get Hope exact-HEAD CI

- HEAD：`9819993532abbb713e6613bc72153da74b639856`
- Native trainer workflow Run [52946968526](https://github.com/hkm665/ADGI-1.0/actions/runs/52946968526)：success；PyTorch CPU 安装、compileall、`tests.test_native_training` 全部通过。
- Pair-aware / Native CLI workflow Run [52946968426](https://github.com/hkm665/ADGI-1.0/actions/runs/52946968426)：success；compile 与 pair-aware / Native CLI 集成测试全部通过。

本轮只完成遥测代码和云端回归验证，没有启动 OASST1 训练，也没有把抽样遥测当作模型质量证据。OASST1 仍仅限内部研究审计，production eligibility 仍为 `NOT_APPROVED`。


## 遥测历史有界化（2026-12-31）

复核逐更新遥测后发现：虽然遥测默认关闭，但显式启用时原实现会将每次 optimizer update 的明细全部追加到 epoch history/checkpoint。长训练中这会使 checkpoint 历史随 optimizer step 数线性增长。

已修正：
- `NativeTrainingConfig.update_telemetry_max_records` 默认 256，必须为正整数。
- CLI 增加 `--update-telemetry-max-records`，默认 256。
- 逐更新明细最多保留前 N 条；超过上限时设置 `trace_records_truncated=true`。
- 所有更新仍计入完整聚合摘要：update count、总有效目标 Token、partial accumulation update 数，以及有效目标 Token、microbatch 数、学习率、裁剪前后梯度范数、抽样参数更新范数和相对更新幅度的 min/max/mean。
- 不改变反向传播、梯度裁剪、学习率或 optimizer step；遥测仍默认关闭。

新增测试 `test_update_telemetry_trace_is_bounded_but_summary_covers_all_updates`：执行两个 optimizer updates，只保留一条 trace，断言摘要仍统计两个 updates、完整 Token 总量和指标范围。

代码提交：
- `a813b60bb324100dae80195d7ed29c7bbcad4faf`：训练器限量 trace + 全量聚合摘要。
- `7d457a3740e5112c728a43ecb3ea711c26cd0501`：Native CLI 暴露 trace 上限。
- `6444abad8710335ce49d239119ecd1b78e70fe5c`：有界 trace 与全量摘要回归测试。

Get Hope exact-HEAD push workflows：
- Pair-aware dialogue window tests Run [52947679974](https://github.com/hkm665/ADGI-1.0/actions/runs/52947679974)：success。
- Native trainer token-weighted accumulation tests Run [52947680127](https://github.com/hkm665/ADGI-1.0/actions/runs/52947680127)：success；CPU PyTorch 安装、compile 与完整 `tests.test_native_training` 步骤均通过。
- 两个 run 均以 exact code/test commit `6444abad8710335ce49d239119ecd1b78e70fe5c` 触发。随后仅追加了本报告的文档提交，没有再改动训练代码或测试。

本轮未启动模型训练。OASST1 仍仅限内部研究审计，production eligibility 仍为 `NOT_APPROVED`。
