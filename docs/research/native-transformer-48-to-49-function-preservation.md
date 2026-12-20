# ADGI 48→49 函数保持插层实验（阶段一）

## 研究问题

在现有 48 层 ADGI-native Transformer 中插入一个新 Transformer Block，能否在初始化时严格保持父模型 logits，并通过分阶段激活避免零输出投影导致的上游梯度阻断与 AdamW 权重衰减副作用？

## 本轮实验范围

- 使用仓库现有 `NativeTransformerConfig`、`TransformerBlock`、`build_model`，不是另写一个替代 Transformer。
- 父模型 48 层；实验宽度 `d_model=32`、`d_ff=64`、GQA（4 query heads / 2 KV heads）、SwiGLU、dropout=0。
- 插入位置：第 0、24、48 个层间边界。
- 每个候选必须同步生成 `n_layers=49` 的新配置；`config.n_layers` 必须始终等于 `len(model.layers)`，禁止只修改 `ModuleList` 而留下 48 层元数据。
- 三个随机种子：11、22、33。
- 新层 attention `o_proj` 与 SwiGLU `down_proj` 零初始化，使 attention 与 FFN 两条残差分支初始输出为零。
- 阶段 A：冻结新层所有上游参数，只训练两个输出投影。
- 阶段 B：输出投影离开零点后，再解冻 Q/K/V、FFN gate/up 等上游参数。
- 单独设置 AdamW 对照，验证零梯度张量和 `grad=None` 的区别。

## 为什么选这一个实验

它直接验证 48→49 的最小结构演化单元。若连初始化函数保持和新层梯度激活都不成立，就没有必要继续讨论大规模生长策略或版本提交。

## 可证伪假设

1. **H1 函数保持：** 新层两条残差输出投影置零后，插入前后的 logits 应逐元素相同（本实验 dropout=0，eval 模式）。
2. **H2 阶段 A 可学习：** 两个输出投影获得非零梯度并在 optimizer step 后离开零点；新层 Q/K/V、gate/up 不参与优化且参数不变化。
3. **H2a 架构一致性：** 候选配置层数与实际模块数均为 49，任何不一致直接拒绝。
4. **H3 阶段 B 可激活：** 输出投影更新后，上游 Q/K/V、gate/up 获得非零梯度。
5. **H4 AdamW 防线：** 若上游参数仍在 optimizer 中且获得零张量梯度，AdamW 的 decoupled weight decay 仍可能改变它们；安全阶段 A 必须冻结参数并确保 `grad=None`，而不只是期待梯度数值为零。

## 当前执行方式

- `tests/test_native_transformer_growth.py` 验证三个确定性数值合同。
- `scripts/native_transformer_growth_experiment.py` 对三种插层位置、三个随机种子运行 48 层模型，并输出 JSON 遥测。
- `.github/workflows/native-transformer.yml` 将该测试和实验脚本纳入 PR CI，并上传实验 JSON artifact。

## 证据边界

该实验验证的是**结构插入的函数保持和梯度激活机制**。它不证明 49 层模型比 48 层模型能力更强，也不证明训练后的旧能力保持、长程泛化、显存/吞吐效率或 optimizer/checkpoint/EWC/Replay 状态迁移已经正确。只有后续同预算任务实验和完整状态迁移测试通过，才可考虑正式接入结构演化流程。

## 复现命令

```bash
python -m unittest discover -s tests -p 'test_native_transformer_growth.py' -v
python scripts/native_transformer_growth_experiment.py --output artifacts/native_transformer_growth_experiment.json
```

## 阶段二：正式宽度短序列结构验证

阶段一使用的 `d_model=32`、`d_ff=64` 是缩小实验模型，不能代表正式模型宽度。本阶段新增独立脚本 `scripts/native_transformer_growth_formal_width.py`，恢复正式架构宽度与头数：

- 48 层父模型；`d_model=256`、`d_ff=704`、8 个 query heads、4 个 KV heads、SwiGLU、dropout=0。
- 仅缩短实验序列为 4 tokens、词表为 64，以便在 CPU CI 上控制运行成本；不把这解释为长上下文验证。
- 固定一个随机种子，在第 24 层边界插入新层。
- 先检查父模型与49层候选模型 logits 是否 bitwise 相等，再执行阶段 A 与阶段 B 梯度路径检查。
- 记录参数量、耗时、Python/PyTorch运行时和进程峰值RSS；峰值RSS是进程级观测值，不等同于模型独占显存。

本阶段成功只意味着正式宽度结构下的函数保持和分阶段梯度路径通过。它仍不证明任务能力提升、旧能力保持、长上下文行为、吞吐效率或完整 checkpoint/optimizer/EWC/Replay 状态迁移。下一步必须进行同数据、同初始化、同训练预算的48层继续训练与48→49增长对照，才能评估新增层是否带来净能力收益。
