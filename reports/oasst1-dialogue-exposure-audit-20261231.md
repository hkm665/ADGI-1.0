# OASST1 对话暴露与 Prompt Replay 审计（2026-12-31）

## 运行与可复现信息

- 仓库：`hkm665/ADGI-1.0`
- 分支：`research/oasst1-pair-aware-history-20261231`
- 审计提交：`2d5c60647088913d2505793a3f1a698ceba46a3f`
- GitHub Actions：Run [52938477139](https://github.com/hkm665/ADGI-1.0/actions/runs/52938477139)，结论 `success`
- 两个审计步骤、切分指纹核验、两份 artifact 上传均成功。
- 输入范围：本次固定审计语料为 3,000 份文档（训练 2,700、验证 300），不是此前提及的全量 47,795 条对话树；因此所有分布与覆盖率结论仅适用于这个 3,000 文档审计子集，不能外推为全量 OASST1 统计。seed=17、validation_fraction=0.1。
- Tokenizer：`utf8-byte-bpe-v1`，vocab=1,024。
- train IDs SHA-256：`d23f0c6f13e93283b774dea432f62c7c1e5c71b5738bde2602d6ad3ab78ae056`
- train order SHA-256：`6d6d18174b0b214fa9f73068408728b84ec2ef912b19caf9078aff810a37a7fc`
- validation IDs SHA-256：`b8283a05512055b9d0ceb24bf969960201f62901d8bf8b0e1ba8cdedc764868c`
- validation order SHA-256：`9bb3e884727541064c52dc2ed33110da5809b93a76074a7ba204106551f39266`
- 对话窗口策略：pair-aware-balanced；max_seq_len=1,024、history_cap=256、continuation_context_cap=128。

## Pair-aware 窗口构造与语料计数

| 指标 | 实测值 |
|---|---:|
| 有效训练对话 | 2,700 |
| 无非空 user/assistant pair 的对话 | 0 |
| Assistant turns | 5,074 |
| Answer body tokens（不含每答最终 EOS） | 1,920,141 |
| 生成窗口 | 18,878 |
| 监督目标 tokens（含每个 answer 一次最终 EOS） | 1,925,215 |
| 每个回答最终 EOS 监督 | 恰好一次（由构造器不变量/测试覆盖） |

超长 user 问题：5,074 个 assistant turns 中有 14 个问题触发 suffix 截断，占 0.2759%。这些问题原始合计 26,260 tokens，保留 14,252 tokens；策略保留问题末尾 suffix，并在窗口 metadata 中记录截断情况。该比例是按 assistant turn 去重后的问题计数，不是 token 比例。

## 对话暴露不均衡

窗口数按对话分布：
- min=1，median=2，p90=3，p95=4，p99≈9.02，max=1,814。
- Gini=0.7516；窗口均匀采样且每个窗口每 epoch 一次时，top 10% 对话占 75.30% 的窗口，top 1% 占 70.17%。
- 最大/最小窗口份额比=1,814。

监督目标 token 按对话分布：
- min=3，median=576，p90≈1,436.3，p95≈1,829.5，p99≈2,776.2，max=7,723。
- Gini=0.4362；top 10% 对话占 28.80% 的监督目标 tokens，top 1% 占 5.31%。
- 最大/最小 target-token 份额比=2,574.33。
- 按 target-token 份额计算的有效对话数约 1,539.6（等对话反事实值为 2,700）。

**解释：**窗口数严重偏斜，主要不能直接等同于训练权重偏斜。训练器在每个 gradient-accumulation update 内按监督目标 token 归一化梯度，因此 target-token 分布比 window count 更接近单 epoch 的监督量分配；但它仍不等于参数影响量。

## Pair-aware 历史上下文覆盖（seq_len=1,024）

- 840,904 个 answer target tokens 所属的 chunk 存在可供回放的前一轮问答上下文，占全部 answer targets 的 43.79%。
- 对所有 answer targets 加权，前一轮 user 内容保留率为 14.66%，assistant 内容保留率为 28.84%；两侧同时出现的 target 占 16.23%；完整前一轮问答对均保留的 target 占 13.59%。
- 仅在“确实存在前一轮问答上下文”的 eligible targets 中，user 内容保留率为 33.48%，assistant 内容保留率为 65.85%；两侧同时出现占 37.06%；完整问答对均保留占 31.03%。

这些是 token suffix inclusion 指标，不衡量语义相关性，也不证明历史内容对当前回答是必要的。

## Prompt replay 与固定步长基线

Prompt replay 审计与先前 exact-context-length audit 使用完全相同的 train/validation document ID 与顺序 fingerprint。固定步长基线中，随着 max sequence length 变短，回答目标可见的原始问题内容显著下降：

| max_seq_len | 至少可见一个问题 token 的 targets | 完整问题可见 targets | 平均问题内容可见比例 |
|---:|---:|---:|---:|
| 128 | 17.29% | 12.76% | 14.46% |
| 256 | 34.05% | 29.63% | 31.47% |
| 512 | 58.76% | 55.72% | 56.95% |
| 1,024 | 83.14% | 81.60% | 82.22% |

在 seq_len=1,024 下，逐 chunk 重放完整 role headers 和 question tail 的方案把加权问题保留率提高到 99.895%，但需要 11,870 chunks、额外重放 6,574,174 prompt tokens，总输入量约为每个监督目标 token 4.575 个模型输入 tokens。更短上下文时重放开销更高（seq_len=128 时约 15.459 input tokens/target）。

在 seq_len=1,024 下，prior-multiturn-history 方案的 question-tail 加权保留率约 99.887%；按每个非最终 chunk 至少 32 个新 answer targets 的配置，history cap 32/64/128/256 对应：
- chunks：5,882 / 5,900 / 5,950 / 6,097
- model input tokens per supervised target：1.425 / 1.466 / 1.548 / 1.709
- 每 chunk 平均 prior dialogue history tokens：13.72 / 27.00 / 52.00 / 96.70

这类 prompt replay 数字是窗口构造成本与 token 覆盖估算，不是训练损失或对话质量结果。不同 replay policy 不能仅按 token 覆盖率判优；还要评估真实模型在相同数据、步数与算力下的验证表现。

## 当前判断与下一步

1. Pair-aware builder 已解决“长回答 continuation 窗口没有当前 user question”的结构性问题；本次 2,700 个训练对话均至少生成一个有效窗口。
2. 不能仅凭窗口数 Gini=0.7516 就启用 equal-dialogue sampler。当前 trainer 的 token-normalized gradient、gradient accumulation 边界、batch composition、shuffle 与 optimizer dynamics 都会改变单次 update 的权重。
3. 也不能把 target-token share 当成最终参数影响量。下一步应先逐行审计 native trainer 的 batch 构造、loss/token normalization、gradient accumulation 和 optimizer.step 边界；再设计固定数据顺序/固定 seed 的可观测对照，记录每个对话/窗口进入每次 update 的监督 token 数，必要时做小规模梯度贡献诊断。证据出来前不修改 sampler。
4. 本审计只验证窗口构造、数据暴露分布和 prompt replay 的 token 成本；没有启动训练，没有证明语言能力或对话质量提升。

## 数据资格

- `training_eligibility=INTERNAL_RESEARCH_PILOT_ONLY`
- `production_training_eligibility=NOT_APPROVED`
- `training_started=false`

本报告不构成对 OASST1 用于正式训练或产品训练的许可批准。

## 原始产物

- Dialogue exposure audit artifact：ID `18318529168`（SHA-256 zip: `0463301a761e280843b4dbe6464122a64bd002376f2bed366942f650a2cc5483`）
- Prompt replay audit artifact：ID `18317699882`（SHA-256 zip: `abc800f78187e92a7431b48e62ab15b8d257a8b02a3e47e003e87877e58b72ba`）


## 关键集成限制：审计构造器尚未接入 Native 预训练入口

后续追踪 `adgi/native_pretrain.py` 与 `adgi/native_data.py` 后发现：
- 当前 Native 预训练 CLI 调用 `build_stateful_text_dataloaders()`。
- 该函数构造的是 `TokenBlockDataset`，按 `max_seq_len-1` 的固定步长切分序列，再交给标准 DataLoader 组批。
- `TokenBlockDataset` 使用 `encode_text_document()` 和 `assistant_turn_end_offsets` 保留文档级因果序列及 assistant EOS 边界，但没有调用 `build_pair_aware_answer_windows()`。
- OASST1 准备脚本确实输出了 `message_spans`，但当前 `TextDocument` / `load_text_documents()` 只读取 `assistant_turn_end_offsets`，没有保留或消费 `message_spans`。

因此，本报告前述 pair-aware 窗口、对话暴露、问题截断和历史保留统计，描述的是被独立审计的 pair-aware 构造策略；**它们不是当前 Native 预训练 DataLoader 实际生成的窗口统计**。当前预训练入口仍使用普通固定步长 token blocks。不能声称 pair-aware 窗口修复已经进入正式训练链路。

这构成下一阶段的 P0 集成工作：
1. 在数据层保留并验证 JSONL 的 authoritative `message_spans`，不可仅凭字符串猜测角色边界。
2. 为 pair-aware windows 建立独立 Dataset / collator，保留每个窗口的 `input_ids`、`labels`、attention mask 与 source metadata。
3. 将 stateful loader 的 fingerprint、sampler state、epoch cursor 与该 Dataset 正确绑定，确保 checkpoint resume 可复现。
4. 在 OASST1 真实样本上做集成测试，证明 Native pretrain CLI 产生的窗口确实保留当前 user turn、监督 answer/EOS 恰好一次。
5. 在上述集成测试通过前，不把 pair-aware exposure 审计当作 Native 预训练实际暴露审计，也不启动正式训练。

## 集成状态更新（2026-12-31）

上述“尚未接入 Native 预训练入口”的限制已在当前研究分支完成代码集成，现状如下：

1. TextDocument 与 JSONL loader 现在保留 message_spans；loader 校验角色交替、整数偏移、消息连续性及完整 User/Assistant pair。corpus_fingerprint 将 spans 纳入哈希；无 spans 的旧文档继续保留旧 fingerprint 记录格式。
2. 新增 PairAwareDialogueWindowDataset 和对应 collator。输入使用 authoritative character spans 切分并分别 tokenize user/assistant 正文；窗口仅监督 assistant answer 与最终 EOS，历史及 continuation replay context 不参与 loss。
3. build_text_dataloaders / build_stateful_text_dataloaders 已支持 pair-aware 模式；训练集和验证集使用同一窗口策略。stateful source fingerprint 包含数据 manifest、窗口模式及 history/continuation caps；sampler fingerprint 绑定窗口计数、目标 token 统计与 loader 配置。
4. native_pretrain.py 新增显式 --pair-aware-dialogue、--dialogue-history-cap、--dialogue-continuation-context-cap 参数。checkpoint 中原有 corpus/tokenizer metadata 比对因此也会拒绝不一致的窗口策略恢复。
5. CI 已在真实 CPU PyTorch 环境运行，精确 HEAD 652a7c22f4b2728e41dc7c641c9da317fa851021 的 workflow run 52943603457 成功；编译检查通过，相关窗口、span、native data、stateful loader 与 CLI 测试共 71 项全部通过。CLI 测试包含一个小型合成 OASST1 格式语料的完整训练 smoke test。

**证据边界：**以上证明 Native 数据链路具备 pair-aware 模式，并通过小型合成数据的训练/验证和 checkpoint 元数据链路测试；尚未证明完整 OASST1 数据集在该模式下已重新构建、重新审计或完成正式训练。之前的 2,700-dialogue exposure 数字仍应视为窗口策略审计结果，不能自动改称为 Native CLI 实际全量训练暴露统计。下一步需在相同 pinned OASST1 输入上通过 Native pair-aware loader 重新计算 train/validation window 与 target-token exposure，并逐项对照旧审计结果。

生产语料资格仍为 NOT_APPROVED；本次 CI 的合成语料 smoke test 不等于 OASST1 训练获批，也不代表模型能力验证。


## Native 实际入口复审结果（2026-12-31，Run 52943915850）

本节基于 Native loader 真实构造的 train/validation Dataset，而非重新手工调用独立窗口构造器。GitHub Actions 在 exact HEAD `6df9968ab1459c66b5536a9f7fb2e5536e80c4ca` 完成全部步骤，结论 `success`；pair-aware 专项 workflow Run `52943915864` 同一 HEAD 亦成功。

### 实际 Native loader 计数

- Dataset：`PairAwareDialogueWindowDataset`；`pair_aware_dialogue=true`。
- train/validation 文档：2,700 / 300；窗口：18,878 / 637。
- train/validation supervised target tokens：1,925,215 / 213,182。
- train source fingerprint：`470514ac870103d7075e872c739a5ccecfa4b5f83c7b2eb387729a2c59bfca6d`。
- train sampler fingerprint：`ce9eac268a74f08e7726126ef4c71d79f1a4d6299465a82b2d7417dd35720cea`。
- 训练集 2,700 份对话均生成窗口；无有效 pair 的对话为 0。
- assistant turns=5,074；answer body tokens=1,920,141；窗口=18,878；监督目标=1,925,215（每个回答含一次最终 EOS）。
- 5,074 个问题中 14 个触发 suffix 截断，占 0.2759%；原始 token 合计 26,260，保留 14,252。

### 与之前独立构造器审计的对照

Native loader 的上述 train 窗口数、目标 token 数、问题截断数、窗口/目标分布统计与此前独立构造器审计一致。说明此次 Native 集成没有改变本次固定子集与指定配置下的窗口暴露结果；此前的核心统计现在得到实际 Native Dataset 的直接复核，而不再只是独立 builder 估算。

Native 实际窗口分布仍呈明显长尾：window-count Gini=0.7516，top 10% 对话占 75.30% 窗口、top 1% 占 70.17%；target-token Gini=0.4362，top 10% 占 28.80%、top 1% 占 5.31%。因此不能用窗口数偏斜直接推出梯度或参数影响偏斜，当前不据此擅自改 sampler。

### Prompt replay 对照和切分指纹

seq_len=128/256/512/1024 四份 prompt replay 审计均成功；与此前 exact-context audit 的 train/validation 文档数、ID hashes、order hashes 全部一致。Native 实际 loader 与 replay 审计使用相同固定切分：
- train IDs SHA-256：`d23f0c6f13e93283b774dea432f62c7c1e5c71b5738bde2602d6ad3ab78ae056`
- train order SHA-256：`6d6d18174b0b214fa9f73068408728b84ec2ef912b19caf9078aff810a37a7fc`
- validation IDs SHA-256：`b8283a05512055b9d0ceb24bf969960201f62901d8bf8b0e1ba8cdedc764868c`
- validation order SHA-256：`9bb3e884727541064c52dc2ed33110da5809b93a76074a7ba204106551f39266`

prior-multiturn-history（每个非最终 chunk 至少 32 个新 answer targets）复核值：
| max_seq_len | history cap | chunks | question-tail 保留率 | input tokens / supervised target |
|---:|---:|---:|---:|---:|
| 128 | 32 | 48,434 | 93.7683% | 3.144 |
| 256 | 32 | 17,737 | 98.3788% | 2.107 |
| 512 | 32 | 8,638 | 99.4691% | 1.607 |
| 1,024 | 32 | 5,882 | 99.8871% | 1.425 |
| 1,024 | 256 | 6,097 | 99.8871% | 1.709 |

这些数据反映窗口构造的上下文保留和计算输入成本，不是模型质量或对话能力指标。

### 原始 CI 产物

- Run：`52943915850`，exact HEAD：`6df9968ab1459c66b5536a9f7fb2e5536e80c4ca`，success。
- Dialogue exposure artifact：`18320473106`。
- Prompt replay artifact：`18320583102`。
- Pair-aware integration tests：Run `52943915864`，success。

### 结论与边界

Native pair-aware 数据路径已在固定 3,000 文档审计子集上完成实际 loader 构建、train/validation 计数、目标 token 暴露和 fingerprint 核验；与先前独立构造器统计一致。四种上下文长度 replay 审计也与先前 exact split 一致。

这仍然不是全量 47,795 对话树审计，不是模型重新训练，不是语言能力验收，也不是数据许可批准。当前仍为 `INTERNAL_RESEARCH_PILOT_ONLY`，`production_training_eligibility=NOT_APPROVED`，本次审计没有启动训练。


## Optimizer update 与来源对话归属集成（2026-12-31）

### 目标

把 pair-aware 窗口的来源信息延伸到 Native trainer 的 optimizer update 边界，确认每次更新实际吸收了哪些对话、每个对话贡献多少有效监督目标 Token。该工作是数据暴露追踪，不是模型质量评估。

### 实现

- `PairAwareDialogueWindowDataset.__getitem__` 返回 `data_provenance`，包含来源 `dialogue_id`、`turn_index`、`chunk_index`、`supervised_target_tokens` 及上下文截断相关字段。
- `collate_pair_aware_dialogue_windows` 保留每个窗口的 provenance 列表。
- Native trainer 在训练入口剥离 `data_provenance`，不把来源元数据传入模型；validation 入口也显式剥离。
- 每个 microbatch 的来源监督 Token 之和必须与 trainer 实际 `loss_token_count` 相等，否则立即报错，避免来源归因与真实 loss 目标不一致。
- 梯度累积期间按 `dialogue_id` 聚合贡献，optimizer update trace 可记录该更新内每个对话的目标 Token 贡献。
- epoch 摘要统计本 epoch 有贡献的对话数量，并给出监督 Token 贡献最高的 20 个对话。
- 现有遥测仍 opt-in，逐更新 trace 仍受 `update_telemetry_max_records` 上限约束；来源元数据的校验/累积与遥测是否开启分开，避免关闭遥测时数据输入契约变得不确定。

### 回归覆盖

- 同一训练更新链路中来源 Token 数与 `loss_token_count` 一致。
- 不同 optimizer updates 中对话 A/B 的 Token 贡献分别归属正确。
- 同一 accumulation group 的多个 microbatch 对同一 dialogue 的贡献正确合并。
- 来源 Token 数不匹配时拒绝训练；验证失败发生在 backward 前时不产生梯度。
- 若后续 microbatch 校验失败，清除此前 microbatch 已累积的梯度与该组计数，避免调用方复用不完整梯度组。
- Pair-aware collate 保留 provenance，且批次来源 Token 总和等于监督 Token 数。
- 验证数据包含 provenance 时，不会将该字段传入模型。

### 云端 exact-HEAD 验收

最新代码/测试 HEAD：`a36a0fdc816e43bc0b6720112dc12ff5536750e7`。

- [Pair-aware workflow Run 52949364093](https://github.com/hkm665/ADGI-1.0/actions/runs/52949364093)：success；编译检查与 pair-aware dialogue 测试步骤通过。
- [Native trainer workflow Run 52949364096](https://github.com/hkm665/ADGI-1.0/actions/runs/52949364096)：success；编译检查与 native trainer 测试步骤通过。
- 两项 workflow 的 head SHA 均与最新代码/测试 HEAD 完全一致。
- 前一精确 HEAD `629e336951c90201aa2c9c0e5de4eb0e1519636d` 的 pair-aware 与 trainer workflows（52949134396 / 52949134391）也均 success。

上述 CI 证明所覆盖的代码路径通过测试，不代表完整 OASST1 全量训练的实际更新分布已经测量。

### 解释边界

这验证了来源元数据与当前 Native trainer 的有效监督 Token 计数在测试路径中一致，并能沿梯度累积边界追踪到 optimizer update。它还没有测量完整 OASST1 全量训练运行中的来源集中度、梯度贡献差异或模型质量变化。上述仍需在获准的研究语料与明确的训练运行中独立审计；当前不启动正式预训练。

## 全量 optimizer-update 暴露审计执行器（2026-12-31）

新增 `scripts/audit_oasst1_optimizer_exposure.py`，审计入口直接调用 `build_text_dataloaders(..., pair_aware_dialogue=True)`，不另造数据切窗逻辑。它按真实 DataLoader 批次顺序迭代一个 epoch，验证每批 provenance 监督 Token 总和与 shifted labels 的有效目标 Token 数一致，并按 `gradient_accumulation_steps` 形成模拟 optimizer-update 分组。

输出包括：
- 固定数据 manifest、切分/采样配置、train/validation windows 和 batches；
- 模拟 optimizer update 数、尾部 partial accumulation 数、监督 Token 总量；
- 对话级 Token 暴露 Gini、Top 1%/10% Token 占比；
- 每个 update 的 microbatch 数、监督 Token 数、对话数、Top 10% 对话 Token 占比；
- 每个对话参与多少个 optimizer updates 的分布（与总 Token 暴露分开统计）。

新增 workflow：`.github/workflows/oasst1-optimizer-exposure-audit.yml`。Push 时仅做编译与 CLI smoke check；手动 dispatch 时可提供 runner-local JSONL 路径执行完整审计并上传 JSON artifact。

**当前状态与边界：** 执行器和 workflow 已提交，但本轮没有可供 GitHub runner 读取的全量 OASST1 JSONL 文件路径或受控数据 artifact，因此尚未执行 47,795 条全量数据审计。不能把 CLI smoke check 写成全量审计结果。该脚本只模拟 DataLoader/梯度累积分组，不运行模型前向、反向或 optimizer.step；Token 归属也不等于真实梯度归属。数据源需由用户/受控 runner 提供，避免把受许可限制的数据复制进仓库。

### Exact-HEAD CI 复验与缺陷修复（2026-12-31）

- 首次加入集中度单测后，Run `52950344017` 在测试中暴露类型假设错误：`concentration()` 接受普通 dict，却调用了 `Counter.most_common()`。同一提交的 pair-aware workflow Run `52950344014` 成功。
- 已修复 Top 20 对话排序：改为对 `counter.items()` 按监督 Token 数降序、dialogue ID 稳定排序，不再依赖 Counter 类型。
- 修复提交：`4eb1ff986e3321f5318a4e4e32c71fd2704613ad`。
- Exact-commit optimizer exposure audit workflow [Run 52950634824](https://github.com/hkm665/ADGI-1.0/actions/runs/52950634824)：success；编译、CLI help、两项单测及 Native DataLoader 集成 fixture 均通过。
- 同一 exact commit 的 pair-aware workflow [Run 52950634825](https://github.com/hkm665/ADGI-1.0/actions/runs/52950634825)：success。
- Run 52950634824 的全量数据执行步骤为 skipped（未提供 runner-local `source_path`），因此这次 CI 只验收执行器和测试，不产生新的 OASST1 全量暴露统计。

**结论：** 执行器代码与集成测试现已通过 exact-HEAD 云端 CI；47,795 对话全量审计仍未执行。需要受控 runner 上可访问且获准用于内部研究审计的 message-span JSONL 路径。生产训练资格仍为 NOT_APPROVED；本次未启动训练、未改变 sampler。

## 全量固定来源版本 optimizer exposure audit 结果（2026-12-31）

### Exact-HEAD 云端执行

- Workflow：[Run 52951659259](https://github.com/hkm665/ADGI-1.0/actions/runs/52951659259)，结论 **success**。
- HEAD：`4514420ad5a10bdec844296b4c42fb5a0af9cfdf`。
- Artifact：`18323774792`，SHA-256：`3daba7c333eca347ecd3a1ba047723482ad134f17ab0794dff4155307b7c63df`。
- 同一 HEAD pair-aware 回归 workflow Run `52951658905`：success。
- 原始归档 revision：`a2c461b87baf5f2c581c20ca75d13d4e7b21c5cb`；归档 SHA-256：`2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7`。

### 重要数据范围澄清

本次固定版本归档实际含 **10,364** 棵 conversation trees；经过现有语料过滤后 **4,033** 棵可用树全部纳入（不是 47,795 棵）。其中 3,630 棵进入 train，403 棵进入 validation；保留 7,603 个 assistant turns。过滤条件包括只保留 en/zh、排除 deleted、review_result=false、synthetic、positive PII 等，并按 whole conversation tree 切分。故本结果只能称为“该固定归档版本下所有当前过滤后可用树的审计”，不能宣称覆盖用户先前提及的 47,795 全量集合。若 47,795 指另一个归档/预处理集合，需要单独确认其来源版本与过滤定义后再审计。

### Native pair-aware DataLoader 实测

配置：batch size=8，max_seq_len=1024，gradient accumulation=1，seed=17，validation fraction=0.1，history cap=256，continuation context cap=128，language_sampling=none；默认 ByteTokenizer（260 vocab），仅用于此数据暴露审计，不是模型最终 tokenizer 或词表方案。

| 指标 | 结果 |
|---|---:|
| Train / validation windows | 110,332 / 7,339 |
| Train batches / simulated optimizer updates | 13,792 / 13,792 |
| Partial accumulation updates | 0 |
| Supervised target tokens | 5,467,243 |
| Train dialogues with target exposure | 3,630 |
| Dialogue-token exposure Gini | 0.4326 |
| Top 1% dialogues' target-token share | 4.96% |
| Top 10% dialogues' target-token share | 28.14% |

语言 target token：en 5,061,874（约 92.58%），zh 369,102（约 6.75%），other 36,267（约 0.66%）。当前 language_sampling=none；此处只是审计观察，不据此直接决定是否启用平衡采样。

### 新发现：update participation 比 token 总量更集中

- Dialogue update-presence Gini：0.9080；Top 1% dialogues 占全部 dialogue-update participation 的 65.83%，Top 10% 占 91.07%。
- 参与度最高的单个对话出现在 3,384 / 13,792 个模拟 updates（约 24.54%）。
- 单个 update 内 Top 10% dialogues 的 target-token share：均值 59.46%，中位数 63.89%；45.27% updates 超过 75%，38.09% updates 超过 90%。
- 这里的 update-presence 是“一个对话是否出现在一个 batch/update”的次数，不是该对话的梯度范数或参数影响。高参与度可能来自少数超长对话生成大量窗口；它提示更新级来源混合不均，但不能单独证明训练偏差或能力损失。

### 下一步诊断（先测量，不改 sampler）

1. 对每个 dialogue 的窗口数、目标 token 数和 update participation 做分位数/长尾分析，识别极长对话尾部。
2. 对照 DataLoader shuffle 后的 update 混合，评估是否需要 dialogue-aware batch sampler；先做离线对照模拟，保证每个 epoch 的窗口和 target token 总量、train/validation split、seed 可复现。
3. 单独报告 en/zh/other target-token 份额；不得把默认 ByteTokenizer 的 260 vocab 当作模型 tokenizer 设计结论。
4. 只有完成上述诊断并取得用户授权后，才考虑改变 sampler；本次没有改变采样策略，也没有训练模型。

### 最终边界

本次成功完成固定来源归档下所有当前过滤后可用树的 Native loader / update-boundary exposure audit。它不是 47,795 对话集合审计，不是模型训练或语言能力评估，也不是数据许可审批。生产训练资格仍为 `NOT_APPROVED`；正式预训练未启动。

## 窗口监督密度与用户上下文预算审计（2026-12-31）

### Exact-HEAD 云端复验

- 全量审计 workflow：[Run 52953145600](https://github.com/hkm665/ADGI-1.0/actions/runs/52953145600)，success。
- Pair-aware 回归 workflow：[Run 52953145201](https://github.com/hkm665/ADGI-1.0/actions/runs/52953145201)，success（71 项）。
- 审计代码 HEAD：`39059f206f2b46a03d7cb098a1955b682889bb4f`。
- Artifact：`18324338379`；SHA-256：`37072e616022c96e052f41d2d878c753e9460482abe5da2b178e6b46b5f7cea8`。

### 全量窗口监督密度

| 指标 | 结果 |
|---|---:|
| Train windows | 110,332 |
| Supervised target tokens | 5,467,243 |
| 每窗口监督 Token 数 P50 | 1 |
| P90 | 71 |
| P99 | 836 |
| Max | 993 |
| 监督目标不超过 1 Token 的窗口 | 97,848（88.69%） |
| 不超过 4 Token 的窗口 | 97,984 |
| 不超过 16 Token 的窗口 | 98,218 |
| 不超过 64 Token 的窗口 | 99,103 |

### 用户上下文预算证据

- 用户上下文发生截断的窗口：73,698（66.80%）。
- 用户上下文长度超过序列长度一半的窗口：98,649（89.41%）。
- 原始用户 Token 长度：P50=1,169，P90=2,372，P99=9,573，max=9,890。
- 保留用户 Token 长度：min=P50=P90=P99=max=1,004。

与代码核对后，当前窗口构造的关键预算表达式为：先尽可能保留用户问题，`max_user_tokens = max_seq_len - 1 - len(user_header) - len(assistant_header) - 2`，这在 max_seq_len=1024 时把用户内容最多保留到 1,004 Token，只给新回答至少留下 1 个目标 Token。长用户问题由此可把回答容量挤压到每窗口 1 Token；每个 assistant 回合因此可能产生数千个低监督密度窗口。

### 解释边界

本次审计使用默认 ByteTokenizer（260 vocab，UTF-8 byte-level）来验证 Native DataLoader 的窗口暴露；它不是最终 tokenizer，也不是最终词表设计。字节级 token 长度不能直接代表未来可增长编码/子词或短语编码的 token 长度。因此：
- 结果足以确认当前窗口预算策略在长上下文输入下存在结构性退化风险；
- 不能把 88.69% 直接外推为最终 tokenizer 或最终训练语料的退化比例；
- 也不能由此推断模型能力、梯度贡献或训练损失。

### 后续设计要求（当前不改变 sampler）

1. 将每窗口最低回答监督容量作为明确预算约束，而不是只保留“至少 1 个目标 Token”。
2. 用户上下文、历史轮次、回答续接上下文和新回答目标共同竞争窗口预算；分配策略应可配置，并随 max_seq_len 变化。
3. 任何截断都必须保留明确 provenance；回答目标仍须每个 Token 恰好监督一次，EOS 只监督一次。
4. 在最终 tokenizer 冻结前，使用 ByteTokenizer 作为压力测试，同时使用候选 tokenizer 做对照；不得用字节级 token 统计替代真实编码长度。
5. 先做窗口构造离线对照与专项回归，不改 sampler、不启动正式预训练。

本次仅新增诊断和报告，没有更改窗口构造算法、采样策略或模型训练状态。生产训练资格仍为 `NOT_APPROVED`。

## 动态回答预算修复与全量对照（2026-12-31）

### 实现

在 `build_pair_aware_answer_windows()` 增加可配置参数 `min_answer_tokens_per_window`，并通过 Native DataLoader 的 `dialogue_min_answer_tokens_per_window` 暴露。默认配置为 128；实际保留预算随 `max_seq_len` 缩放，采用 `min(configured_reserve, max(1, max_seq_len // 8))`。预算先为回答目标留空间，再分配当前用户问题、历史轮次和回答续接上下文。对话历史和续接上下文均不得挤占最低回答预算；超长用户问题保留后缀并记录截断元数据。

该参数已加入 OASST1 optimizer exposure audit CLI 与输出 config。回答目标每个 Token 仍只监督一次，EOS 仍只监督一次。

### 全量 Native DataLoader 对照

- 全量审计 Run [52953692398](https://github.com/hkm665/ADGI-1.0/actions/runs/52953692398)：success，HEAD `8c9e289c1bc73fe3b7396c2b1dc4960d9fcb2a10`。
- 配置：batch=8，seq_len=1024，history cap=256，continuation cap=128，minimum answer reserve=128，seed=17，language_sampling=none。
- Artifact：`18324948656`；SHA-256：`c214a3902d61420e6b9a251d2d878c753e9460482abe5da2b178e6b46b5f7cea8`。

| 指标 | 原窗口策略 | 回答预算策略 |
|---|---:|---:|
| Train windows | 110,332 | 12,942 |
| Supervised target tokens | 5,467,243 | 5,467,243 |
| 每窗口监督 Token P50 | 1 | 419 |
| P90 | 71 | 811 |
| P99 | 836 | 964 |
| 最多 1 个目标 Token 的窗口 | 97,848 | 0 |
| 最多 4 个目标 Token 的窗口 | 97,984 | 39 |
| 用户问题截断窗口 | 73,698 | 729 |
| 用户上下文超过序列长度一半的窗口 | 98,649 | 1,262 |
| 对话窗口数 P99 / max | 1,071 / 3,817 | 16 / 38 |

同一份 train split、同一监督目标 Token 总量下，窗口数减少约 88.27%，监督密度显著提高，原来极端的对话窗口长尾也大幅收敛。这里是窗口构造的离线数据暴露对照，不是模型训练效果或能力提升结论。

### 短序列回归与修正

第一版预算缩放在短序列 fixture 中挤掉了既有的历史轮次上下文，导致 3 项既有测试失败。已将缩放分母从 4 调整为 8：seq_len=1024 时仍保留 128 个目标 Token；短序列则适当缩小保留值，为角色结构与历史轮次留下空间。

最终 pair-aware workflow [Run 52953882564](https://github.com/hkm665/ADGI-1.0/actions/runs/52953882564)：success，72 项测试通过，其中新增长用户问题回答预算专项测试通过。最终测试 HEAD 为 `b018b0608c347c58a00acf5d14fa3f2c3d43f38f`。

### 边界与状态

全量对照使用的仍是 ByteTokenizer 压力测试编码；最终 tokenizer 下必须重跑对照。当前只完成窗口预算策略修复和数据暴露对照，没有启动模型训练、没有改变 sampler。生产训练资格仍为 `NOT_APPROVED`。
