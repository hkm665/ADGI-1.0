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

## 阶段二实测结果（Run 50696892724）

正式宽度短序列实验在 GitHub Actions CPU runner 上通过，artifact ID 为 `17394304081`，SHA-256 为 `5f714a572c55f37c1a17ec7d33db2e1a2a87ff69bd447a5267d8ab90d68899d5`。

- 父模型参数量：35,432,192；49层候选：36,169,984；新增层：737,792。
- 插入位置：24；固定 seed：20261221。
- logits bitwise equal：`true`；最大绝对差和相对差均为 0。
- 阶段 A attention 输出投影梯度范数 2.3784，FFN 输出投影梯度范数 1.2820；更新后两者范数分别为 0.2560、0.4245；上游梯度为 `None`。
- 阶段 B 的 Q/K/V、gate/up 梯度范数分别约为 0.00742、0.00689、0.54567、0.22656、0.20578，全部非零。
- CPU runner 实测耗时 1.523 秒，进程峰值 RSS 703,496,192 bytes（约 671 MiB）；Python 3.12.16、PyTorch 2.16.0+cpu、2线程。

**阶段二判定：通过结构函数保持与梯度可达性门槛。** 该结果仍是短序列、单seed、单插入位置的结构实验；不证明能力收益、旧任务保持、长上下文、吞吐、完整训练或优化器/检查点/持续学习状态迁移。


## 阶段三：延长训练与扩大配对种子数

三种子先导实验显示平均差值略偏向49层，但离散度大，不能作为稳定收益证据。为减少小样本偶然性，本阶段保持任务、模型宽度、插层位置（24）、优化器、学习率、权重衰减、每步token数和两组共享初始化方式不变，只扩大配对随机种子数并延长训练：

- 随机种子：10个连续种子（20261222–20261231）。
- 每个候选训练32次更新；每次8条序列、64 tokens。
- 49层仍采用1次Stage A + 31次Stage B；48层基线进行32次全模型继续训练。
- 记录每个seed的配对验证损失差、均值、样本标准差、标准误、95%配对t区间和胜负次数。
- 仍然是固定的合成模16 next-token任务；两组更新数和token数相同，但49层每次更新多计算一个Transformer block，因此不宣称FLOP严格相等。

**判定原则：** 若区间跨过0或不同种子结果方向不稳定，则结论仍是“尚未证明增长收益”；若区间稳定低于0，也只能说明该合成任务和训练预算下的局部收益，不能外推为语言能力提升、旧能力保持或持续学习安全。此实验不授权合并结构增长机制或发布模型版本。
