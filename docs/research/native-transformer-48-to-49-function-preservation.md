# ADGI 48→49 函数保持插层实验（阶段一）

> **Status: historical mechanism research, not the current base-model specification (2026-12-25).** The 48→49 experiments below study structural growth mechanics only. They do not override the current 12-layer natural-language bootstrap baseline, do not establish a 48-layer starting requirement, and do not prove language-capability gains.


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


## 阶段三实测结果：10 seeds × 32 updates（Run 50822469138）

本轮在正式模型宽度（d_model=256、d_ff=704、48层父模型）下完成十种子配对对照。Artifact ID：`17447303026`；ZIP SHA-256：`4bd6f89b09eb7d449c3c692e84f21bd24f74704a40f9cb393b7a1996574f0541`。运行提交为 `623c605646920803508348d28a691827baca53e1`。

| 指标 | 48层基线 | 48→49增长 |
|---|---:|---:|
| 平均最终验证loss | 1.233641 | 1.220431 |
| 胜出种子数 | 4 | 6 |
| 更新次数 | 32 | 32 |

配对差值定义为（49层loss − 48层loss），均值为 **−0.013210**，样本标准差 **0.043402**，标准误 **0.013725**，95%配对t区间 **[−0.044258, +0.017838]**。区间跨过0，故不能拒绝“无稳定差异”的解释。49层在10个种子中6胜4负，只能称为轻微正向趋势，不能称为能力提升。

训练集loss从约4.18–4.32降至约0.15–0.19，而验证loss均值仍约1.22–1.23；训练/验证差距较大，说明当前只有8条固定训练序列、8条固定验证序列的合成任务不足以给出稳定泛化判断。该实验还没有严格匹配FLOPs：49层每次更新多计算一个Transformer block。

运行环境：Python 3.12.16、PyTorch 2.16.0+cpu、2线程；总耗时141.53秒，进程峰值RSS 1,244,860,416 bytes（约1.16 GiB）。

**阶段三判定：结构增长可训练，但收益未证实。** 不增加层数，不调整正式模型架构，不合并或发布。

## 阶段四：改进评测信号，而不是继续堆训练步数

阶段三暴露的主要限制不是训练没有收敛，而是固定小样本合成任务出现明显训练/验证差距，配对差值方差大。因此下一轮只改评测任务的数据覆盖，不改变48→49插层方法：

1. 使用可复现生成器生成更大的训练/验证序列集合；训练与验证按生成参数/初始状态分组隔离，避免同一小批序列被反复记忆。
2. 保持同一48层初始化配对、同一正式宽度、同一优化器和分阶段增长机制。
3. 同时记录训练loss、验证loss、逐token准确率、各生成子群指标和配对差值；预先固定seed清单。
4. 保留48层基线与49层候选，不新增第三种模型结构；先验证评测信号是否稳定，再决定是否调整Stage A/Stage B。

这一步仍是受控合成任务，不替代真实语言语料评估，也不构成旧能力保持或完整持续学习安全证明。


## 阶段五：条件规则泛化任务（新增实验，等待CI实测）

阶段三的固定模16递增任务每轮反复使用8条训练序列，训练loss已降至约0.15–0.19，但验证loss仍约1.22–1.23。为减少固定样本记忆造成的评估噪声，新实验保持48层基线与48→49增长机制不变，只更换为覆盖更广的条件序列任务：

- 规则token 4、5、6、7分别代表模16加1、加2、减1、减2。
- 数据token为16–31；每条序列先给出规则token和随机起点，再连续生成8个符合规则的后继token。
- 起点token本身是随机值，因此仅屏蔽“规则token预测随机起点”这一目标；其余8个条件转移全部计入loss和token accuracy。
- 训练起点限定16–23；验证起点限定24–31，按起点范围隔离。每次更新使用16条新生成训练序列，验证集128条。
- 8个配对seed（20261232–20261239），每个候选32次更新。每个seed预先生成同一批次序列，供48层和49层两组使用。
- 正式宽度d_model=256、d_ff=704、8 query heads、4 KV heads；插层位置24；保持原有零输出插层、Stage A/Stage B和AdamW设置。
- 除loss外，报告token accuracy、配对差值及95% t区间。

新增实现：
- `scripts/native_transformer_growth_rule_generalization.py`
- `tests/test_native_transformer_growth_rule_generalization.py`
- 已接入 `.github/workflows/native-transformer-growth.yml`。

**当前状态：** 代码与测试已提交到PR分支，CI尚未完成；在获得真实artifact之前不报告任务结果。该任务仍是受控合成算法任务，不能替代真实语言语料或旧能力保持评估。

## 阶段五实测结果：8 seeds × 32 updates（Run 50823746238）

条件规则泛化实验已在 GitHub Actions CPU runner 完成，workflow/job 均为 SUCCESS。Artifact ID：`17447084292`；ZIP SHA-256：`13f79e842aae87c702dfaa3336e2e8e486c7f295f39085c5a094dc51fa0ebf10`；运行提交：`3286fd09aacb4257e7debf33db244f8ed321f424`。

| 指标 | 48层基线 | 48→49增长 |
|---|---:|---:|
| 平均最终验证loss | 3.185030 | 3.189845 |
| 平均最终验证token accuracy | 14.0259% | 14.2822% |
| 配对胜出种子（loss） | 4 | 4 |
| 配对胜出种子（accuracy） | 3 | 5 |

配对差值定义为（49层 − 48层）：
- 验证loss均值 **+0.004815**，样本标准差 **0.037192**，95%配对t区间 **[−0.026278, +0.035909]**。
- 验证token accuracy均值 **+0.002563**（约 **+0.256个百分点**），样本标准差 **0.017066**，95%配对t区间 **[−0.011704, +0.016831]**。

两个区间均跨过0，loss胜负各4，准确率49层胜5/8。两项指标方向不完全一致，不能据此认定49层有稳定泛化优势。所有seed的初始logits均bitwise相同；每seed共享初始化与预生成batch；两组各32次更新、每次16条序列/160个输入token，学习率2e-4、AdamW weight decay 0.01。49层每次更新多计算一个Transformer block，故FLOPs并未严格匹配。

逐seed配对差值（49层−48层）：

| Seed | 验证loss差 | 验证accuracy差 |
|---|---:|---:|
| 20261232 | +0.030720 | −0.019531 |
| 20261233 | +0.012868 | +0.003906 |
| 20261234 | +0.066257 | −0.005859 |
| 20261235 | −0.009084 | +0.007812 |
| 20261236 | +0.021691 | −0.017578 |
| 20261237 | −0.058905 | +0.025391 |
| 20261238 | −0.016567 | +0.025391 |
| 20261239 | −0.008458 | +0.000977 |

训练起点为16–23、验证起点为24–31，但模16转移会让后续状态集合重叠；因此这是不同起点范围上的规则迁移测试，不是验证阶段所有状态token都完全未见。任务仍为合成模16规则任务，验证准确率约14%，没有证明广泛语言能力、旧任务保持或持续学习安全。

运行环境：Python 3.12.16、PyTorch 2.16.0+cpu、2线程；耗时250.72秒，峰值RSS 1,355,046,912 bytes（约1.26 GiB）。

**阶段五判定：48→49函数保持和新层梯度激活机制成立；但在当前条件规则任务中，49层没有显示统计上可确认的泛化收益。** 暂不扩大层数、不合并结构增长机制、不发布。下一步应先诊断Stage A/B训练调度与优化器状态对学习动力学的影响，而不是继续堆层或扩大模型。


## 阶段六：Stage A 切换时机配对消融（已完成，结果见下）

阶段五确认新层的函数保持和梯度激活机制成立，但49层没有相对48层基线显示统计上可确认的验证收益。下一轮不增加模型深度，也不改变任务、插层位置或总更新预算，只改变Stage A持续时间：

- 对照臂：48层模型继续训练32次更新。
- 增长臂：49层候选分别采用Stage A=1、4、8次更新；剩余Stage B更新数分别为31、28、24，总更新数始终为32。
- 每个seed的四个臂共享同一48层初始化、同一预生成训练批次和同一验证集；三个49层臂还共享完全相同的新层随机初始化。
- Stage A逐步记录attention O与FFN down投影的梯度范数、更新前后参数范数、更新L2和相对更新率；零初始化时相对更新率标记为未定义，不用任意epsilon制造巨大比率。
- Stage B逐步记录Q/K/V、gate/up的梯度范数、更新前后参数范数、参数更新L2和相对更新率。
- 每个臂记录最终验证loss与token accuracy，并报告相对48层基线及不同Stage A时长之间的配对差值和95%配对t区间。
- 优化器设置、学习率、权重衰减、训练数据、验证数据和总更新数沿用阶段五。所有增长臂计算49层，因此Stage A时长是预先指定的处理变量；不同臂总FLOPs相同。

新增实现：
- `scripts/native_transformer_growth_stage_a_timing.py`
- `tests/test_native_transformer_growth_stage_a_timing.py`
- `.github/workflows/native-transformer-growth.yml` 增加专项测试和完整8种子配对消融。

**预设判定：** 只有在梯度/更新轨迹符合机制预期，且验证指标对48层基线出现稳定、可复现的改善时，才考虑延长后续研究；若置信区间跨零或方向不稳定，结论仍是“Stage A时长效应未证实”。该实验不证明真实语言能力、旧任务保持或持续学习安全。

## 阶段六实测结果：Stage A=1/4/8 配对消融（Run 50932094088）

本实验在修复Stage A全局梯度裁剪范围后重新执行。此前版本Stage A只裁剪两个新增输出投影，而Stage B和48层基线裁剪所有有梯度参数；该不一致会混淆切换时机效应，因此此前对应结果不用于选择Stage A时长。当前版本在Stage A和Stage B均对optimizer中所有grad非None参数执行统一global norm clipping（max norm=1.0），并记录每步裁剪前全局梯度范数。

- 提交：`ad7da8b1f96c89290a509f3b0ecb0b468003b110`。
- Workflow Run：`50932094088`，job `function-preservation` SUCCESS；专项消融和artifact上传步骤均成功。
- Artifact ID：`17495432234`；ZIP SHA-256：`149997a6f58d53aff42b7c33a31a9444f0673c64a66fa5fe8e0948aa485bc2ee`。
- 原始JSON SHA-256：`f64a32fd22ffe19b06295050e671c0251e5aae72831f030d700af89fe677d469`；实验耗时382.81秒。
- 8个配对seed（20261232–20261239）；每seed包含48层基线和Stage A=1/4/8三个49层臂；每臂32次更新。所有臂共享对应seed的48层初始权重和预生成批次，三个增长臂共享新增层初始化；初始logits逐位一致。
- 记录完整：104条Stage A逐步记录、664条Stage B逐步记录；所有记录均包含全局裁剪前梯度范数，Stage A输出投影更新及Stage B Q/K/V/gate/up梯度与更新字段齐全。零初始化投影的relative update按未定义处理。

### 最终验证结果

| 方案 | Stage A / Stage B更新数 | 平均验证accuracy | 平均验证loss |
|---|---:|---:|---:|
| 48层基线 | — / 32 | 0.140259 | 3.185030 |
| 49层，Stage A=1 | 1 / 31 | 0.140747 | 3.198199 |
| 49层，Stage A=4 | 4 / 28 | 0.140381 | 3.191670 |
| 49层，Stage A=8 | 8 / 24 | 0.146851 | 3.179672 |

相对48层基线的配对差值（49层−48层）：

- Stage A=1：accuracy **+0.000488**，95% CI **[−0.008707, +0.009684]**；loss **+0.013170**，95% CI **[−0.006026, +0.032366]**。
- Stage A=4：accuracy **+0.000122**，95% CI **[−0.009834, +0.010078]**；loss **+0.006641**，95% CI **[−0.011150, +0.024431]**。
- Stage A=8：accuracy **+0.006592**，95% CI **[−0.008359, +0.021543]**；loss **−0.005357**，95% CI **[−0.031412, +0.020697]**。

三个增长臂相互比较的accuracy和loss配对95%区间也全部跨零。Stage A=8的均值方向最好，但8个seed不足以支持它优于1步或4步；同样不能证明三种方案等效。

### 梯度动力学观察

- Stage A延长时，新增输出投影梯度均值下降：Attention O从A第1步的约0.8135降至第8步约0.1298；FFN down从约0.4076降至约0.0700。对应平均update L2也分别从约0.0512降至0.0155、从约0.0848降至0.0290。
- Stage B首步Q/K梯度均值随Stage A时长增加：A=1时约0.000108/0.000101，A=4时约0.000157/0.000159，A=8时约0.000479/0.000492。A=8首步Q/K梯度约为A=1的4.4–4.9倍，而V梯度从约0.01662降至0.01067，早期Q/K相对V的失衡减轻。
- Q/K并未在Stage B持续停滞：以A=1为例，Q/K平均梯度从Stage B首步约0.000108/0.000101增长到末步约0.002751/0.002941。不同臂后段Q/K梯度均增长至相近量级。

### 判定与边界

**机制判定：** Stage A时长确实改变新增层进入Stage B时的梯度状态；更长Stage A能提高Stage B初期Q/K梯度相对V的比例。但该机制差异没有转化为当前32更新预算下可统计确认的验证收益。不能仅凭梯度比例改善选择Stage A=8，也不能把均值最高误写成能力提升。

**工程判定：** 修复后的全局裁剪实验已完成CI，artifact结构与配对统计已从原始JSON复核；此前裁剪不一致版本降级，不再作为时长决策依据。

**边界：** 任务仍是合成conditional modular transitions；8 seeds、32 updates、短序列。结果不证明真实语言能力、旧任务保持、持续学习安全、完整checkpoint/optimizer状态迁移或生产可用性。PR保持Draft/Open/unmerged。

**下一步只沿本问题深入：** 不扩大研究方向；后续验证应围绕Stage A造成的Q/K早期梯度改善是否在更充分训练预算下带来可重复的泛化收益，并继续保持统一全局裁剪与配对数据设计。


## 阶段六补充：64-update预算复验（Run 50938447427，已完成）

为判断32次更新下Stage A时长效应是否只是短训练阶段的瞬态现象，在完全相同的模型、任务、seed清单、配对初始化、预生成批次、Stage A=1/4/8 schedules和统一全局裁剪规则下，将每臂总更新预算从32提高到64。48层基线也训练64次；49层增长臂分别执行1+63、4+60、8+56次Stage A/Stage B更新。该长实验被隔离到独立120分钟CI job，避免与其他增长测试共享30分钟job时限。

### 执行与artifact

- PR head：`70648f433e57afa75a20cf70a36831b696ecc2b2`（PR #287，Draft/Open/unmerged）。
- Workflow Run：`50938447427`，整体SUCCESS；`stage-a-64-updates`与`function-preservation`两个job均SUCCESS。
- 64-update artifact：`17497263565`，ZIP SHA-256：`3838414e4db40d9423e7b3caf48e48a83ed04efe0e64d5d4bab86a9827d90a1a`。
- 64-update JSON SHA-256：`ba1aadd9a46bcf426c627f71ab1858d4ab651b5f3ceca43239ccfc7a3f0bfeb0`；实验耗时1003.69秒。
- 同一run的32-update原始JSON artifact：`17497123749`；JSON SHA-256：`32d016f855189d097a3e9d420792adff433af4b4e30b3ee7d36bc36734a22baa`；实验耗时488.33秒。
- 两份JSON均已从下载的artifact解压并逐字段检查；每份均包含8个seed、三个增长臂的逐步Stage A/B遥测和配对统计。

### 预算与配对完整性

- 8个seed仍为20261232–20261239；父模型48层、候选49层，d_model=256、d_ff=704，插入位置24。
- 64-update每臂更新数为64；baseline 64步；增长臂A=1/4/8分别为1+63、4+60、8+56步。逐seed trace长度均符合预设。
- 三个增长臂初始logits逐位一致；每seed共享新增层初始化和预生成训练批次；所有记录使用Stage A/B一致的optimizer-wide global norm clipping（max norm=1.0）。
- 三个增长臂均实际计算49层，彼此的更新数、token预算和模型计算图相同，因此A=1/4/8之间可视为同计算预算的Stage A时长对照。**48层baseline每步只计算48层，故49层增长臂与48层baseline并非严格FLOPs匹配**；本实验不能据此宣称增长路线比固定深度路线更省计算。

### 64-update最终验证结果

| 方案 | Stage A / Stage B更新数 | 平均验证accuracy | 平均验证loss |
|---|---:|---:|---:|
| 48层基线 | — / 64 | 0.327148 | 2.764585 |
| 49层，Stage A=1 | 1 / 63 | 0.323730 | 2.790069 |
| 49层，Stage A=4 | 4 / 60 | 0.310547 | 2.801632 |
| 49层，Stage A=8 | 8 / 56 | 0.318848 | 2.798815 |

相对48层基线的配对差值（49层−48层）：

- Stage A=1：accuracy **−0.003418**，95% CI **[−0.033128, +0.026292]**；loss **+0.025484**，95% CI **[−0.065468, +0.116436]**。
- Stage A=4：accuracy **−0.016602**，95% CI **[−0.032190, −0.001013]**；loss **+0.037048**，95% CI **[−0.044059, +0.118155]**。
- Stage A=8：accuracy **−0.008301**，95% CI **[−0.034960, +0.018359]**；loss **+0.034230**，95% CI **[−0.089752, +0.158212]**。

A=4的accuracy配对区间在未作多重比较校正的名义95%水平下略低于0（约−1.66个百分点，区间约−3.22至−0.10个百分点）；但loss区间跨零，且三个Stage A时长之间的配对accuracy/loss区间均跨零。该单项窄幅结果应视为探索性负向信号，不能当作已经确证的普遍退化。A=1与A=8相对baseline的accuracy区间也跨零。所有三个增长臂的平均loss均高于48层baseline，但对应配对区间仍跨零。

### 64步梯度动力学

- Stage B首步Q/K/V平均梯度与32步实验一致：A=1约0.0001079/0.0001013/0.016623；A=4约0.0001573/0.0001590/0.014030；A=8约0.0004789/0.0004924/0.010671。A=8相对A=1的首步Q/K梯度约4.4–4.9倍，说明Stage A时长对刚进入Stage B时的梯度分配影响可复现。
- 64步训练末端，Stage B Q/K梯度均值分别约为：A=1的0.002061/0.002053；A=4的0.002270/0.002228；A=8的0.002444/0.002501。较长Stage A的Q/K梯度优势仍可观察到，但差距远小于首步的倍数差。
- Stage A输出投影梯度均值随A增加而下降：attention O约0.8135→0.4435→0.3023；FFN down约0.4076→0.2254→0.1562。这符合输出投影逐步离开零点后，阶段A梯度尺度逐步下降的机制预期。

梯度范数变化说明训练动力学被改变，但不能单独代表新增层学到了有效、独立的算法变换，更不能代表最终能力提高。

### 32与64更新预算的联合解释

两种预算下的Stage A均值排序并不稳定：

- 32更新时A=8的accuracy均值最高（0.146851），loss均值最低（3.179672），但相对baseline和其他Stage A schedule的所有配对95%区间均跨零。
- 64更新时A=4的accuracy均值最低（0.310547）；A=1均值最高（0.323730），但相对48层baseline的accuracy区间跨零。A=4对baseline出现名义负向accuracy区间，但没有经多重比较校正，也没有loss指标的显著配套证据。
- 32与64步的绝对验证指标不可直接横向比较，因为训练预算不同；可比较的是每个预算内部的配对差异及其方向。当前没有一个Stage A时长在两个预算下都稳定胜出。

### 阶段六最终判定

1. **机制结论成立：** Stage A时长会改变新增层进入Stage B时的Q/K/V梯度分配；A较长时，初期Q/K相对V的梯度比例更高。该现象在32与64更新预算下均出现。
2. **收益结论不成立：** 32步下A=8只有非显著的正向均值；64步下三个增长臂的平均accuracy和loss均未优于baseline的明确统计证据。A=4的名义accuracy负向信号需要谨慎看待，不能据此宣称所有扩层都会退化。
3. **Stage A选择暂不定案：** 不将A=8或任何其他时长设为默认策略；目前证据不支持按单一梯度比例指标决定切换时机。
4. **渐进扩层总命题尚未验证：** 现有实验只覆盖48→49和一个合成条件规则任务。尚未证明2→3→4逐层增长、真实语言能力增益、旧任务/知识保持、扩展触发条件、全FLOPs预算下的经济性、完整optimizer/checkpoint状态迁移或长期持续学习安全。
5. **后续工作边界：** 仍沿同一研究主线，先分析当前负向/不确定结果并补齐严格的计算预算比较与能力保持证据；不因梯度轨迹好看而直接扩大模型深度，不合并、不发布、不部署。



## 阶段七：训练后新增Block因果贡献消融（Run 50942422988，已完成）

阶段六显示Stage A时长改变了新增层的梯度动力学，但没有在48层基线之上带来可确认的验证收益。仅看梯度和参数更新仍不能回答新增Block是否真正学到了有用变换。因此本阶段不改训练流程，只在每个训练完成的49层模型上执行一次局部因果干预：

- 使用同一验证batch先评估完整49层模型；
- 临时将新增Block的Attention `o_proj.weight` 与SwiGLU `down_proj.weight` 置零，使标准残差Block退化为恒等映射；父模型及其他参数保持不变；
- 再评估旁路模型，记录loss、accuracy和logits差异；
- 在finally中恢复两个输出投影权重和模型原training状态；
- 定义 `loss_improvement_from_new_block = bypass_loss - full_loss`，因此**正值表示新增Block降低loss，负值表示新增Block使loss变差**；accuracy improvement定义为full accuracy减bypass accuracy。

源码结构复核确认当前实验配置下Attention `o_proj` 与SwiGLU `down_proj` 均为无bias线性层，TransformerBlock两条子层均以残差相加；故同时置零两个输出投影会使该Block成为恒等残差映射。该解释限定于本实验的标准Transformer配置（LCSI等额外支路关闭），不外推到带额外状态支路的模型。

### 执行、CI与artifact

- 代码提交：`2482007f8df6950458e2e209336592f44e2fc46a`；专项测试提交：`8e805879bb36e760108e2cf02efceb270e64b257`。
- PR #287 head：`8e805879bb36e760108e2cf02efceb270e64b257`，仍为Draft/Open/unmerged。
- Growth workflow Run：`50942422988`，两个job均SUCCESS；Native Transformer Run：`50942422947`，SUCCESS。
- 专项测试日志明确显示 `test_identity_new_block_has_zero_measured_contribution_and_is_restored` 通过；该测试验证恒等Block的测量贡献为零且参数被恢复。
- 32-update artifact：ID `17499776139`，ZIP SHA-256 `e2b79a1526ef6bd569cf8575f28077fba2c52d4ac980cc840fb57df3397acea7`。
- 64-update artifact：ID `17498909776`，ZIP SHA-256 `659f207dafc686d524b9c0caa1da1f30fa831f40ff26f28389230c73fce5c598`。
- 两份ZIP均已下载并在本地解压检查；32-update JSON和64-update JSON分别包含8个seed、A=1/4/8三个训练臂的完整贡献测量及聚合统计。CI运行和artifact上传成功，且统计值已直接从原始JSON复算。

### 32-update因果消融结果

| Stage A | 新Block loss improvement均值 | 95%配对t区间 | accuracy improvement均值 | 95%配对t区间 | logit delta RMS均值 |
|---|---:|---:|---:|---:|---:|
| 1 | -0.003013 | [-0.005200, -0.000825] | -0.001465 | [-0.008529, +0.005599] | 0.014067 |
| 4 | -0.005222 | [-0.007976, -0.002467] | -0.001099 | [-0.006121, +0.003924] | 0.016263 |
| 8 | -0.004639 | [-0.007850, -0.001429] | -0.000122 | [-0.004084, +0.003840] | 0.017509 |

三个Stage A schedule的loss improvement区间均严格低于0；accuracy区间均跨0。新增Block确实改变了logits（RMS约0.0141–0.0175），但在该验证集上，完整Block的loss反而高于恒等旁路模型。准确率差异没有统计上可确认的方向。

### 64-update因果消融结果

| Stage A | 新Block loss improvement均值 | 95%配对t区间 | accuracy improvement均值 | 95%配对t区间 | logit delta RMS均值 |
|---|---:|---:|---:|---:|---:|
| 1 | -0.016455 | [-0.023597, -0.009314] | +0.000488 | [-0.002202, +0.003178] | 0.024466 |
| 4 | -0.018315 | [-0.026921, -0.009710] | -0.002319 | [-0.004824, +0.000185] | 0.025606 |
| 8 | -0.020989 | [-0.029396, -0.012583] | -0.003296 | [-0.007270, +0.000678] | 0.028204 |

三个Stage A schedule的loss improvement区间仍全部严格低于0；accuracy区间仍跨0。完整新增Block相对旁路模型使验证loss平均增加约0.0165–0.0210，logits变化RMS约0.0245–0.0282。逐seed原始值显示64-update三个schedule下8个seed的loss improvement均为负。

### 因果解释与当前判定

1. **新Block并非没有参与计算。** 完整模型与旁路模型的logits存在可测差异；新Block的输出分支已经离开零点，且前序实验记录到上游参数获得梯度并发生更新。
2. **但“发生变化”不等于“学到有用能力”。** 在当前合成conditional modular transitions任务和当前训练配方下，旁路新增Block反而降低验证loss；32与64更新预算、A=1/4/8三种schedule的loss差方向一致，六个聚合区间均严格低于零。
3. **准确率证据较弱。** 所有accuracy improvement置信区间均跨零，因此不能声称新增层稳定改变了离散预测正确率；更准确的说法是它稳定地改变了logits，并使当前验证loss恶化。
4. **这不是“48→49必然有害”的普遍定理。** 干预只识别当前训练模型、当前验证batch和当前合成任务中的局部新增Block贡献；它不说明新增层在更大数据、更充分训练、不同初始化/训练目标或真实语言任务中必然无效。
5. **增长机制的能力收益仍未通过验收。** 现有证据支持函数保持和梯度可达性，但不支持新增层在本任务上提供正向净能力贡献；因此不选择Stage A默认值、不继续增加层数，也不把逐层自增长描述为已验证能力。

### 下一步边界

下一步仍只围绕同一个问题：弄清楚为什么新Block的可训练参数在训练后对验证loss产生负贡献。需要先在同一因果框架中区分“新增Block本身的表征/变换质量”与“训练时对父模型参数的共同扰动”，而不是立刻铺开2→3→4层增长或引入新的架构机制。当前结果仍限于合成任务，尚未验证真实语言能力、旧任务保持、长期持续学习安全、完整checkpoint/optimizer状态迁移或FLOPs匹配下的经济性。


## 阶段八：Parent-Frozen对照与双预算复验（Run 50955078155，已完成）

阶段七发现：联合训练的49层模型中，新增Block相对恒等旁路的loss贡献为负。为了判断这是否只是父模型共同训练/参数漂移与新增Block之间的相互作用，本阶段增加一个Parent-Frozen对照臂：

- Joint A=1：48层父模型与新增Block按原Stage A=1 / Stage B流程共同训练。
- Parent-Frozen A=1：冻结全部48层父模型，只训练插入的新增Block；Stage A训练新增Block的两个输出投影，Stage B解冻新增Block上游参数。
- 两组共享seed、新增Block初始化、预生成训练batch、验证batch、总更新数和AdamW超参数；冻结臂父参数训练前后逐参数核对。
- 两组训练结束后都执行新增Block bypass因果消融。

**关键设计限制：** 本次冻结的48层父模型是训练开始时的随机初始化父模型，并不是已经学会任务的预训练父模型。因此该实验只能检验“新增Block能否在一个固定随机底座上学到有用变换”，不能回答“冻结已学成父模型是否有利于继承旧知识”。

### 执行、CI与artifact

- 最新实验代码head：`d285e4ac5ab7cc319a2b77e6ad1567062c9dcb3c`。
- Growth workflow Run：`50955078155`，整体SUCCESS；`function-preservation` job `157303798389`与`stage-a-64-updates` job `157303798987`均SUCCESS。
- 32-update artifact：`17505870691`，名称`adgi-native-transformer-growth-experiment`，ZIP SHA-256：`c260d6580c7bbf9d950583be31adfa9f4426e973a40e43cc6aa30d54db9a0af5`。
- 64-update artifact：`17504719226`，名称`adgi-stage-a-64-update-evidence`，ZIP SHA-256：`14a966eaccf2b7953b60c13d2d6a3e40f82f8dba1179bc5ddc7b4e2f327a65a1`。
- Native Transformer Run：`50955078176`，job `157305574005` SUCCESS。
- 两份Growth artifact均已下载并直接解析JSON；8个seed均为`20261232–20261239`，父层参数漂移在冻结臂中逐seed严格为0。

### 新增Block因果贡献：冻结组与联合训练组呈相反方向

定义仍为`bypass loss - full loss`；正值表示保留新增Block降低loss，负值表示新增Block反而提高loss。

| 训练预算 | 训练臂 | 新Block loss improvement均值 | 95%配对t区间 | 新Block accuracy improvement均值 | 95%配对t区间 |
|---|---|---:|---:|---:|---:|
| 32 updates | Joint A=1 | -0.003013 | [-0.005202, -0.000825] | -0.001465 | [-0.008529, +0.005599] |
| 32 updates | Parent-Frozen A=1 | +0.555843 | [+0.511232, +0.600454] | +0.021118（+2.11个百分点） | [+0.007120, +0.035117] |
| 64 updates | Joint A=1 | -0.016455 | [-0.023597, -0.009314] | +0.000488 | [-0.002202, +0.003178] |
| 64 updates | Parent-Frozen A=1 | +0.693229 | [+0.648228, +0.738229] | +0.067993（+6.80个百分点） | [+0.060486, +0.075500] |

- Parent-Frozen臂在32与64 updates下均为8/8 seeds的loss improvement正值；Joint A=1在32 updates下仅2/8、64 updates下0/8为正。
- 冻结臂父模型参数漂移L2均值严格为0；`all_parent_parameters_frozen=true`。
- 这说明新增Block不是没有学习能力：在固定随机父模型上，它确实学到对当前合成验证任务有正贡献的变换。
- 与此同时，联合训练臂中新增Block的净贡献在两个预算下均为负。由此可知新增Block的贡献高度依赖父模型训练状态和共同优化路径；不能只凭新增层梯度可达或参数发生更新就判定其学到了有益能力。

### 整体模型表现：冻结随机父层明显落后

| 训练预算 | 训练臂 | 最终验证loss均值 | 最终验证accuracy均值 |
|---|---|---:|---:|
| 32 updates | 48层Joint baseline | 3.185032 | 14.03% |
| 32 updates | 49层Joint A=1 | 3.198195 | 14.07% |
| 32 updates | 49层Parent-Frozen A=1 | 3.633940 | 3.34% |
| 64 updates | 48层Joint baseline | 2.764585 | 32.81% |
| 64 updates | 49层Joint A=1 | 2.78989 | 32.41% |
| 64 updates | 49层Parent-Frozen A=1 | 3.49655 | 8.03% |

冻结臂相对Joint A=1的配对最终表现差异：

- 32 updates：loss +0.435745，95% CI [+0.317270, +0.554221]；accuracy -10.73个百分点，95% CI [-13.16, -8.30]个百分点。
- 64 updates：loss +0.706660，95% CI [+0.583091, +0.830229]；accuracy -24.38个百分点，95% CI [-28.60, -20.15]个百分点。

因此，“新增Block在冻结组有正向局部贡献”与“冻结组整体模型更好”是两件不同的事。前者成立，后者明显不成立。冻结组底座从未学会任务，新增层的正向贡献不足以弥补父模型未训练造成的整体能力缺口。

### 阶段八判定

1. **双预算机制复现：** 32与64 updates都显示，Parent-Frozen新增Block对当前验证loss有稳定正贡献，而Joint A=1新增Block贡献为负；父层冻结臂的父参数漂移严格为零。
2. **不能归因于已学知识保持：** 冻结对象是随机初始化父模型，而非已训练父模型。实验没有测试旧知识继承，也没有测试训练后父模型的冻结扩层。
3. **共同训练相互作用成为下一步待检验因素：** 联合训练中新增Block负贡献可能与父模型/新增Block的共同优化路径有关，但当前对照尚不能把原因分解为父模型漂移、表示协同、优化器状态或数据适配问题。
4. **Stage A时长仍不定案：** 本对照只使用A=1；不据此选择A=1/4/8的默认时长。
5. **渐进式自增长总命题仍未通过验收：** 现有结果仅来自48→49、合成条件规则任务和短训练预算；尚未验证从已训练小模型逐层增长、真实语言能力、旧任务保持、容量瓶颈触发、长期持续学习安全、完整checkpoint/optimizer状态迁移或严格FLOPs预算下的经济性。

### 下一阶段唯一实验：从已训练父模型分叉

下一轮不再冻结随机父模型。先训练48层父模型并保存同一个已训练checkpoint，再从该checkpoint分叉：

- A：冻结已训练48层父模型，只训练新插入的49层Block；
- B：父48层与新增Block联合训练；
- C：48层父模型继续训练、不扩层。

三个分支必须共享父checkpoint、seed、后续训练数据顺序和验证集；插入新Block后先验证扩层前后logits函数保持。训练预算应同时报告updates、tokens和FLOPs，不能把不同深度的相同update数冒充等FLOPs。最终对三组都测新Block bypass贡献、最终任务泛化，以及父模型旧任务保持。只有这组实验才能直接回答“冻结已学知识是否有利于逐层扩展”。

该下一阶段目前是实验设计，尚未提交实现或运行。PR #275/#287继续保持Draft/Open/unmerged；不合并、不发布、不部署。


## 阶段六补充：64-update复验与Parent-Frozen消融（Run 50966745999，64-update job已完成）

本次head `adc41fada02375f8f8f0ce77d7d9748ad418ce0f`重新执行64-update Stage A实验，并增加Parent-Frozen A=1对照。64-update job `157342161607` SUCCESS；artifact ID `17509224826`，名称 `adgi-stage-a-64-update-evidence`，大小576,751 bytes，ZIP SHA-256 `f0efe557190b1c0a6ef9f7cf2d74cf34037b12ff7ef4993d252b2a058636020f`。下载后ZIP SHA与GitHub artifact登记digest一致，内部JSON已直接复算。8 seeds仍为20261232–20261239，所有臂64 updates，统一optimizer-wide global norm clipping。

### 最终验证结果

| 方案 | 平均验证accuracy | 平均验证loss |
|---|---:|---:|
| 48层基线 | 0.328247 | 2.764856 |
| 49层，Stage A=1 | 0.323975 | 2.788567 |
| 49层，Stage A=4 | 0.311523 | 2.799872 |
| 49层，Stage A=8 | 0.320923 | 2.800248 |

配对差值（49层−48层）：
- A=1：accuracy **−0.004272**，95% CI **[−0.034770, +0.026225]**；loss **+0.023711**，95% CI **[−0.064958, +0.112380]**。
- A=4：accuracy **−0.016724**，95% CI **[−0.032843, −0.000604]**；loss **+0.035017**，95% CI **[−0.046087, +0.116120]**。
- A=8：accuracy **−0.007324**，95% CI **[−0.032961, +0.018312]**；loss **+0.035392**，95% CI **[−0.090098, +0.160882]**。

A=4相对48层baseline出现名义95%准确率负向区间，但该比较属于多个探索性比较之一，未做多重比较校正；loss区间跨零，A=1/A=8准确率区间也跨零。三个Stage A schedule相互比较的准确率和loss区间全部跨零。故不把A=4的单项结果解释为已确证的普遍退化，也不选择任何Stage A时长为默认值。

### 新Block因果旁路结果

定义 `loss_improvement = bypass_loss - full_loss`，正值表示保留新增Block降低loss，负值表示新增Block使loss变差。

| Stage A | loss improvement均值 | 95% CI | accuracy improvement均值 | 95% CI |
|---|---:|---:|---:|---:|
| 1 | -0.016405 | [-0.023602, -0.009207] | +0.000977 | [-0.001291, +0.003244] |
| 4 | -0.018308 | [-0.026931, -0.009685] | -0.001953 | [-0.004178, +0.000272] |
| 8 | -0.021077 | [-0.029556, -0.012598] | -0.003052 | [-0.006990, +0.000886] |

三个schedule下loss improvement区间均严格低于零；accuracy区间均跨零。即新增Block改变了模型输出，但在当前合成验证任务上完整Block的loss均劣于旁路模型。不能将梯度可达或参数更新当作正向能力证据。

Parent-Frozen A=1臂中父参数更新L2严格为0；新增Block的loss improvement均值为 **+0.693229**，95% CI **[+0.648228,+0.738229]**，accuracy improvement均值 **+0.067993**，95% CI **[+0.060486,+0.075500]**。但该冻结臂冻结的是本次实验开始时的随机初始化父模型，不是已经学会旧任务的父模型，不能用来证明冻结已学知识后扩层更好。

**阶段六补充判定：** 64-update下Stage A时长未产生稳定收益；联合训练新增Block的局部loss贡献仍为负，而冻结随机父层时新增Block有明显正向局部贡献。父模型训练状态/共同优化路径与新增层贡献之间存在值得进一步检验的交互，但本对照不能确定具体原因。

## 阶段九：已训练父模型分叉增长pilot（Run 50966745999，已完成）

本阶段终于从一个已训练的48层父checkpoint分叉，而不是冻结随机初始化父模型。每个seed建立三个分支：
- `frozen_parent_49`：冻结已训练48层父参数，只训练新增Block；
- `joint_parent_49`：父模型与新增Block联合训练；
- `continue_parent_48`：不扩层，48层继续训练。

新任务由父模型已经见过的四种运算token构成双步组合，不引入未见embedding token；训练值区间16–23，验证值区间24–31；每个训练batch 50%旧单步任务与50%新组合任务。三个分支共享父checkpoint、恢复的AdamW状态、seed对应的预生成batch和验证集。插入第24位置的新Block通过零初始化输出投影保证初始logits与48层父模型bitwise相等。每分支96次更新。两个seed的父checkpoint训练终点并不相同，因此这只是小样本pilot，不是确认性实验。

### CI、artifact和复算

- PR #287 head：`adc41fada02375f8f8f0ce77d7d9748ad418ce0f`，仍为Draft/Open/unmerged。
- Growth workflow Run：`50966745999`；`trained-parent-readiness-pilot`与`trained-parent-growth-pilot`均SUCCESS。
- Growth artifact：`17508916575`，名称 `adgi-trained-parent-growth-branches`，大小31,469,924 bytes，SHA-256 `aef96d28d8c4d1b49e61966fb49f0742a6b524d2f3544cab02473b46a98ee2e6`。下载后SHA与登记digest一致，内部JSON已解析复算。
- Native Transformer workflow同head对应run `50966746003`，job `native-transformer-cpu` SUCCESS。
- 两个seed：20261241、20261242；每seed均验证插层前后logits逐位相等，checkpoint中AdamW状态恢复成功，输出49层checkpoint。

### 96-update整体验证表现（两个seed均值）

| 分支 | 旧任务accuracy | 新组合任务accuracy | 旧任务loss | 新组合任务loss |
|---|---:|---:|---:|---:|
| 冻结父模型，49层 | 90.23% | 26.17% | 1.3068 | 1.9628 |
| 联合训练，49层 | 84.18% | 38.09% | 0.9605 | 1.7956 |
| 继续训练，48层 | 78.71% | 38.09% | 1.0299 | 1.7101 |

联合训练49层与48层继续训练的新组合任务准确率均值相同（38.09%）；49层新组合任务loss均值反而更高（1.7956 vs 1.7101）。因此当前没有证据表明新增深度在整体任务准确率上带来额外收益。冻结父层分支旧任务准确率最高，但新组合任务准确率明显较低；不能只看旧任务保持而忽略新任务学习。

### 时间轨迹与新增Block旁路

在训练更新1、16、32、64、96测量完整模型与新增Block旁路模型。联合训练分支的新任务loss improvement（bypass−full）：

| Seed | update 16 | update 32 | update 64 | update 96 |
|---|---:|---:|---:|---:|
| 20261241 | +0.02709 | +0.01743 | +0.01128 | +0.00657 |
| 20261242 | +0.00833 | +0.00935 | +0.00090 | +0.00159 |

两个seed在训练中期都观察到新增Block对新组合任务loss的正向局部贡献，但到96步时贡献缩小到约0.0016–0.0066；新增Block对新任务accuracy的最终改善分别为−0.00977和0。与此同时，父模型参数漂移L2从update 1的约0.13–0.17增长到update 96的3.06和4.30。父层继续训练的48层控制组也出现相近量级漂移（3.18和4.23）。

这意味着新增Block在训练轨迹中并非完全无用：它在部分中期节点对新任务loss有正向局部贡献；但该贡献随训练推进明显衰减，最终不足以在整体新任务准确率上超过48层继续训练。由于父层在Joint组与48层控制组都发生大幅漂移，当前数据不能将贡献衰减单独归因于父层漂移，也不能断言冻结父模型一定更好。

### 阶段九判定

1. **扩层函数保持成立：** 已训练父模型插入49层后，初始logits逐位一致。
2. **训练checkpoint可加载：** 父模型AdamW状态恢复成功；但当前测试尚未逐张量比较恢复前后每一个optimizer state tensor，也尚未验证恢复后的下一步更新与不中断训练逐位一致。
3. **旧任务保持尚不充分：** 冻结父层参数不漂移，但新增Block本身仍会影响输出；联合训练时旧任务准确率下降。需要更充分、多seed的旧任务保持评估。
4. **新增Block存在短暂局部贡献，但最终贡献很小：** 两个seed的中期新任务loss improvement为正，最终降至0.0066和0.0016；最终accuracy improvement没有正向一致性。
5. **未证明增长优于不扩层：** 联合49层与48层继续训练的新任务accuracy均值相同，49层loss更高；两seed远不足以做确认性结论。
6. **计算效率未验证：** 各分支更新步数相同，但49层比48层每步多计算一个Block；未做严格FLOPs配平，不能声称渐进扩层更经济。
7. **总体结论仍为pilot：** 当前证据不足以批准2→3→4或48→49自动增长功能进入生产核心；不合并、不发布、不部署。

 
## 固定训练预算的已训练父模型准备实验（下一轮修正）

前一轮 readiness pilot 在首次达到 90% 旧任务准确率时提前停止，导致两个 seed 的父 checkpoint 分别来自不同训练步数（160 与 256）。这使跨 seed 汇总混入父模型成熟度差异。虽然每个 seed 内部的 A/B/C 分支仍是配对的，但跨 seed 结果不适合直接合并解释。

下一轮已将 pilot 改为**每个 seed 固定训练 256 updates**，在固定终点评估 90% 门槛，不再提前停止，也不从训练中途挑选 checkpoint。任一 seed 在固定终点未达门槛，整个 readiness pilot 判为不通过，不进入后续增长比较。checkpoint 仍保存模型、AdamW optimizer 与 global step。

这项修正只消除父模型训练预算不一致这一混淆，不代表 256 updates 已被证明是充分训练预算；必须等新 CI artifact 核实所有 seed 的固定终点指标后才能决定是否启动确认性三分支实验。当前仍是合成模运算任务，不构成自然语言能力或扩层收益证明。


## Checkpoint 冻结策略恢复契约（实现候选，待 CI 验证）

已在隔离分支 `chatgpt/checkpoint-trainability-contract-20261222` 补充 Native checkpoint 的参数可训练状态恢复：

- 保存每个稳定参数名对应的 `requires_grad` 布尔值，而不是依赖 `state_dict`（PyTorch 的 `state_dict` 不包含该属性）。
- 保存 `training_stage` 与 `freeze_policy` 元数据，支持区分 Stage A / Stage B。
- 加载前先验证参数名称集合、布尔值类型、stage/policy 元数据，以及 optimizer state 可恢复性；参数清单不匹配时不得先修改模型或 optimizer。
- 加载模型参数后恢复逐参数可训练状态，再恢复 optimizer state。
- 新增严格选项 `require_trainability_state` 和 `expected_training_stage`。确认性续训可要求两者；旧 checkpoint 默认保持调用方当前的冻结设置并明确返回 `trainability_state_restored=false`，不会伪装成完整恢复。
- EWC 参数名检查使用 checkpoint 中的目标 trainability map，避免把当前构造模型的临时默认状态误当作 checkpoint 的冻结策略。
- Growth 分支 checkpoint 记录 Stage B 与父模型/新增层冻结策略；父模型 readiness checkpoint 标记为训练完成状态。

新增测试覆盖通用 checkpoint 的冻结状态恢复、旧 checkpoint 兼容、参数名称错配的原子拒绝，以及 48→49 增长测试中的 Stage A 冻结/Stage B 解冻恢复和 optimizer 精确续训对照。

**状态边界：**这些代码目前只在隔离分支上提交，尚未合入 PR #287，也尚未通过 CI。必须等 PR #287 当前长实验结束后再将分支提交接入该 PR，避免取消正在运行的实验。当前不能声称冻结策略恢复已通过验收。


## 固定 256-update 已训练父模型的 48→49 三分支结果（探索性，2 seeds）

PR #287 head `aee0261` 的 Growth CI 中，固定训练预算 readiness pilot 与 trained-parent growth pilot 均成功。两个父模型均从头训练恰好 256 updates，最终旧任务验证准确率分别为 91.992%（seed 20261241）与 90.625%（seed 20261242），均超过预先设定的 90% 门槛。未提前停止、未挑选中途 checkpoint；两个父 checkpoint 均包含模型和 AdamW 状态。

Growth artifact：
- artifact ID：`17510837851`
- ZIP SHA-256：`1e3b96a7c6172ae137a68922b4513638d52c2cfb29e838251ab2aaca08e20548`
- 两个 seed；每个分支 96 mixed-task updates；每 seed 使用同一父 checkpoint、同一混合训练 batch 序列和同一新增层初始化。
- 新任务是已见运算符的双步组合，训练值域与验证值域分离；旧任务是单步运算。
- 48/49 层分支 update/token budget相同，但49层每步计算量更高；不是 FLOPs 配平。

| 分支 | 旧任务准确率均值 | 新组合任务准确率均值 |
|---|---:|---:|
| Frozen parent 49 | 95.51% | 30.47% |
| Joint parent 49 | 83.69% | 31.45% |
| Continue parent 48 | 87.99% | 34.47% |

按 seed 配对，Joint-49 相对 Continue-48 的新任务准确率差值分别为 -5.27 与 -0.78 个百分点；旧任务准确率差值分别为 -0.20 与 -8.40 个百分点。只有两个 seed，故只报告逐 seed 差值和均值，不构造确认性置信区间。

新增层 bypass 因果消融（`bypass_loss - full_loss`，正数表示新增层降低验证 loss）：
- Joint-49：seed 20261241 为 +0.00442；seed 20261242 为 -0.01314，方向相反。
- Frozen-49：seed 20261241 为 +0.11701；seed 20261242 为 -0.17947，方向相反且异质性很大。

因此，即使父模型已学会旧任务，当前插层机制仍未显示稳定新增能力；49层联合训练在新任务准确率上未超过48层继续训练。函数保持（扩层初始 logits 逐位相等）成立，但不等于扩层后训练有效。该结果不证明自然语言能力、深度增长的普遍规律或计算经济性。

## 本轮 CI 状态

固定 256-update readiness pilot job 与 trained-parent growth pilot job均成功；Native Transformer workflow `50971777833` 成功。PR #287 head `aee0261` 的 64-update Stage A 与 function-preservation 长任务仍在运行，尚未形成最终整轮证据。以上数据仅为探索性 2-seed pilot，后续确认性实验至少需要 8 个固定预算 seed，并严格记录 FLOPs。

## Follow-up: checkpoint compatibility and parent-pilot reproducibility gate (2026-12-22)

The PR #288 validation exposed two issues that must be resolved before treating the trained-parent growth path as reliable:

1. The fixed-step parent-readiness pilot produced materially different trajectories for seed 20261241 across two CI runs, despite matching script logic, configuration, seed, batch construction, and update count. The earlier artifact ended at 91.99% validation accuracy; the later artifact ended at 78.52% (best observed 81.05%). Seed 20261242 remained above threshold in both runs. The two runs both installed PyTorch `2.16.0+cpu`; inspection of the pilot script revisions found no algorithmic difference (the PR #288 revision only added checkpoint training-stage/freeze-policy metadata), and both runs used two CPU threads. Re-reading both raw JSON histories shows that divergence begins as tiny floating-point differences and is then amplified by optimization: for seed 20261241, validation loss differs by only (2.38\times10^{-7}) at updates 16 and 32, grows to (8.63\times10^{-4}) at update 48, and reaches a 13.46-percentage-point accuracy gap by update 256. Seed 20261242 stays much closer through most of training, with its final accuracy differing by 1.17 percentage points. This is consistent with sensitivity to small numerical execution differences, not evidence of different data or task definitions. The job logs add a concrete environment difference: both used runner version `2.338.2`, image `ubuntu-26.04` / image version `20261214.36.1`, Python 3.12, and PyTorch `2.16.0+cpu`; however, the successful parent pilot ran on Azure `westus3`, while the failed rerun ran on AWS `us-west-2`. This makes host/CPU implementation differences a plausible source of the tiny initial numerical perturbation, but CPU model details were not captured, so this is not yet a proven cause. As a useful control, the two 64-update Stage-A jobs ran on different Azure regions (`westus2` and `centralus`) and their parsed JSON outputs were identical in every field except elapsed wall time; their final per-seed metrics and training traces match exactly. The second artifact is PR #288 run `50972912543`, artifact `17512207132`, ZIP digest `89993e3aa51291724aeb827111681b4d156572dfb39c35d9bf9497e37ab283fa`; it exactly reproduces PR #287 artifact `17510909580` at the parsed-JSON field level apart from `elapsed_seconds`. Thus the reproducibility failure is currently localized to the 48-layer readiness pilot across different cloud providers, not evidence that every ADGI training path is generally nondeterministic. The isolated follow-up now uses one intra-op thread, one inter-op thread, disables MKLDNN, enables PyTorch deterministic algorithms, and forces AdamW's non-fused/non-foreach implementation. It also records these execution controls in the artifact. These controls are now paired with an in-job exact-repeat gate: each seed is trained twice from scratch in the same CI job; the pilot compares every recorded validation metric plus canonical SHA-256 fingerprints of the complete model and optimizer states. Any mismatch blocks the parent-readiness decision and therefore blocks the downstream growth experiment. The artifact also records Python/platform/processor/thread-environment metadata. This repeat-run gate is committed but not yet validated by CI.

2. Native checkpoint lifecycle CI found that an older dense checkpoint's saved trainability map lacks exactly the LCSI parameters added to the target architecture. The strict equality check incorrectly rejected this supported legacy model expansion. The isolated follow-up now allows only the exact known LCSI extension set to be absent from the saved trainability map, preserves the caller's current policy for those new parameters during training resume, and reports `trainability_state_partially_restored=true`. Strict resume requests reject this partial restoration. Arbitrary missing or unexpected parameter names remain errors. Inference-only loads (no optimizer and no explicit strict-resume request) do not apply saved training freeze flags; they preserve the caller's inference model policy.

Validation status update (2026-12-22):
- PR #288 Native CI originally failed on the two legacy LCSI compatibility tests described above.
- The isolated correction was submitted as PR #289. Its full Native Transformer job (run `50974177217`, job `157366583439`) has now completed SUCCESS with no failed steps. In particular, `Native training checkpoint lifecycle and resume`, continual-learning EWC/replay lifecycle, and sparse-MoE gradient contracts all passed.
- PR #288 parent-readiness pilot still fails because seed 20261241 missed the fixed-step 90% threshold. The earlier successful parent-pilot artifact remains historical evidence only and must not override the later failed rerun.
- Exact same-seed repeatability controls are committed to the follow-up branch `chatgpt/repeatable-parent-readiness-20261222`; they are not yet CI-validated.
- No trained-parent growth comparison should be accepted until the parent readiness pilot passes its fixed-step threshold and exact repeat-run checks.

## Stage A 64-update independent CI rerun (PR #287, Run 50971777668)

The completed 64-update job produced artifact `17510909580` (`adgi-stage-a-64-update-evidence`). Downloaded ZIP SHA-256 `1badf5fe087652c263b90d89146893d4f934e914a745d6c74d16ad5ccb848f36` matched the GitHub artifact digest. The JSON was parsed and its paired statistics independently recomputed.

Eight paired seeds (20261232–20261239), 64 updates per arm:

| Arm | Mean validation accuracy | Mean validation loss |
|---|---:|---:|
| 48-layer baseline | 0.328125 | 2.764688 |
| 49-layer, Stage A=1 | 0.324097 | 2.789895 |
| 49-layer, Stage A=4 | 0.310547 | 2.801291 |
| 49-layer, Stage A=8 | 0.318848 | 2.798865 |

Paired accuracy differences (49-layer minus 48-layer):
- A=1: `-0.004028`, 95% CI `[-0.034289, +0.026233]`.
- A=4: `-0.017578`, 95% CI `[-0.033813, -0.001343]`.
- A=8: `-0.009277`, 95% CI `[-0.034133, +0.015578]`.

The A=4 accuracy interval is nominally below zero, but this is one of multiple exploratory comparisons without multiplicity correction; it is not a universal Stage-A=4 harm claim. All three loss intervals include zero, and all pairwise schedule-vs-schedule intervals include zero. No Stage A duration is selected.

New-block bypass loss improvement (bypass loss minus full-model loss) remains negative for every joint-training schedule:
- A=1: mean `-0.016455`, 95% CI `[-0.023597, -0.009314]`.
- A=4: mean `-0.018315`, 95% CI `[-0.026921, -0.009710]`.
- A=8: mean `-0.020989`, 95% CI `[-0.029396, -0.012583]`.

The Parent-Frozen A=1 control again has exactly zero parent parameter drift and positive local new-block contribution (loss improvement `+0.693229`, 95% CI `[+0.648228, +0.738229]`; accuracy improvement `+0.067993`, 95% CI `[+0.060486, +0.075500]`). As before, its parent is random initialization rather than a trained parent, so this is not evidence that freezing learned knowledge improves growth.

The new run is directionally consistent with the earlier 64-update run but not bitwise identical. Comparing the two raw per-seed traces shows that tiny differences can begin as early as the first Stage-B update: for seed 20261236, the A=1 first observed train-loss difference is about `9.78e-6`; across all seed/schedule pairs, the largest final accuracy difference is 1.46 percentage points (seed 20261236, A=8), and the largest final loss difference is about 0.00957 (seed 20261237, A=4). Six of eight seeds have identical final accuracy in all three schedules; the remaining two show small but nonzero final metric drift. This further supports adding exact same-seed repeat checks before relying on narrow differences between growth arms. It reinforces the current decision: the joint-trained inserted block has not shown positive held-out loss contribution in this synthetic task, while the frozen-random-parent control is not a valid proxy for preserving learned capability. It does not settle the trained-parent growth question.


## 阶段七：八种子已训练父模型增长确认实验（已执行；readiness gate 未通过）

### 为什么需要扩大样本

阶段六后的已训练父模型 pilot 只包含两个配对 seed。虽然父模型 readiness 对每个 seed 做了两次独立训练，并要求完整验证轨迹、模型状态指纹和优化器状态指纹精确一致，但增长分支本身只有两个 seed，且新增 Block bypass 的新任务 loss 改善在两个 seed 间变号。因此该 pilot 不能支持“新增层稳定产生新能力”的结论。

### 已准备的确认实验配置

新分支：`chatgpt/confirm-trained-parent-growth-8seed-20261222`，基于 PR #290 head `8840e548648938e87c6a37c246f8e8cc82ab92d5`。

- seed：20261241–20261248，共八个配对 seed。
- 父模型：每个 seed 从头训练同一 48 层配置，固定 256 updates；每个 seed 在同一 CI job 内重复训练，比较完整验证轨迹、模型参数指纹和优化器状态指纹。
- readiness：每个 seed 最终旧任务准确率至少 90%，且重复训练必须精确一致；任一 seed 不满足时，增长分支被依赖门禁阻止。
- 三个分支：冻结父模型的 49 层、联合训练的 49 层、继续训练的 48 层；均从该 seed 的同一父 checkpoint 分叉。
- 训练：每分支 96 updates，固定 50%旧任务/50%双步组合任务混合批次；新组合任务验证值域与训练值域分离。
- 函数保持：扩层初始 logits 必须与对应 48 层父模型逐位相等。
- 因果消融：记录新增 Block 完整模型与 bypass 后的旧任务/新任务 loss、accuracy。
- 计算公平性：当前仍按相同更新数和token预算配对；49层每步计算更多，未达到 FLOPs 配平，因此不作效率优势声明。
- 数值控制：增长分支固定单线程、关闭 MKLDNN、启用 PyTorch deterministic algorithms，并将 AdamW foreach/fused 设为 false；运行时元数据一并记录。

### 预先规定的判读边界

八个 seed 仍是小规模确认实验，不等于自然语言能力验证。主要报告逐 seed 配对差值、均值和不确定区间；不能只看均值。只有新增层 bypass 对新任务的影响在多数 seed 中方向一致、总体配对区间支持正向贡献，并且增长分支在旧任务保持及新任务泛化上相对 48 层继续训练有可重复优势，才可考虑更大规模实验。若 readiness gate 未通过，或因果贡献仍频繁变号，则停止宣称当前增长策略有效，先定位失败机制。

### 当前状态

该实验已提交为 PR #291（Draft/Open/unmerged），head 52da4492d3f98d0972b8043e84a4144e716add63。Native Transformer job 成功；八种子 readiness pilot 因 2/8 个 seed 未达到固定 256-update 的 90% 终点门槛而失败，故 trained-parent growth 三分支按预设 gate 跳过。两个 Stage A job 均成功并已上传 artifact。没有合并、发布或部署。

## 阶段七执行结果与证据归档（PR #291，2026-12-22）

### 1. 八种子 readiness gate：重复性通过，父模型门槛未通过

Readiness artifact 17513309581，ZIP SHA-256 27d888ac1c530d367b6b5652f869c07f480ba631d42bf499e2e459eae0df1413。

- 八个 seed 均在同一 job 内从头重复训练两次；每个 seed 的完整 validation history、model-state SHA-256、optimizer-state SHA-256 均完全一致。
- 但只有 6/8 个 seed 在固定 256 updates 终点达到旧任务准确率至少 90%。
- seed 20261245 终点 83.20%；seed 20261248 终点 84.96%。其余六个 seed 通过。
- 八 seed 平均终点准确率 92.58% 不能抵消逐 seed gate 失败；没有使用中途 best checkpoint，也没有事后延长训练步数。
- 因此 decision 为 PILOT_NOT_READY，增长三分支 job 按依赖关系跳过。不能把此前两 seed pilot 的通过结果替代本轮八 seed gate。

### 2. 32-update Stage A timing：八种子实验完成

Function-preservation artifact 17515990186，ZIP SHA-256 b5187cf72b720b6f2200e63bbcccaf321e291e09512d966825ce0e294fb403db。JSON 中 script elapsed time 为 667.48 秒。八个 seed 为 20261232–20261239；每个 arm 总预算 32 updates。

| Arm | Stage A / Stage B updates | Mean validation accuracy | Mean validation loss |
|---|---:|---:|---:|
| 48-layer baseline | — / 32 | 0.140259 | 3.185032 |
| 49-layer, A=1 | 1 / 31 | 0.140747 | 3.198195 |
| 49-layer, A=4 | 4 / 28 | 0.140381 | 3.191656 |
| 49-layer, A=8 | 8 / 24 | 0.146851 | 3.179674 |

配对差值（49-layer minus 48-layer）：
- A=1：accuracy +0.000488，95% CI [-0.008707, +0.009684]；loss +0.013163，95% CI [-0.006025, +0.032352]。
- A=4：accuracy +0.000122，95% CI [-0.009834, +0.010078]；loss +0.006625，95% CI [-0.011164, +0.024413]。
- A=8：accuracy +0.006592，95% CI [-0.008359, +0.021543]；loss -0.005358，95% CI [-0.031416, +0.020700]。

所有 Stage A schedule 两两比较的 accuracy 与 loss 95% 区间均跨零；A=8 的均值方向最好，但没有统计依据将其定为最佳。

新增层 bypass 因果消融（bypass loss minus full-model loss；正值代表保留新增层降低验证 loss）：
- A=1：mean -0.003013，95% CI [-0.005202, -0.000825]。
- A=4：mean -0.005222，95% CI [-0.007977, -0.002467]。
- A=8：mean -0.004640，95% CI [-0.007851, -0.001428]。

三个区间均低于零；accuracy contribution 区间均跨零。该任务下新增层改变了函数，但联合训练的新增层没有带来正向验证 loss 贡献。

Parent-Frozen A=1 control：父参数漂移严格为零；新增层 loss improvement +0.555843，95% CI [+0.511232, +0.600454]；accuracy improvement +0.021118，95% CI [+0.007120, +0.035117]。但其父模型是随机初始化父模型，并非已训练父模型，因此不能用它证明冻结已学知识后扩层有效。

### 3. 64-update Stage A timing：八种子独立任务完成

Artifact 17515118556，ZIP SHA-256 ceb832edce84892fea1caebf05e84ea6a0f78c021fa01cc5ef0f33e273b7db46。JSON script elapsed time 994.90 秒；八个 seed 为 20261232–20261239；每个 arm 64 updates。

| Arm | Mean validation accuracy | Mean validation loss |
|---|---:|---:|
| 48-layer baseline | 0.328247 | 2.764856 |
| 49-layer, A=1 | 0.323975 | 2.788567 |
| 49-layer, A=4 | 0.311523 | 2.799872 |
| 49-layer, A=8 | 0.320923 | 2.800248 |

配对 accuracy 差值：
- A=1：-0.004272，95% CI [-0.034770, +0.026225]。
- A=4：-0.016724，95% CI [-0.032843, -0.000604]。
- A=8：-0.007324，95% CI [-0.032961, +0.018312]。

A=4 的区间名义上低于零，但这是多项探索性比较之一且未作多重比较校正；不据此宣称普遍退化。三个 schedule 的 loss 差值区间均跨零，schedule 之间的成对比较区间也跨零。

新增层 bypass loss improvement：
- A=1：-0.016405，95% CI [-0.023602, -0.009207]。
- A=4：-0.018308，95% CI [-0.026931, -0.009685]。
- A=8：-0.021077，95% CI [-0.029556, -0.012598]。

三个区间均低于零。Parent-Frozen A=1 control 的父参数漂移为零，新增层 loss improvement +0.693229，95% CI [+0.648228, +0.738229]；accuracy improvement +0.067993，95% CI [+0.060486, +0.075500]。同样，该父模型为随机初始化，不代表已训练父模型。

### 4. 64-update 跨 CI rerun 数值复现审计

将 PR #290 run 50976560186 的 64-update artifact（17513637419，ZIP SHA-256 ead820c7d54ea2260f45e608ab97613063e2f2cb748d3893426cc6ef8b44547a）与 PR #291 run 50979793575 的 artifact 逐字段比较：

- 源码文件 SHA 一致：Stage A script f8377a7bf13802cbf675c2b813700843f7e278df；核心任务脚本与 Transformer 实现的 SHA 也一致。
- seeds、模型配置、预计算批次控制说明、训练预算与实验配置一致。
- 但 JSON 并非逐字段相同（排除 elapsed_seconds 后仍有数值差异）。A=1/A=4/A=8 中分别有 1/2/2 个 seed 的最终 accuracy 发生变化；最大单 seed accuracy 差 1.4648 个百分点；最大单 seed final loss 差约 0.00957。
- 两轮均使用 PyTorch 2.16.0+cpu、Python 3.12、Ubuntu 26.04；Stage A script 只固定 torch.set_num_threads(2)，未启用 torch.use_deterministic_algorithms(True)，也未关闭 MKLDNN。当前没有证据确认两轮 runner 的 CPU 型号/底层执行路径相同。
- 因此，先前“两个 64-update artifact 仅 elapsed_seconds 不同、逐字段精确复现”的描述在这次复核后更正为：两轮总体结论方向一致，但不是 bitwise/fieldwise reproducible；具体数值漂移原因尚未证实。不能把浮点差异直接归因于 CPU 或云区域。
- script elapsed：PR #290 为 871.85 秒，PR #291 为 994.90 秒（约 +14.1%）。另一个历史成功 run 的 script elapsed 为 1092.59 秒。该差异表明 CI 执行速度有明显波动；不能用单次耗时外推固定 runner 性能。

### 5. PR #291 最终 CI 状态与结论边界

- Growth run 50979793575：function-preservation job 157384877061 SUCCESS；64-update Stage A job 157384877506 SUCCESS；readiness job 157384877349 FAILURE（预设 gate 未通过）；trained-parent growth job 157388597301 SKIPPED（符合 gate 设计）。
- Native run 50979793559：job 157384877346 SUCCESS。
- PR #291 仍为 Draft/Open/unmerged；PR #275/#287/#288/#289/#290 也保持 Open/Draft/unmerged。

**阶段七结论：**当前 48→49 Stage A timing 实验未找到能可靠优于48层基线的 Stage A 时长；三个 schedule 的新增层联合训练因果消融在32与64 updates任务中都没有显示正向 held-out loss 贡献。冻结随机父模型的局部正向贡献不能外推到冻结已学父模型。八 seed readiness gate 阻止了已训练父模型增长确认实验，因此“从已训练的小模型逐层增长能保留旧能力并学到新能力”仍未验证。实验均为合成算法/规则任务，不代表自然语言能力、通用模型能力或生产可用性。

## 阶段八：未达标父模型逐样本训练轨迹诊断（PR #292，2026-12-22）

### 诊断目的与控制

PR #291 的八种子 readiness gate 中，seed 20261245 与 20261248 未在固定 256 updates 终点达到 90% 旧任务准确率。为区分分类边界波动与末段模型退化，新增独立诊断脚本 `scripts/native_transformer_parent_readiness_diagnostics.py`，只重放这两个 seed，并在 update 208、224、240、256 保存同一固定 512-example validation set 的逐样本预测、目标概率、top-1 与目标 logit 差、模型/优化器 state SHA256，以及训练 loss 摘要。

诊断严格复用父模型 pilot 的配置、seed、batch生成、AdamW参数、梯度裁剪与训练顺序；确定性控制为单线程、关闭 MKLDNN、启用 deterministic algorithms、AdamW foreach/fused=false。没有改变256步预算、90%终点门槛或增长gate。诊断重放四个检查点的 accuracy/loss 与 PR #291 readiness artifact 完全吻合。

Artifact 17516928798，ZIP SHA-256 `61a0fd5c23d1c5a48fa5ba8eae23df7052bdf3c5840f8197cfeb51d220814a83`。PR #292 的诊断 workflow、编译、逐样本capture单测和重放任务均 SUCCESS。

### Seed 20261245：分类结果波动，但验证 loss 持续改善

| Update | Accuracy | Correct / 512 | Validation loss | Wrong-example mean target-logit deficit |
|---:|---:|---:|---:|---:|
| 208 | 82.03% | 420 | 1.3002 | 0.1264 |
| 224 | 89.65% | 459 | 1.2038 | 0.1012 |
| 240 | 78.52% | 402 | 1.1594 | 0.1917 |
| 256 | 83.20% | 426 | 1.0826 | 0.2142 |

相邻检查点的预测翻转：
- 208→224：125个样本翻转，其中33个由正确变错误、72个由错误变正确，净正确数增加39。
- 224→240：146个翻转，其中97个正确变错误、40个错误变正确，净正确数减少57。
- 240→256：178个翻转，其中68个正确变错误、92个错误变正确，净正确数增加24。

该seed的验证 loss 在四个检查点持续下降，但准确率显著波动；因此不能把它简单归因为整体训练发散或单纯过拟合。逐样本轨迹显示分类决策边界在不断重排，且 loss 改善并未保证固定验证集的离散分类正确数单调上升。终点仍只有426/512正确，未达到预设90%门槛。

### Seed 20261248：最后16步发生明显的过度自信错误翻转

| Update | Accuracy | Correct / 512 | Validation loss | Wrong-example mean target-logit deficit |
|---:|---:|---:|---:|---:|
| 208 | 94.14% | 482 | 1.2172 | 0.1344 |
| 224 | 92.97% | 476 | 1.1033 | 0.1864 |
| 240 | 96.68% | 495 | 0.9761 | 0.0413 |
| 256 | 84.96% | 435 | 1.0250 | 0.8231 |

240→256 之间有76个样本改变预测：68个原本正确的样本变错，只有8个原本错误的样本变对，净损失60个正确样本（11.72个百分点）。这些新错误的平均目标概率从翻转前约0.404降至约0.195；错误样本的平均 top-1 相对目标 logit 优势从约0.041上升至约0.823。也就是说，这不是大量样本仅在接近并列的边界上轻微抖动，而是出现了更有置信度的错误预测。

同一时段训练 loss 没有同步恶化：update240的最后一个训练batch loss约0.9399，update256约0.9442；后16步平均训练loss约0.9631。与此同时验证loss从0.9761升至1.0250。这与末段泛化退化/训练数据干扰相容，但当前证据还不能区分过拟合、梯度更新过冲或任务批次干扰，不能把某一种解释写成已证实根因。

### 当前解释与下一步

两个失败seed不是同一种现象：
1. seed 20261245 主要呈现验证分类边界/预测排序波动，loss仍持续改善；
2. seed 20261248 在最后16步呈现可定位的验证退化，且错误预测置信度显著上升。

因此当前不能仅通过延长训练或降低90%门槛来“修好”readiness。下一步应在不改变正式gate的前提下，对 seed 20261248 的 update 240→256 做单步/小窗口训练更新审计：记录每个update的训练loss、验证loss、准确率、梯度范数、参数更新范数及逐样本翻转；并检查导致大幅错误margin上升的输出类别/操作符/数值区间是否集中。对 seed 20261245 则继续以逐样本决策变化为主，不与seed48混为同一故障。

**结论边界：** 这是两个合成模运算任务seed的固定验证集诊断，不证明自然语言能力，也不证明48→49增长有效。Readiness门槛仍未通过，PR #291 的增长三分支仍被gate阻断；PR #292 仅补充诊断证据，保持Draft/Open/unmerged。


### 逐样本错误结构的进一步分层（同一 artifact 的重算）

利用同一 validation seed 重建512条输入后，按 operation token 与模16输出差值分组：

- seed 20261248 在 update 240 的17个错误样本全部预测为 `(target - 1) mod 16)，且全部来自 operation token 6（-1）。
- update 256 的77个错误样本仍全部预测为 `(target - 1) mod 16)：operation 6（-1）38例、operation 7（-2）33例、operation 4（+1）6例；operation 5（+2）仍为103/103正确。
- 240→256新增的68个正确转错误样本也全部是预测值比正确目标低1（模16）。其中operation 7有33例、operation 6有29例、operation 4有6例；8个错误转正确样本全部来自operation 6。

这说明 seed 20261248 的末段退化不是随机分散到16个输出类别的错误，而是高度结构化的“目标值减1”偏移，并且从单一操作类别扩散到多个操作类别。它提示需要检查输出头/类别边界更新、相邻数值token的logit竞争，以及末段梯度更新对不同操作条件的差异影响；但仅凭现有输出还不能确定根因。

对照 seed 20261245，其错误主要落在目标值相邻的 +1 或 -1 两类：update 224 的53个错误中47个为目标+1、6个为目标-1；到 update 256 则51个为目标+1、35个为目标-1。该seed的错误结构随训练阶段发生变化，与 seed48 单向的目标-1偏移不同。

这进一步支持将两个seed作为不同诊断对象。当前尚不能据此调整学习率、梯度裁剪或训练步数；下一轮逐update窗口记录将定位 seed48 的目标-1偏移究竟在第241至256步中的哪一步开始出现，并与该步梯度范数及参数更新范数对应。


### 对逐更新重放的复现性审计更正（2026-12-22）

对 PR #292 artifact 17516994557 做模型/优化器 state SHA-256 对照后，发现逐更新诊断重放并未复现 PR #291 readiness artifact 的原始训练轨迹。两seed在update256的model-state与optimizer-state指纹均不匹配，且update208/224/240/256的validation metrics也不同。因此此前对该重放中step 244→245的具体预测翻转、错误类别结构及梯度/参数更新轨迹，全部降级为**非原始训练轨迹的诊断线索**，不得用于解释 PR #291 readiness失败的根因。

定位到诊断脚本与原pilot训练执行节奏存在差异：原pilot每16步调用一次 `evaluate_parent`；此前诊断脚本只在稀疏快照点评估。虽然评估理论上不应改变无dropout模型的训练更新，但必须按相同执行路径复现，不能假设其无状态影响。现已修正诊断脚本：在每个16步边界执行原 `evaluate_parent`，并在240–256逐步使用逐样本诊断；新增单测锁定该评估调用节奏。

**当前状态：**修复代码已提交，必须等待新artifact的update256模型与优化器指纹同时匹配PR #291原readiness artifact，并且各固定检查点指标一致，才可恢复对逐样本翻转及梯度轨迹的根因分析。之前声称诊断重放与原readiness四个检查点完全吻合的说法已撤回。readiness 90% gate不变，增长实验仍被阻断。


### 修正后逐更新轨迹：原始训练状态已精确复现（PR #292，2026-12-22）

第二轮诊断修复评估调用节奏后，重新下载并审计 artifact 17516957638（ZIP SHA-256 `60bd6e3dc39dde033fd8d6a3a2f5e97d6e117c94cf710a0eedf8c2aa3c3ba9c1`）。这次与 PR #291 readiness 原始 artifact 逐seed、逐检查点对照：
- seed 20261245：update 208/224/240/256 的 validation accuracy、loss、model-state SHA-256、optimizer-state SHA-256 全部一致；
- seed 20261248：上述四个检查点的四项字段也全部一致；
- 第256步model/optimizer指纹与原readiness最终指纹完全一致。

因此本节逐更新数据现在是**原始失败训练轨迹的确定性重放**，可以用于根因分析。此前第一版重放artifact 17516994557仍然无效，不能与本轮数据混用。

#### Seed 20261248：末段退化是连续多步发生，不是单一异常大更新

| Update | Accuracy | Validation loss | Pre-clip grad norm | Parameter update L2 |
|---:|---:|---:|---:|---:|
| 240 | 96.68% | 0.9761 | 1.904 | 0.1578 |
| 241 | 91.60% | 0.9962 | 3.385 | 0.1264 |
| 242 | 96.09% | 0.9828 | 7.184 | 0.1163 |
| 243 | 93.36% | 0.9734 | 3.140 | 0.1386 |
| 244 | 95.51% | 0.9542 | 3.753 | 0.1401 |
| 245 | 96.09% | 0.9478 | 4.863 | 0.1691 |
| 246 | 91.41% | 0.9743 | 3.967 | 0.1710 |
| 247 | 83.59% | 1.0064 | 4.916 | 0.1630 |
| 248 | 82.42% | 1.0014 | 4.897 | 0.1322 |
| 249 | 87.89% | 0.9563 | 4.180 | 0.1390 |
| 250 | 98.83% | 0.9314 | 4.677 | 0.1644 |
| 251 | 95.31% | 0.9380 | 2.817 | 0.1584 |
| 252 | 92.77% | 0.9369 | 3.970 | 0.1557 |
| 253 | 90.82% | 0.9474 | 2.658 | 0.1531 |
| 254 | 81.84% | 0.9731 | 3.071 | 0.1522 |
| 255 | 77.93% | 0.9993 | 5.175 | 0.1388 |
| 256 | 84.96% | 1.0250 | 4.322 | 0.1404 |

重要观察：
1. 准确率不是从240开始单调下降，而是在241–253间反复恢复，update250甚至达到98.83%（505/512）。
2. 最大梯度范数出现在update242（7.184），但该步后准确率从91.60%回升至96.09%，不是最终退化的直接起点。
3. update254–256的参数更新L2约0.14–0.15，没有出现相对前面步骤突增的更新范数；因此现有证据不支持“单次异常巨幅参数更新”这一简单解释。
4. 253→254准确率下降8.98个百分点，254→255再下降3.91个百分点，255→256回升7.03个百分点，但validation loss持续升至1.025。即分类正确率和概率质量都在波动，最终checkpoint仍明显差于240/250。
5. 末段错误不再只有一种固定的目标−1偏移；逐步错误偏移包含±1（模16）以及边界环绕类别。因此此前“所有最终错误均为目标减1”的概括只适用于特定检查点/特定错误集合，不可外推到整个末段轨迹。

#### Seed 20261245：高波动且存在较大的梯度脉冲，但没有同样的最终轨迹

| Update | Accuracy | Validation loss | Pre-clip grad norm | Parameter update L2 |
|---:|---:|---:|---:|---:|
| 240 | 78.52% | 1.1594 | 3.014 | 0.1587 |
| 241 | 66.80% | 1.2103 | 4.486 | 0.1290 |
| 242 | 64.84% | 1.1950 | 10.233 | 0.1148 |
| 243 | 80.27% | 1.1395 | 6.323 | 0.1287 |
| 244 | 79.69% | 1.1394 | 3.373 | 0.1588 |
| 245 | 73.44% | 1.1745 | 4.348 | 0.1466 |
| 246 | 67.97% | 1.2093 | 5.242 | 0.1604 |
| 247 | 67.38% | 1.2050 | 6.143 | 0.1490 |
| 248 | 70.51% | 1.1729 | 6.867 | 0.1394 |
| 249 | 73.24% | 1.1385 | 4.997 | 0.1334 |
| 250 | 80.86% | 1.1400 | 2.938 | 0.1401 |
| 251 | 84.18% | 1.1327 | 5.004 | 0.1236 |
| 252 | 90.82% | 1.0931 | 4.097 | 0.1329 |
| 253 | 92.19% | 1.0720 | 4.643 | 0.1344 |
| 254 | 86.52% | 1.0714 | 3.405 | 0.1611 |
| 255 | 86.33% | 1.0747 | 2.261 | 0.1571 |
| 256 | 83.20% | 1.0826 | 3.740 | 0.1436 |

该seed在update242出现10.233的pre-clip梯度范数峰值，但参数更新L2并未同步变大（0.1148）；随后accuracy从64.84%回升至80.27%。update252–253跨过90%，随后254–256回落至83.20%。这说明单看梯度范数峰值不能解释终点readiness失败，且两seed的优化轨迹异质。

### 根因结论与后续实验边界

当前可确定：
- 原始训练轨迹中确有显著的validation分类波动；
- seed48在第254–256步出现连续退化，但不是单一异常大梯度/大参数更新；
- seed45存在较大的梯度范数脉冲，但经全局裁剪后更新范数没有相应放大；
- 两个seed都没有在固定256-step终点稳定达到90%。

当前仍不能确定：
- 是否由50/50旧/新任务混合batch的特定组成引发；
- 是否由AdamW动量状态、输出类别竞争或学习率造成；
- 是否是512例固定验证集的有限样本效应；
- 是否能通过早停/回滚/学习率策略改善而不损害其他seed。

因此不立即改变学习率、batch比例、梯度裁剪或90% readiness gate。下一步优先做**同一seed、同一训练batch序列的单步回滚定位**：对 seed48 的240–256窗口逐步保存训练batch样本ID/任务类型及checkpoint，比较每一步更新前后固定验证集变化；先识别导致退化的训练batch组成，再设计单变量对照。Seed45作为独立异质性对照，不与seed48合并归因。

**实验状态：**逐更新诊断代码与单测已提交；PR #292 新诊断 workflow run 50988134226 成功；artifact已下载，SHA-256与GitHub登记digest一致；原始训练状态指纹与验证指标精确匹配。该结果仍是合成模运算任务，不构成自然语言能力或自增长Transformer有效性的证明。
