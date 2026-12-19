# ADGI 1.0-alpha.89 — A structure is only claimed when it is the only one alive

## 架构能力边界：A + P1

ADGI 是一个混合式研究系统：包含符号化控制、验证、权限、执行与审计内核，也包含原生 48 层 Transformer、Tokenizer、训练流程、认知状态接口（LCSI）和因果记忆组件；语言服务还可通过可插拔外部 LLM Provider 提供。外部 Provider 的输出仍是待验证的 intent/answer candidate，不自动获得事实、权限或执行资格。

**模型能力边界：** 原生 Transformer 和训练代码已经实现，但当前没有经过独立留出评测合格的生产模型 checkpoint 随 Alpha.89 包交付。模型发布状态仍为 NOT_TRAINED，`model_checkpoint = null`。这不等于训练基础设施不存在，也不代表已经具备通用自然语言理解能力。内部 FoundationSkill 是从带来源哈希的示例中构造的有界声明式规则，不是神经参数训练的替代品。

**上下文目标：** 128K tokens 是首个稳定端到端验收里程碑；256K tokens 是第一代正式设计目标；512K 和 1M 分别属于后续研究规模与长期研究上限。当前 48 层模型以 4,096-token 有界窗口执行，并可通过记忆机制传递部分跨窗口信息。预算计算和窗口执行代码不等于已经证明 128K/256K 长程语义能力；相应能力仍需真实 checkpoint、生产 Tokenizer 和独立留出评测。

**Alpha.89 发布状态：** PR #133 仍为 Draft，未合并、未正式发布。已有可安装 wheel/sdist 的短期 GitHub Actions artifact，但它不是永久 GitHub Release 或 PyPI 发布。当前也没有随软件包交付的合格训练模型权重。

**发行物边界：** runtime wheel 与 runtime sdist 面向安装和运行，不包含完整仓库的 tests、scripts 与开发 fixtures；它们通过干净安装、公开 API/import、CLI、运行时 package data 与 package-level regression 验收。完整研发测试使用独立 developer source bundle（由 Git 跟踪文件构建），其中包含 tests/scripts/examples/knowledge/benchmarks，可解包后分批运行完整测试。不要把 runtime sdist 当作完整开发仓库，也不要把开发语料无差别塞入运行库安装包。

**长上下文执行边界：** `LongContextRuntime` 会把已通过整体请求预算检查的序列化输入切成 `chunk_tokens` 大小的模型执行窗口；但整体 prompt 仍必须先满足 `context_window_tokens - output_reserve_tokens` 的上下文预算。它不会把一个超出整体上下文窗口的 prompt 自动拆成多个独立请求来绕过预算，也不会静默截断内容。

现有中文字符级 BIO 感知机仅是一个窄任务跨度标注器；它不是通用语义理解器。因果/结构模型是可检验假设，不应与神经模型混称。


Alpha.85 could admit a hidden cause. It could not find one: the family was pre-written, and the
review said so — *"it accepted a latent model it was handed."* Alpha.86 removes the handout. The
task family never says that `U` exists, what it feeds, or how many classes it has.

**Two shapes that one template cannot serve.** `hidden_direct` has `U→x1, U→y`. `hidden_via_mediator`
has `U→x1, U→x2` with only `x2` reaching `y`. The alpha.85 family, coupling set fixed at
`(x1, y)`, answers the first and is **wrong on the second, 8 seeds out of 8**. The discovery arm
answers `(x1, x2)` on 7 of 8 and `(x1, y)` on 8 of 8 — the coupling set is measured, not assumed.

**Four stages, because "it worked" is a claim with a source.** `REQUESTED → ACKNOWLEDGED → APPLIED →
EFFECT_OBSERVED`. The witness reads only the manipulated column, so it can certify that the world
moved without revealing which hypothesis is right. In the `forged_ack` task the executor
acknowledges all 160 requests and applies none: the naive chain accepts **160 of 160**, the witness
certifies **0**, and every control arm still answers with full confidence while the discovery arm
refuses in 8 of 8.

**Inventing is an error too.** `no_hidden` and `decoy` punish a variable that is not there:
**0 false inventions in 16 episodes**. `underpowered` has a real hidden cause and 60 rows; the
right answer is refusal, and the arms that claim it are wrong **8 of 8**.

**Cost is in the utility, not next to it.** `U = Σ risk·(correct − wrong) − 0.15·cost` over all 48
episodes per arm, with structural errors charged double. F86 **+0.096**, T −1.043, A85 −1.268,
S −1.435, R −1.238. Only one arm is above water. Robust to the cost weight and to an abstention
penalty — a system that buys silence with refusals would be caught by the second sweep.

**What failed, and why it is not a soundness failure.** G2 and G3 miss the all-episodes bar: one
seed of `hidden_via_mediator` produced LRT p=3.0e-4 but a BIC margin of −0.39, so the system
refused a borderline sample. Seven of eight, not eight of eight. **It refused; it did not invent.**
The verdict is therefore `VARIABLE_DISCOVERY_PARTIAL`, not `SUPPORTED` — and the sample size was
not raised afterwards to make it pass.

**What is still not done.** The form is still a binary latent-class model: the coupling and the
class count are discovered, the functional family is not. An external implementer still has not
reproduced any of this — one author wrote the tasks, the thresholds and the arm that wins.

## alpha.65：结构探针、特征容量对照与错误可解释性

alpha.65 在 alpha.64 的固定结构 OOV 协议上增加三项可复核能力：

1. 固定结构 OOV 探针同时报告样例数和**唯一骨架数**；可通过 `min_fixed_oov_unique_skeletons` 设置最低多样性门槛。若训练使用全量训练池的子集，可提供 `fixed_oov_reference_skeleton_ids`，防止因抽样遗漏而把训练池已有骨架误算为结构 OOV。
2. 字符级感知机支持严格定义的 12 特征基线与 30 特征扩展配置。扩展特征仅增加通用局部字符上下文、字符类别和前序标签上下文；没有注入词性标签、词典或预训练模型。Viterbi 解码改用 backpointer，避免每条候选边复制完整路径。
3. 推理诊断增加 top-2 合法路径、全 O 路径分数、NEG 字符局部特征贡献及转移分数。所有分数均为未校准感知机原始分数，不是概率，也不是因果解释。新增 30 条结构探针评估器，逐条输出 gold/predicted spans、错误计数和句式分组结果。

### 本轮真实语料实验（固定配置）

数据来自 `examples/language_grounding_zh/alpha65_5000_dataset.json`，标记为 `programmatically generated, seed=20261213; NOT human-annotated`。完整数据有 4,000 条训练、1,000 条 holdout、128 个训练骨架；固定结构 OOV 探针为 70 条、26 个唯一骨架，且与完整训练骨架池不相交。实验脚本对特征对照采用同一份确定性分层 1,000 条训练子集、同一份 1,000 条 holdout、1 epoch；这不是 4,000 条全量训练的容量结论。

| 指标 | 12 特征基线 | 30 特征扩展 |
|---|---:|---:|
| 普通 holdout span F1 | 0.9856 | 0.9882 |
| 普通 holdout exact | 0.9620 | 0.9670 |
| 固定结构 OOV span F1（70 条 / 26 骨架） | 0.9182 | 0.9632 |
| 30 条结构开发探针 span F1 | 0.3022 | 0.2625 |
| 结构开发探针 exact | 0.0000 | 0.0000 |

解释：扩展局部特征在普通留出和固定 OOV 子集上有小幅提升，但在复杂结构开发探针上没有改善，反而下降。它支持“局部特征容量增加并不等于获得结构归纳能力”，不支持“模型天花板已经确定”。实验只有 1,000 条训练子集、1 epoch，且语料为程序生成，不是人工真实语料。

30 条探针金标准是扁平、互不重叠的跨度，不是句法树；因此不能用这组结果判断父子嵌套、依附关系或语义作用域。独立 POS 对照未运行，因为没有提供独立 POS 标注或标注器。30 条探针已被检查过，定位为开发诊断集，不是未触碰的最终测试集。

运行复现实验：

```bash
python scripts/run_alpha65_experiments.py --epochs 1 --ablation-training-count 1000
```

输出：`artifacts/alpha65_experiment_report.json`。专项测试覆盖特征维数、固定 OOV 骨架多样性门、完整训练池参考防泄漏、结构探针不参与训练和 NEG 路径诊断。

## alpha.64：从字符 OOV 转向固定结构 OOV

alpha.64 不把字符未见过误当成结构未见过。新增显式 `skeleton_id` 与固定 `fixed_oov_ids` 协议：

- 训练/holdout 样例可提供人工审定的 `skeleton_id`；系统不从字符或模型预测中自动猜骨架身份。
- 数据集顶层 `fixed_oov_ids` 指定固定结构探针 holdout 样例 ID。每个探针必须有 `skeleton_id`，且该骨架不得出现在完整训练池中；发现泄漏立即报错。
- 学习曲线的 `skeleton_oov_span_f1` 始终在同一组固定探针 ID 上计算，因此不同训练规模之间可比较；缺少显式标注时返回 `None`，不伪造结构 OOV 指标。
- 另行报告 `observed_skeleton_oov_span_f1`，表示当前训练子集下临时未见骨架表现；它会随子集变化，不应替代固定探针曲线。
- 原有字符 OOV 指标保留为诊断指标，但不再作为结构泛化的代理。

数据行示例（骨架 ID 必须来自人工定义/裁决，不是自动推断）：

```json
{"id":"probe-001","text":"李四请王五吃饭","construction":"double_object","skeleton_id":"double_object_with_beneficiary","spans":[...]}
```

数据集顶层增加：

```json
{"fixed_oov_ids":["probe-001","probe-002"]}
```

运行命令不变。现有 18 条示例基准没有经过骨架标注，因此其 `skeleton_oov_span_f1` 正确返回 `null`。**本版只实现测量协议与泄漏门，不声称已对用户的 5,000 条语料复测；真实结构 OOV 分数必须使用人工审定的骨架标签和固定探针集计算。**

## alpha.63：把“天花板”改成可测的学习曲线问题

alpha.63 接受一个关键区分：当前小样本结果不是模型路线的固定天花板。数据量、模型容量、表示能力是三个不同变量；本版只研究第一层，固定字符级结构化感知机与 BIO 表示，不同时换模型或表示，避免混淆性能变化的来源。

新增重复、确定性、按句式分层抽样的学习曲线：

- 使用同一份固定 holdout，所有训练子集都与 holdout ID 严格隔离。
- 每个标注量级重复多次抽样，按 construction family 分层，避免原始文件排序造成偏差。
- 分别报告整体 span F1、exact match、OOV span F1，以及各句式表现的均值和标准差。
- 记录每次抽样的训练 ID、随机种子和 holdout ID，保证可复现。
- 训练集不足 1,000 条时不计算或外推“每千条标注收益”；不生成合成标签来伪造大样本曲线。

当前六句式基准只有 18 条训练标注、12 条 holdout。固定 seed=1729、每个规模重复 5 次的诊断结果：6 条训练时 span F1 为 0.584±0.097，12 条为 0.697±0.033，18 条为 0.772±0.028；OOV span F1 分别为 0.537、0.629、0.612，并未单调上升。这只是 18 条样本上的子采样趋势，不能证明真实数据量增加时必然持续提升，也不可能回答 500、1,000 或 5,000 条标注时能达到多少。要回答这个问题，必须先建立真实标注语料并保持测试集独立。

运行：

```bash
python -m adgi induce-zh curve examples/language_grounding_zh/syntax_transfer_benchmark.json --sizes 6,12,18 --repeats 5 --seed 1729
```

**本版刻意不更换模型，也不更换 BIO 表示。** 模型容量比较和嵌套结构表示比较留待数据层曲线有足够样本后单独开展。

---

alpha.60 不再扩展人工动词表或正则填槽。新增字符级结构化感知机，从人工标注的字符跨度样例中学习 ACTOR、ACTION、OBJECT、ADJUNCT、CONJ、NEG 等 BIO 结构；不依赖预训练解析器、依存树库或人工动词白名单。它先学习可观察的跨度，再以已学习的连接词和否定跨度划分局部子句。未知句式若没有可靠动作跨度则 fail-closed，不输出结构化角色，也不修改状态。

```bash
python -m adgi induce-zh train examples/language_grounding_zh/annotated_seed.json --output artifacts/induced_language_zh_model.json
python -m adgi induce-zh predict artifacts/induced_language_zh_model.json "小林昨天在药店买了药品"
python -m adgi induce-zh predict artifacts/induced_language_zh_model.json "小吴买了报纸，而且没有买杂志"
python -m adgi induce-zh curve examples/language_grounding_zh/syntax_transfer_benchmark.json --sizes 6,12,18 --repeats 5 --seed 1729
```

当前数据仅有 10 条训练标注、4 条固定 holdout。alpha.60 本地诊断：整体 span F1 约 0.955，OOV span F1 约 0.917，OOV 字符率约 38.8%，holdout exact match 0.75。四条 holdout 中仍有一条并列句出现角色/连接词混淆。alpha.60 的旧版前缀抽样曲线只作历史记录；alpha.63 已改为按句式分层的重复抽样。**这些数字只证明小型受控实验可运行，不证明稳定泛化。** 数据不足 1,000 条，不报告伪造的“每千条标注收益”；该指标须在后续扩大数据后计算。

本轮负向门：已学习的状语样例不能被识别为主体；已学习的并列否定必须保持分句局部作用域；未学习的把字句和动补句必须拒绝结构化解释，不得错填角色或更新世界状态。把字句/动补目前是安全拒绝，不是成功理解。旧六框架仅保留在 `language_world_state.py` 作为回归基线；`world-zh` 与统一 runtime 默认均使用学习出的语言/动作模型，不再回退到正则框架。

**表示与规划边界：** `add/delete` 状态差分只保留为可验证的效果表示，不等于完整 STRIPS 算子。完整规划还需要参数绑定、前置条件与适用性判断；这些不能继续手写扩展，后续应从配对状态观察中学习并独立验证。alpha.61 开始从状态对归纳动作效果和前置条件候选；alpha.62 对前置条件增加至少 5 个去重后的 blocked 对照门槛。当前原始数据只有 2 个独立 blocked 对照，因此 `has_funds` 被标为 `insufficient_contrast`，不会参与适用性判断，也不会输出可执行差分。

---


这是 ADGI 的可运行研究原型。alpha.52 将核心精确发现模块接入统一运行时，并提供 `python -m adgi` 包级入口；问题建模、候选发现、训练复算、留出检验和认知留痕可由统一工作流调用。**它不是通用人工智能，也不代表自主发明算法已实现。**


## alpha.62：句式迁移诊断与证据门槛

alpha.62 对上一版的独立复核问题做了针对性修正：

- 新增 `syntax_transfer_benchmark.json`：六类句式（状语、把字、被字、动补、双宾、连动），每类 3 条训练标注、2 条固定 holdout，共 18 train / 12 holdout。加入 `RECIPIENT` 角色，按句式分别报告 exact match 与 span F1。
- 本次固定 holdout 诊断：状语 span F1 0.750、把字 1.000、被字 1.000、动补 0.571、双宾 1.000、连动 1.000。每类只有 2 条留出样例，属于小样本诊断，不可外推为真实泛化率；尤其高分可能受样例相似性影响。
- 增加 top-2 合法 BIO 路径分数差。低 margin 输出 `ambiguous` 并拒绝结构化解析。感知机分数不是概率，当前 margin 是拒答启发式，明确标记 `uncalibrated_sequence_margin`，不伪称概率校准。
- 动作表面形式只在独立归纳出的参数化 add/delete 效果签名一致时建立“观察性等价簇”；这不是词典同义词证明，也不是语义等价的因果证明。
- 前置条件至少需要 5 个去重后的 blocked 对照；相同主体/对象/状态重复记录不增加证据数。低于门槛标记 `insufficient_contrast`，动作适用性拒绝推断。现有“买了”数据只有 2 个独立 blocked 对照，因此不再把 `has_funds` 当成已学会的前置条件。
- `world-zh` CLI 和 `chinese_sentence_to_world_state` runtime 能力改为调用学习出的语言/动作模型；缺少模型或结构证据时返回 `unknown`，不再默认调用旧正则框架。旧模块仅保留作回归对照。

alpha.62 的核心结果不是“六种句式都理解了”，而是首次按句式维度公开报告迁移结果，并让低证据的前置条件、低 margin 解析和未知动作都能拒绝。

CLI：

```bash
python -m adgi induce-zh train examples/language_grounding_zh/annotated_seed.json --output artifacts/induced_language_zh_model.json
python -m adgi induce-actions-zh train examples/action_induction_zh/buy_action_observations.json --language-model artifacts/induced_language_zh_model.json --output artifacts/induced_action_zh_model.json
python -m adgi world-zh --language-model artifacts/induced_language_zh_model.json --action-model artifacts/induced_action_zh_model.json "小红把书送给了小明"
```

**严格边界：** 六类句式仍是人工标注的有限受控集，不是开放语料；margin 未做概率校准；动作簇是效果观察等价，不等于词义同义；5 个 blocked 对照只是最低工程门槛，不构成统计显著性或因果证明。

## alpha.61：从语言结构到可学习动作模型

alpha.61 将 alpha.60 学到的 ACTOR/ACTION/OBJECT 跨度与配对的 `before/after` 状态样例连接起来。动作身份按学习出的 ACTION 跨度分组；实体角色绑定为 `$actor` / `$object`；成功样例中稳定出现的状态差分形成候选 add/delete 效果；成功与 blocked 对照中出现的差异形成候选 precondition。当前使用的是交集与对照筛选启发式，不是 DreamCoder wake-sleep，也没有实现 MDL 算子库搜索。**这里没有人工写入“买了”的动作语义或资金规则**，训练数据提供的是语言实例、状态事实和观察结果。alpha.62 将前置条件的对照数量门槛提高到至少 5 个去重 blocked 样例；alpha.61 原始数据不足这一门槛，所以不能据此执行适用性判断。

先训练语言跨度模型，再归纳动作模型：

```bash
python -m adgi induce-zh train examples/language_grounding_zh/annotated_seed.json --output artifacts/induced_language_zh_model.json
python -m adgi induce-actions-zh train examples/action_induction_zh/buy_action_observations.json --language-model artifacts/induced_language_zh_model.json --output artifacts/induced_action_zh_model.json
python -m adgi induce-actions-zh predict artifacts/induced_action_zh_model.json --language-model artifacts/induced_language_zh_model.json --state examples/action_induction_zh/state_with_funds.json "小吴买了报纸"
python -m adgi induce-actions-zh predict artifacts/induced_action_zh_model.json --language-model artifacts/induced_language_zh_model.json --state examples/action_induction_zh/state_without_funds.json "小吴买了报纸"
```

当前受控演示数据是人工构造的合成样例（不是现实世界观测），包含 4 条成功训练样例、2 条 blocked 对照和 2 条固定 holdout。状态谓词 `has_funds`、`available`、`owns` 由数据提供，当前算法没有自主发现这些谓词。holdout 使用语言跨度训练集中未出现的参数字符；报告 exact outcome/delta rate 与 OOV 参数字符率。当前小样本 holdout 为 2/2，但这只是单一“买了”动作族的组合迁移诊断，不代表开放域动作理解。

**重要限制：** 学出的 precondition 是成功/受阻样例间的观察性候选，不是因果必要条件；若要宣称因果关系，必须有控制干预或随机化实验。效果模板只保留成功样例共有的变化。动作身份仍按 ACTION 表面跨度分组，同义表达尚未聚类；暂不支持多个动作、嵌套动作、复杂条件、数值资源消耗或时间约束。预测只生成候选状态差分，不修改真实状态。完整规划还需要独立验证器审查前置条件和效果，并通过真实反馈校正。

alpha.61 的意义是补上“从语言候选结构 + 状态观察学习动作参数、效果和前置条件”的最小闭环；它不是完整 STRIPS 学习器，也不是通用语言理解突破。

## alpha.59：修复无监督词汇学习，并建立句子到状态的桥接

alpha.58 的分词 DP 存在加性奖励偏差，导致切分越碎越容易得分。alpha.59 改为两部分 MDL 近似，词典条目本身计入成本；只用真实内部上下文计算边界熵；过滤被更长高频候选完全覆盖的碎片；未知连续片段整体保留；输出去重后的 n-best 候选路径。

三句原始失败案例现在有精确 token 序列回归断言。另有独立的四句人工标注 holdout，训练过程不读取该文件：

```bash
python -m adgi learn-zh train examples/chinese_raw/seed.json --output artifacts/chinese_lexicon_model.json
python -m adgi learn-zh evaluate artifacts/chinese_lexicon_model.json examples/chinese_raw/heldout_gold.json
```

当前四句 holdout 的诊断结果为 4/4 exact match、boundary F1 1.0；样本极小，不可解释为生产级分词准确率。

新增有限中文事件—世界状态桥接：

```bash
python -m adgi world-zh --language-model artifacts/induced_language_zh_model.json --action-model artifacts/induced_action_zh_model.json "小明买了一台电脑" --output artifacts/chinese_world_state.json
```

它把受支持的事件句式转换为事件结构和状态差分；否定事件不改变状态，未知句式返回 Unknown。事件框架是显式语义先验，不是自主学习出的完整世界模型。

## 本轮主线：组合式语言认知核心（alpha.57）

本轮把研发重心从个税等垂直业务扩展转回基础语言认知。新增 `adgi/language_core.py`，将词汇 grounding、角色/句法归纳、否定算子归纳和二元连接词归纳组装成一个可版本化模型；模型输出统一的语义图（实体、谓词、命题、角色边与极性），保留模型指纹和训练来源。

使用受控训练语料训练并验证：

```bash
python -m adgi language-core train examples/language_core_seed.json --output artifacts/language_core_model.json
python -m adgi language-core interpret artifacts/language_core_model.json "nu ka lom mi" --mode proposition
```

当前样例在 20 个预先声明的组件留出用例上通过 20/20，覆盖词汇组合、角色反转、否定、连接词真值组合和未知词拒绝。该语料仍是空格分词的受控实验，不是开放域中文理解；不包含通用中文分词、跨句指代、时态、模态、量词和现实事实认证。它证明的是现有语言学习子系统已被统一成可训练、可查询的组合式核心，不证明大模型级语言能力已经实现。

## 1. 电脑环境

- Windows 10/11、macOS 或 Linux
- Python 3.10 或更高版本（建议 Python 3.11/3.12）
- 不需要安装第三方 Python 包；核心项目只使用标准库
- 无需 API Key、模型账号或联网服务

检查 Python：

```bash
python --version
```

Windows 如果 `python` 命令不可用，可尝试 `py --version`，并把下面命令中的 `python` 换成 `py`。

## 2. 解压后运行：统一入口

在项目根目录（能看到 `README.md`、`adgi/`、`examples/` 的目录）打开终端：

```bash
python -m adgi
```

不带参数时，默认运行“发现 → 精确复算 → 未触碰留出集检验”示例，并生成：

- `artifacts/cognitive_state.json`：本次认知证据与条件性声明；
- `artifacts/runtime_report.json`：任务执行、发现候选、训练复算和留出结果。

显式指定工作流：

```bash
python -m adgi workflow examples/workflows/adgi_discovery_verify_holdout.json
```

运行完整五步集成工作流：

```bash
python -m adgi workflow examples/workflows/alpha40_full_workflow.json
```

查看统一运行时支持的任务类型：

```bash
python -m adgi capabilities
```

旧的有限状态规划入口仍然保留：

```bash
python -m adgi solve examples/jug_3l5l.json
```

历史调用形式 `python -m adgi.cli examples/jug_3l5l.json` 也保持兼容。


## 4. 可恢复的自主研究控制器（alpha.54）

alpha.54 新增证据门控控制器。它与一次性声明式 workflow 不同：启动后先分析候选假设并提出一个有限实验；如果需要外部观察，系统会持久化状态并停止等待。只有用户/外部实验者提交与当前提案完全匹配的测量，系统才会吸收观察、重新分析假设、比较假设集合变化并提出下一项实验。

控制器不伪造测量、不自动执行现实实验、不把外部来源标签当作真实性证明。固定 holdout 的 ID 与观测行保持不变；新反馈只进入训练观察。**但现有发现算法会在每轮用 holdout 筛选候选，因此它是重复使用的模型选择验证集，不是独立的一次性最终测试集。** 实验候选耗尽或轮数预算用尽时，控制器会停止。

启动（必须使用不含预置 `feedback_batches` 的 mission）：

```bash
python -m adgi research start examples/missions/alpha54_controller_seed.json --state artifacts/research_controller.json
```

查看状态：

```bash
python -m adgi research status --state artifacts/research_controller.json
```

提交外部观察。观察 JSON 必须包含唯一 `id`、提案要求的 `state`、测量 `value` 和可追溯的 `source`：

```json
{
  "id": "external-measurement-001",
  "state": {"x": 6, "z": 1},
  "value": 49,
  "source": "实验记录编号或数据源说明"
}
```

```bash
python -m adgi research resume --state artifacts/research_controller.json --observation observation.json
```

该种子是一个安全停止示例：当前数据只留下一个有效假设，因此不会强行制造区分性实验。要进入等待观察状态，必须提供至少两个在允许探针状态上预测不同的竞争假设。提交的数值必须来自真实执行的实验或明确标注的合成实验，不能照抄成现实测量。当前控制器仍运行在有限表示语法和有限探针候选空间内；它是可暂停、可恢复的研究决策循环，不是开放世界科学家或物理机器人。

## 5. 运行自动化测试

运行完整单元测试：

```bash
python -m unittest discover -s tests -v
```

运行跨问题类型的集成验收矩阵（推荐作为每次完整交付的验收入口）：

```bash
python -m adgi.system_validation --project-root . --output artifacts/validation_report.json
```

该矩阵一次性覆盖数值状态规划、布尔状态规划、非线性特征发现、组合表示发现、跨情境迁移诊断、竞争模型区分、认知状态依赖失效。它生成一份统一 JSON 报告，不为每个功能重复创建单独运行脚本。


```bash
python -m unittest discover -s tests -v
```

全部测试通过才算本机基础环境与核心闭环正常。

## 3.0.1 alpha.52：核心发现模块接入统一运行时

`discovery.py` 不再是只通过独立脚本调用的孤立模块。统一运行时新增 `exact_symbolic_discovery` 任务类型，调用精确有理数发现器，并明确记录四个阶段：

1. 问题与数据分区检查；
2. 有界候选生成与精确拟合；
3. 对训练样本进行独立精确复算；
4. 对预先声明、未参与候选生成的留出样本进行检验。

默认一条命令即可运行：

```bash
python -m adgi
```

该示例使用 4 条训练样本发现平方关系，并用 2 条预先隔离的留出样本检验。通过只说明候选在该有限样本与有限特征语法下成立，不证明普遍规律或因果关系。运行时将输出记录为 `conditional`，不会自动升级为 `validated`。

包级 API 也已提供：

```python
from adgi import run_workflow
```

## 3.1 统一工作流运行时（alpha.39—alpha.41）

`adgi.runtime` 可在一个 JSON 工作流中组织有限状态规划、组合表示发现、模型竞争、跨情境迁移诊断和多轮闭环发现任务。支持任务依赖、失败隔离、依赖失败跳过、认知证据登记和完整执行报告。

运行 alpha.41 五类能力的完整集成示例：

```bash
python -m adgi workflow examples/workflows/alpha40_full_workflow.json
```

该工作流把闭环发现任务作为统一运行时中的正式任务类型执行。每项任务输出登记为 `conditional` 认知声明；运行时不会自行把计算结果提升为 `validated`。同一运行产生的证据共享一个独立性分组，不会伪装成多份独立证据。

运行九类集成验收：

```bash
python -m adgi validate --project-root . --output artifacts/validation_report.json
```

更多内容见 `ARCHITECTURE.md` 与 `VALIDATION_MATRIX.md`。


## 3.2 自主语义形成实验原型（alpha.43）

运行受控语义形成实验：

```bash
python -m adgi.semantic_formation examples/semantic_formation_seed.json --output artifacts/semantic_formation_report.json
```

该实验不给学习器提供 `ka`、`zu`、`mi` 的词典。学习器从配对的语言 token 与世界事实观察中，计算每个 token 在不同上下文中的共同事实交集；只有唯一候选才标记为 `grounded`，多个候选保留为 `ambiguous`，没有稳定交集则标记为 `insufficient_evidence`。随后将已学习 token 组合应用到训练中未出现的组合样本，并对未知 token 保持 `unknown`。

**严格边界：**这是受控的、不考虑词序的 token—事实落地基线，不是中文/英文自然语言理解器；事实交集算法可能受偶然共现影响，不能处理一般多义词、句法、指代、否定、量词、语用或开放世界知识。实验通过仅证明该有限设置下的词项对应和组合泛化。

## 4. 用 JSON 定义新问题

复制 `examples/jug_3l5l.json`，修改问题状态、目标和操作，然后运行：

```bash
python -m adgi.cli examples/你的问题.json
```

DSL 核心字段：

- `problem_id`、`title`：问题标识和标题。
- `state_schema`：状态变量及类型/取值边界，目前支持 `int`、`float`、`bool`。浮点状态变量必须声明有限 `min`/`max` 边界；这使其可参与有界状态搜索，但不等于连续优化器或数值求解器。
- `initial_state`：初始状态，键必须与状态变量完全一致。
- `goal`：目标表达式。
- `invariants`（可选）：状态不变量列表；初始状态及每次操作后的状态都必须满足。
- `operators`：操作列表，每个操作含 `name`、`precondition`、`effects`。
- `search.max_depth`、`search.max_nodes`：搜索深度和扩展节点上限。

表达式采用安全 JSON AST，不执行 `eval`、`exec` 或用户 Python 代码：

| 类别 | 支持表达式 |
|---|---|
| 变量/字面量 | `{"var":"x"}`、数字、布尔值 |
| 比较 | `eq`、`ne`、`lt`、`le`、`gt`、`ge` |
| 算术 | `add`、`sub`、`mul`、`div`、`abs`、`min`、`max` |
| 布尔 | `and`、`or`、`not` |
| 条件表达式 | `if`，包含 `cond`、`then`、`else` |
| 状态效果 | `{"var":"x","value":表达式}` |

同一操作中的多个 effects 按同一份操作前状态求值，再统一更新（同步效果语义）。每次更新都会检查变量类型和边界。


## 6. 跨情境迁移评估（alpha.22）

运行：

```bash
python -m adgi.context_transfer examples/context_transfer.json
```

该模块先核对源/目标变量的声明语义与单位，再把源模型参数映射到目标变量，并用目标情境观察检查参数能否直接复用。语义或单位不一致时拒绝迁移；元数据兼容但缺少目标观察时保持 `unverified`；目标观察不匹配时只拒绝直接复用源参数，不擅自宣称公式结构已被证实或自动发明新机制。

示例刻意展示“变量语义与单位相同，但目标情境参数不同”：源模型 `y=2x+5` 在目标样本上不匹配，因此状态为 `conditional_structure_may_transfer_parameters_not_portable`。这只是有界线性模型的迁移门禁，不是通用跨领域迁移能力。

## 5. 输出与历史

每次成功运行会向 `artifacts/runs.jsonl` 追加一条 JSON 记录，不覆盖之前记录。可用 `--history` 指定其他路径：

```bash
python -m adgi.cli examples/jug_3l5l.json --history artifacts/my_runs.jsonl
```

### 关系候选发现与认知账本（alpha.13）

两变量关系发现仍可运行：

```bash
python -m adgi.relation_induction examples/relationship_observations.json --output artifacts/induced_relations.json
```

三变量及四变量有界仿射关系候选：

```bash
python -m adgi.relation_induction examples/three_variable_relation_observations.json --coefficient-bound 2 --output artifacts/three_variable_relations.json
```

可选地把观察集和候选关系写入持久认知账本：

```bash
python -m adgi.relation_induction examples/three_variable_relation_observations.json --ledger artifacts/relation_cognition.json --output artifacts/three_variable_relations.json
```

账本策略：观察集登记为 evidence；通过留出检验的关系登记为 `candidate` claim，**不会自动标记为 `validated`**。只有经过人工审查并满足账本规则后，才可显式改变状态。

当前仿射搜索范围：3—4 个整数变量，系数绝对值 1—3（默认 2），只搜索 `a*x+b*y+c*z(+d*w)=k` 形式的恒定关系。它不搜索任意非线性关系，也不证明因果性或普遍性。

## 5.1 alpha.38 表示结构发现与模型诊断

新增 `adgi/adaptive_representation.py`：从已观测变量构造有限组合表示语法（变量两两求和、差、平方和、平方差及可选比值），使用训练集残差关联对候选排序，精确拟合训练集，并仅在最后使用留出集评估。该模块是有限、显式语法下的表示扩展，不是任意表达式发明。

**留出隔离规则：**训练集决定候选生成和排序；留出集不参与生成、排序或提前剪枝。候选在留出集上出现除零等未定义情况时，按留出失败处理。

新增 `adgi/system_validation.py`：集成验收入口，覆盖七类不同系统问题，输出单份报告 `artifacts/alpha38_validation_matrix.json`。

新增 `artifacts/alpha38_validation_matrix.json`：本次集成验收记录。

## 6. 当前模块

- `models.py`：统一问题、状态、操作、计划、验证结果和运行记录数据结构。
- `kernel.py`：D/C/T 软件接口（区分、构造、变换）。
- `dsl.py`：JSON 问题描述语言、安全表达式校验与编译。
- `planner.py`：有限状态空间 BFS 与均匀成本搜索，带深度/节点上限。
- `executor.py`：按计划执行操作。
- `verifier.py`：从初始状态重新回放计划，检查前置条件、转移和目标。
- `memory.py`：追加式 JSONL 历史记录。
- `experience.py`：召回历史验证经验，并在当前问题下重建、复验候选计划。
- `registry.py`：运行时声明式操作注册。
- `reference.py`：独立 DSL 参考解释器。
- `synthesis.py`：有限范围候选方案生成，支持按累计成本排序。
- `cli.py`：命令行运行入口与经验迁移流程。

## 7. 必须明确的工程边界

1. 当前算法搜索是经典 BFS，不是 ADGI 原创算法。
2. 操作语义仍由问题 DSL 的作者提供；系统可以组合和搜索操作，但还不能从任意自然语言或现实观察中自主发明可信的新操作。
3. 验证器与规划器控制流程分离，但当前两者仍调用编译后的同一套操作语义；这不等于完全独立的双实现验证。后续必须引入独立参考语义/验证模型。
4. 搜索达到资源上限或深度上限，只能说明当前搜索范围内未找到，不能证明问题无解。
5. 现实事实需要外部观测或数据来源；内部计算正确不等于现实结论正确。

## 8. 目录

```text
adgi_1_0_alpha/
  adgi/                 核心源码
  examples/             JSON 问题定义
  tests/                自动化测试
  artifacts/            运行记录（首次运行后生成/追加）
  README.md             本说明
  requirements.txt      空依赖清单（仅标准库）
```

## 9. Windows 快速启动

双击 `run_windows.bat` 可运行示例；双击 `test_windows.bat` 可运行测试。也可以按前文在终端运行命令，以便查看完整输出和错误信息。

macOS/Linux 可执行 `./run_unix.sh`。

## 10. 本轮新增：动态操作注册与独立参考验证

本版本在 DSL 之上增加了两项工程能力：

- `adgi/registry.py`：运行时注册、注销和导出声明式操作。注册前会先校验完整候选问题；失败时回滚，不留下半更新状态。
- `adgi/reference.py`：独立参考解释器，直接解释原始 JSON DSL，不调用规划器编译出来的 Python 操作函数。
- `adgi/verifier.py`：使用参考解释器重新执行操作序列，并逐状态核对规划器报告的轨迹；不一致则拒绝。

可以通过独立操作库为问题增加操作，不必修改 Python 源码：

```bash
python -m adgi.cli examples/jug_3l5l.json \\
  --operator-library examples/operator_library_sample.json
```

操作库是 JSON 数组，每个元素使用与问题文件中 `operators` 相同的声明式结构。重复名称、未知变量或非法表达式会被拒绝。

## 11. 第二个领域样例

`examples/two_switches.json` 使用布尔状态和 `not` 表达式，目标是打开两盏灯。它与双容器问题的数据类型和状态转移结构不同，用于检查同一内核是否能处理不止一种问题形态：

```bash
python -m adgi.cli examples/two_switches.json
```

## 12. 历史验证结果（早期版本）

早期版本自动化测试覆盖：DSL 加载和校验、整数与布尔状态、端到端求解、搜索边界、运行时操作注册/注销、注册失败回滚、独立参考重放、伪造状态轨迹拦截，以及两个不同结构的问题样例。

**验证独立性的边界：**参考解释器与规划器不共享编译后的操作闭包，降低了同一段执行代码同时产生和认可错误的风险；但二者仍解释同一份 DSL 规范，且由同一软件包维护。因此它是独立实现路径，不是独立团队、独立规格或现实证据层面的完全独立验证。

**自主生成的边界：**操作注册使操作可以在运行时以数据形式扩展；规划器仍只在已提供的操作定义中搜索组合。它尚未自主发现新的现实操作规律，也没有证明能从任意自然语言问题自动形成可靠 DSL。

## 13. 本轮新增：候选计算方案生成

`adgi/synthesis.py` 增加了有限范围的候选方案生成：

- 在声明式操作集合上搜索多条不同的无环状态路径；
- 为每条候选方案保留操作序列和完整状态轨迹；
- 将候选方案逐一交给独立参考验证器；
- CLI 从通过验证的候选中选择步骤数较少的方案。

例如生成并检查最多 5 个候选：

```bash
python -m adgi.cli examples/two_switches.json --candidates 5
python -m adgi.cli examples/jug_3l5l.json --candidates 3
```

这让系统从“只返回第一条搜索结果”推进到“生成候选—独立验证—择优选择”的可运行闭环。但候选仍来自有限状态搜索和人工提供的操作定义；这属于已有搜索/规划思想的工程实现，不是已解决的通用自主算法发明。

## 14. 本轮新增：经过验证的经验记忆与方案迁移

`adgi/experience.py` 从追加式运行历史中召回过去通过验证的操作序列。历史记录只提供候选，不直接作为答案：

1. 只读取历史记录中 `verification.valid=true` 的方案；
2. 检查操作名称是否存在于当前问题；
3. 从当前问题的初始状态重新执行，重建当前状态轨迹；
4. 交给独立参考验证器重新回放并检查目标；
5. 只有再次通过验证，才可参与候选方案择优。

CLI 每次运行会记录当前 DSL 源规范、验证结果、召回候选数量及是否复用历史经验。历史文件仍为追加式 JSONL，可用 `--history` 隔离不同实验。

示例：连续运行同一问题两次，第二次会尝试召回第一次的已验证方案：

```bash
python -m adgi.cli examples/jug_3l5l.json --history artifacts/learning_demo.jsonl
python -m adgi.cli examples/jug_3l5l.json --history artifacts/learning_demo.jsonl
```

**能力边界：**这实现的是经过验证的情景记忆与受约束的计划迁移，不是从经验中自动归纳新定律，也不是跨领域知识迁移。相同操作名称并不保证语义相同，因此每次迁移必须在当前 DSL 下重新执行和独立验证。历史记录也可能过时或存在错误，验证失败的经验不会被采纳。

## 15. 本轮新增：从观察中归纳候选操作

本轮新增 `adgi/induction.py` 和命令行入口 `adgi.induce`。它目前只研究一个明确、可检验的假设族：**整数状态变量的常量增量/减量变换**。

观察数据分为两组：
- `training`：至少两组状态变化，用于提出常量 delta 假设；训练样本的 delta 不一致则拒绝归纳。
- `validation`：至少一组独立留出样本。候选操作必须在每个留出样本上都适用，并精确预测观察到的后继状态，否则状态为 `rejected`。

运行示例：

```bash
python -m adgi.induce examples/increment_observations.json --output artifacts/induced_operator.json
python -m adgi.cli examples/counter_problem.json --operator-library artifacts/induced_operator.json --history artifacts/induction_demo.jsonl
```

示例使用 3 组训练观察归纳 `x = x + 1`，再用另外 2 组留出观察检验；之后将候选操作注册到一个新问题中，系统求解从 5 到 6，并由独立 DSL 解释器验证。当前测试还覆盖训练规律冲突和留出反例拒绝。

**必须正确理解这项能力：**这是有限假设空间内的归纳式操作候选生成，不是任意规律发现，也不是通用算法创造。留出样本通过不代表普遍真理；候选操作进入其他问题前仍需检查变量语义、适用条件和边界。它是一个可运行的研究切片，不应夸大为通用自主学习。

## 16. 本轮新增：统一认知状态与证据依赖账本

`adgi/cognition.py` 提供一个可持久化的认知状态账本，记录证据、认知项（claims）、状态、依赖关系和事件历史。它不是自动判真模块，而是保证系统不会在证据变化后继续把旧结论当成无条件有效。

核心规则：
- 认知项默认是 `candidate`；标为 `validated` 必须有已登记证据，且依赖项必须已验证。
- 每条证据记录来源和 `independence_group`，可以检查证据来自多少个不同独立组；不同组只是独立性线索，不自动证明统计或因果独立。
- 修订证据时，所有直接依赖该证据的认知项，以及它们的下游依赖项，都会被改为 `unknown`，要求重新审查。
- 已验证的上游认知项被降级时，其下游认知项也会被置为 `unknown`。
- 每次变更写入递增 revision 和事件历史；状态文件通过临时文件替换方式保存，避免半写入文件。

CLI 示例（在项目根目录执行）：

```bash
python -m adgi.cognition_cli --store artifacts/cognition_demo.json add-evidence ev1 --content "制度原文支持条件X" --source "policy-A" --group "document-A"
python -m adgi.cognition_cli --store artifacts/cognition_demo.json add-evidence ev2 --content "业务记录观察到条件X" --source "record-B" --group "record-B"
python -m adgi.cognition_cli --store artifacts/cognition_demo.json add-claim c1 --content "条件X成立时应执行规则Y" --evidence ev1,ev2
python -m adgi.cognition_cli --store artifacts/cognition_demo.json set-status c1 validated --reason "人工审查证据与适用范围"
python -m adgi.cognition_cli --store artifacts/cognition_demo.json independence c1
python -m adgi.cognition_cli --store artifacts/cognition_demo.json revise-evidence ev1 --content "修订后的制度增加了条件Z"
```

最后一步会把 `c1` 自动降为 `unknown`，而不是继续保留旧的 `validated`。完整状态可通过 `show` 查看。

**边界：**当前状态账本记录的是证据与认知状态管理，不会自动判断现实证据真伪，也不提供多用户并发写入锁。`validated` 是经过人工/外部验证后由调用者明确设置的状态，不是系统仅凭写入动作就能证明的事实。


## 17. 本轮新增：成本感知搜索与目标优化

操作可选增加 `cost`（默认 1，必须为有限正数），问题的 `search.strategy` 可设为：
- `breadth_first`：优先最少操作步数；
- `uniform_cost`：优先最小累计操作成本。

例如 `examples/cost_optimization.json` 中，系统可以选择一个一步但成本高的方案，或两个步骤但总成本更低的方案。使用：

```bash
python -m adgi.cli examples/cost_optimization.json --candidates 5
```

成本会进入计划、运行历史和独立参考验证。验证器会从原始 DSL 重新累计每一步成本，并与规划器报告值核对。成本是建模者提供的目标权重；如果现实成本数据不准确，优化结果也会失真。当前只支持单一加和成本目标，尚未实现多目标权衡、风险约束或动态成本学习。

## 17. 本轮新增：保守型自然语言问题建模

新增 `adgi/modeler.py`，提供一个不依赖大模型/API 的确定性模板识别器。目前仅支持明确表达的整数计数问题，例如：

```bash
python -m adgi.modeler "从5开始，每次增加1，直到达到8" --output artifacts/counter_from_text.json
python -m adgi.cli artifacts/counter_from_text.json
```

也支持“初始值为9，每次减少2，目标是3”这类减少型表达。

建模器会生成候选 Problem DSL，并在写文件前调用 DSL 编译器检查。模型中保留原始文本、识别模板、假设和人工确认标记。对方向矛盾、步长无法精确到达目标、缺少关键槽位或不支持的文本，系统会拒绝建模，而不是补猜条件。

**重要边界：**这不是通用自然语言理解。它只是一个小范围、可解释、可测试的规则解析器；没有理解任意上下文、指代、省略、多约束、现实常识或复杂业务目标。生成 DSL 后仍应检查模型假设，再运行求解。

### Alpha.9：双变量同步问题建模

新增有限模板：`初始 x=0，y=0；每步 x 增加 1，y 增加 2；目标 x=3，y=6`。两个变量必须同步更新、固定步长且在同一步精确到达目标；否则拒绝生成模型。这是规则模板解析，不代表通用自然语言理解。


## 6. alpha.10：多变量可选择动作与状态约束

支持一个明确限定的中文输入示例：

```bash
python -m adgi.modeler "初始 x=0，y=0；每步可选择 x 增加 1 或 y 增加 1；目标 x=2，y=1；约束 x+y<=3" --output artifacts/selectable_problem.json
python -m adgi.cli artifacts/selectable_problem.json
```

该示例将生成两个独立操作 `increase_x`、`increase_y`，搜索器可选择操作顺序；`x+y<=3` 会在每次状态转移后检查。若文本没有说明两个变量是同步变化还是二选一，建模器会拒绝猜测并要求澄清。

注意：自然语言解析仍是有限模板，不是通用语言理解；生成模型带有来源和假设记录，使用前仍需确认。


## 17. 本轮新增：竞争性问题模型

`adgi.modeler.model_candidates()` 和 `python -m adgi.modeler "..." --candidates` 支持一种受限的双变量歧义表达。例如：

```bash
python -m adgi.modeler "初始 x=0，y=0；每步 x 增加 1 和 y 增加 1；目标 x=2，y=2" --candidates --output artifacts/competing_models.json
```

系统会尝试构造两种解释：
- `synchronous`：每一步同时更新 x 与 y；
- `selectable`：每一步只选择 x 或 y 中的一个动作。

每个候选都要通过 DSL 编译校验，并保留原始输入、解释类型、假设和 `requires_user_confirmation=true`。某个候选不满足步数、类型或其他约束时，会进入 `rejected_candidates` 并记录原因。系统不会按搜索结果或内部一致性自动选定用户意图。

**边界：**这不是通用语义理解，也不是开放式假设生成；仅对一个显式、有限的文本模式构造两种预先定义的语义解释。候选通过计算验证，只说明该候选 DSL 在当前内核中可执行且满足目标，不证明其符合现实或原文真实意图。


## 17. 本轮新增：从观察中发现有限变量关系（alpha.12）

新增 `adgi/relation_induction.py`，在明确限定的假设空间内，从多组整数状态观察中提出变量关系候选，并使用留出状态检验：

- 两变量之和恒定：`x+y=c`；
- 两变量之差恒定：`x-y=c`；
- 变量顺序关系：`x<=y` 或 `x>=y`。

训练样本只用于提出候选；留出样本中的任一反例都会使对应候选被拒绝。候选结果包含关系表达式、训练一致性、逐条留出检查、来源和局限。

运行示例：

```bash
python -m adgi.relation_induction examples/relationship_observations.json --output artifacts/induced_relations.json
```

示例会从状态观察中提出 `x+y=10`，并在未参与候选生成的留出状态上检查该关系。

**严格边界：**这不是开放式关系发现。系统只枚举代码中明确列出的有限关系模板；留出样本通过只说明候选与这些有限观察一致，不证明它是普遍规律、因果关系或现实真理。样本来源、独立性、覆盖范围和测量误差仍需外部审查。候选关系目前作为带证据的研究结果输出，不会自动写入问题 DSL 或被当成全局事实。

本版新增 4 项关系归纳测试；完整自动化测试共 51 项。

## 15. ADGI 1.0-alpha.14：关系组合、冲突检测与迁移检验

新增 `adgi/relation_reasoning.py`，在用户明确提供的仿射等式前提上执行精确有理数线性组合：

```bash
python -m adgi.relation_reasoning examples/relation_reasoning.json --output artifacts/relation_reasoning.json
```

输入关系形如 `x+y=10`、`x-y=2`，系统可判断 `x=6` 是否由前提推出；也可报告关系组是否代数不一致。所有系数使用整数或有理数字符串，避免浮点误差。

Python 接口 `validate_transfer(relation, target_states, variables)` 可在目标问题的观察状态上重新检查候选关系。迁移检验必须有目标场景数据；变量名相同或源问题曾经成立，不构成迁移证据。

**边界：**本模块只组合显式给出的线性等式，不负责判断输入前提是否符合现实，也不自动将归纳候选升级为事实。关系组不一致只能说明至少存在冲突，不能仅凭代数运算定位错误来源。

## 17. 本轮新增：从关系集合生成证明型问题（alpha.15）

`adgi/question_generation.py` 会根据显式输入的线性关系，自动提出一组有界问题：各变量能否被唯一确定、变量两两之和/差能否被确定。若可推出，输出精确有理数答案、来源关系 ID 和线性组合证明；若不可推出，明确标记 `not_determined_by_current_relations`。同时逐条检查关系是否可由其余关系推出，以识别冗余约束。

运行：

```bash
python -m adgi.question_generation examples/relation_reasoning.json --output artifacts/generated_questions.json
```

该模块生成的是有限假设空间内的证明型问题，不会从开放世界自动产生研究目标。若输入关系互相矛盾，模块停止生成答案。数学推导正确性仍以输入前提为条件。

## 18. alpha.15 验收记录

本版本测试命令 `python -m unittest discover -s tests -v`：64 项通过。另完成以下回归：3L/5L 双容器 6 步求解并通过独立回放；双开关 2 步求解并通过独立回放；三变量关系归纳示例成功生成候选；关系推理与自动问题生成 CLI 均可独立运行。运行输出保存在 `artifacts/alpha15_*.json` 与 `artifacts/alpha15_*.jsonl`。

## 10. alpha.16：主动探索（有限仿射假设空间）

本版新增 `adgi/active_exploration.py`，包含三项能力：

1. **未知空间识别**：判断变量或用户指定线性形式能否由现有方程唯一确定；输出 `unknown` 时表示“当前前提不足以推出”，不代表该命题为假。
2. **探索问题排序**：按显式权重计算不确定性、影响范围与结构成本代理值；评分是可解释的启发式，不是客观科学价值。
3. **竞争模型区分实验**：在用户明确给定的有限整数域中枚举输入，寻找使仿射模型预测不同的见证；找到的只是模拟输入，不是现实观测。

示例命令：

```bash
python -m adgi.active_exploration examples/active_unknowns.json --mode unknowns
python -m adgi.active_exploration examples/active_ranking.json --mode rank
python -m adgi.active_exploration examples/competing_affine_models.json --mode discriminate
```

边界：该模块只处理显式仿射等式和有限整数域；有界域内未找到区分点，不证明模型在全域等价；不包含现实实验执行、因果识别或开放域自主科学发现。


## alpha.17：主动探索闭环

从显式竞争性仿射模型生成有界实验方案，再接收外部观察并重新评估模型：

```bash
# 设计实验：只生成建议输入和各模型预测，不生成观察数据
python -m adgi.exploration_loop design examples/exploration_loop.json --experiment-id exp001 --output artifacts/alpha17_plan.json

# 提交真实观察（下面的数值仅为命令示例，请替换成实际观察值和来源）
python -m adgi.exploration_loop observe artifacts/alpha17_plan.json --value 2 --source "现场测量记录编号-001" --ledger artifacts/cognition_alpha17.json
```

观察记录会进入认知账本。匹配模型仅获得 `conditional` 状态；单点不匹配的确定性模型会被标记为 `rejected`。观察来源由提交者提供，系统不声称已独立认证来源真实性。

完整测试：`python -m unittest discover -s tests -v`。

## 6. alpha.18：竞争模型修订（有限假设空间）

从两份示例文件运行：

```bash
python -m adgi.model_revision examples/model_revision_dataset.json examples/model_revision_observations.json --output artifacts/alpha18_model_revision.json --ledger artifacts/alpha18_cognition.json
```

模块会从种子仿射模型出发，对每个系数或常数项分别尝试声明的有限改变量（默认 `-1`、`1`），再使用全部输入观察过滤候选。若多个不同模型仍与现有观察一致，会保留多个竞争等价类；只有系数和常数项完全相同的模型才会合并。

账本中的观察作为证据，修订模型作为 `candidate` 主张，不自动标记为 `validated`。可通过 `--depends-on CLAIM_ID ...` 声明候选模型依赖的既有认知主张；依赖主张或证据后来被修订时，账本的失效机制会要求下游重新评估。

可配置参数：

- `--deltas -1 1`：每次修改系数/常数项的候选增量；
- `--max-candidates 500`：候选数量上限；
- `--ledger PATH`：可选认知账本路径；
- `--depends-on CLAIM_ID ...`：可选父主张 ID。

重要边界：当前候选生成仅改变一个仿射参数，且只尝试有限增量。真实正确模型若不在这个编辑集合中，系统就找不到它；有限观察吻合也不等于全域正确或因果关系成立。

## 7. alpha.19：联合参数与分段结构修订

alpha.19 在 alpha.18 的单参数仿射修订之外，增加一个有界结构搜索模块：

```bash
python -m adgi.structure_revision examples/structure_revision_dataset.json examples/structure_revision_observations.json --output artifacts/alpha19_structure_revision.json
```

新增能力：

- **多参数联合修改**：在明确的增量集合中，同时修改最多若干个不同系数/截距参数；默认最多联合修改 2 个参数。
- **分段仿射候选**：根据观察样本中相邻取值的中点生成单阈值、双分支候选；分支仍是仿射函数。
- **候选复杂度排序**：按非零系数数量和结构项数量计算透明的复杂度代理分，优先列出较简单候选。
- **精确验证**：使用 `Fraction` 对全部输入观察逐条核验；候选不一致时保留具体反例记录。

常用参数：

- `--deltas -1 1`：每个被修改参数允许的有理数增量。
- `--max-joint-edits 2`：每个候选最多联合修改几个不同参数（1 至 4）。
- `--max-candidates 1000`：仿射候选上限。
- `--no-piecewise`：关闭分段候选。
- `--max-piecewise-candidates 250`：分段候选上限。

复杂度分只是透明启发式，不是统计学上校准的模型选择标准。分段候选仅允许一个阈值和两个仿射分支；搜索空间是有限的，可能漏掉正确结构。通过已有观察只表示“与这些观察一致”，不能证明全域正确、因果关系或外推有效性。观察来源标签由调用者提供，系统不认证其真实性。


## 13. alpha.20：问题表示空间扩展与重构

新增 `adgi/representation_reconstruction.py`，用于检查当前线性表示是否能解释给定观察，并在显式、有限的特征语法中提出扩展表示：

- 基础特征：变量本身；
- 扩展特征：单变量平方、变量两两乘积；
- 使用精确 `Fraction` 有理数和高斯消元，不使用 `eval` / `exec`；
- 对每个候选表示重新逐条计算观察预测，记录不一致候选；
- 区分唯一可识别与欠定表示；
- 对搜索空间、扩展特征数量和候选总数设置上限；
- 输出候选特征系数、复杂度代理分数、来源、假设和局限。

运行示例：

```bash
python -m adgi.representation_reconstruction examples/representation_reconstruction.json --max-added-features 2 --output artifacts/alpha20_representation.json
```

示例使用合成观察 `value = x^2 + y`。基础线性表示无法解释全部观察，扩展特征语法能够提出包含 `x^2` 的候选表示。由于示例中 `y` 固定为 1，常数项与 `y` 无法从样本中区分，系统将结果标记为 `underdetermined`，而不是伪造唯一性。

**重要边界：**这不是任意表示空间的自主创造。系统只在明确声明的有限特征语法中搜索；无法解释观察只意味着当前候选语法/参数范围不足，不证明原问题定义必然错误。有限样本拟合不证明因果性、普遍规律或外推有效性。

## 14. alpha.20 验收

当前完整测试套件为 99 项。运行：

```bash
python -m unittest discover -s tests -v
python -m compileall -q adgi tests
```

## 13. alpha.21：表示泛化验证

本版本新增 `adgi/representation_validation.py`，将表示候选的训练拟合与留出观察评估分开。数据集必须显式提供 `holdout_ids`，系统只用其余观察拟合候选，再对留出观察逐项预测。欠定的训练拟合会跳过，不会任意选取一组系数来伪装成确定模型。

运行示例：

```bash
python -m adgi.representation_validation examples/representation_validation.json --max-added-features 1 --output artifacts/alpha21_representation_validation.json
```

排序规则为：先比较留出集精确匹配数量，再比较声明的特征复杂度。并列候选仍保留，不声称唯一表示。留出数据只是有限检验，不证明全域正确、因果关系或现实迁移能力；数据来源标签由调用者提供，尚未认证。

## 7. 跨情境迁移失败归因（alpha.23）

先运行参数变化示例：

```bash
python -m adgi.transfer_diagnosis examples/transfer_diagnosis_parameter_shift.json
```

再运行结构变化候选示例：

```bash
python -m adgi.transfer_diagnosis examples/transfer_diagnosis_structure_change.json --max-added-features 1
```

模块会先执行 alpha.22 的语义与单位兼容性门禁，再用有限特征语法比较源仿射模型与目标样本。可能输出参数变化候选、结构变化候选、多个解释竞争、证据不足或当前语法无法解释。

**重要边界：**“结构变化候选”只表示目标观察需要某种扩展数学表示才能在当前有限语法中精确拟合，不表示系统已经发现因果机制。候选解释必须结合独立证据、更多目标观察和实际领域机制进一步验证。


## ADGI 1.0-alpha.24：区分性观察设计

在 alpha.23 的迁移诊断基础上，新增 `adgi/experiment_design.py`。当诊断中存在至少两个不同的唯一候选方程时，在用户声明的变量范围网格内计算候选预测分歧，提出可区分候选解释的观察状态。

运行：

```bash
python -m adgi.experiment_design examples/discriminating_experiment_design.json --top-k 10 --output artifacts/alpha24_experiment_design.json
```

输出只是待执行观察/实验建议，不是新证据。真实测量必须由外部执行并记录来源，再将新观察加入数据重新诊断。当前使用有限网格最大预测分歧作为设计启发式，不等同于期望信息增益，不验证实验可行性、安全性或因果关系。


## 10. 外部观察接入与竞争模型更新（alpha.25）

alpha.24 的区分性观察设计只会提出建议状态，不会执行实验。alpha.25 新增 `adgi.observation_update`，用于接收外部实际测量记录，并逐一比较竞争模型的预测误差。

先生成区分性观察设计：

```bash
python -m adgi.experiment_design examples/discriminating_experiment_design.json --output artifacts/alpha24_experiment_design.json
```

注意：仓库提供的 `alpha25_synthetic_demo_fixture.json` 只是软件链路测试夹具，数值由候选方程生成，不是真实测量，不能用作现实证据。正式使用时必须替换为外部实际测量记录。每条记录必须包含：`id`、`record_status`（必须明确为 `actual_measured`）、`state`、`value`、`unit`、`observed_at`（ISO-8601）、`source`、`method`、`independence_group`、`record_ref`。模拟值、预测值和待执行方案不能作为实际证据导入。

运行演示更新（仅验证软件流程，不代表真实世界结论）：

```bash
python -m adgi.observation_update artifacts/alpha24_experiment_design.json examples/alpha25_synthetic_demo_fixture.json --output artifacts/alpha25_observation_update.json --ledger artifacts/alpha25_cognition.json
```

可选参数 `--tolerance 0.1` 用于明确测量/模型误差容限；`--output-unit` 可声明本批次统一输出单位。单位不一致时必须在导入前完成有记录的单位转换，不做隐式换算。

结果将模型标记为 `supported_on_observed_batch`、`challenged_by_observed_batch` 或 `mixed_evidence`。这些只是当前观测批次上的比较状态，所有模型认知项仍保持 `candidate`，不会自动升级为 `validated` 或 `rejected`。来源、方法和记录引用由调用方提供，系统不认证传感器或原始记录真实性。


## 7. 浮点状态计算（alpha.26）

运行有界浮点状态示例：

```bash
python -m adgi.cli examples/float_control.json
```

浮点变量支持有限数值、上下界、加减乘除、绝对值及比较；独立参考解释器会重新执行原始 DSL 并核对状态轨迹。当前仍是有限状态搜索：浮点值按 Python `float` 精确相等参与状态去重，不提供容差聚类、连续域完备搜索、梯度优化或高精度十进制运算。需要连续优化时必须另建专门求解器，不能把本功能夸大为已具备。

## 12. alpha.27：精确有理数符号特征发现

运行自动特征生成与精确参数求解：

```bash
python -m adgi.discovery examples/discovery/D_three_percent.json
python -m adgi.discovery examples/discovery/E_unknown_affine.json --max-features 2
python -m adgi.discovery examples/discovery/G_underdetermined.json
python -m adgi.discovery examples/discovery/F_commission.json --piecewise
```

`adgi/discovery.py` 在有限语法中自动生成变量、平方、立方、倒数、倒数平方、两变量乘积、变量比值及三变量乘积比值等特征；通过精确有理数 RREF 求解特征系数。支持训练/留出分离，明确报告秩、参数数、自由参数和残差自由度。单变量分段模式使用动态规划寻找最少分段的精确分段仿射解释，并标记只有两个观测点的段缺乏内部冗余验证。

重要语义：输入小数按其十进制文本精确转换为有理数。例如 `0.037` 被解释为精确的 `37/1000`。这只是在该数据编码语义下精确，不表示现实测量没有误差；因此 `3.1416` 只能得到对应的有理数拟合，不能据此宣称识别出数学常数 π。当前版本不做容差拟合、区间推断、异常值处理或误差传播。

当前符号特征生成仍是有界语法，不是任意表达式空间中的开放式符号回归；组合搜索有上限。精确拟合、留出通过也不证明因果关系或全域规律。


## 13. alpha.28：带容差的精确有理数拟合

运行含测量偏差的线性发现示例：

```bash
python -m adgi.discovery examples/discovery/noisy_linear.json --tolerance 0.1 --max-features 1
```

`--tolerance` 启用带容差发现：候选特征仍由有限符号语法生成，参数通过精确有理数正规方程最小二乘求解；报告最大绝对残差、残差自由度、参数秩、训练/留出误差及候选诊断。容差单位与目标变量一致，并且训练集和留出集使用同一阈值。训练集和留出集均通过、且存在正残差自由度的候选才可进入可靠结果；零残差自由度模型和留出失败模型只保留在诊断区。

注意：正规方程在精确有理数下不会产生浮点舍入误差，但可能导致分数分子/分母快速膨胀，规模受限。当前仅支持单一绝对误差阈值，不是异方差噪声模型，不自动剔除异常值、不计算统计置信区间、不做区间参数推断，也不支持带噪声的分段断点发现。容差拟合与最小二乘是成熟数值方法的工程应用，不是 ADGI 原创数学算法。

## 14. 本轮新增：受约束的异常观测诊断（alpha.29）

运行：

```bash
python -m adgi.discovery examples/discovery/robust_outlier.json --tolerance 0.1 --robust --max-features 1 --output artifacts/robust_result.json
```

该模式不会自动删除或改写观测。它在训练集内枚举最多 1 个（可配置为最多 2 个）被排除观测的候选组合，并要求：保留训练数据可识别且有正残差自由度、保留点均在容差内、被排除点在容差外、原始留出集全部通过。留出数据不参与异常点选择。`--max-subsets` 控制枚举上限，达到上限会在结果中明确标记。

输出中的 `hypotheses` 是竞争性数据质量解释，不是“已确认异常值”。偏离模型也可能意味着遗漏变量、情境变化或模型结构不完整。系统保留原始数据和基线结果，必须由后续数据源核查或独立测量决定是否纠正。

本功能是有限子集枚举 + 已有精确有理数最小二乘的受约束工程实现，不是原创鲁棒统计方法，也不等于对任意噪声的鲁棒学习。


## 15. alpha.30：单变量仿射参数可行区间

运行：

```bash
python -m adgi.discovery examples/discovery/affine_interval.json --tolerance 0.1 --affine-intervals --output artifacts/alpha30_affine_intervals.json
```

`--affine-intervals` 针对单变量模型 `y = a*x + b`，把每条训练观测转换为两条精确有理数线性不等式：`y-tolerance <= a*x+b <= y+tolerance`，通过枚举边界交点并检验全部约束，求可行参数多边形及斜率、截距的投影范围。状态区分唯一参数对、非唯一可行区域、无可行参数集和不可识别情形。留出数据不参与参数区域构造，只报告每个留出点的预测区间与容差区间是否相交。

重要限制：该模式只支持 `y=a*x+b`、单一自变量和固定绝对容差；参数范围是联合可行区域在各坐标轴上的投影，不能把两个范围当作任意笛卡尔组合。逐点留出区间相交也不证明存在同一参数对同时解释所有留出点。该算法是二维精确半平面交点枚举的工程应用，不是 ADGI 原创数学算法，不提供概率置信区间、因果结论或全域规律证明。

## 15. 多轮实验生命周期（alpha.32）

alpha.32 将精确参数可行区域、有限域观察设计和外部观测接入串成一个可追溯的多轮实验流程。它只提出观察建议，不会执行现实实验，也不会认证数据来源。

启动一个实验周期：

```bash
python -m adgi.experiment_cycle start examples/discovery/active_affine_experiment.json \\
  --x-variable x --tolerance 0.1 --domain-min -5 --domain-max 10 \\
  --max-rounds 4 --output-unit output-units --output artifacts/my_cycle.json
```

接入一条外部观测：

```bash
python -m adgi.experiment_cycle ingest artifacts/my_cycle.json \\
  examples/discovery/alpha32_cycle_observation.json --output artifacts/my_cycle.json
```

观测必须明确声明 `record_status=actual_measured`，并提供时间、单位、来源、方法、独立性分组标签和记录引用。模拟/建议数据会被拒绝。字段由调用者提供，不代表来源已认证；不同独立性分组标签也不证明统计独立。

实验周期记录每轮设计、观测、证据质量元数据和事件序列。停止状态只针对当前单变量仿射模型、误差容差及有限整数候选域：参数对唯一、约束无解、域内无区分候选或达到轮数上限。它们都不等于现实规律已被证明。

## 16. alpha.33：模型结构竞争与独立留出验证

运行结构竞争样例：

```bash
python -m adgi.structure_competition \
  examples/structure_competition/dataset.json \
  examples/structure_competition/training.json \
  examples/structure_competition/holdout.json \
  --output artifacts/alpha33_structure_competition.json
```

候选结构只使用训练数据生成。模块复用有限的联合仿射参数编辑和单阈值双分支分段仿射候选生成器；随后才读取独立留出集，对每个训练一致候选执行精确有理数预测检查。训练/留出观测 ID 重叠会被拒绝。报告保留留出反例，并区分参数候选与结构变化候选；若多个候选都通过留出检查，系统明确报告仍有竞争解释，而不强行选择“唯一真理”。

该版本的模型空间仍严格有限：仿射种子模型的有限参数编辑，以及单变量阈值条件下的双分支仿射结构。留出集通过仅说明候选与这些已提供观测一致；不能证明全域规律、因果关系或现实来源可靠。复杂度分数是透明的排序启发式，不是统计学模型选择准则。该功能是既有有限候选生成与独立留出验证的工程整合，不是通用开放式结构发现算法。

## 4. alpha.34：模型表达不足诊断示例

本版本新增有限的遗漏特征扩展实验。示例中基线模型只包含 `x`，观测记录还提供额外特征 `z`。系统检查基线残差与 `z` 的关联，随后在指定系数增量集合中生成扩展模型，并用独立留出集验证。

```bash
python -m adgi.model_misspecification examples/discovery/alpha34_dataset.json examples/discovery/alpha34_training.json examples/discovery/alpha34_holdout.json --output artifacts/alpha34_model_misspecification.json --deltas -3 -2 -1 1 2 3 --max-candidates 100
```

示例合成数据中，系统得到候选 `y = 2x + 3z`，训练和留出数据均精确一致。该结果只说明这个有限候选在给定样本上通过检查，不证明因果关系或全局规律。当前不自动发现潜变量、不搜索非线性特征，也不处理噪声容差。


### 组合非线性结构发现（alpha.36）

alpha.36 在 alpha.35 的平方/交互特征生成基础上，增加受限的多特征联合系数编辑。默认 `--max-joint-edits 1` 保持旧行为；要允许两个特征同时参与，可运行：

```bash
python -m adgi.nonlinear_expansion examples/discovery/alpha36_composed_dataset.json examples/discovery/alpha36_composed_training.json examples/discovery/alpha36_composed_holdout.json --deltas 1 --max-features 10 --max-candidates 5000 --max-joint-edits 2 --output artifacts/alpha36_composed_discovery.json
```

示例目标是合成关系 `y=x²+z²`。它展示联合特征系数编辑能力，不是开放式符号回归；候选系数仍受 `--deltas` 限制，特征语法仍限于平方和两变量乘积。留出通过仅表示与给定留出观测一致，不证明因果或普遍规律。

### 模型竞争诊断（alpha.37）

非线性候选通过训练与留出检查后，可进一步做复杂度、有限域等价性与预测分歧诊断。调用者可提供探测状态 JSON 数组：

```bash
python -m adgi.nonlinear_expansion \
  examples/discovery/alpha36_composed_dataset.json \
  examples/discovery/alpha36_composed_training.json \
  examples/discovery/alpha36_composed_holdout.json \
  --max-joint-edits 2 \
  --diagnostic-domain examples/discovery/alpha37_diagnostic_domain.json \
  --output artifacts/alpha37_model_diagnostics.json
```

复杂度分数只是“非零变量项数 + 非零常数项”的透明代理；更低分不代表更真实。模型等价分组只对提供的有限探测状态成立。最大预测跨度用于找出当前候选域内更能区分模型的输入，不代表信息增益，也不保证现实可测或可执行。

## 1.0-alpha.38：残差引导的组合表示搜索

新增有限、显式的组合表示语法：变量两两求和、求差、求比，以及和/差的平方。系统先用训练集基线残差与候选特征的协方差对候选排序，再进行精确有理数拟合，并只用预先指定的留出集检验候选。

```bash
python -m adgi.adaptive_representation examples/discovery/alpha38_composite_representation.json --max-features 1
```

注意：这仍然是有限语法内的自适应搜索，不是任意表示的开放式发明；残差关联不是因果证据，留出集通过也不证明全局规律。

## 3.2 多轮闭环自主发现任务（alpha.41）

alpha.41 将表示发现、留出验证、竞争假设、主动探测、外部观测接入和再发现组合为一个多轮任务。它不是单独增加一个特征生成器，而是首次把“提出假设—寻找区分性观察—接收新证据—重新评估假设”接成可运行闭环。

运行完整示例：

```bash
python -m adgi.autonomous_discovery examples/missions/alpha40_closed_loop_discovery.json --state artifacts/alpha40_cognition.json --output artifacts/alpha40_mission_report.json
```

任务会：

1. 使用训练观测生成候选表示；
2. 使用固定留出集检验候选；
3. 对幸存候选在调用者提供的探测域中比较预测；
4. 选择预测分歧最大的候选状态；
5. 将示例中明确提供的外部观测加入训练数据；
6. 保持原始留出 ID 不变，再次生成和验证候选；
7. 将每轮结论写入认知账本，保持条件性状态。

重要：`feedback_batches` 是外部提供的测量结果，不是系统自己执行实验得到的结果。真实使用时，应在看到 `probe_proposed` 后，由外部实验或用户取得测量，再把结果作为下一轮反馈提交。系统不会把建议探测点伪装成真实证据。

闭环任务的输入结构见 `examples/missions/alpha40_closed_loop_discovery.json`。完整测试仍统一运行：

```bash
python -m unittest discover -s tests -v
python -m adgi.system_validation --project-root . --output artifacts/alpha40_validation_matrix.json
```


## alpha.41: finite-domain problem formulation and reasoning

The runtime now supports `finite_domain_reasoning`. It accepts a typed, finite-domain
problem IR with arithmetic, comparison, boolean, and all-different constraints.
The solver exhaustively enumerates bounded assignments, preserves multiple solutions
as ambiguity, distinguishes unsatisfiable from resource-limited/unknown, and replays
each reported solution against the declared constraints. User code is never executed.

Run the standalone example:

```bash
python -m adgi.problem_engine examples/problems/finite_domain_logic.json
```

Run the integrated workflow:

```bash
python -m adgi.runtime examples/workflows/alpha41_reasoning_workflow.json
```

This is bounded symbolic problem solving over an explicit IR, not unrestricted
natural-language understanding or general algorithm invention.


## alpha.42：安全文本问题建模

新增 `text_problem_formulation` 工作流任务。它可以把受限数学描述（例如 `x+y=5；x-y=1`）编译为有限域问题 IR，再交给约束求解器执行。变量取值域必须显式提供；解析器只接受安全的算术表达式和单一比较，不执行用户代码。

运行示例：

```bash
python -m adgi.runtime examples/workflows/alpha42_text_reasoning.json --state artifacts/alpha42_cognition.json --output artifacts/alpha42_report.json
```

边界：这不是自由自然语言理解。它不能自行猜测变量范围、单位、量词、隐含前提或因果关系。遇到不支持的语义会拒绝，而不是静默猜测。

### ADGI 1.0-alpha.44：关系角色与组合语义归纳

新增 `adgi/relational_semantics.py`。在受控三词及物事件实验中，系统从不透明词项与事件观察的配对样本中，联合归纳词项含义和位置—语义角色顺序（施事、动作、受事），并在未见组合、角色交换和未知词测试上验证。

```bash
python -m adgi.relational_semantics examples/relational_semantics_seed.json --output artifacts/relational_semantics_report.json
python -m adgi.system_validation --project-root . --output artifacts/alpha44_validation_matrix.json
```

该实验依赖配对的事件角色观察，范围限于三个词位的受控及物事件；不代表已解决开放域中文句法、否定、指代、省略或一般自然语言理解。


### ADGI 1.0-alpha.45：对照式语义算子归纳

新增 `adgi/semantic_operators.py`。在受控事件语法上，系统通过同一事件的肯定/否定对照样本，归纳不透明词项所处的前缀或后缀位置及其命题极性作用。解释阶段保持事件角色不变，只改变命题极性；未知词、未知算子形式和无法唯一归纳的模型不会被猜测。该实验不覆盖一般否定范围、嵌套否定、时态、情态或开放域中文句法。

运行：

```bash
python -m adgi.semantic_operators examples/semantic_operator_seed.json --output artifacts/semantic_operator_report.json
python -m adgi.system_validation --project-root . --output artifacts/alpha45_validation_matrix.json
```

## 3.5 自主发现二元组合语义（alpha.46）

运行受控二元连接语义归纳：

```bash
python -m adgi.semantic_composition examples/semantic_composition_seed.json --output artifacts/semantic_composition_report.json
```

学习器从不透明连接标记及两个组成命题的真值对照样本中归纳完整的二元真值表，并在未见过的事件组合上验证迁移。示例中的 `za` 对应一个方向不对称的真值函数：左项为真、右项为假时结果为假；反向输入则为真。未知词、未知连接标记、未知组件真值不会被猜测。

**严格边界：**组成命题的真值由数据提供；实验只验证有限的真值函数归纳与组合迁移，不等于系统已理解自然语言条件句，不代表它能从现实中判断两个命题的真假，也不覆盖量词、模态、因果、时间或嵌套作用域。

### ADGI 1.0-alpha.46：二元组合语义归纳

本版本在 alpha.45 单一否定算子实验之后，增加二元组合语义的受控归纳实验。它从不透明连接标记及组成命题真值的对照数据中归纳完整真值表，并检验方向不对称、未见事件组合和未知输入处理。

专项运行：

```bash
python -m adgi.semantic_composition examples/semantic_composition_seed.json --output artifacts/semantic_composition_report.json
```

完整验收：

```bash
python -m adgi.system_validation --project-root . --output artifacts/alpha46_validation_matrix.json
python -m unittest discover -s tests -q
```

本版本仍是受控语义组合实验。它没有从原始自然语言自主归纳句法，也没有从现实观测中独立确定组成命题的真值；不可据此宣称已具备一般自然语言理解能力。


## 3.6 递归语义作用域与嵌套组合（alpha.47）

在 alpha.45/46 的受控算子归纳基础上，alpha.47 将已归纳的否定标记与二元连接标记组合为递归表达式解释器。解释器输出 AST，区分整体否定、局部否定及不同左右嵌套，并对未知原子、未知算子和括号错误返回 unknown。

```bash
python -m adgi.semantic_scope examples/semantic_scope_seed.json --output artifacts/semantic_scope_report.json
python -m adgi.system_validation --project-root . --output artifacts/alpha47_validation_matrix.json
```

边界：语法采用预先限定的完全括号化表达式；原子真值由外部样本提供。这证明的是受控递归组合解释，不是自由中文句法发现、量词/时态/模态理解或现实真值验证。


## 3.7 无括号语义结构自主发现（alpha.48）

alpha.48 不向结构发现器提供括号或标准语法树。系统先复用对照样本归纳的否定与二元连接标记，再为无括号表达生成保持词序的二叉解析森林，通过多组原子真值—复合结果观察筛选结构。证据唯一时报告 `unique_structure`；多个结构仍符合观察时报告 `ambiguous_structure`；未知词或格式错误报告 `unknown`。

```bash
python -m adgi.semantic_structure_discovery examples/semantic_structure_discovery_seed.json --output artifacts/semantic_structure_discovery_report.json
python -m adgi.system_validation --project-root . --output artifacts/alpha48_validation_matrix.json
python -m unittest discover -s tests -q
```

边界：这是对固定有限语法（原子、前缀否定、单一二元连接、保持词序的二叉组合）的解析森林搜索，不是无限制语法归纳。原子真值仍由外部观察提供，搜索最多八个项；示例用有限真值观察区分蕴含式组合的左右嵌套。


## 3.8 无监督序列语法归纳（alpha.49）

alpha.49 引入基于最小描述长度（MDL）思想的重复片段归纳器。输入仅为未标注 token 序列，不提供 gold span、句法树或语义标签。算法在训练集内寻找重复连续片段，采用贪心替换形成非终结符规则，并要求近似 MDL 描述成本实际下降；留出集只用于检查已学规则的覆盖与压缩迁移，不参与规则生成。

```bash
python -m adgi.grammar_induction examples/grammar_induction_seed.json --output artifacts/alpha49_grammar_induction.json
python -m adgi.system_validation --project-root . --output artifacts/alpha49_validation_matrix.json
python -m unittest discover -s tests -v
python -m compileall -q adgi tests
```

边界：这是基于重复子序列与单位符号成本近似的贪心语法归纳，不是全局最优 MDL 求解。重复片段只是分布规律，不自动等于句法成分或语义单位；当前未覆盖自由中文分词、长距离依存、跨句指代或现实语义 grounding。

## 3.9 语言与外部状态的弱 grounding（alpha.50）

alpha.50 新增 `adgi/grounded_learning.py`。输入为表达序列与独立环境观察的前后状态对，不提供人工词义、语义角色或句法树。学习器比较某 token 出现与未出现时各状态变化的发生率差异，形成带支持度、置信度和关联强度的 token—变化候选；在独立留出表达上进行组合预测。未知 token 不猜测。显式反馈可以加入训练集并重拟合，留出集保持不变。另提供候选模型分歧驱动的主动探针选择，按预测分歧信息量/观察成本排序。

```bash
python -m adgi.grounded_learning examples/grounded_event_learning_seed.json --output artifacts/grounded_event_learning_report.json
python -m adgi.system_validation --project-root . --output artifacts/alpha50_validation_matrix.json
python -m unittest discover -s tests -v
python -m compileall -q adgi tests
```

边界：这是弱 grounding 基线，统计关联不是因果或词义证明；状态转移由外部观察提供；当前采用空格 tokenization，不处理自然语言分词、词序、句法角色、否定、指代或 token 间交互。跨领域测试证明同一数据接口可用于不同状态字段，不证明开放领域语义迁移。

## 3.10 因子干预 grounding 与组合效应识别（alpha.51）

alpha.50 的弱 grounding 只比较 token 出现与状态变化之间的关联，不能排除混杂，也不能识别组合效应。alpha.51 新增 `adgi/causal_grounding.py`，将实验推进到显式声明随机分配的平衡 factorial design：每个实验 block 必须覆盖全部 token-presence 组合，学习器从 before/after 数值状态差中估计各 token 主效应及二阶交互项，并在完全独立的 holdout block 上评估预测误差。采用标准库实现的带主元高斯消元检查设计矩阵可识别性，不依赖外部数值库。

```bash
python -m adgi.causal_grounding examples/causal/factorial_grounding_seed.json --output artifacts/alpha51_interventional_grounding.json
python -m adgi.system_validation --project-root . --output artifacts/alpha51_validation_matrix.json
```

示例中的隐藏生成机制为两个 token 的主效应和一个非加性交互；系统只接收 token 组合、随机化声明及状态前后差，不接收效应系数或语义标签。该实验展示的是受控合成环境下的识别能力。随机化仅由数据声明，系统没有独立审计实验执行；因此结果状态为 `conditional_causal_candidate`，不是已验证的现实因果知识。自然语言中的词义、说话意图、语境、语用和行动者遵从行为仍未解决。

## 3.11 统一能力注册与架构可达性审计（alpha.53）

alpha.53 将“入口统一”推进到“能力注册统一”。`adgi/capability_registry.py` 对现有 33 项有界能力提供静态注册、任务类型、来源模块和 JSON 输入契约。runtime 直接分派这些任务，不执行用户代码、不使用动态 import。涵盖语义形成、关系语义、否定与组合语义、作用域、无括号结构发现、MDL 序列语法归纳、弱/干预 grounding、主动实验设计、关系归纳、模型修订、表征重建和有限自然语言建模。

新增九任务联合工作流：

```bash
python -m adgi workflow examples/workflows/alpha53_semantic_grounding_suite.json \
  --state artifacts/alpha53_cognitive_state.json \
  --output artifacts/alpha53_semantic_suite_report.json
```

新增静态架构审计：

```bash
python -m adgi audit --project-root . --output artifacts/alpha53_architecture_audit.json
python -m adgi capabilities
```

审计以包级入口、CLI 和 runtime 为根，利用 AST import graph 计算模块可达性；独立兼容 CLI 与低层库接口单独列出，不把它们误报为 runtime task。审计只说明静态导入可达，不证明所有函数均已作为 workflow task 暴露，也不分析语义重复或运行时数据流。

alpha.53 的目标不是继续增加孤立算法，而是把既有研究模块纳入可发现、可调用、可验收的统一任务目录，并让剩余未接入项可被自动审计。

## ADGI 1.0-alpha.55：中文约束理解与可编程算子

本版本新增两个可直接使用的子系统：

### 中文自然语言约束理解（有界语法）

```bash
python -m adgi understand-zh examples/chinese/two_equations_zh.json
```

输入示例：

```json
{
  "domains": {"x": [0,1,2,3,4,5,6], "y": [0,1,2,3,4,5,6]},
  "text": "求两个整数x和y，使得x加y等于五，并且x减y等于一"
}
```

支持显式有限域、中文变量名、中文数字（当前支持零至千位的常用写法）、加减乘除/取模/平方、等于/不等于/大于/小于/不小于/不大于、且/并且连接的独立约束，以及变量范围声明。系统把输入转换为结构化约束，再由有限域求解器穷举并回放验证。

**边界：** 这是可测试的中文数学与约束语言子集，不是开放域中文理解。调用者必须提供变量有限域；未识别的语句会拒绝，不会猜测。当前不处理开放域对话意图、复杂指代、常识隐含前提、因果/时序/模态语义。

### 用户可编程、可组合算子

```bash
python -m adgi operator validate examples/operators/custom_operators.json
python -m adgi operator run examples/operators/custom_operators.json 平方和 3 4
```

算子库使用 JSON 声明参数和表达式。支持数值/布尔表达式、条件、比较、逻辑组合、内建 `abs/min/max/round`，以及调用其他用户算子。支持中文算子名和参数名。静态检查会拒绝未声明变量、未注册函数、错误参数数量、递归循环、属性访问、导入、任意 Python 语句；运行时有调用深度、步数、指数、数值范围限制。表达式由受限 AST 解释器执行，不使用 `eval` 或 `exec`。

算子库示例：`examples/operators/custom_operators.json`。算子程序目前是独立的安全表达式计算环境；它尚未自动转化为所有 ADGI 规划器的状态转移算子，也未实现自然语言自由描述到算子程序的自动综合。


## 6. 中国居民个人综合所得年度个税测算（alpha.56）

alpha.56 不再只用抽象数学句子验证中文输入，而是选择一个明确业务域打通中文事实描述、字段提取、规则计算、方案比较和结果解释。当前切片仅处理**已确认属于居民个人的境内综合所得年度测算**。

支持工资薪金、劳务报酬、稿酬、特许权使用费四类综合所得收入额折算；年度 60000 元费用减除额；调用方明确提供的专项扣除、专项附加扣除、其他依法扣除、已核实可扣除的公益捐赠金额；减免税额和已预缴税额；年终奖单独计税/并入综合所得/两种方式比较；只有明确确认该笔奖金符合全年一次性奖金政策条件时，系统才会把单独计税纳入比较。未确认时只计算合并计税，不擅自假定资格。

示例：

```bash
python -m adgi tax-zh \
  "居民个人，本年度累计金额：工资收入十二万元，劳务报酬两万元，专项扣除一万八千元，专项附加扣除两万四千元，已确认符合全年一次性奖金条件，年终奖三万元，已预缴税额五千元。" \
  --year 2026 --bonus-mode compare
```

也可以指定 `--bonus-mode separate` 或 `--bonus-mode combined`。同一能力已注册到统一 runtime，可直接运行 `python -m adgi workflow examples/workflows/alpha56_chinese_tax.json`。结果默认写入 `artifacts/personal_income_tax_report.json`，其中列出收入额折算、扣除项、应纳税所得额、税率档位、两种年终奖税额、选择的方案及补退税测算。

业务样例位于 `examples/personal_income_tax/annual_comprehensive_income_22_cases.json`；执行 22 个固定黄金用例：

```bash
python -m unittest tests.test_personal_income_tax -v
```

**重要边界：** 这不是开放域中文理解，也不是正式个税申报软件。输入金额必须真实且完整；必须明确确认居民个人身份和金额为年度累计；扣除资格、限额、家庭分摊、公益捐赠金额须为已经按适用限额处理后的可扣除额；其他扣除资格、限额、家庭分摊、减免税资格和资料真实性由使用者核实，系统不会凭空推断。规则集目前仅配置 2019—2027 纳税年度；年终奖单独计税政策配置至 2027 年，之后年度必须重新核验政策并更新规则版本。公益捐赠输入必须是已按适用比例限额及法定例外处理后的可扣除金额。计算结果是基于指定规则版本的条件性测算。

规则来源包括国家税务总局《个人所得税综合所得汇算清缴管理办法》、财政部税务总局全年一次性奖金政策，以及国务院专项附加扣除标准通知；规则参数应随正式政策更新而版本化。

### 算子与动作的边界

alpha.56 明确保留两种不同语义：用户编程算子是无副作用纯函数 `f(inputs) -> value`；规划器动作是状态转移 `precondition(state) -> transition(state)`。纯函数可以用于计算和判定，但不应偷偷修改认知状态。规划器动作需要独立的前置条件、状态变更、后置条件和回放验证契约。当前版本不把两者硬接。


### alpha.62 发布验收记录

- 483 项单元测试全部通过。
- 32/32 项集成验收通过。
- `compileall` 通过。
- 架构审计：66 个模块、62 个 runtime 可达、4 个隔离的历史入口/基线、0 个未分类不可达模块、37 个 `main()`。
- `test_all.sh` 包含集成验收、完整单测和编译检查。

## ADGI 1.0-alpha.66：显式嵌套结构学习

alpha.66 将扁平 BIO 跨度学习与嵌套树学习分成两条明确路径。若要训练嵌套结构，数据必须为每个节点提供 `id`、`parent_id`、`start`、`end` 和 `label`；兄弟节点不能交叠，子节点必须严格包含于父节点。只有扁平跨度而没有父子边的数据会被拒绝。

项目附带的 `examples/language_grounding_zh/nested_structure_toy.json` 是小型手工受控测试夹具，不是生产中文树库。可通过 Python API 运行：

```python
import json
from pathlib import Path
from adgi import train_nested_structure_model, parse_nested_structure

source = json.loads(Path("examples/language_grounding_zh/nested_structure_toy.json").read_text(encoding="utf-8"))
model = train_nested_structure_model(source, epochs=4, max_span_length=6)
Path("artifacts/my_nested_model.json").write_text(json.dumps(model, ensure_ascii=False, indent=2), encoding="utf-8")
result = parse_nested_structure("小赵早晨吃饭", model)
print(json.dumps(result, ensure_ascii=False, indent=2))
```

统一 runtime 任务：`nested_language_structure_training`、`nested_language_structure_parsing`。

### alpha.66 复测

```bash
python -m unittest discover -s tests -v
python -m adgi validate --project-root . --output artifacts/alpha66_validation_matrix.json
python scripts/run_alpha66_capacity_sweep.py
python -m compileall -q adgi tests scripts
```

全量容量脚本会对每个训练规模启动独立 Python 进程，避免长时间训练时前序实验状态影响后续运行。当前容量曲线每档为一个确定性样本，没有方差估计；4,000 条 extended 特征实验若未完成，会在报告中显式标为 `not_run`。5,000 条语料是程序生成、非人工标注数据。

### 标注数据审计与无泄漏实验副本

alpha.66 增加 `audit_annotation_dataset(dataset)`，可审计 ID、文本重复、训练/留出精确文本泄漏、跨度/树结构、标签覆盖、句式覆盖、字符 OOV 和固定骨架 OOV 探针。原始 alpha.65 语料审计发现 15 条跨集合完全相同的文本，以及 56 个 split 内重复文本组。原始文件保留不改；用于 alpha.66 复测的派生文件为：

`examples/language_grounding_zh/alpha66_5000_leakfree_dataset.json`

派生后 3,943 条训练、980 条 holdout，跨集合精确文本泄漏为 0，split 内重复文本为 0；原 70 条固定 OOV 探针、26 个唯一骨架均保留。该数据仍是程序生成、非人工标注，所以审计结果的 `release_readiness` 仍为 `blocked`。这一步只解决数据切分完整性，不把合成语料变成真实语言基准。

完整阶段报告见 `ALPHA66_RELEASE_REPORT.md`，包括工程改动、数据审计发现、复测指标、未完成项与严格能力边界。

## Alpha.67: raw-token structural discovery (bounded research experiment)

Alpha.67 adds a Re-Pair-style repeated-digram grammar learner in
`adgi/structural_grammar.py`. Its training interface accepts only `id` and
`tokens`; annotation spans, labels, and trees are ignored. It induces reusable
binary chunks from repeated adjacent token pairs, then parses unseen
recombinations of those learned chunks into a laminar parent-child forest.

Run the controlled benchmark:

```bash
python -m adgi structure-discover train examples/structural_discovery/alpha67_compositional_benchmark.json --output artifacts/structural_grammar_model.json
python -m adgi structure-discover parse artifacts/structural_grammar_model.json '["pa","ne","so","tu","JOIN","ka","mi","zu","lo"]'
python -m adgi workflow examples/workflows/alpha67_structural_discovery.json --state artifacts/alpha67_structural_state.json --output artifacts/alpha67_structural_workflow_report.json
```

The included benchmark has 24 raw-token training sequences and 26 heldout
combinations. Six reusable four-token chunks are repeated in training under
unique left/right sentinels. The heldout set recombines these chunks into
pairings not present in training. On this deliberately regular synthetic
benchmark, the induced grammar obtains span-and-parent-edge F1 1.0 and exact
structure 1.0; a zero-rule baseline obtains F1 0.0. Twenty training-order
permutations preserve the result. These are controlled synthetic results, not
real Chinese language generalization. The method discovers repeated surface
chunks, not semantic categories or arbitrary grammar rules; input tokenization
is supplied. See `ALPHA67_RELEASE_REPORT.md` and
`artifacts/alpha67_structural_generalization_report.json` for scope and details.

Alpha.67 release verification: 531 unit tests passed, 36/36 integrated
validation cases passed, and compile checks passed. Static architecture audit:
69 modules, 65 runtime-reachable, four explicitly isolated historical or
baseline modules, zero unclassified unreachable modules, and 37 `main()`
definitions. The capability registry exposes 44 runtime task types.

## Alpha.68: unsupervised variable-slot abstraction

Alpha.68 adds bounded positional abstraction over raw token windows. It can discover repeated patterns with invariant anchors and changing slots, then match unseen combinations of slot values. Run:

```bash
python -m adgi structure-discover abstract examples/structural_discovery/alpha68_variable_slots.json --output artifacts/abstract_patterns_model.json
```

This controlled synthetic result tests positional slot recombination only. It does not infer semantic roles or demonstrate open-domain Chinese grammar understanding. See `ALPHA68_RELEASE_REPORT.md`.

Alpha.68 verification: 539 unit tests passed, 37/37 integrated validation cases passed, and compile checks passed. Static audit: 70 modules, 66 runtime-reachable, four explicitly isolated historical/legacy modules, zero unclassified unreachable non-entrypoint modules, and 37 `main()` definitions.

## Raw Chinese natural-language ingress (first-stage pipeline)

The `nl-zh` entry point accepts ordinary unsegmented Chinese text. It normalizes Unicode and whitespace, splits sentence boundaries while preserving offsets, runs the learned character-span model, preserves clause-local negation and explicitly evidenced coordinated-subject ellipsis, and emits semantic event graphs only when each clause has an admissible role frame. Questions and requests carry an illocutionary-force marker and are never marked as asserted facts. Unsupported or ambiguous input remains visible as an abstention; this path never mutates world state.

Train the bounded span model and run raw text without pre-tokenizing the utterance:

```bash
python -m adgi induce-zh train examples/language_grounding_zh/annotated_seed.json --output artifacts/induced_language_zh_model.json
python -m adgi nl-zh artifacts/induced_language_zh_model.json "小吴买了报纸，而且没有买杂志。"
```

Optional unsupervised word segmentation is a separate model and must be requested explicitly:

```bash
python -m adgi learn-zh train examples/chinese_raw/seed.json --output artifacts/chinese_lexicon_model.json
python -m adgi nl-zh artifacts/induced_language_zh_model.json "小吴买了报纸。" --lexicon-model artifacts/chinese_lexicon_model.json
```

This is a raw-text ingress, not open-domain comprehension. The underlying parser remains a character-level structured perceptron trained on finite annotated examples; confidence is an uncalibrated margin. Coreference beyond narrowly licensed coordinated-subject ellipsis, nested syntax, modality, quantifier scope, temporal reasoning, discourse relations, and broad pragmatic understanding remain unsolved. No semantic parse is treated as real-world truth, and no action is executed.



The unified runtime capability `chinese_sentence_to_world_state` uses the same raw-text semantic ingress as `world-zh`: it preserves speech-act and negation scope, then passes only asserted positive event frames to the learned action model. It records proposed effects without committing them to the supplied state.


### Human-corrected language-model revision

A parse correction is not silently learned as truth. Supply explicit character-span annotations in a feedback JSON object (`{"examples":[{"id":"fb-001","text":"…","spans":[{"start":0,"end":2,"label":"ACTOR"}]}]}`) and run:

```bash
python -m adgi revise-zh examples/language_grounding_zh/annotated_seed.json feedback.json
```

The revision trainer appends feedback only to the training split, rejects ID/text overlap with the original training or holdout, retrains a candidate, and compares it against the unchanged holdout (including fixed-OOV metrics where available). It writes a candidate model only when at least one metric strictly improves and none regress. It never replaces the active model automatically.


### Conservative cross-sentence Chinese coreference

Raw-language ingress now emits a discourse layer. Singular `他/她` in agent position can resolve only to a unique prior agent/recipient; singular `它` in patient position can resolve only to a unique prior patient. Ambiguous or absent antecedents remain unresolved, and questions/requests are excluded as antecedent sources. Resolved entity nodes retain their surface pronoun and source offsets. This is a bounded role-compatibility heuristic, not general coreference or entity typing.
