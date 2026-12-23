## ADGI 1.0-alpha.61 — 语言 grounding 到动作模型归纳

- 7 项专项单元测试：动作参数化、add/delete 效果交集、成功/blocked 对照前置条件、未见参数字符绑定、holdout 隔离、无状态变化成功样例拒绝。
- 2 条固定 holdout：1 条新参数成功案例、1 条缺少候选前置条件的受阻案例。
- OOV 参数字符率单独报告；holdout 不参与动作 schema 归纳。
- 预测不修改状态；前置条件标记为 observational candidate，未声称因果识别。
- 集成验收新增 `induced_parameterized_action_schema_learning`。
- 示例为人工构造的合成演示数据；状态谓词由数据提供。当前交集启发式不是 DreamCoder wake-sleep/MDL 搜索。
- 该验证只覆盖一个受控动作表面形式和有限状态事实，不证明开放域动作发现、同义表达聚类或完整规划。

# ADGI 1.0-alpha.56 Release Acceptance Matrix

Run from the project root:

```bash
python -m adgi.system_validation --project-root . --output artifacts/alpha57_validation_matrix.json
python -m unittest discover -s tests -v
python -m compileall -q adgi tests
```

The release matrix now covers twenty-six distinct acceptance areas across the integrated suite and release-specific extensions:

1. Numeric finite-state planning.
2. Boolean finite-state planning.
3. Nonlinear feature discovery.
4. Composite representation discovery.
5. Cross-context transfer diagnosis.
6. Competing-model discrimination.
7. Cognitive-state dependency invalidation.
8. Unified runtime orchestration across planning, representation discovery, model competition and transfer diagnosis.
9. Multi-round closed-loop discovery: candidate generation, fixed-holdout evaluation, active disagreement probe, explicit external feedback, reassessment and holdout immutability.

10. Finite-domain symbolic reasoning, including unique/ambiguous/unsatisfiable/resource-limited outcomes and solution replay.
11. Safe mathematical text-to-IR formulation with explicit domains, arithmetic constraints, solver execution, and rejection of unsupported syntax.
12. Opaque-token semantic grounding and compositional fact-set generalization with ambiguity preservation.
13. Relational role induction from paired utterance/event observations, including agent/action/patient order discovery, role reversal, unseen combinations and unknown-token rejection.
14. Contrastive negation-operator induction and polarity preservation.
15. Binary connective truth-table induction and directional asymmetry.
16. Recursive semantic scope and nested composition.
17. Unparenthesized semantic structure discovery with ambiguity preservation.
18. Unsupervised MDL sequence grammar induction with held-out coverage.
19. Language/world weak grounding with associational prediction and active probe selection.
20. Factorial interventional grounding: balanced randomized-assignment declaration, main effects, pairwise interaction, held-out experiment block and explicit causal-assumption reporting.

The matrix is a bounded acceptance suite. It is not a benchmark of general intelligence, proof of arbitrary algorithm invention, causal discovery, or evidence that synthetic examples describe the real world.


| Finite-domain reasoning | Unique / ambiguous / unsatisfiable / resource-limited cases; solution replay; unsafe expression rejection | tests/test_problem_engine.py |

| Safe text-to-problem formulation | Explicit variable domains, arithmetic equations/inequalities, safe AST parsing, unsupported syntax rejection, end-to-end solve | tests/test_text_formulation.py |


## 自主语义形成（alpha.43）

- 使用不透明 token 与变化的世界事实上下文学习候选词义，不提供 token 词典。
- 检查多上下文交集能否恢复稳定的 token—事实对应。
- 使用训练未出现的 token 组合进行精确事实集合留出测试。
- 检查未知 token 不会被猜测为已知意义。
- 检查多候选解释保留歧义，并能提出区分性观察需求。
- 该测试仅覆盖受控无词序语义单元，不代表开放自然语言理解。


## 关系角色与组合语义归纳（alpha.44）

- 使用不透明词项和配对的三元事件观察，联合归纳词项落地及词位到施事/动作/受事角色的映射。
- 在留出组合中检查角色组合泛化。
- 通过主客体词项交换，检查系统是否改变事件角色而非仅输出词袋。
- 对未知词拒绝猜测；对语法候选不唯一的训练集保留未知状态。
- 该测试依赖外部提供的结构化事件角色观察，仅覆盖受控三词及物事件，不代表开放域自然语言理解。


## 对照式语义算子归纳（alpha.46）

- 从同一事件的肯定/否定对照样本中归纳不透明标记。
- 验证否定只改变命题极性，不改变事件角色。
- 验证未见事件组合、未知词和未知算子形式。
- 验证矛盾标注不会被静默吸收。
- 边界：单一标记、单层作用域；不覆盖嵌套否定、时态、情态或开放域句法。

- `binary_connective_truth_table_induction`：不透明二元连接标记的完整布尔真值表归纳、方向不对称检验、未见组合迁移与未知项拒绝。


## 递归语义作用域与嵌套组合（alpha.47）
- 使用 alpha.45/46 独立归纳出的否定与二元连接标记；不把标记身份硬编码进递归解释器。
- 对完全括号化表达式构造递归 AST，区分 `nu (p za q)`、`(p za nu q)` 及左右不同嵌套。
- 留出集覆盖作用域差异、左右嵌套、未知原子、括号错误；原子真值由数据显式提供。
- 边界：括号语法是预先限定的工程归纳偏置，不代表自主发现自由中文句法、量词、时态、模态或现实真值。


## 无括号语义结构发现（alpha.48）
- 不提供括号或标准解析树，生成保持词序的二叉候选结构。
- 使用多组原子真值观察约束候选结构，并在不同原子组合上进行留出验证。
- 检查证据不足时是否保留多个候选结构，而不是强行选定。
- 检查未知词、格式错误、缺失真值和八项搜索上限。
- 边界：固定有限语法与外部真值，不等同自由自然语言句法发现。


## 无监督序列语法归纳（alpha.49）
- 不提供 gold spans、语法树或语义标签，从原始 token 序列归纳重复连续片段。
- 使用 MDL 单位成本近似评估规则引入收益，要求训练描述成本下降。
- 留出集不参与规则生成，仅评估已学规则的覆盖与压缩迁移。
- 检查无可压缩语料、未知 token 保留、输入边界和确定性。
- 边界：贪心近似 MDL；分布重复不证明句法成分或语义对应。

## alpha.50 增补验收

| 验收点 | 方法 | 通过条件 |
|---|---|---|
| 语言—状态弱 grounding | 未标注表达与 before/after 状态对 | 训练集形成有支持度的 token—变化候选 |
| 留出组合迁移 | 留出表达组合 | 预测与外部观察一致 |
| 未知词处理 | 引入训练中未出现 token | 不生成臆测效果 |
| 证据隔离 | 独立 holdout | holdout 不参与拟合 |
| 主动实验 | 两个竞争映射模型 | 选出预测分歧最高/成本最低的候选 |
| 反馈更新 | 追加显式观察 | 模型重拟合且 holdout ID 不变 |
| 跨状态域 | 电机状态数据 | 同一接口可完成预测 |
| 噪声容忍 | 加入反例样本 | 置信度下降，不宣称绝对确定 |

上述均为有限合成数据验收；不能推出自然语言开放域理解、因果识别或真实世界泛化。


## alpha.51 因子干预 grounding 验收

- 使用完整二因子设计（含全零控制组），不提供 token 语义标签或预置效应系数。
- 从状态 before/after 差估计两个 token 的主效应与非加性交互项。
- 使用完全独立的实验 block 验证跨 block 预测，holdout 不参与拟合。
- 对随机化协议缺失、单条试验未声明随机分配、不完整 factorial block、训练/留出 block 泄漏、未知 token、非数值结果、重复 ID 进行拒绝测试。
- 结果只标记为 `conditional_causal_candidate`：随机化协议由数据声明，学习器不审计随机化是否真实执行；因果解释依赖一致性、无干扰、无携带效应、测量可比及模型阶数充分等假设。


## alpha.52 统一入口专项验收

- 包级入口 `python -m adgi` 与 `workflow` 子命令可执行统一工作流。
- `adgi.__init__` 对外导出 `run_workflow`。
- `discovery.py` 经由 runtime 的 `exact_symbolic_discovery` 任务类型可达。
- 训练样本精确复算与预先隔离留出检验作为显式阶段输出。
- 历史 `python -m adgi.cli <problem.json>` 调用保持兼容。

21. Unified package entry point and core discovery integration: `python -m adgi`, runtime task dispatch, exact training replay, predeclared holdout evaluation, package exports, and legacy CLI compatibility.

## alpha.53 统一能力注册与架构整合验收

| 验收点 | 方法 | 通过条件 |
|---|---|---|
| 能力注册完整性 | 对比能力目录与 runtime handler 表 | 每个注册任务均可由 runtime 分派 |
| 语义子系统统一调用 | 单一 workflow 串行执行 9 个语义/grounding 任务 | 9/9 成功，认知状态记录 9 条条件性主张 |
| 入口可达性 | AST 静态导入图 | runtime 核心、能力注册表及已接入业务模块可达 |
| 剩余孤岛分类 | 区分 legacy CLI、底层库接口与未分类模块 | 未分类的非入口孤岛为 0 |
| CLI 目录 | `python -m adgi capabilities` | 输出任务类型、来源模块、输入契约与能力家族 |
| 架构审计 | `python -m adgi audit` | 生成可复查 JSON 报告及局限说明 |
| 兼容性 | 全量旧测试与旧入口回归 | 不破坏既有模块调用 |

22. Unified capability registry and architecture audit: 33 bounded runtime task types, a nine-task semantic/grounding workflow, static import reachability, explicit classification of remaining legacy entrypoints, and public package APIs.


## alpha.54 可恢复证据门控控制器验收

| 验收点 | 方法 | 通过条件 |
|---|---|---|
| 等待真实观察 | 启动 mission 并检查持久化状态 | 有提案时暂停等待；无区分假设时停止；绝不生成测量值 |
| 提案状态匹配 | 提交不同于当前提案的状态 | 拒绝，不改变认知数据 |
| 外部来源声明 | 缺少 source 或 observation ID | 拒绝 |
| 观察吸收与重分析 | 提交匹配观察 | 训练观察增加，重新分析并记录假设变化 |
| holdout 不可变 | 比较 ID 与 holdout 行指纹 | 新观察不得改变 holdout |
| 重复实验/观察防护 | 重复 ID、重复探针 | 拒绝重复观察；已测探针不再提出 |
| 状态持久化 | 进程重启后 status 查询 | 可恢复当前轮次、提案与状态 |
| 预算与停止 | 轮数耗尽或候选空间耗尽 | 明确停止，不无限循环 |

该控制器只自动决定有限候选集合中的下一步实验提案；实验执行、测量采集和来源真实性仍依赖外部主体。


## alpha.55 中文自然语言理解与算子编程验收

| 验收点 | 方法 | 通过条件 |
|---|---|---|
| 中文问题建模 | 中文变量、中文数字、算术表达式、比较关系和并列约束 | 生成结构化有限域约束，求解结果可回放验证 |
| 中文变量与范围 | 中文变量名、范围声明及用户给定域 | 变量映射正确，范围约束参与求解 |
| 未知/歧义拒绝 | 缺少域、未知变量、不支持的自由文本 | 明确拒绝，不猜测补全 |
| 用户算子定义 | JSON 声明参数与表达式 | 静态校验通过并可执行 |
| 算子组合 | 一个用户算子调用另一个用户算子 | 组合计算结果正确 |
| 中文算子标识符 | 中文函数名和参数名 | 可编译、可调用 |
| 安全边界 | 导入、属性访问、未声明变量、递归环、错误元数 | 静态拒绝；执行受步数/深度/数值限制 |

当前中文理解能力是数学/有限域约束语言的有界子集，不是开放域对话理解。用户算子是独立的安全表达式程序环境，尚未自动综合为规划器状态转移算子，也未实现自然语言自由描述到算子程序的自动生成。


## alpha.56 中国居民个人综合所得年度汇算业务域验收

- 新增 `adgi/personal_income_tax.py`：受限中文业务陈述编译器 + Decimal 精确金额计算 + 分段税率表 + 年终奖两种计税路径比较 + 减免税额与已预缴税额结算。
- 新增 22 个中文业务用例：零收入、年度费用扣除边界、七档税率、工资薪金、劳务报酬、稿酬、特许权使用费、四类综合所得合并、专项扣除、专项附加扣除、其他扣除、合规捐赠金额、年终奖单独/合并比较及资格确认、减免税额和预缴结算。
- 注册统一 runtime 任务 `chinese_personal_income_tax_annual_settlement`，新增完整 workflow 示例 `examples/workflows/alpha56_chinese_tax.json`，通过同一调度器执行并保留任务输出。
- 金额支持阿拉伯数字及常用中文整数金额表达；必须显式确认居民个人身份及输入金额为年度累计；已知字段缺少金额、重复字段、负数和未配置年度的年终奖单独计税均拒绝。
- 所有扣除金额均由输入方提供；公益捐赠金额必须是已按适用比例限额/法定例外处理后的可扣除额。系统不判定其他扣除资格、家庭分摊或凭证真实性；结果仅为条件性测算，不是申报结果。
- 年终奖单独计税仅按当前已配置政策覆盖至 2027 年，且必须明确确认奖金符合政策条件；整个计算规则集只接受 2019—2027 纳税年度，之后拒绝沿用，需更新规则版本并复核正式文件。
- 算子边界决议：现有用户算子继续定义为无副作用纯函数；规划器的状态动作仍由独立 transition/action contract 表达，暂不混接。

## ADGI 1.0-alpha.57 — 组合式语言认知核心

- 新增统一语言模型训练入口：将词汇 grounding、关系角色归纳、否定算子归纳和二元连接词归纳装配为一个版本化模型。
- 新增统一语义图输出，保留实体、谓词、命题极性及 agent/action/patient 角色关系。
- 20 个预声明留出用例全部通过；未知词保持 unknown，不进行猜测补全。
- 统一 CLI 与 runtime 接入验收通过。
- 边界：受控空格分词语料，不代表开放域中文理解或大模型能力。


## ADGI 1.0-alpha.58 — 无监督中文词汇结构学习

- 原始语料：12 条未分词中文句子，不含 gold segmentation 或外部词典。
- 专项测试：8 项，覆盖无监督训练标记、原文无损分段、未知字符回退、特征邻近边界、未知词拒绝、输入规模边界、CLI 和统一 runtime。
- 方法：n-gram 频率 + 最小切分 PMI + 左右边界熵 + 动态规划；所有候选分数可检查。
- 边界：统计候选不等于词义；邻近度不是语义相似；没有句法、指代或开放域理解。

## ADGI 1.0-alpha.59 — MDL 词汇学习修复与世界状态桥接

- 词汇分段从无词典成本的加性分数改为两部分 MDL 近似，具体计入词表描述长度与语料编码长度。
- 真实内部左右上下文熵门槛、句边界处理、重叠碎片覆盖过滤均有专项断言。
- 三条中文回归句锁定预期 token 序列；未知域句子整体保留；n-best 路径去重并按 MDL 成本排序。
- 中文事件句到世界状态差分：买入增加所有权，卖出/丢失移除所有权，否定事件不改变状态，未知句式安全拒绝。
- 运行时增加 `chinese_sentence_to_world_state`，命令行增加 `world-zh`。
- 当前分词仅是小语料上的无监督 MDL 研究原型；世界状态桥接依赖显式声明的有限事件框架，不代表开放域中文理解。


## ADGI 1.0-alpha.60 — 数据驱动中文结构归纳

| 验收点 | 方法 | 本轮结果与边界 |
|---|---|---|
| 结构来源 | 字符级 BIO 监督学习 | 不使用预训练解析器、依存树库或手写动词白名单；10 条训练标注 |
| 状语干扰 | 固定 holdout 中的时间/地点状语 | 目标案例正确分离 actor 与 adjunct；小样本条件性结果 |
| 并列否定 | 学习 CONJ/NEG 跨度后进行局部子句作用域分析 | 3/4 holdout 案例通过，1 条连接词/角色混淆；不得宣称普遍解决 |
| OOV 泛化 | 按训练字符集计算 OOV span 指标 | OOV span F1 单独报告；仅 12 个 OOV gold spans，统计不稳定 |
| 标注效率 | 固定 holdout 上分批增加训练标注 | 曲线非单调；少于 1,000 条，不虚构每千条收益 |
| 未知结构 | 把字句与动补句负向门 | 无动作证据时安全拒绝，不输出结构化角色，不更新状态；不是成功解析 |
| 世界状态 | 独立状态观察尚未接入本学习器 | 不从语言猜测现实效果，不自动生成 add/delete 更新 |

---


## ADGI 1.0-alpha.62 — 句式迁移与证据门槛

| 验收点 | 方法 | 本轮结果与边界 |
|---|---|---|
| 句式维度 | 六类结构，每类 3 train / 2 holdout | 状语 F1 0.750；把字 1.000；被字 1.000；动补 0.571；双宾 1.000；连动 1.000；每类仅 2 个 holdout，不能外推 |
| 置信/拒答 | top-2 合法 BIO 路径归一化 margin | 低 margin 返回 ambiguous；margin 未做概率校准，probability 明确为 null |
| 动作同一性 | 独立归纳 add/delete 参数化效果签名聚类 | 可形成观察性等价簇；不是同义词或因果等价证明 |
| 前置条件 | 至少 5 个去重 blocked 对照 | 现有买入样例仅 2 个独立对照，has_funds 标记 insufficient_contrast，不参与适用性判断 |
| 默认世界状态入口 | CLI/runtime 使用 induced language/action model | 旧正则框架不再是默认入口；无模型或低证据时 unknown，状态不变 |
| 安全负向门 | 把字句、未见动作、证据不足前置条件 | 允许拒答，不把未知解释升级为状态更新 |


## ADGI 1.0-alpha.63 — 数据规模学习曲线协议

| 验收点 | 方法 | 本轮结果与边界 |
|---|---|---|
| 抽样偏差 | 按六类句式分层、固定随机种子重复抽样 | 每个子集均覆盖六类句式；可复现 |
| 数据泄漏 | 所有规模共享固定 holdout，逐次检查 ID 不相交 | 通过 |
| 学习曲线稳定性 | 每个样本量重复训练，报告均值和标准差 | 仅 18 条训练数据，属于协议验证 |
| OOV 与句式维度 | 单独报告 OOV F1 和各 construction F1 | 可用；样本极少，不具备稳定统计解释 |
| 每千条标注收益 | 数据不足 1,000 时不计算、不外推 | 返回 null |
| 实验变量控制 | 固定当前感知机与 BIO 表示 | 本版只研究数据量，不对模型容量/表示天花板下结论 |


## ADGI 1.0-alpha.64 — 固定结构 OOV 协议

| 验收点 | 方法 | 本轮结果与边界 |
|---|---|---|
| 骨架身份 | 数据行显式 `skeleton_id` | 由人工定义/裁决；系统不自动猜骨架 |
| 固定结构探针 | 数据集顶层 `fixed_oov_ids` | 固定 holdout ID，跨学习曲线档位不变 |
| 骨架泄漏 | 探针骨架与完整训练池比较 | 重叠即拒绝运行 |
| 结构 OOV 指标 | 固定探针上的 span F1 | 缺少显式骨架标注时返回 null |
| 移动靶隔离 | 另报当前子集临时 OOV 指标 | `observed_skeleton_oov_span_f1` 不作为固定曲线 |
| 当前真实语料结果 | alpha.63 18/12 小基准 | 未提供骨架标注，故本轮不报告结构 OOV 分数 |

## ADGI 1.0-alpha.66 additions

| Acceptance area | Method | Required result |
|---|---|---|
| Structured-perceptron update correctness | Construct a two-position gold/predicted sequence whose previous labels differ | Gold and predicted emission/transition updates use their own histories |
| N-best decoder parity | Compare top-1 path from optimized top-k decoder with single-best Viterbi | Exact path equality |
| Explicit nested tree validation | Parent containment, sibling overlap, duplicate IDs, missing parents, equal-span child | Valid laminar trees accepted; invalid/crossing structures rejected |
| Nested structure learning | Four hand-authored training trees and two fixed holdout trees | Parent-child output structurally valid; toy fixture exact tree and node F1 reported, not generalized |
| Flat-to-nested false promotion | Train with root-level flat spans only | Rejected for lack of parent-child supervision |
| Runtime integration | Invoke nested structure training through capability registry/workflow | Task registered and runtime completes |
| Structural support abstention | Introduce unseen structural characters/NEG/CONJ while preserving entity-slot OOV | Unsupported structure returns Unknown; no world-state mutation |
| 5k corpus capacity diagnostic | Fixed holdout, stratified sample sizes, fixed OOV IDs, 12/30 feature comparison | Every run records IDs, seed, profile, metrics, and limitations; incomplete runs marked not_run |

Release matrix: 34 integrated acceptance cases. The matrix remains a bounded engineering acceptance suite, not a general-intelligence benchmark.

| Annotation asset integrity audit | Audit original alpha.65 corpus and deduplicated alpha.66 derivative | Detect 15 cross-split exact-text leaks and within-split duplicates in source; derived split has 0 exact-text leaks/duplicates, preserves 70 fixed OOV IDs / 26 skeletons, and remains blocked because provenance is synthetic |

## Alpha.67 structural compositional generalization

- 24 raw-token training sequences; six repeated opaque-token chunks.
- 26 heldout recombinations with heldout-only hierarchical gold (parent-child edges included in exact comparison).
- Training interface ignores gold spans and parse trees.
- 18 induced binary rules; span/edge F1 1.0; exact structure 1.0 on this controlled fixture.
- No-rule baseline F1 0.0.
- 20 training-order permutations: identical metrics and rule count.
- These results establish only repeated-chunk discovery and bounded recombination on a synthetic fixture; they do not establish Chinese syntax understanding or open-domain generalization.

Alpha.67 release-level verification: **531 unit tests passed; 36/36 integrated validation cases passed; compileall passed.** Architecture audit: 69 modules / 65 reachable / 4 explicitly isolated / 0 unclassified unreachable / 37 `main()` definitions; 44 registered runtime capabilities.
