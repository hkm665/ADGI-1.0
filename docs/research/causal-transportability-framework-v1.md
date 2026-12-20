# ADGI 因果知识跨环境迁移：理论、识别与系统架构研究规格 v1.0

- 状态：研究规格草案（Research Specification），不是实现完成声明。
- 本文目的：先锁定迁移对象、可识别条件、证据等级、系统边界和统一基准，再决定代码实施。
- 冻结原则：本阶段不新增模型训练、不扩张测试矩阵、不以 CI 绿灯替代理论验证；PR269 是第一阶段原型，PR270 是过早建立的第二阶段草案，二者均不得视为最终方案或生产能力。

## 0. 核心结论

ADGI 要实现的不是“把源环境学到的知识直接复制到目标环境”，而是一个**因果迁移编译与审计系统**：

1. 明确用户想迁移的目标量（estimand）；
2. 明确源环境、目标环境、干预版本、变量定义和数据可用性；
3. 用因果图/selection diagram表达环境之间哪些机制相同、哪些可能变化；
4. 先判定目标量是否可识别，再生成 transport formula；
5. 依据公式融合多源实验与目标环境信息；
6. 估计结果并量化抽样、结构、测量、支持域和假设不确定性；
7. 通过迁移闸门决定完整迁移、条件迁移、局部迁移、部分识别或拒绝迁移；
8. 将结论连同假设、来源、适用范围和失效条件写入可治理的因果记忆。

**先识别，后估计；先定义目标量，后选择算法；先检查支持域与假设，后谈迁移成功。**

## 1. 术语与迁移对象

### 1.1 基本对象

- 环境/域 (e)：一个具有明确数据生成过程、总体范围、时间窗、干预制度和测量体系的场景。
- SCM：环境 (e) 下的结构因果模型，记作 (M_e=(U,V,F_e,P_e))。跨环境变化可发生在外生变量分布 (P_e(U))、结构方程 (F_e)、变量测量映射或干预制度。
- Selection diagram：在因果图中用选择节点 (S) 标明哪些变量分布或生成机制可能随环境改变。(S) 是环境差异的标记，不是普通业务变量。
- Source environment：具有可用实验/观察证据的来源环境。
- Target environment：最终要作出因果或决策判断的目标环境。
- Transport formula：由因果图与可识别性推导出的目标因果量表达式，明确每个分布项来自哪个环境、哪种数据。
- Support/positivity：目标环境需要的协变量或处理组合，在来源数据中具有足够支持；完全无支持的区域不能仅靠模型外推变成已识别区域。

### 1.2 不可混称的迁移对象

每次请求必须选择一个或多个明确目标，不得统称为“知识迁移”：

| 对象 | 目标量示例 | 不能推出的结论 |
|---|---|---|
| 因果效应迁移 | Target ATE/PATE、Target CATE、潜在结果均值 | 不能自动推出预测模型可用 |
| 机制迁移 | 结构方程、因果父节点、机制参数是否稳定 | 参数相近不等于整个系统可迁移 |
| 预测迁移 | 目标分布下风险、校准、预测误差 | 预测稳定不等于因果效应可识别 |
| 决策迁移 | 目标效用和约束下的策略价值/最优策略 | 源环境最优策略不自动适用于目标 |
| 语义/概念迁移 | 同一实体、事件、动作或概念在不同表达环境中的对应关系 | embedding 域不变不等于语义因果关系不变 |

### 1.3 Estimand Contract（必须先冻结）

每个迁移任务都必须声明：

- target population / target environment；
- intervention 与 comparator，包含版本、强度、执行方式和时间；
- outcome 定义、测量单位、时间窗及缺失/删失处理；
- estimand：ATE/PATE、CATE、潜在结果均值、机制参数、预测风险或策略价值；
- effect scale：风险差、风险比、均值差、比值比、hazard ratio 等；
- 是否为边际量或条件量；
- 目标人群协变量分布的来源；
- 目标数据等级及来源；
- 允许的外推范围和业务损失边界。

同一干预在不同环境中的执行版本不同，首先是 consistency/treatment-version 问题，不能先假设它们是同一个 treatment。

## 2. 环境变化分类

环境变化必须逐类登记，允许同时发生多种变化：

1. **人群/协变量分布变化**：(P_t(X)
e P_s(X))，机制可能稳定；若 (X) 包含所有相关效应修饰变量且有支持，可标准化。
2. **处理分配机制变化**：(P(Amid X,e)) 改变；不等于 (P(Ymid do(A),X,e)) 改变。随机试验与目标观察策略必须分开建模。
3. **结果机制变化**：(P(Ymid do(A),X,e)) 或结果结构方程变化；一般不能仅靠人群重加权解决。
4. **效应修饰结构变化**：治疗效应随 (X) 改变，且目标与来源的修饰变量分布不同；必须明确目标效应尺度和可调整变量。
5. **混杂结构变化**：新增/消失混杂路径、未测混杂或处理选择机制变化；需重新判断内部有效性与可识别性。
6. **中介机制变化**：中介 (M) 或 (A\to M\to Y) 路径变化；总效应、直接效应、间接效应需分别定义，不能把中介当普通基线协变量调整。
7. **测量/语义变化**：变量定义、量表、传感器、标签政策、编码体系或语言语义发生变化；先做测量不变性与实体对齐。
8. **支持域断裂**：目标出现来源完全未覆盖的 (X) 或处理组合；相应区域不具备非参数识别基础。
9. **干预版本变化**：同名 treatment 的剂量、执行、依从性或配套策略不同；需定义 treatment version。
10. **干扰/网络变化**：个体之间存在影响，且网络结构、暴露映射或干扰范围跨环境变化。
11. **时间漂移**：机制随时间变化；需区分可预测的时间趋势、突变和持续漂移。
12. **缺失、删失和选择变化**：观测机制随环境改变；需要相应的缺失/删失识别假设。

特别注意：selection diagram 中的 (S\to Y) 等箭头表示某个生成机制可能跨环境变化；它不是简单的“两个环境的均值不一样”。图结构必须结合目标 estimand 和效应尺度解释。

## 3. 两条理论推理通道

### 3.1 因果结构已知或部分已知：图识别通道

输入：
- source/target 的因果 DAG 或 SCM；
- 每个环境对应的 selection diagram；
- 目标 query，例如 (P_t(Y\mid do(A=a))) 或 (ATE_t)；
- 每个环境实际可获得的观察/干预分布。

流程：
1. 校验图结构、变量语义和干预版本；
2. 显式标记环境选择节点；
3. 调用 do-calculus / transportability identification algorithm；
4. 判断目标 query 是否可由现有分布与图假设唯一计算；
5. 若可识别，输出 transport formula 及逐项数据来源；
6. 若不可识别，输出阻断识别的图结构、缺失分布或额外假设，不允许改用黑箱预测冒充因果识别。

已知图通道的输出应包含可审计的推导步骤或 proof certificate，而不只是一个数值。

### 3.2 因果结构未知：不变性与结构学习通道

输入多个环境的观察/干预数据，使用 invariant prediction、机制变化检测、因果发现、负对照和敏感性分析产生候选结构。

必须遵守：
- 不变性检验未拒绝，不等于证明机制不变；
- 低统计功效、环境干预不足、观测等价图和遗漏变量都可能造成假不变；
- 只允许把结果标为候选结构、部分识别或证据不足；
- 若没有足够环境变化激发可区分机制，必须保留多个候选图；
- 只有通过图识别、支持域和假设审查，才能进入正式迁移估计。

Invariant prediction 可在其特定假设下提供识别集合和置信区间，但不应被实现为“看见跨环境准确率相近就自动认证因果关系”。

## 4. 目标环境数据等级与能力边界

| 等级 | 目标端可用信息 | 允许的主要操作 | 不能自动支持 |
|---|---|---|---|
| T0 | 无目标数据 | 在明确图假设下做符号识别；列出理论所需数据 | 目标分布、经验支持域、目标校准 |
| T1 | 目标无标签协变量 X | 估计目标 X 分布、可观测支持域；在已识别的条件效应可迁移时标准化 | 检查目标结果机制、隐藏效应修饰、直接估计目标效应 |
| T2 | 目标有结果标签 Y，但缺少可靠的处理 A 信息或缺乏处理变异 | 目标预测校准、结果测量/分布漂移检查；在特定设计下估计部分结果机制 | 仅凭 P(Y,X) 识别 ATE 或反事实效应 |
| T3 | 目标观察数据 (X,A,Y) | 在目标观察数据的混杂控制、positivity、consistency 等假设成立时识别目标效应；可与来源证据融合 | 未测混杂、无支持区域、测量/版本不一致不会因数据完整而自动消失 |
| T4 | 目标端随机化或明确的干预数据 | 对已测试干预直接估计目标效应，并与来源进行对照 | 小样本不确定性、未测试干预/子群、干扰和版本差异 |

统一规则：T0–T4 只表示目标端可用数据的信息类型；样本量、测量质量、代表性、缺失率和统计功效是独立的质量维度。有限标签不是单独等级。详细契约见 causal-transportability-target-data-and-sensitivity-v1.md。

## 5. 可识别条件与公式闸门

### 5.1 内部有效性条件

至少检查：
- consistency：干预定义明确且版本可比；
- exchangeability：随机分配或足够的混杂控制；
- treatment positivity：目标分析层内每个处理均有正概率；
- no interference，或明确建模干扰；
- outcome/covariate measurement validity；
- 缺失、删失、依从性处理符合对应识别假设。

### 5.2 跨环境运输条件

至少检查：
- **S-admissibility / conditional exchangeability over selection**：给定已测 (X) 后，目标与来源的潜在结果/相关因果机制满足所需不变性；
- **selection positivity**：目标中有正概率质量的效应修饰变量组合，在来源数据中有支持；
- (X) 确实包含影响目标效应且跨环境分布不同的必要变量；
- 目标与来源的变量定义、干预版本和结果测量可比；
- 目标人群与 estimand 明确；
- 所选效应尺度、边际/条件定义和模型假设一致。

### 5.3 简单标准化只是一个特例

在来源试验内部随机化、条件效应跨环境可交换、目标 (X) 分布可获得且满足选择 positivity 等条件下：

[
ATE_t = \mathbb{E}_{X\mid S=0}\left[
\mathbb{E}(Y\mid A=1,X,S=1)-
\mathbb{E}(Y\mid A=0,X,S=1)
\right].
]

等价地，先在来源估计 (CATE_s(x))，再对目标人群的 (P_t(X)) 标准化。

这条公式不能作为通用 transportability 公式。若选择图中存在其他机制变化，必须由图识别算法判断是否存在其他 transport formula。不得默认把源 ATE、多个源 ATE 的算术平均或神经网络预测当成目标 ATE。

### 5.4 支持域闸门

至少报告：
- 目标与来源协变量范围/密度重叠；
- 目标样本在来源中的支持比例；
- sampling score 分布；
- 权重最大值、分位数、变异系数和有效样本量（ESS）；
- 被截断权重及截断前后 estimand 变化；
- 无支持目标子群比例。

若存在结构性无支持：
- 不允许用极端权重或模型外推将其标记为“已识别”；
- 可限制目标人群到有支持子群并重新定义 estimand；
- 或输出部分识别/敏感性区间；
- 或拒绝迁移并说明需要哪类新数据。

### 5.5 效应尺度不能省略

风险差、风险比、比值比、hazard ratio 等尺度可能有不同的效应修饰集合；非可折叠尺度还可能要求额外条件。DAG 本身不编码边际/条件尺度与可折叠性。必须先冻结 estimand scale，再确定最小调整集；不能无条件把所有通向结果的变量全部纳入权重模型。

## 6. 多源环境融合：禁止盲目 pooling/平均

每个来源 (s_i) 都应有自己的：
- selection diagram；
- 可提供的观察/干预分布；
- 变量覆盖和测量版本；
- 数据质量与内部有效性；
- 对目标 query 的可识别贡献。

多源流程：
1. 为每个 source 单独判断可提供的因果信息；
2. 对每个 source-target 图运行可识别性分析；
3. 检查是否存在单一来源无法识别、但多个来源组合后可识别的 meta-transportability 情形；
4. 由算法生成融合公式，按公式拼接信息；
5. 对每个公式项追踪来源、样本、版本和假设；
6. 对冲突来源保留冲突，不以简单平均消除差异。

多源 meta-transportability 的关键不是“更多来源平均更稳”，而是不同来源可能提供互补的因果信息；某些来源单独不能迁移，联合信息却可能使目标效应可识别。融合规则必须由结构与公式决定。

## 7. 不确定性、敏感性与拒绝机制

不确定性必须拆成不同来源：
1. 抽样不确定性；
2. 模型/函数形式不确定性；
3. 因果图与 selection diagram 不确定性；
4. 环境选择/未测效应修饰假设不确定性；
5. 测量映射和语义对齐不确定性；
6. 支持域不足与权重不稳定；
7. 多源冲突和数据版本不一致。

必要输出：
- 置信区间/后验区间及其覆盖假设；
- 等价性检验的预注册 margin；
- 效应异质性与来源间差异；
- 目标支持域、ESS 和权重诊断；
- 未测效应修饰/未测混杂的敏感性分析；
- 部分识别区间；
- 目标数据成本与补充实验建议。

“未发现显著差异”不等于“效应等价”。只有置信区间完全落在预先定义的等价区间内，才可在该 margin 下支持等价；区间过宽时必须输出 insufficient evidence。

## 8. 迁移结果状态：采用四轴契约，不使用单一状态机

旧版把识别、估计、证据充分性与迁移结论混在一个互斥枚举中，已由配套OGM生命周期规格纠正。每个结果必须分别输出：

1. identification_status：POINT_IDENTIFIED / PARTIALLY_IDENTIFIED / UNIDENTIFIED / NOT_ASSESSED；
2. estimation_status：NOT_ESTIMATED / ESTIMATED / PARTIALLY_ESTIMATED / ESTIMATION_FAILED；
3. precision_status：ADEQUATE / INADEQUATE / NOT_ASSESSED；
4. transport_assessment：TRANSPORTABLE / CONDITIONALLY_TRANSPORTABLE / NON_TRANSPORTABLE / PARTIALLY_TRANSPORTABLE / INSUFFICIENT_EVIDENCE / CONFLICTED / NOT_ASSESSED；
5. operational_availability：ACTIVE / RESTRICTED / SUSPENDED / SUPERSEDED / ARCHIVED / FROZEN。

UNIDENTIFIED只属于identification_status，不得写成NON_TRANSPORTABLE；PARTIALLY_IDENTIFIED表示原estimand仅有识别集合，不等于某个子群已成功迁移。PARTIALLY_TRANSPORTABLE必须对应一个明确重定义的受限目标estimand，并保存derived_from_estimand_id、支持规则R(X)、目标覆盖质量q及未覆盖质量1-q。受限子群的ATE不得冒充原目标总体ATE。

NON_TRANSPORTABLE只允许用于目标效应已识别、且相对于预先冻结的等价界限有充分证据表明不满足迁移要求的情形。估计区间太宽、支持/测量证据不足时应为INSUFFICIENT_EVIDENCE。

具体字段、合法状态组合和OGM读取规则以同分支文档causal-transportability-evidence-lifecycle-ogm-governance-v1.md第6节为准。

## 9. ADGI 系统架构：Transportability Compiler

### 9.1 模块

1. **Estimand Parser**：把自然语言请求转成 Estimand Contract；无法确定目标人群、干预版本或效应尺度时提出澄清。
2. **Environment Registry**：登记环境、时间、总体、数据来源、抽样机制、测量体系和干预政策。
3. **Semantic/Measurement Ontology**：维护跨环境实体、概念、事件、变量和测量版本映射；不以 token 相同或 embedding 相近代替语义等价。
4. **Causal Structure Store**：保存 DAG、SCM、selection diagrams、图版本、边来源和结构不确定性。
5. **Identification Engine**：运行 ID/transportability/meta-transportability 识别程序；产出公式或不可识别证书。
6. **Formula Planner**：把公式映射到每个环境可用的观察/干预分布，验证数据是否齐备。
7. **Evidence Fusion Engine**：按公式组合来源信息；支持多源互补，禁止无依据平均。
8. **Estimator Portfolio**：根据 estimand、数据等级和识别公式选择标准化、inverse odds weighting、entropy balancing、outcome regression、doubly robust/AIPW、TMLE 或图公式估计器。
9. **Diagnostics & Sensitivity**：支持域、ESS、权重、模型拟合、负对照、敏感性和部分识别。
10. **Uncertainty Engine**：输出统计区间、等价性、结构不确定性和敏感性范围。
11. **Transfer Gate**：根据可识别性、假设、支持域、区间和风险策略给出状态；必要时 abstain。
12. **Causal Memory Governance**：把迁移结果作为有作用域的证据记录，而不是无条件覆盖全局知识。

### 9.2 LLM 与确定性引擎职责边界

- LLM：从自然语言中提出候选变量、干预、结果、环境差异、可能效应修饰因素和候选图；解释公式、生成数据需求清单。
- 符号/统计引擎：验证图、运行识别算法、计算 transport formula、检查数据条件、估计结果和区间。
- 证据治理层：校验来源、权限、版本、有效期和适用范围。

LLM 不得仅凭文本相似度、训练记忆或模型置信度认证因果图和可迁移性。模型提出的假设必须标记为候选，并由证据或人工批准。

### 9.3 输出证据包

每次迁移必须生成可复核的 `TransportabilityEvidence`，至少包含：
- query_id、estimand_contract；
- source_env_ids、target_env_id、target_data_level；
- graph/selection_diagram 版本和来源；
- identification_status、proof/derivation、transport_formula；
- formula_terms 与每项数据来源；
- support diagnostics、ESS、weights；
- estimator、软件/模型版本、参数；
- estimate、CI、equivalence margin、sensitivity results；
- transfer_status、reason_codes、abstention_reason；
- assumptions、known violations、counterexamples；
- data snapshot/version、created_at、valid_until、invalidation triggers。

## 10. 与 OGM/全局记忆的连接

因果知识不是一个无作用域的 FACT。建议建立 `CAUSAL_TRANSPORT_CLAIM` 记录，包含：
- claim/entity key；
- estimand 与 effect scale；
- source/target 环境和适用人群；
- selection diagram/SCM 版本；
- transport formula 与推导证书；
- 假设、支持域、数据等级；
- 估计值、区间、敏感性与状态；
- 数据版本、模型版本、时间戳、有效期；
- 反例、冲突、失效触发条件和审批记录。

治理原则：
- 全局唯一 memory entity 不等于所有 Agent 共用同一模型上下文；
- 存储可复用不意味着可跨租户、跨业务域或跨环境无条件读取；
- 每次读取重新做 ACL 和适用范围校验；
- 环境机制、变量定义、干预版本或数据版本变化时，局部降级/失效对应 claim，不覆盖其他环境的独立证据；
- 不可识别或证据不足的结论也要可记录，但必须显式标为限制/拒绝结果。

## 11. 统一基准设计

### 11.1 SCM 生成因子

每个任务有已知 ground truth，并系统控制：

- 稳定机制 + 仅协变量分布变化；
- 效应修饰变量分布变化；
- treatment assignment policy 变化；
- outcome mechanism / 结构方程变化；
- 新增/移除混杂因素；
- 中介机制变化；
- measurement mapping / label policy 变化；
- positivity/support 完全或部分断裂；
- intervention version / consistency 变化；
- missingness/censoring 变化；
- interference/network 变化；
- temporal drift 与突变；
- 多源互补、来源冲突、来源质量差异；
- 未测效应修饰与图结构不确定。

### 11.2 实验正交维度

- target data：T0–T4；
- graph knowledge：真图已知、部分边已知、候选图集合、完全未知；
- source count：单源、多个同质源、多个异质源、互补源；
- sample size：小/中/大，含环境级聚类；
- outcome：连续、二元、生存/删失、多变量；
- effect scale：加性、乘性、条件与边际量；
- semantic mapping：完全一致、可映射、歧义、错误映射；
- target support：充分、弱重叠、局部无支持、完全无支持。

### 11.3 Baselines

- source-only；
- naive pooled；
- standardization / g-computation；
- inverse probability / inverse odds of sampling weighting；
- entropy balancing；
- outcome-regression；
- doubly robust/AIPW/TMLE；
- ICP/invariant prediction；
- selection-diagram transport formula；
- meta-transportability；
- domain-invariant representation；
- causal matching；
- abstain / partial-identification baseline。

所有方法必须在相同 estimand、数据可用性和训练/目标分割下比较；不允许某方法使用目标结果标签而另一方法只能用无标签协变量却仍声称公平比较。

### 11.4 指标

- ATE/PATE bias、RMSE、绝对误差；
- CATE error、亚群覆盖率；
- CI coverage、平均区间宽度、等价性判定错误率；
- false transport acceptance（最重要的安全指标）；
- false rejection、abstention accuracy、selective risk；
- support overlap、ESS、weight concentration；
- formula identification accuracy / proof checker accuracy；
- 多源互补识别成功率；
- 对结构、测量、干预版本错误的检测率；
- 目标标签成本、需要补充的实验数、检测延迟；
- 记忆失效/撤销延迟与跨环境误用率。

### 11.5 必须设置的负对照

- 故意隐藏真实效应修饰变量；
- 加入未观测混杂或 (S\to Y) 机制变化；
- 目标支持域落在来源之外；
- 目标测量单位/编码发生未映射变化；
- treatment 名称相同但版本不同；
- 破坏随机分配声明；
- 环境标签置换；
- 目标结果机制变化但只给目标无标签 (X)；
- 多源中注入一个错误来源；
- 只改变 baseline，确认不误报非截距因果效应漂移。

### 11.6 验收原则

- 先冻结 SCM 生成器、estimand、目标数据等级、分割和门槛；
- 按 seed × SCM family × shift type × target-data level 报告；
- 报告最差任务、最差 seed、错误迁移案例，不只报平均；
- 预注册 false-transfer 风险上限和区间覆盖标准；
- 识别失败必须正确拒绝；支持域断裂不得被外推模型“修复”为通过；
- 不允许看完结果再改阈值、换 split 或重复抽样覆盖失败；
- 机制识别、统计估计、预测表现和决策收益分别验收，不互相代替。

## 12. 当前 PR 的准确定位

### PR269

当前仅是两 token factors、单 numeric outcome、平衡 factorial 的系数稳定性原型。它可以展示 source block spread、target block 事后系数变化、baseline delta 和 pooled prediction RMSE 的区分，但没有 selection diagram、通用 transport formula、目标协变量标准化、多源 meta-transportability 或有限样本区间。因此不能称为完整 transportability engine。

### PR270

PR270 是在 PR269 理论边界尚未完整审定前过早建立的 block-level Welch interval 扩展。它只覆盖独立 block 采样假设下的一个窄统计层，不解决图识别、目标人群权重、支持域、隐藏效应修饰、多源互补或语义对齐。按研究顺序冻结，不以其代码或排队 CI 作为研究完成证据。

## 13. 实施顺序建议

1. **阶段 A：理论与契约冻结**——estimand schema、环境/测量/干预版本规范、selection diagram 表达和状态机。
2. **阶段 B：识别内核**——已知图的 ID/transportability/meta-transportability，公式和不可识别证书。
3. **阶段 C：数据/估计层**——目标数据等级、标准化/加权/DR estimator、支持域和敏感性。
4. **阶段 D：未知图候选层**——invariance、机制变化检测、图不确定性，不越权认证。
5. **阶段 E：统一 SCM benchmark**——多源、各类 shift、负对照、错误迁移率和覆盖率。
6. **阶段 F：记忆治理集成**——证据包、作用域、ACL、失效/冲突处理。
7. **阶段 G：自然语言/语义接入**——LLM 负责候选解析，确定性内核负责识别与认证。

每阶段先做设计评审，再一次性安排实现与连线验收；不为单个小测试反复重跑全套 CI。

## 14. 核心参考文献

1. Pearl, J. & Bareinboim, E. (2014). *External validity: From do-calculus to transportability across populations*. Statistical Science 29(4), 579–595. https://doi.org/10.1214/14-STS486
2. Bareinboim, E. & Pearl, J. (2013). *A General Algorithm for Deciding Transportability of Experimental Results*. Journal of Causal Inference 1(1), 107–134. https://doi.org/10.1515/jci-2012-0004
3. Bareinboim, E. & Pearl, J. (2013). *Meta-Transportability of Causal Effects: A Formal Approach*. AISTATS / PMLR 31, 135–143. https://proceedings.mlr.press/v31/bareinboim13a.html
4. Peters, J., Bühlmann, P. & Meinshausen, N. (2016). *Causal inference by using invariant prediction: identification and confidence intervals*. JRSS B 78(5), 947–1012. https://doi.org/10.1111/rssb.12167
5. Dahabreh, I. J. et al. (2017). *Transportability of Trial Results Using Inverse Odds of Sampling Weights*. American Journal of Epidemiology 186(8), 1010–1014. https://doi.org/10.1093/aje/kwx164
6. Dahabreh, I. J. et al. (2021). *Study Designs for Extending Causal Inferences From a Randomized Trial to a Target Population*. American Journal of Epidemiology 190(8), 1632–1642. https://doi.org/10.1093/aje/kwaa270
7. Manke-Reimers, F. et al. (2025). *When, why and how are estimated effects transported between populations? A scoping review*. European Journal of Epidemiology 40, 255–273. https://doi.org/10.1007/s10654-025-01217-w
8. Mahajan, D., Tople, S. & Sharma, A. (2021). *Domain Generalization using Causal Matching*. ICML / PMLR 139, 7313–7324. https://proceedings.mlr.press/v139/mahajan21b.html

---
**冻结声明：** 本文是研究规格，不代表算法已经实现、实验已经通过或具备生产决策能力。所有未识别、未验证或依赖强假设的结论必须保留其限制与拒绝状态。


## Experimental evidence update — ADGI-CT-EXP-001

The first formal synthetic known-truth experiment is recorded in [ADGI-CT-EXP-001 results](causal-transportability-experiment-001-results-v1.md), with preregistered protocol at [EXPERIMENT_PROTOCOL.md](../../experiments/causal_transportability/EXPERIMENT_PROTOCOL.md) and aggregate machine-readable results at [ct_exp_001_summary.json](../../artifacts/causal_transportability/ct_exp_001_summary.json).

The observed-effect-modifier/T1 standardization case recovered the known target ATE (truth 0.3400; estimate mean 0.3439; bias +0.0039; RMSE 0.0467; nominal 95% coverage 94%). Reusing the source marginal ATE was biased (mean 0.1604; bias −0.1796). A hidden effect modifier produced severe non-transport (truth 0.4200; X-only estimate mean 0.1797; bias −0.2403; 0% interval coverage), while the declared sensitivity interval [0.18, 0.42] contained the truth. Exact structural positivity failure was rejected in 200/200 runs.

This validates only a narrow randomized binary-covariate standardization case and a few refusal/counterexample behaviors. It does not validate general selection-diagram identification, multi-source meta-transportability, unmeasured confounding, near-positivity, measurement alignment or empirical external validity. Implementation remains experimental and must not be declared frozen.


## Experimental evidence update — ADGI-CT-EXP-002

See [CT-EXP-002 formal estimator comparison](causal-transportability-experiment-002-results-v1.md), [frozen protocol](../../experiments/causal_transportability/EXPERIMENT_PROTOCOL_EXP002.md) and [aggregate results](../../artifacts/causal_transportability/ct_exp_002_summary.json). Under moderate covariate shift, standardization, inverse-odds weighting and doubly robust estimation all met the preregistered bias/RMSE/coverage criteria. Under severe shift, median source-weight ESS fell to 72.7 and the overlap gate abstained in 70% of runs; with smaller source n=1,000, median ESS was 26.4 and abstention was 100%. A measurement-error scenario retained high ESS (median 4,748) while all estimators showed bias and only 83–85% nominal interval coverage. Thus overlap adequacy and measurement validity are independent requirements. These results are specific to the tested continuous-modifier randomized SCM and do not establish general estimator dominance.


## Experimental evidence update — ADGI-CT-EXP-003

CT-EXP-003 compared raw inverse-odds weights with fixed caps 10/25/50 across moderate shift, severe shift and severe shift with a small source sample. Under severe shift, cap=10 reduced RMSE from 0.3066 to 0.0953 but introduced bias −0.0527. In the small-source case it raised median *capped* ESS to 104.7 while median *raw* ESS remained 26.4. The gate must therefore use raw, untruncated overlap evidence and may not be cleared by a mitigation that changes the weights. Capping is a versioned sensitivity policy with estimand-distortion disclosure, not a way to turn an unsupported transport into PASS. Exact local source bytes were verified against the fetched repository blob for this experiment. See [CT-EXP-003 results](causal-transportability-experiment-003-results-v1.md) and [protocol](../../experiments/causal_transportability/EXPERIMENT_PROTOCOL_EXP003.md).


## Experimental evidence update — ADGI-CT-EXP-004

CT-EXP-004 ran in GitHub Actions (Python 3.12.16 / NumPy 2.5.5), 100 replicates in each of nine cells, comparing naive polynomial regression, oracle-SIMEX and validation-calibrated SIMEX under classical additive Gaussian modifier measurement error. SIMEX reduced absolute bias in all tested cells, but validation-SIMEX reduced RMSE in only 2/6 cells with validation data; in four cells its added variance outweighed the bias reduction. Therefore measurement calibration and correction are separate from transport overlap, and correction methods must be selected using both bias and variance evidence. The run also exact-checkout reran CT-EXP-002 and reproduced its previous aggregate results, closing that experiment's source-copy mismatch. See [CT-EXP-004 report](causal-transportability-experiment-004-results-v1.md).


## Experimental evidence update — ADGI-CT-EXP-005

CT-EXP-005 tested five-fold cross-fitting and uncertainty intervals for an augmented inverse-odds weighted target ATE estimator under moderate and severe covariate shift. The cloud experiment used 100 outer replicates per scenario and 60 stratified bootstrap resamples per replicate. Density ratios were oracle-known to isolate outcome-nuisance and inference behavior.

Under moderate shift, normal influence-function and corrected bootstrap coverage were 94% for the cross-fit estimator. Under severe shift, normal IF coverage fell to 68% and 45% in the severe and small-source scenarios, while corrected bootstrap coverage was 95% and 97%; the price was very wide intervals (mean widths 6.26 and 14.89). Cross-fitting was not uniformly superior: RMSE increased versus in-sample nuisance fitting under severe shift. Raw ESS was below 100 in 98% and 100% of those runs, so the benchmark abstention gate dominates interval choice. The first bootstrap run was invalidated after discovering duplicate-source-unit leakage across folds; the corrected runner groups all bootstrap copies of an original unit into the same fold. See [CT-EXP-005 report](causal-transportability-experiment-005-results-v1.md). This remains synthetic evidence, not implementation readiness.


## Experimental evidence update — ADGI-CT-EXP-006 (execution pending)

CT-EXP-006 replaces the oracle density ratio used in CT-EXP-005 with a learned logistic domain classifier. The frozen design compares a correctly specified Beta log-density-ratio feature family `[1, log(X), log(1-X)]` with a deliberately misspecified linear feature family `[1, X]`, each in-sample and cross-fitted. A stratified full-pipeline bootstrap refits the domain classifier and outcome regressions; duplicate copies of a bootstrap sampling unit are constrained to the same ratio-estimation fold. The experiment is designed to quantify selection-model error propagation, weight tails and interval behavior. **No scientific result is claimed until the final exact-checkout GitHub Actions run succeeds.**

## Experimental evidence update — ADGI-CT-EXP-006 (final cloud run)

CT-EXP-006 replaced oracle density ratios with learned logistic domain classifiers and full-pipeline bootstrap refitting. The exact Beta log-ratio feature model and deliberately misspecified linear model were compared in-sample and cross-fitted across moderate, severe and severe-small-source shifts (60 outer replicates × 40 bootstrap resamples per cell). Under moderate shift, RMSE was 0.0556–0.0583 and median raw ESS 1,007–1,127. Under severe shift, median raw ESS was 35.0–50.7 and ESS<100 occurred in 98.3% of runs; bootstrap coverage was 88.3–91.7% with mean interval widths 2.26–2.76. Under severe shift with n_source=600, median raw ESS was 21.6–25.7 and all runs fell below the benchmark ESS threshold; mean interval widths were 6.06–6.86 and RMSE 1.52–1.77. Bootstrap coverage in this cell ranged 90.0–96.7%, but wide intervals and failed raw-overlap diagnostics do not establish usable transport. The corrected bootstrap refit preserves the point estimator's in-sample/cross-fit ratio procedure. See [CT-EXP-006 results](causal-transportability-experiment-006-results-v1.md), [protocol](../../experiments/causal_transportability/EXPERIMENT_PROTOCOL_EXP006.md) and aggregate artifact.



## Experimental evidence update — ADGI-CT-EXP-007: correlated multivariate shift

CT-EXP-007 evaluated four-dimensional Gaussian covariate shift with shared equicorrelation 0.55 and differing source/target means. Under this shared-covariance design, the linear logistic domain classifier [1,X1,...,X4] is correctly specified for the log density ratio; the quadratic classifier is a richer alternative, not the correct-model baseline. The cloud run used 50 outer replicates × 30 full-pipeline bootstrap resamples (seed 20261228). Under moderate shift, all four variants had RMSE 0.0478–0.0482 and median raw ESS about 1,830–1,862. Under severe shift, RMSE was 0.1303–0.1408 and median raw ESS 243–284. With n_source=700, RMSE ranged 0.2242–0.5733, median raw ESS 85–107, and the quadratic cross-fit variant had the widest intervals (1.9513) and highest RMSE (0.5733). Cross-fitting and quadratic feature expansion were not uniformly superior. ESS<100 is benchmark-only and remains independent of bootstrap coverage. This is synthetic evidence only; it does not establish production thresholds or real-world transportability. See [CT-EXP-007 results](causal-transportability-experiment-007-results-v1.md).


## Experimental evidence update — ADGI-CT-EXP-008: multivariate Gaussian covariance shift

CT-EXP-008 compared linear and quadratic logistic domain classifiers, in-sample and five-fold cross-fit, under four-dimensional zero-mean Gaussian covariance shift. GitHub Actions run [50581938923](https://github.com/hkm665/ADGI-1.0/actions/runs/50581938923) succeeded; the exact runner Git blob `9271c7f897ead91d505b262f068a9fcb6da40401` was verified before execution. The run used 50 outer replicates × 30 full-pipeline bootstrap resamples (seed 20261229).

A key interpretation limit: the arm-specific quadratic outcome regression was correctly specified for the synthetic DGP. Because the estimator is augmented/doubly robust, consistency can be retained through the correct outcome nuisance even when the linear domain-classifier ratio is misspecified, under regularity conditions. The observed comparison therefore measures finite-sample nuisance variance tradeoffs in a correct-outcome-model setting; it does not isolate the causal cost of ratio misspecification. The lower-dimensional linear classifier often had lower RMSE than the theoretically correct quadratic ratio model, while quadratic fitting reduced raw ESS and increased variance. Cross-fitting was not uniformly beneficial.

Moderate RMSE ranged 0.0383–0.0432; severe RMSE 0.0564–0.0704; severe small-source RMSE 0.1156–0.1272. Empirical bootstrap coverage ranged 84–96%, but 50 outer replicates and 30 bootstrap resamples provide only coarse descriptive resolution. The 250,000-draw target oracle is a Monte Carlo approximation. Raw ESS<100 occurred in 0–6% of small-source runs and 0% in the other cells; this is not a general overlap guarantee or production threshold. See [CT-EXP-008 results](causal-transportability-experiment-008-results-v1.md), [protocol](../../experiments/causal_transportability/EXPERIMENT_PROTOCOL_EXP008.md) and cloud artifact 17348106904.

Next, CT-EXP-009 must factorially vary ratio-model correctness and outcome-model correctness, and include a ratio-dependent weighting-only diagnostic. This is required to distinguish double-robust protection from density-ratio model performance.


### Post-run implementation audit clarification

The runner's `crossfit` flag is passed to `_weights()` only. The outcome regressions in `_outcomes()` are fitted once on the full source sample in every variant; they are not cross-fitted and their residuals are not out-of-fold. Therefore labels such as `linear_crossfit` and `quadratic_crossfit` mean **domain-classifier cross-fitting only**, not a fully cross-fitted augmented estimator. This does not invalidate the recorded execution or its descriptive metrics, but it narrows their interpretation further. The experiment provides no evidence about full nuisance cross-fitting or its orthogonality/inference benefits. Future protocols and result tables must name this factor explicitly and independently vary ratio-model fitting and outcome-model fitting. The report's primary results should be read with this clarification.


## Experimental evidence update — ADGI-CT-EXP-009: factorial double-robustness and cross-fitting

CT-EXP-009 completed successfully in GitHub Actions run [50583896339](https://github.com/hkm665/ADGI-1.0/actions/runs/50583896339), using the exact runner blob `afaa94ecac43b84769d383b504f9276c212ebfba` from execution commit `77075078ebd89ab2ddb8b0b0c25473961fb5b6d0`. Artifact 17348649352 (SHA-256 `ad95f71961530a8fd9eacb44934d0910bd697c05ac40125cbb249bd1e6f1941f`) contains provenance, summary and all 1,800 outer rows. Independent checks confirmed 3 scenarios × 20 cells × 30 replicates, all point estimates and intervals present, and no bootstrap failures.

The factorial benchmark visibly supports the expected double-robust pattern under its randomized-treatment synthetic DGP. With both AIPW nuisances misspecified, bias was about -0.032 moderate, -0.047 severe and -0.048 severe-small-source. Correcting either the outcome nuisance or the ratio nuisance brought bias much closer to zero. However, the correctly specified quadratic ratio could increase finite-sample variance: in severe-small-source its median ESS was about 340 versus 696 for the linear ratio, and IPW RMSE increased from about 0.087 to 0.152. Thus model correctness and finite-sample efficiency are distinct.

The severe covariance pair has infinite population density-ratio second moment (see the Gaussian overlap audit); finite empirical ESS and apparently favorable finite-run coverage do not establish finite-variance inference. Cross-fitting effects were mixed. With only 30 outer replicates and 30 bootstrap refits, coverage is coarse descriptive evidence, not calibration. The result report re-scores the raw estimates and intervals against the exact analytic target ATE (0.477 moderate; 0.503 severe) to remove the frozen 250k-draw oracle's small Monte Carlo error. See [CT-EXP-009 results](causal-transportability-experiment-009-results-v1.md) and [protocol](../../experiments/causal_transportability/EXPERIMENT_PROTOCOL_EXP009.md).

The protocol's original “target equicorrelation” label is corrected by a post-run erratum: target matrices use constant off-diagonal covariance, not equal pairwise correlations. The executed DGP is unchanged.


## Methodological extension — estimator-specific weighted residual moments and heavy-tail inference

AIPW double robustness is not a blanket finite-variance guarantee. For fitted ratio limit (w_0), the source residual contribution has conditional second moment governed by (w_0(X)^2{[sigma_1^2+r_1^2]/e+[sigma_0^2+r_0^2]/(1-e)}), where (r_a=mu_a-m_a). When the outcome contrast is correct, the population bias may be zero even for a misspecified ratio; the estimator's variance then depends on that fitted (w_0), not automatically on the true ratio (w^*). If the ratio nuisance is correctly specified and outcome noise is non-degenerate, the true ratio second moment enters. For EXP-009's unit-variance Gaussian noise and (e=.5), the correct-ratio residual variance factor is (4E_S[(w^*)^2]), which is infinite in severe shift.

A q-moment audit sharpens the Gaussian result: (E_S[w^q]) is finite iff (qSigma_T^{-1}-(q-1)Sigma_S^{-1}succ0). For the exact EXP-009 matrices, the upper q boundaries are approximately 5.71271 (moderate) and 1.87460 (severe). Thus severe has moments above one but below two; this supports neither a finite-variance CLT nor a claim of a particular stable-law limit. Cross-fitting cannot alter this population moment boundary.

The unrestricted target estimand must not be silently replaced by a trimmed one. A prespecified region (Omega) defines a new target distribution (P_T(cdotmid XinOmega)), retained mass and new ATE; it requires a new Claim revision and explicit excluded-mass accounting. Alternatives include outcome-model g-computation (less weight-tail exposure but no DR protection against outcome misspecification), justified tail-aware inference, partial-identification bounds, or additional target data. Each has distinct assumptions and inferential scope. See [AIPW heavy-tail moment and inference audit](causal-transportability-aipw-heavy-tail-moment-and-inference-v1.md).


## Estimand-preserving bounds for target restriction and normalized clipping

Target restriction can support a scientifically honest partial-identification result for the **original** target ATE. For prespecified \(\Omega\), retained target mass \(p=P_T(\Omega)\), and excluded-region effect bound \(\psi_{\Omega^c}\in[L,U]\), the original estimand is in \([p\psi_\Omega+(1-p)L,\;p\psi_\Omega+(1-p)U]\). Its width is \((1-p)(U-L)\). Reporting \(\psi_\Omega\) alone is reporting a different estimand, not recovering the unrestricted ATE.

Normalized clipping likewise defines a different target distribution. With \(r_c=\min(w,c)\), \(Z_c=E_S[r_c]\), and \(q_c=r_c/Z_c\), let \(\delta_c=E_S[(w-c)_+]=1-Z_c=E_T[(1-c/w)_+]\). Then \(TV(P_T,Q_c)\le\delta_c\); if \(\tau\in[L,U]\), the original-target bias of the clipped-distribution functional is bounded by \((U-L)\delta_c\). This does not make clipping unbiased and does not cover nuisance or sampling error. If effect range or discarded mass is not defensibly bounded, no finite original-target bias bound may be claimed. Full derivation and acceptance criteria: [AIPW heavy-tail moment and inference audit](causal-transportability-aipw-heavy-tail-moment-and-inference-v1.md).


## Finite-sample discarded-mass assurance

For fixed clipping threshold c, define \(\delta_c=1-E_S[\min(w,c)]\). If a nonnegative ratio estimate \(\widehat w\) is trained independently of n source evaluation observations, then \(\widehat\delta_c=1-n^{-1}\sum_i\min(\widehat w(X_i),c)\). Given a separately valid L1 ratio-error certificate \(E_S|\widehat w-w|\le\varepsilon_w\) with failure probability \(\alpha_{fit}\), Hoeffding plus a union bound yields a \(1-\alpha_{fit}-\alpha_{eval}\) interval with radius \(\varepsilon_w+c\sqrt{\log(2/\alpha_{eval})/(2n)}\), clipped to [0,1]. Without the L1 certificate, the bounded evaluation summand alone does not certify the true discarded mass.

For a fixed target region Omega, retained mass p is a binomial probability and requires an exact/prespecified confidence interval. Data-adaptive region selection must use an independent discovery/evaluation split or valid simultaneous/selective inference. Uncertainty in p, regional effect, excluded-region effect bounds and discarded mass must be propagated into the original-target partial-identification interval. ESS/max observed weight cannot replace ratio-error or population-moment evidence. Full contract and acceptance tests: [AIPW heavy-tail moment and inference audit](causal-transportability-aipw-heavy-tail-moment-and-inference-v1.md).


## Conditional L1 density-ratio certification and impossibility boundary

A finite-sample L1 ratio-error certificate is possible only under explicit restrictions. If on a declared domain \(m\le w=dP_T/dP_S\le M\), use balanced domain classification with Bayes posterior \(\eta=w/(1+w)\), restrict a finite prespecified classifier class of size K to \([a,b]=[m/(1+m),M/(1+M)]\), and fit by empirical logistic risk on independent source/target samples, then Hoeffding plus union bound controls excess risk by the class approximation error plus bounded-loss sampling terms. Pinsker's inequality for Bernoulli KL and the inverse-odds Lipschitz constant yield
\[
E_S|\widehat w-w|\le 2(1+M)^2\sqrt{\mathcal E_\alpha/2},
\]
where \(\mathcal E_\alpha\) is the high-probability excess-risk bound. This is conditional on a justified global/local ratio envelope and a valid approximation-error bound; training loss does not certify either assumption.

Without distribution/function-class restrictions, finite samples cannot provide a nontrivial distribution-free global L1 ratio bound: unseen low-probability regions may carry arbitrarily large likelihood ratio. Held-out log-loss, calibration plots, ESS and observed maximum weights are not substitutes. Severe Gaussian EXP-009 has unbounded global ratio, so only a prespecified compact-domain local certificate may be considered, with excluded mass retained separately. Compiler statuses distinguish conditional, local-only, model-dependent, unavailable and invalidated certificates. Full derivation: [AIPW heavy-tail moment and inference audit](causal-transportability-aipw-heavy-tail-moment-and-inference-v1.md).


### Multi-estimator agreement is diagnostic, not truth certification

For candidate ratio estimates \(\widehat w_1,\ldots,\widehat w_J\), pairwise agreement only bounds disagreement among the candidates; it does not bound their common error relative to the true \(w\). By triangle inequality, a certified anchor bound \(E_S|\widehat w_1-w|\leq b_1\), together with a separately valid discrepancy bound \(E_S|\widehat w_j-\widehat w_1|\leq d_{j1}\), implies \(E_S|\widehat w_j-w|\leq b_1+d_{j1}\). Without a truth-anchored certificate, agreement cannot establish accuracy.

If each of J estimators has a valid finite-sample certificate with failure probability \(\alpha_j\), simultaneous validity follows by a union bound at failure probability at most \(\sum_j\alpha_j\); independence is not required for this coverage statement. Taking the smallest certified upper bound is valid only on that simultaneous event and only when all certificates target the same measure, domain, snapshot and ratio definition. Multiple algorithms sharing data, representation, feature map, model assumptions, labels, or implementation can share common-mode error.

Estimator independence must therefore be represented as a typed vector (data provenance, sampling split, model/function class, assumptions, feature/measurement mapping, implementation/build, validation authority), not a binary flag. A two-sample test can detect some discrepancies under its alternatives and power; failure to reject is not proof of equality. Agreement of density-ratio estimates does not establish causal identification, outcome-model validity, support, or decision safety.

The conditional logistic certificate in the heavy-tail audit was corrected to include the factor 2 in the ERM oracle inequality. Its sampling term is \(2B[\sqrt{\log(4K/\alpha)/(2n_S)}+\sqrt{\log(4K/\alpha)/(2n_T)}]\).


## Direct MMD/RKHS functional transport bound (CT-EXP-015)

A density-ratio-free alternative is available when the shared conditional treatment-effect function \(\tau\) belongs to a declared RKHS with \(\|\tau\|_{H_k}\le B_\tau\) and the kernel is bounded by \(k(x,x)\le\kappa^2\). Under conditional-effect invariance \(\tau_T=\tau_S=\tau\):
\[
|\psi_T-\psi_S|\le B_\tau\operatorname{MMD}_k(P_T,P_S).
\]
A finite-sample Hilbert mean-embedding bound gives an upper confidence limit for MMD directly from independent source/target covariate samples, without fitting \(dP_T/dP_S\). Combining it with a valid source ATE interval yields a target ATE interval by union-bound coverage. If target conditional effects drift by \(\delta\), an explicit bound \(|E_T\delta|\le\Gamma\) must be added.

This avoids the EXP-009 severe Gaussian infinite ratio-second-moment path, but replaces it with substantive RKHS norm and effect-invariance assumptions. MMD does not certify support overlap, causal identification, or outcome measurement. See [Direct MMD transport bound](causal-transportability-direct-mmd-transport-bound-v1.md).


### EXP-010 validation protocol

A proposed preregistered experiment is recorded at `experiments/causal_transportability/EXPERIMENT_PROTOCOL_EXP010.md`. It reuses the audited EXP-009 Gaussian covariance matrices but defines a new bounded RBF-kernel-section treatment-effect DGP, with exact Gaussian ATE and population-MMD oracles. It includes a conservative source ATE interval, finite-sample MMD upper bound, a union-bound target interval, severe infinite-ratio-variance scenario, and adversarial arms for RKHS misspecification, norm uncertainty, effect drift, kernel-selection leakage, support separation and sampling-frame bias. This is a new experiment; EXP-009 remains frozen.


### CT-EXP-015 concentration-bound audit correction

The MMD finite-sample upper bound is now derived explicitly using McDiarmid on \(F=\|\widehat\mu-\mu\|\): \(E[F]\le\kappa/\sqrt n\), and replacing one observation changes \(F\) by at most \(2\kappa/n\). Thus \(P(F>\kappa/\sqrt n+t)\le\exp(-nt^2/(2\kappa^2))\). Splitting failure probability across source and target gives the corrected conservative MMD upper bound with both \(\kappa/\sqrt n\) and concentration terms. This replaces the earlier shorthand Hilbert-Hoeffding/Pinelis expression; the protocol and theory now use the same explicit proof.


## CT-EXP-010 implementation status

A first executable MMD/RKHS simulation runner now exists at `experiments/causal_transportability/run_mmd_exp010.py`, with deterministic tests in `tests/test_mmd_exp010.py` and an isolated workflow at `.github/workflows/causal-transportability-exp010.yml`. The first runner evaluates the primary conditional-effect-invariant DGP at two prespecified RBF bandwidths, computes analytic Gaussian ATE/MMD audit oracles, estimates empirical MMD from a prespecified 512-per-domain covariate subsample, applies the matching finite-sample McDiarmid correction, and combines it with a full-source randomized-trial ATE interval. It records per-replicate rows and interval coverage/width.

The runner does not claim that MMD certifies support overlap or causal invariance. The first run does not yet implement AIPW comparison or the full target-drift/support/kernel-selection adversarial simulation matrix; those remain follow-on work. An initial focused test job passed on an earlier runner revision. A subsequent code audit found and fixed a bandwidth-to-outcome-DGP binding error, and a regression test was added. Validation of the corrected current HEAD is pending in a fresh workflow run; the earlier simulation artifact is not accepted as a valid EXP-010 result. The 1,000-replicate cloud simulation must be audited before empirical conclusions.


## CT-EXP-010 cloud result

The corrected first EXP-010 runner completed on GitHub Actions run `50586584934` (focused tests and formal simulation SUCCESS). Artifact `17349029193` contains 6,000 raw rows (3 scenarios × 2 RBF bandwidths × 1,000 replicates). Its ZIP SHA-256 was independently recomputed as `4d8c062184bf0a1e9306dc7de13ae215ad0d455bb681e0a29dec41459a4c7d36`; provenance binds runner commit `114c3a6ea908e51dfd00dd86b4eb57a79979825e` and blob `4220337dbd00433877d6686764e10d485c36377f`.

Independent row audit verified all six cells have 1,000 unique replicates, all numeric values are finite, and every row's source radius, McDiarmid MMD upper bound and target interval endpoints reproduce from the recorded inputs. All target intervals covered the analytic synthetic truth in this finite run; source interval coverage ranged 99.6–99.9%. This is simulation evidence under the stipulated DGP, not a production guarantee.

Mean target interval widths were 0.405–0.424 for full-source scenarios and 0.627–0.630 for severe-small-source. Mean empirical MMD upper bounds 0.407–0.454 substantially exceeded population MMD oracles 0.037–0.086. Thus the current construction is conservative and valid under its assumptions but has weak practical precision at these sample sizes. The next research priority is a sharper, still-valid finite-sample MMD uncertainty bound and compute/sample-size trade-off. No unproved tighter formula may replace the current one.


## CT-EXP-016: MMD concentration tightening audit

A variance-adaptive Hilbert-space Bernstein candidate was derived using the RBF identity (E k(X,X')=\|E\phi(X)\|^2), a one-sided Hoeffding lower confidence bound for its order-2 U-statistic, and the independent Hilbert-space Bernstein inequality of Mirzaei et al. (AISTATS 2025, PMLR 258). A 30-replicate-per-cell exploratory pilot found no uniform improvement over the existing McDiarmid correction: it was materially worse for all (ell=1) cells, nearly unchanged for severe (ell=2), and only marginally smaller for moderate (ell=2). The candidate is documented but NOT adopted. The existing EXP-010 McDiarmid bound remains the operative valid bound. See `docs/research/causal-transportability-mmd-concentration-tightening-audit-v1.md`.


## CT-EXP-017: MMD sample-size and compute/precision scaling

The CT-EXP-016 empirical-Bernstein candidate remains unadopted. A separate deterministic scaling audit keeps the existing McDiarmid theorem unchanged and evaluates larger prespecified MMD subsamples. With normalized RBF kernel, alpha_M=0.025 and B_tau=0.20, equal per-domain n=512, 1,024, 2,048, 2,400, 4,096 and 10,000 produce additional target half-widths 0.070011, 0.049505, 0.035005, 0.032337, 0.024753 and 0.015842 respectively. Exact complete-kernel pairwise work scales quadratically (1x, 4x, 16x, 21.97x, 64x, 381.47x relative to 512). In the severe-small-source design, use the actual unequal sizes 700 and 2,400; increasing MMD samples does not reduce source ATE uncertainty. This is deterministic scaling analysis, not empirical coverage evidence. A separately preregistered scaling extension is recommended; the frozen 512-subsample EXP-010 primary result and McDiarmid formula are unchanged. See `causal-transportability-mmd-subsample-scaling-audit-v1.md`.


### CT-EXP-017 implementation vertical slice

The scaling extension now has an isolated utility module `experiments/causal_transportability/run_mmd_exp010_scaling.py`, deterministic tests in `tests/test_mmd_exp010_scaling.py`, and a separate focused workflow `.github/workflows/causal-transportability-exp010-scaling.yml`. It generates nested value-independent sample prefixes, calculates distinct source/target McDiarmid corrections for unequal sample sizes, reports the transport half-width contribution and exact complete-Gram pair-count proxy, and proposes bounded/deduplicated caps. This does not alter the primary EXP-010 runner or its artifact. The new focused workflow is pending; no scaling simulation or coverage claim exists yet.


CT-EXP-017 focused cloud validation completed: GitHub Actions run 50587260990 SUCCESS; Python 3.12.16 compilation passed and all five deterministic scaling tests passed. This is limited to utility correctness (nested deterministic sample prefixes, unequal-n correction, monotonic width/work behavior, reference constants and input validation). It is not a formal coverage experiment and does not change the EXP-010 primary artifact.


CT-EXP-017 implementation has advanced beyond formula-only scaling: the 7-test focused suite passed in Actions run 50587388827, including blockwise-versus-naive MMD equivalence and unequal sample availability. A separate benchmark runner measures 3 repeated timings at each nested cap through full available sample counts for equal 2400/2400 and severe-small 700/2400 designs, and emits timing/metric JSON as an artifact. Its Actions run 50587505198 is queued; no runtime numbers are yet validated. This is not a formal coverage experiment and does not alter EXP-010 primary data.


CT-EXP-017 cloud benchmark completed successfully in Actions run 50587505198 (both deterministic-test and runtime-benchmark jobs SUCCESS). The artifact was downloaded and its ZIP SHA-256 independently matched GitHub metadata. Median blockwise MMD times (3 repeats) on the hosted runner: equal 512/512 0.00939s, 1024/1024 0.02892s, 2048/2048 0.18133s, 2400/2400 0.20965s; severe-small 512/512 0.01018s, 700/1024 0.02744s, 700/2048 0.07557s, 700/2400 0.09881s. Added target half-width falls from 0.07001 to 0.03234 (equal full) and to 0.04611 (700/2400). The 2400/2400 timing is about 22.3x the 512/512 timing on this single runner. This is not a portable performance guarantee, coverage result, or peak-memory measurement. It indicates single-replicate feasibility but makes a 1,000-replicate full-sample run a separate compute-budget decision. Frozen EXP-010 primary result unchanged.


CT-EXP-017 formal scaling extension is now specified and implemented as a resumable 10-batch design: 1,000 replicate IDs per scenario/bandwidth, 100 per batch, four nested caps, 24,000 raw rows. Paired source/target replicate data are reused across caps; each batch writes JSONL, summary and SHA-256 provenance. An independent aggregator checks all batch identities/digests, key uniqueness, exact row count and 1,000 replicates per cell, then calculates coverage with Wilson Monte Carlo intervals. Formal execution requires an explicit workflow_dispatch input run_formal=true. The normal push workflow runs only deterministic tests, a five-replicate integration pilot and benchmark. This formal extension has not yet been executed; readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


The batch implementation has passed an end-to-end five-replicate pilot in Actions run 50587840840. The focused suite passed 10/10 tests; the pilot generated 120 unique rows across 24 groups, and an independent artifact audit verified row/summary SHA-256 provenance. This is a pipeline integrity check, not a coverage claim. Formal 1,000-replicate execution remains opt-in and unrun.


CT-EXP-017 aggregator now has a passing full synthetic fixture test and tamper-rejection test. Actions run 50588015792 completed SUCCESS with 12/12 tests, the five-replicate batch pilot and runtime benchmark all successful. The aggregator's synthetic test validates the complete 10-batch/24,000-row/24-cell/1,000-replicate-per-cell contract; the real pilot independently validates row/provenance digests and 120 unique rows. Formal simulation remains opt-in and unrun.

CT-EXP-017 follow-up audit identified and closed a row-semantic validation gap in the aggregator: every raw row must now match its scenario's frozen sample sizes and its exact `cap_index`-to-MMD-cap mapping; interval widths, interval ordering, finite numeric values, MMD bound ordering and stored coverage flags are cross-checked against raw endpoints and analytic truth. Digest-recomputed semantic tamper tests were added. The latest revision has not yet been observed in a successful Actions run, so only the earlier 12/12 suite applies to the prior commit. Formal 1,000-replicate scaling remains opt-in and unexecuted; overall readiness remains NOT READY FOR IMPLEMENTATION FREEZE.

CT-EXP-017 aggregator follow-up now also recomputes Gaussian source/target ATE and population MMD analytic oracles, checks source interval endpoints against estimate ± radius, recalculates the McDiarmid MMD upper bound from the actual cap sizes, and reconstructs target interval endpoints from the frozen RKHS norm bound. First cloud run 50595182623 compiled and ran 16 tests: 14 passed; two new tamper tests failed due to malformed JSONL newline serialization in their fixtures (the aggregator was not reached by those tests). Fixture serialization was corrected in commit `de6e4a1b50c6289681e579adc445719e885c620e`; rerun 50595242781 was queued. Do not treat the new checks as cloud-validated until rerun completion.

CT-EXP-017 row-semantic and analytic-oracle aggregator hardening has now passed GitHub Actions run `50595242781`: focused deterministic tests 16/16, runtime benchmark SUCCESS, five-replicate end-to-end pilot SUCCESS. The four digest-recomputed tamper tests passed. Pilot artifact `17352579380` has ZIP SHA-256 `da7e92c74b56afd786258424729ce534cec693218185a20f0ea6c521db8e0e86`. Formal scaling/aggregation jobs were SKIPPED as intended; no 1,000-replicate coverage evidence exists yet. NOT READY FOR IMPLEMENTATION FREEZE.

A pre-formal provenance audit identified that equality of `runner_sha256` across batches did not prove the batches used the runner code in the aggregation checkout. The batch writer now records `GITHUB_SHA`; the aggregator recomputes the runner file digest from its own checkout and checks every batch against it, plus checks `git_commit_sha` against the Actions checkout SHA. A forged-runner-digest regression test was added, and its fixture uses the actual Actions `GITHUB_SHA` when present. This provenance-binding change is awaiting a fresh Actions run and is not yet validated.

CT-EXP-017 batch runner/commit provenance binding is cloud-validated. Actions run `50595505677` SUCCESS: focused suite 17/17, runtime benchmark SUCCESS, five-replicate pilot SUCCESS; formal jobs SKIPPED by design. Pilot artifact `17353278473` ZIP SHA-256 `31d7a78fdfb55fcc8d40ded902ca6684b598197cc3cfbca6ba4c94cf0986f767`; independently inspected 120 rows/120 unique keys, 24 cells ×5 replicates, both internal file digests match provenance, and provenance commit matches the tested commit. This does not constitute 1,000-replicate coverage evidence. NOT READY FOR IMPLEMENTATION FREEZE.

A final source-interval audit found that endpoint arithmetic alone did not verify the declared concentration radius: radius and endpoints could be altered together. The batch rows now carry randomized treated/control arm counts; the aggregator checks those against the fixed allocation and independently recomputes the source ATE sub-Gaussian radius using the frozen alpha and effect bound. A digest-recomputed tamper test covers this. Actions run `50595856803` is pending. This closes the radius/formula validation gap but does not independently reconstruct the source point estimate from raw outcomes; the formal aggregate still relies on the batch runner's generated point estimate and its artifact provenance.

The aggregator additionally replays source data generation and the source ATE estimate for each unique `(scenario, bandwidth, replicate, seed)` using the frozen deterministic seed schedule. It verifies the recorded point estimate and interval endpoints, caching the replay across four MMD cap rows. A digest-recomputed point-estimate-plus-endpoint tamper test was added. This is replay against the SHA-bound frozen runner functions, not a separately coded DGP implementation; provenance and the source-radius analytic formula remain separately checked. Actions validation is pending.

The deterministic source replay change initially exposed fixture defects in CI: coverage booleans had been hard-coded, and the radius test was intercepted by a prior replay endpoint check. These were corrected. A further integrity gap was found: batch summary JSON was only hash-checked, not semantically reconciled with raw rows. Aggregation now validates summary identity/seed and recomputes each per-cell coverage, Wilson interval and width/MMD statistic from raw rows; a digest-recomputed summary tamper test was added. Latest combined CI run `50596238465` pending; formal simulation remains unrun.

The next CI cycle found validation-order interference: when raw rows and their digest were modified, summary reconciliation could reject first, hiding whether the intended row-level MMD/radius invariant rejected the tamper. Summary reconciliation is now executed after per-row semantic checks, so both raw-row invariants and summary integrity are independently exercised. Deterministic source replays and fixture source statistics are memoized to reduce repeated test runtime. Latest Actions run `50596491289` pending; formal simulation not run.

The latest focused run exposed one remaining fixture-only assumption: the complete synthetic fixture test required 100% target coverage in every cell, although its fixed illustrative empirical-MMD value does not mathematically guarantee that outcome. This was an invalid test expectation. It has been replaced by range and Wilson-interval consistency checks; all row-level and summary tamper rejection tests passed in that run. Follow-up CI is pending; formal simulation remains unexecuted.


CT-EXP-017 fixture correction and CI result: Actions run `50596620390` completed SUCCESS on `c43151755e03c08f9a97917248721f930477e616`; focused deterministic tests **20/20 passed**, runtime benchmark SUCCESS, and five-replicate pilot SUCCESS. The pilot produced 120 raw rows/24 cells and artifact `17354176076` (ZIP SHA-256 `9c81556a932622390e747b80223dd827611f43ec214a4f0729bfa7248e2f8506`). Formal jobs were SKIPPED by design. The fixture no longer assumes universal target coverage; it checks valid coverage bounds and Wilson interval consistency. This is a fixture correction, not a change to the experiment design or acceptance thresholds.

Workflow static audit confirms formal execution requires an explicit `workflow_dispatch` with `run_formal=true`; the input defaults to false, ten 100-replicate batches run with max-parallel 5, and the aggregate job depends on all batches. No formal 1,000-replicate evidence exists yet. NOT READY FOR IMPLEMENTATION FREEZE.


CT-EXP-017 formal reproducibility audit found a seed-protocol gap: previous aggregation enforced only cross-batch seed equality, not equality to the preregistered seed. A uniform alternative seed could therefore pass the existing equality check if all artifacts were regenerated. The runner now defines `FROZEN_SEED=20261220`; the aggregator rejects any provenance using another seed. A regression test for uniformly altered batch seeds was added. This is awaiting Actions validation (runs `50596966064` / `50596969782`); formal scaling remains unexecuted.


CT-EXP-017 reproducibility update: Actions run `50596972264` SUCCESS, with focused tests **21/21**, runtime benchmark and five-replicate pilot all successful. The pilot has 120 rows/24 cells (artifact `17353804254`). Uniform alternate-seed tampering is rejected. A further gap was closed in code: the aggregator now binds summary `batch_size`, replicate start/stop, total replicate count and both alpha levels to the frozen protocol; two digest-recomputed tamper tests were added. Latest Actions run `50597172075` is queued, so this metadata-binding patch is pending validation. Formal 1,000-replicate experiment remains unrun.


CT-EXP-017 CI correction: Runs #40 (50597172075) and #41 (50597175394) failed because the test fixture still generated legacy summaries and omitted the six newly frozen protocol metadata fields. The aggregator rejected the fixture as intended, which masked eight downstream tamper assertions. This is corrected by updating fixture metadata; validation has not yet succeeded on that correction. Additional hardening requires exactly ten summary files and a flat three-file artifact directory per batch, rejecting orphan summaries, nested directories and stray files. Two artifact-layout regression tests were added. Commits: a92dc818, f79716c6, 65dd1376. Runs #42/#43 cover intermediate commits; the latest test commit is pending CI. Formal 1,000-replicate run remains unexecuted.


CT-EXP-017 artifact layout gate validated: Actions #44 (50597386589) SUCCESS, focused suite **25/25**, runtime benchmark SUCCESS and five-replicate pilot SUCCESS. Formal scaling/aggregation jobs were skipped as designed on push. Rerun safety was then tightened: existing batch artifacts are no longer silently overwritten; explicit overwrite is required, and unknown files in the output directory cause refusal. Three regression tests cover this behavior. Runner commit b31281cf; test commit 2aa4fbe2. Actions #45/#46 are pending, with #46 covering the latest test changes. This does not constitute a formal 1,000-replicate run.


### Workflow artifact immutability and attempt isolation

The formal CT-EXP-017 workflow now treats each GitHub Actions run attempt as a distinct artifact namespace. All upload artifact names include `${{ github.run_attempt }}`; the aggregator downloads only that attempt, keeps artifacts in separate directories (`merge-multiple: false`), requires exactly the ten expected batch directories, and verifies each directory suffix and embedded batch index. This is necessary because `actions/upload-artifact@v4` artifacts are immutable and same-name uploads cannot be appended; the upstream migration guide documents this behavior: https://github.com/actions/upload-artifact/blob/main/docs/MIGRATION.md.

The batch runner's explicit overwrite is now staged: it computes all replacement files in a sibling temporary directory, then swaps the completed directory into place. A failed generation preserves the old artifact triplet. Additional guards reject unexpected non-file entries. Runner staging commit `1637d4003a48c1b2d34594b490ea866fb9699a1b`; workflow namespace commit `1a1fbdc649c9930806713c1b1992a8f06566e265`; aggregator namespace commit `12b1788d2d36110ad11a468495e6fb5d5c97cbed`. The latest fixture/glob corrections are committed in `c6b873d60c41c6f90c82ec95d152aea6b34cffe8`. Run #47 passed; later CI exposed test fixture and assertion drift, corrected in the latest commit. Run #59 is pending. Implementation readiness remains NOT READY FOR IMPLEMENTATION FREEZE pending the authoritative current CI and formal simulation.


### Independent raw-row-to-summary audit

The aggregator does not trust uploaded summary statistics. It reconstructs per-batch summary fields from raw rows and compares them; it then concatenates rows, verifies exact replicate coverage and unique scenario/ell/replicate/cap keys, and recomputes final aggregate statistics from the raw rows. It additionally replays source ATE estimates/intervals from the frozen seed and recomputes analytic truths, population MMD, MMD upper bounds, target intervals, and coverage flags. This closes the summary/raw-row consistency gap at source level.

Run #60 failed solely because the new cross-attempt regression test omitted `from unittest.mock import patch` (32 tests passed; one NameError). Corrected in `8c4dc6f620bacda0de1188fe21dfbb4277bd06be`; Run #61 is pending and is the authoritative verification. Readiness remains NOT READY FOR IMPLEMENTATION FREEZE until the current gate and formal simulation are complete.


Run #61 (`50598331022`) closes the test-only `patch` import defect: focused deterministic tests **33/33 passed**, runtime benchmark SUCCESS, and five-replicate pilot SUCCESS. Formal scaling batches and formal aggregation were SKIPPED as designed on a push event without `run_formal=true`. Therefore current deterministic/pilot gates are green, but implementation freeze and scientific conclusions remain pending the formal 1,000-replicate run and review of its artifacts.


### Real artifact transport test added

The workflow now has a push-only ten-artifact smoke test. Ten matrix jobs upload three-file fixtures using the same artifact naming pattern as formal batches; a dependent job downloads with the same wildcard and `merge-multiple: false`, then checks exact directory names and flat three-file contents. Both smoke jobs are restricted to push events to avoid name collisions with actual formal batches on `workflow_dispatch`. Runs #62 and #63 are pending; their result will determine whether the production artifact directory contract is confirmed. This is a transport/layout test only, not a formal experiment.


Run #63 (`50599297509`, commit `01fb923d5c853c6323134fe02e754b71892b09a5`) passed all workflow jobs. Deterministic suite **33/33**, benchmark, five-replicate pilot, all ten real GitHub artifact uploads, and artifact download/layout assertion passed. Logs show ten artifacts downloaded and exactly ten correctly named isolated directories verified, each with flat provenance/rows/summary files. Formal scaling batches and aggregation remained skipped because this was a push event without `run_formal=true`. Therefore the real artifact transport contract is closed, but this is not the formal 1,000-replicate experiment; readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


### Run #66: production Aggregator consumes real downloaded Actions artifacts

Run #66 (`50599847838`, commit `4c63292222506260d34eb343ee37baccd988c6f4`) completed SUCCESS. The push-only smoke matrix created ten semantically valid miniature batch artifacts using the existing aggregator test fixture factory (`make_fixture(total_replicates=10)`), with each matrix job uploading its own batch directory under the production artifact naming convention. The download job retrieved the ten current-attempt artifacts with `merge-multiple: false`, verified the exact ten isolated directories and flat `provenance.json` / `rows.jsonl` / `summary.json` triplets, then invoked the production CLI: `python -m experiments.causal_transportability.aggregate_mmd_exp010_scaling --input-dir batch-artifacts --output ct_exp017_transport_smoke_summary.json --expected-batches 10 --total-replicates 10`. The CLI returned `VALIDATED_COMPLETE`, `raw_row_count=240`, `group_count=24`, `replicates_per_group=10`. This closes the small-scale real Actions transport-to-Aggregator semantic smoke gate, including actual provenance/row/summary validation and global aggregation. It does not validate the formal 1,000-replicate scientific result: formal workflow jobs were skipped on this push event without `run_formal=true`; implementation readiness remains NOT READY FOR IMPLEMENTATION FREEZE.
