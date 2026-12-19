# 因果迁移证据的生命周期、依赖失效与 OGM 治理 v1

- 状态：研究规格补充；不是实现或生产安全认证。
- 范围：将 TransportabilityEvidence 作为有依赖、有作用域、有版本的证据对象管理。
- 冻结：仅文档研究；不改代码、不新增测试、不追 CI、不创建 PR。

## 1. 本轮核心结论

因果迁移结果不能作为普通、永久有效的 FACT 写入全局记忆。它是一个带证明条件的派生证据对象：

`Claim = f(Estimand, GraphSet, Formula, DataSnapshots, SemanticMappings, InterventionVersions, Assumptions, Estimator)`

其有效性依赖的不只是数值结果，还包括：
- 目标estimand与目标人群；
- 每个来源/目标环境的图和选择机制假设；
- 公式中每个观察/干预分布；
- 数据快照、抽样框、预处理和测量版本；
- 变量概念映射、单位、时间窗和干预协议；
- 识别证明、支持域义务、敏感性参数；
- 估计器/软件版本和不确定性计算；
- ACL、purpose limitation和使用范围。

任一依赖变化，都应沿依赖图做影响分析；但不能把所有变化都简单处理成“整条知识删除”。应区分硬失效、需要重算、需要重新审查、局部范围收缩和仅有新版本可用。

## 2. 必须区分的四种 provenance

### 2.1 Logical proof provenance（逻辑证明来源）
回答：为什么从给定selection diagram与假设能推出该transport formula？
- 图版本、节点/边与selection node；
- do-calculus/ID算法的规则步骤；
- 每一步使用的条件独立关系；
- 图假设的提出者、证据等级、反证；
- 识别算法版本、proof checker版本。

它证明的是“在这些图和假设下推导有效”，不证明图本身一定真实。

### 2.2 Data lineage provenance（数据血缘）
回答：公式中的分布、统计量、估计值由哪些原始记录和变换产生？
- dataset ID + immutable snapshot/version；
- 表/文件/记录范围、抽样框和聚类单位；
- join/filter/imputation/encoding/aggregation代码与参数；
- 训练/验证/目标数据隔离；
- 每个公式因子到数据工件、估计量和区间的映射。

2024年的ML数据准备pipeline研究展示了record-level why-provenance如何用于追踪输出行的输入记录，并检测训练/测试泄漏；其启示可借鉴到公式因子和统计工件血缘，但不能直接等同于因果证明。参考：https://link.springer.com/article/10.1007/s13222-024-00483-4

### 2.3 Assumption provenance（假设来源）
回答：哪些关键条件不是数据直接证明的？
- exchangeability、consistency、positivity、无干扰；
- S-admissibility / 跨环境机制不变；
- 变量充分性、未测混杂和未测效应修饰边界；
- 选择图中缺失的S箭头；
- 敏感性参数范围及其依据、责任人和预注册时间。

每条假设必须标记 USER_SPECIFIED / DOMAIN_EXPERT_ASSERTED / DESIGN_DOCUMENTED / DATA_SUPPORTED_CANDIDATE / UNRESOLVED 等证据状态。未被数据拒绝不等于已被数据证明。

### 2.4 Governance provenance（治理来源）
回答：谁在什么授权、用途和范围下能读取、使用、更新或撤销证据？
- tenant/business domain/subject/purpose；
- ACL决策版本、审批记录；
- 使用限制、有效期、保留策略；
- 读取时重新授权的结果；
- 是否允许导出、跨环境复用或用于自动决策。

四种来源不能合并成一个 provenance 字段或一个 confidence score。

## 3. 证据依赖DAG（Evidence Dependency Graph）

建议将每条派生结论表示成有类型的有向无环依赖图：

`RawDatasetSnapshot → PreparedArtifact → DistributionEstimate → FormulaTerm → FormulaNode → TransportClaim`

并存在并行依赖：
- `GraphVersion → IdentificationProof → FormulaNode`
- `ConceptMappingVersion → VariableCompatibilityCheck → FormulaTerm`
- `InterventionProtocolVersion → ConsistencyCheck → FormulaTerm`
- `AssumptionSetVersion → IdentificationProof / SensitivityRegion`
- `EstimatorVersion → Estimate / SamplingUncertainty`
- `ACLPolicyVersion → ReadAuthorization`

每条边需要：
- dependency_type；
- exact immutable version/hash；
- scope（tenant/domain/environment/population/estimand）；
- dependency strength：HARD / CONDITIONAL / DIAGNOSTIC；
- affected formula terms；
- invalidation rule；
- revalidation procedure。

不要只存一个“父claim ID”列表；应存节点类型和边类型，否则无法判断一个依赖变化究竟破坏识别证明还是只要求重新估计数值。

## 4. 失效触发器与影响范围

### 4.1 HARD_INVALIDATION（硬失效）
下列变化通常使原结论不可继续作为当前有效证据：
- 公式所用dataset snapshot被撤回、证实损坏或授权失效；
- 关键变量concept ID被证明映射错误/不可比较；
- treatment intervention version实际不同，且原consistency论证不再成立；
- selection diagram关键边/缺边被可靠反证；
- 识别证明步骤或公式AST被发现不合法；
- 数据泄漏污染了训练/验证/目标证据；
- 原目标人群或estimand定义被替换；
- 关键source因数据完整性问题被撤销。

结果：原claim状态改为 INVALIDATED 或 SUSPENDED；保留历史记录和原因，不静默覆盖或物理删除。

### 4.2 RECOMPUTE_REQUIRED（数值重算）
结构识别仍成立，但数值工件改变：
- 同一定义下追加数据或修订数据；
- 估计器、权重截断、bootstrap或方差估计实现变化；
- 数据清洗/缺失处理参数改变；
- 共享样本/协方差关系被重新识别。

结果：旧claim保留为历史版本；新建candidate revision并重新估计区间。不能把新数值覆盖到旧证据上。

### 4.3 REIDENTIFICATION_REQUIRED（重新识别）
因果结构或公式合法性可能变化：
- selection diagram增删边或S-node；
- 新的候选图进入仍可接受的图集合；
- 变量的因果角色或时间顺序改变；
- 新证据显示某来源只能提供观察分布而非干预分布；
- 新的干预协议或中介定义改变query分解。

结果：先重新运行图识别/公式推导；禁止只重跑原估计器。

### 4.4 SCOPE_NARROWING（作用域收缩）
变化只影响部分目标范围：
- 某子群失去source support；
- 测量校准只对部分设备/时间有效；
- 某一地区的政策版本发生改变；
- 部分时间窗出现机制漂移。

结果：原claim不能继续覆盖整个旧范围；可以派生一个更窄的有效claim，同时把原claim标为范围受限。不能将“部分失效”简化成全局失效或继续全局复用。

### 4.5 REVIEW_REQUIRED（需要审查）
- 新反例或负对照结果；
- 估计值落在既有敏感性区域之外；
- source之间出现无法解释的冲突；
- 关键假设从DOMAIN_EXPERT_ASSERTED变成DISPUTED；
- 领域政策或目标效用发生变化。

结果：暂停高风险自动使用，进入人工/领域审查；不要自动把冲突来源平均掉。

### 4.6 DIAGNOSTIC_ONLY（仅诊断更新）
仅改变不参与识别或数值计算的辅助指标时，可只更新诊断元数据；必须证明该指标不是公式、门槛或决策的依赖项。

## 5. 依赖变化的传播算法

推荐采用反向依赖索引 + 依赖类型规则，而非全库扫描：

1. 收到变更事件，先校验事件签名、主体权限和精确版本。
2. 根据 `dependency_id + version` 查找直接下游节点。
3. 沿依赖DAG向下遍历，按 HARD / CONDITIONAL / DIAGNOSTIC 边传播。
4. 对每个下游claim调用其具体 invalidation rule。
5. 生成影响清单：claim ID、旧版本、受影响estimand/公式因子、传播原因、建议动作。
6. 对共享依赖的多个claim分别判断；相同数据快照可能影响多个业务域，但ACL和目的限制仍独立执行。
7. 事务性写入事件与Outbox，确保事件可重放且不丢失。
8. 对可重算项创建新revision；对硬失效项立即暂停使用。
9. 重算完成后，执行 proof/data/assumption/governance 四类重新验证。
10. 只有全部必需闸门通过，才将新revision置为ACTIVE。

事件重复投递必须幂等；事件乱序必须按依赖版本比较；旧事件不能把新ACTIVE版本回滚成旧版本。

## 6. 证据状态机：把计算状态和治理状态分开

建议不要把所有状态塞进单一枚举。使用两个正交状态轴。

### 6.1 Scientific validity
- CANDIDATE：候选结果，尚未完整审查；
- IDENTIFIED：图与公式层面识别通过；
- ESTIMATED：已产生估计与不确定性；
- CONDITIONALLY_VALID：在明示假设/敏感性范围内成立；
- PARTIALLY_VALID：仅对指定子群、因子或区间成立；
- UNIDENTIFIED：无法点识别；
- CONFLICTED：可接受证据互相冲突；
- INVALIDATED：既有结论的关键依据被推翻。

### 6.2 Operational availability
- ACTIVE：当前可按scope使用；
- RESTRICTED：仅允许受限范围/用途；
- SUSPENDED：等待重新审查，禁止高风险使用；
- SUPERSEDED：已有新revision取代，但旧版保留审计；
- ARCHIVED：仅历史查询；
- FROZEN：法律、治理或审计要求下不可变更。

科学状态和运行状态不可混淆。例如一个claim可以是科学上CONDITIONALLY_VALID，但因ACL撤销而运行上SUSPENDED；也可以科学上INVALIDATED但保留ARCHIVED以供审计。

## 7. OGM实体模型建议

主实体：
- `causal_claim_id`：稳定业务实体ID；
- `revision_id`：不可变修订ID；
- `supersedes_revision_id`；
- `estimand_contract_id/version`；
- `evidence_graph_id/version`；
- `formula_ast_id/hash`；
- `proof_certificate_id/hash`；
- `data_snapshot_refs[]`；
- `concept_mapping_refs[]`；
- `intervention_protocol_refs[]`；
- `assumption_set_ref`；
- `sensitivity_spec_ref`；
- `estimate_artifact_ref`；
- `scientific_validity`；
- `operational_availability`；
- `scope`；
- `invalidation_triggers[]`；
- `created_at / valid_from / valid_until`；
- `acl_policy_ref`；
- `audit_event_refs[]`。

建议实体唯一键继续遵循OGM既定的tenant + business domain + idempotency key原则；revision是版本身份，不能把每次重算都当成新的业务claim实体。

## 8. 读取与模型上下文注入规则

读取流程：
1. 根据tenant/domain/subject/purpose执行实时ACL检查；
2. 校验claim operational_availability；
3. 校验请求环境、目标人群、estimand、时间窗是否落在claim scope；
4. 检查当前依赖版本是否仍满足revision声明；
5. 若状态为RESTRICTED，返回精确限制；
6. 若SUSPENDED/INVALIDATED/SUPERSEDED，默认不作为当前有效事实注入模型上下文；
7. 只有通过以上步骤，才生成materialized view/handle；
8. 模型上下文只接收必要摘要、范围、状态、版本和引用句柄，不把“全局唯一存储”误解为所有Agent共享上下文或token自动节省。

缓存只可缓存数据视图，不可绕过ACL、scope或invalidation检查。缓存key至少包含subject、tenant/domain、purpose、claim revision、scope、dependency epoch和policy version。

## 9. 冲突与反例回写

新证据与旧claim冲突时：
- 不直接覆盖旧claim；
- 建立CONFLICT_EVENT，绑定双方revision和冲突维度；
- 判断是否为estimand不同、目标人群不同、效应尺度不同、时间漂移、测量差异、图假设冲突或真实效应异质性；
- 若estimand不同，可能是并存结论，不应判为事实冲突；
- 若scope不相交，可保留两条局部claim；
- 若同一scope/estimand下不可调和，标记CONFLICTED并暂停自动升级；
- 新反例必须保留可复现条件，不能只存自然语言摘要；
- 只有新的识别/估计/审查过程完成后，才可创建替代revision。

## 10. 数据删除、权限撤销与不可变审计

数据主体删除、授权撤销与科学失效是不同事件：
- 删除/撤销要求停止继续使用相关原始数据或派生工件，按法律和合同规则执行删除/重算；
- 科学失效要求标记结论不可继续作为当前证据，但通常仍需保留不含受限数据的审计元数据；
- 不可变审计日志不能成为绕过删除义务的借口；日志应最小化，必要时保留不可逆摘要而非个人数据；
- 若派生估计/模型确实受删除记录影响，应根据数据血缘判断重算或其他合规处置，不得假设只删原始行就自动消除影响。

ML数据血缘研究指出，记录级provenance可以识别某条输入记录是否进入训练工件，从而判断删除请求是否要求重新训练；这说明细粒度血缘是治理能力的前提，而非仅保存一个文件名/版本号即可。https://link.springer.com/article/10.1007/s13222-024-00483-4

## 11. 必须覆盖的统一验收场景（未来一次性测试）

以下是设计验收要求，不是本轮已运行的测试：
1. source数据新增但图和语义不变：只创建新估计revision，不覆盖旧revision。
2. source数据快照撤销：所有依赖该快照的公式因子及claim暂停。
3. 只更新一个source的无关字段：若证明不在依赖闭包中，不误使claim失效。
4. treatment协议剂量变化：一致性检查失败时触发重新识别/硬失效。
5. mediator概念映射从EXACT改为PROXY：多源公式的对应因子停止点识别。
6. graph新增合理候选：重算图稳健识别集合，不只更新最优图。
7. 一个子群support断裂：收缩目标scope，不错误撤销所有子群或保留全域结论。
8. 估计器版本变化：重新估计和区间，不伪装成识别图变化。
9. ACL撤销：即使缓存存在，也不能读取或注入模型上下文。
10. 重复/乱序invalidation event：幂等且不能回滚新版本。
11. 同一claim在两个tenant使用：依赖可共享计算，但授权和materialized view隔离。
12. 新反例只影响一个效应尺度：不得无条件使其他尺度的claim失效。
13. 不同estimand的两个结论并存：不误报冲突。
14. 数据删除事件：按记录级血缘确定受影响工件，审计日志不泄露被删除数据。
15. 公式proof仍成立但sampling uncertainty扩大：只更新统计状态，不错误宣布图识别失败。

## 12. 文献与现有OGM原则的衔接

- Schelter, Guha & Grafberger (2024), *Automated Provenance-Based Screening of ML Data Preparation Pipelines*, Datenbank-Spektrum 24, 187–196. 说明数据准备pipeline可用record-level why-provenance追踪输入记录到训练/测试工件，并检测数据泄漏。https://link.springer.com/article/10.1007/s13222-024-00483-4
- W3C PROV-O：可作为实体、活动、代理及其派生关系的通用交换/审计词汇；它不提供因果识别证明本身。https://www.w3.org/TR/prov-o/
- Bareinboim & Pearl (2013), meta-transportability：公式识别依赖选择图和来源分布；当图/分布/公式依赖变化时，必须重新判断其证明条件。https://proceedings.mlr.press/v31/bareinboim13a.html

与OGM既有冻结原则保持一致：
- entity key = tenant + business domain + idempotency key；
- materialized view ≠ injected model context；
- 每次读取重新计算ACL；
- handle固定memory_id + version_pin；
- 状态变化需保留事件和版本，不把全局唯一实体误解为共享上下文；
- Outbox/adapter/metrics用于可靠事件传播。

## 13. 本轮结论与未决问题

1. 因果迁移claim必须作为派生证据对象，不是无条件全局FACT。
2. 逻辑证明、数据血缘、假设来源和治理来源是四种不同provenance。
3. 失效传播必须按依赖边类型执行，区分硬失效、重算、重新识别、范围收缩、审查和诊断更新。
4. 科学有效性与运行可用性是两个状态轴。
5. OGM必须保留不可变revision、作用域、依赖闭包、失效事件和读取时ACL/scope校验。
6. 新证据冲突不等于旧事实被覆盖；先判断estimand、scope、尺度、时间和测量是否相同。
7. 本规格尚未解决高成本问题：记录级provenance的存储开销、隐私删除与可复现性的张力、复杂公式的增量重算、跨租户共享计算的侧信道风险。这些需要在架构评审中单独做成本/威胁模型。

下一研究增量应研究**因果迁移决策的风险分层**：哪些claim只可作为解释性背景，哪些可辅助建议，哪些可以进入自动决策；错误接受迁移与错误拒绝迁移的损失如何进入阈值设计。依然先写研究规格，待整体研究包完成后再统一实施。

---
**冻结声明：** 本文只定义研究和验收要求，不代表OGM已有这些能力，也不代表法律合规已得到认证。
