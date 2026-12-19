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

## 6. 证据状态模型：识别、估计、迁移判断、运行权限四轴分离

单一scientific_validity枚举会混淆逻辑识别、计算进度、证据充分性和迁移结论。它们必须拆开保存。

### 6.1 identification_status（结构识别状态）
- POINT_IDENTIFIED：在固定图/假设下目标量唯一识别；
- PARTIALLY_IDENTIFIED：原目标量有非单点、但有证明依据的识别集合；
- UNIDENTIFIED：当前图/数据/假设下没有可用的非平凡识别结果；
- NOT_ASSESSED：尚未完成识别。

图集合不确定性另存graph_robust_identification_region；不能凭某一候选图点识别就把整体设为点识别。

### 6.2 estimation_status（数值估计状态）
- NOT_ESTIMATED：没有执行数值估计；
- ESTIMATED：所有允许计算的公式项均已估计，并附估计器与抽样设计；
- PARTIALLY_ESTIMATED：只估计了部分公式项/子群，且明确未估部分；
- ESTIMATION_FAILED：估计程序失败或数据不满足计算契约。

精度另存precision_status：ADEQUATE、INADEQUATE、NOT_ASSESSED，并附预注册精度门槛及区间依据。一个结果可以是ESTIMATED但precision_status=INADEQUATE。

### 6.3 transport_assessment（迁移结论）
- TRANSPORTABLE：原始estimand在声明scope内通过识别、支持、假设和预设证据/精度门槛；
- CONDITIONALLY_TRANSPORTABLE：仅在明确列出的附加假设/敏感性范围内成立；
- NON_TRANSPORTABLE：原始estimand可识别且有足够证据表明目标效应不满足预先定义的迁移等价标准；
- PARTIALLY_TRANSPORTABLE：只对明确重定义的受限目标estimand成立，必须保存原始estimand与受限estimand的映射；
- INSUFFICIENT_EVIDENCE：识别原则上可行，但估计精度、支持、测量或假设证据不足；
- CONFLICTED：相同estimand/scope下的可接受证据互相冲突；
- NOT_ASSESSED：尚未作迁移判断。

UNIDENTIFIED属于identification_status，不是迁移assessment值。PARTIALLY_IDENTIFIED也不自动等于PARTIALLY_TRANSPORTABLE：前者是原estimand的识别集合，后者是对明确缩小scope后的新estimand作出的迁移结论。

### 6.4 operational_availability（运行可用性）
- ACTIVE：当前可按scope使用；
- RESTRICTED：仅允许受限范围/用途；
- SUSPENDED：等待重新审查，禁止高风险使用；
- SUPERSEDED：已有新revision取代，但旧版保留审计；
- ARCHIVED：仅历史查询；
- FROZEN：法律、治理或审计要求下不可变更。

四轴不可混淆。例如POINT_IDENTIFIED + ESTIMATED + INADEQUATE + INSUFFICIENT_EVIDENCE是合法组合；CONDITIONALLY_TRANSPORTABLE也可能因ACL撤销而运行上SUSPENDED。

### 6.5 状态组合硬约束
- 图集合并集不是单点时，整体不得标为POINT_IDENTIFIED。
- PARTIALLY_IDENTIFIED必须附识别集合及其推导；不得用抽样置信区间充当识别集合。
- ESTIMATED要求所有允许计算的公式项完整；否则只能标PARTIALLY_ESTIMATED。
- TRANSPORTABLE至少要求POINT_IDENTIFIED、ESTIMATED、precision_status=ADEQUATE，以及强制假设和支持闸门通过。
- CONDITIONALLY_TRANSPORTABLE必须绑定明确假设集和敏感性范围，不能只写“在合理假设下”。
- NON_TRANSPORTABLE必须有可识别的目标效应及预先冻结的等价界限；没有界限或区间过宽时只能是INSUFFICIENT_EVIDENCE。
- PARTIALLY_TRANSPORTABLE必须指向新受限estimand；不能因原公式中一个因子可估就给原始目标量贴此状态。
- CONFLICTED必须先确认冲突双方的estimand、效应尺度、目标人群、时间窗和测量版本一致；不一致时是不同claim而非事实冲突。

## 6.6 部分迁移与目标总体重定义契约
必须区分三种结果：

1. **原estimand的部分识别**：estimand不变，只返回其识别集合/区间；状态为PARTIALLY_IDENTIFIED，不代表某个子群已迁移。
2. **受限目标总体上的新estimand**：来源仅覆盖目标总体子集时，定义支持指示函数R(X)=1，并显式建立：
   ATE_T,R = E_T[Y(1)-Y(0) | R(X)=1]。
   同时报告覆盖质量q=P_T(R(X)=1)、未覆盖质量1-q、R的可复现定义、纳入/排除规则及支持诊断。必须生成新的estimand_contract_id，记录derived_from_estimand_id、限制原因、创建时间和责任主体；不得把ATE_T,R冒充原始ATE_T。
3. **原目标总体上的敏感性/界限分析**：未覆盖部分仍属于原目标总体时，只能在明确附加假设下给原estimand识别界限；不能静默删除无支持人群后仍报告全体目标ATE。

若R由多维X支持域确定，必须保存阈值/算法/版本，并在目标数据变化后重新计算q。连续X中样本未观察到某区域不自动等于结构性零支持；必须区分有限样本稀疏、弱重叠和设计上结构性无支持。权重截断、trim或caliper改变分析目标/估计器时，必须另存具体规则及对应estimand，禁止事后选择有利子群。



## 6.7 OGM状态字段映射
每个revision至少保存：identification_status、identification_set_ref、graph_robust_identification_region_ref、estimation_status、precision_status、transport_assessment、operational_availability、estimand_contract_id、derived_from_estimand_id（若受限）、target_population_restriction_ref、support_coverage_q、uncovered_target_mass、equivalence_margin_ref及reason_codes。状态字段必须与公式、数据快照和proof certificate的精确版本绑定。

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
- `identification_status` + `identification_set_ref` + `graph_robust_identification_region_ref`；
- `estimation_status` + `precision_status`；
- `transport_assessment` + `reason_codes`；
- `target_population_restriction_ref` + `support_coverage_q` + `uncovered_target_mass`（受限estimand时必填）；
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
6. 若operational_availability为SUSPENDED/ARCHIVED/FROZEN，或identification_status为UNIDENTIFIED/NOT_ASSESSED，或transport_assessment为CONFLICTED/INSUFFICIENT_EVIDENCE/NOT_ASSESSED，默认不得作为已验证因果事实注入；仅可在明确标注状态和用途的诊断/研究请求中返回；SUPERSEDED只允许历史审计，不作为当前结论注入；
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


## 14. 实体身份、作用域与 revision 身份的确定性契约（本轮补齐）

本节是对第7节“tenant + business domain + idempotency key”的规范化补充。此前只规定了键的外层结构，没有定义幂等键的语义输入，无法防止不同因果问题误合并，也无法防止同一问题因数据更新而重复建实体。

### 14.1 三层身份，禁止混用

1. **Claim identity（业务主张身份）**：回答“这是哪一个目标因果问题”。稳定，不随一次估计或数据刷新改变。
2. **Revision identity（证据修订身份）**：回答“这一次主张由哪一组精确证据依赖和计算产物支持”。不可变；依赖或计算发生实质变化时创建新revision。
3. **Materialized view / handle identity（读取视图身份）**：回答“当前主体在当前purpose下读取哪个revision的哪种视图”。它不是claim身份，也不能成为跨主体共享上下文的依据。

### 14.2 Claim idempotency key 的规范输入

先构造版本化、规范序列化的 ClaimIdentityV1，再计算确定性摘要：

idempotency_key = SHA256(canonical_json(ClaimIdentityV1))

外层实体键仍为：

(tenant_id, business_domain_id, idempotency_key)

ClaimIdentityV1 必须包含：
- claim_kind（例如 target causal effect / mechanism claim；不同问题类型不可碰撞）；
- target_environment_id；
- target_population_definition_hash（包括纳入排除规则及其版本）；
- outcome_concept_id + outcome_measurement_definition_hash；
- intervention_contrast（treatment/control两端的协议语义摘要；不能只用自然语言名称）；
- estimand_kind（ATE/CATE等）、effect_scale、marginal_or_conditional_definition；
- time_zero、follow_up_horizon、目标时间窗；
- 若为受限目标总体，restriction_rule_hash，并链接原estimand身份。

必须遵守：
- 同一个目标estimand的不同来源组合，默认属于同一claim的不同evidence revision；来源列表属于证据依赖，不是目标问题身份。
- 不同target environment、target population、outcome definition、intervention contrast、effect scale或时间窗，必须生成不同claim identity。
- intervention版本若改变了剂量、执行方式、共同干预或其他会改变潜在结果定义的语义，必须改变intervention contrast摘要，从而建立不同claim；仅版本标签更新而协议内容完全相同，可保留同一语义摘要，但必须保留版本血缘。
- 受限支持子群ATE不得复用原总体claim identity；restriction rule及其语义必须进入身份摘要。

### 14.3 明确排除在 Claim identity 之外的字段

以下属于revision依赖、运行状态或治理元数据，不得进入稳定claim identity：
- source environment集合及其排列；
- dataset snapshot/version、样本量和数据追加批次；
- graph/selection diagram版本、candidate graph集合；
- formula AST、proof certificate、识别算法版本；
- estimator/software版本、超参数、随机种子；
- estimate、置信区间、precision status、transport assessment；
- ACL policy版本、读取主体、purpose、缓存epoch；
- 创建时间、运行时间、失效事件和审批状态。

这些字段变化应触发相应的revision、重算、重新识别或治理更新，而不是无条件创建新的业务claim实体。例外：若某字段变化实质改变了上面定义的目标estimand或干预/测量语义，则必须改变ClaimIdentityV1中对应语义摘要。

### 14.4 Revision identity 与不可变依赖清单

每个revision必须绑定不可变的 RevisionManifest，至少包括：
- claim_id；
- exact source environment set（有序规范化后保存，不能把顺序当成语义）；
- graph set及每个图的版本/hash；
- estimand contract完整版本/hash；
- formula AST hash与proof certificate hash；
- 每个formula term的source binding及distribution type；
- dataset snapshot及prepared artifact版本/hash；
- concept mapping、measurement mapping和intervention protocol精确版本；
- assumption set、sensitivity specification；
- estimator/software/container版本与参数；
- sampling design、random seed、uncertainty artifact；
- 结果状态各轴及reason codes；
- ACL/purpose约束引用（治理依赖另行版本化，不把读取主体写入科学revision身份）。

revision_id 必须由 claim_id 与规范化RevisionManifest摘要确定，或由等价的不可变revision注册表分配；相同manifest的重复写入必须幂等。任何依赖变化不得原地修改已发布revision。只改变读取权限或purpose授权时，不得伪造新的科学revision；更新治理状态/授权事件即可。

### 14.5 并发、重复与来源扩展规则

- 相同ClaimIdentityV1、相同RevisionManifest：返回同一claim/revision，不重复创建。
- 相同ClaimIdentityV1、不同RevisionManifest：创建新revision并记录supersedes/competes关系；旧revision保留。
- 不同ClaimIdentityV1：不得因结果数值相同、变量名称相同或embedding相似而合并。
- 两个并发candidate revision不能互相覆盖；需通过revision registry的唯一约束/乐观并发控制处理。无法判定先后或两者均有效时，保留并标记竞争证据，不能按最后写入者自动胜出。
- 新增source属于新证据revision；若新source与旧source结论冲突，应先执行estimand/scope对齐与冲突审查，不得把冲突值平均后覆盖。
- 同一claim跨tenant或business domain不得共享可读实体或materialized view。允许在合规隔离下复用底层计算工件，但工件引用、ACL、审计和读取结果仍必须按tenant/domain重新授权；不得从缓存命中推断读取授权。

### 14.6 读取时的精确匹配

检索不能只按claim文字相似度或entity key返回“最近的一条”。必须先解析请求的target estimand identity，再做字段级兼容性判断：
- exact match：目标环境、人群、结果定义、干预对比、效应尺度和时间窗均匹配；
- explicitly mapped compatibility：只有存在经批准、版本固定且可审计的映射时才允许；
- mismatch：拒绝作为当前请求的已验证因果证据；可返回为背景/冲突候选，但必须标明差异字段。

若请求没有提供足以确定ClaimIdentityV1的必要字段，不得静默选取一个scope最宽的claim；应要求补齐关键estimand信息，或只返回明确标注为候选的记录。

### 14.7 必须保留的身份不变量

1. 一个claim可有多个revision；一个revision只属于一个claim。
2. 一个revision可依赖多个source和多个数据快照；source数量不决定claim数量。
3. 一个claim的revision不能改变目标estimand身份；若目标estimand改变，必须创建新claim并记录derived_from关系。
4. 新revision不得自动继承旧revision的ACTIVE状态；必须重新通过该revision所需的识别、估计、精度、迁移和治理闸门。
5. memory handle必须固定为claim/memory identity + revision version pin；禁止不带version pin的“latest”句柄进入可审计推理链。
6. 全局唯一只保证实体去重，不代表跨Agent共享上下文、跨tenant可读或免除每次ACL检查。

## 15. Cross-generation lineage and late corrections

Claim/Revision immutability and typed dependency invalidation extend across trust generations. The [Cross-Generation Revocation, Late Evidence and Lineage Continuity Contract v1](causal-transportability-cross-generation-revocation-late-evidence-lineage-v1.md) distinguishes scientific correction, trust/authority revocation, privacy erasure, route revocation and revision supersession. A late event creates an impact assessment and, where needed, a new immutable Claim Revision; it never rewrites historical provenance. Deletion obligations traverse replicas/indexes/backups and must be replayed before restored content becomes active. Deletion propagation is not interchangeable with scientific dependency invalidation.
