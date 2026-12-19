# 因果迁移 Claim 与 OGM Runtime 的身份、事务和缓存兼容性审计 v1

- 状态：研究规格审计；不是运行时实现或安全认证。
- 分支：`chatgpt/causal-transportability-spec-20261219`
- 范围：核对 causal Claim/Revision/Handle 与 ADGI Causal Memory Runtime（CMR）现有契约及 OGM 冻结原则。
- 冻结：本轮只新增研究文档；不改代码、不新增测试、不追 CI、不创建 PR、不合并、不部署。

## 1. 审计结论

当前因果迁移生命周期文档中的三层身份设计方向正确，但还没有完整定义其与运行时身份、事务边界、缓存一致性和授权边界的连接。直接把 OGM 设计原则写成“当前已具备”会夸大能力。

仓库现有依据：
- `docs/architecture/causal-memory-runtime-v1.md` 定义实体键 `tenant_id + domain_id + idempotency_key`，每次读取重新检查 ACL；缓存键至少包含 subject、tenant/domain、entity version、purpose/sensitivity view 和 policy version。
- 同一文档明确当前没有 distributed cache invalidation/coordination，也没有 atomic cross-store conversation+memory commit。
- 当前 CMR 的内部 `write/link/correct/feedback/mark_conflict/archive` 是 trusted-internal primitives，不自行认证 actor，也不建立外部调用的 mutation authorization；actor/role mutation authorization 标为 NOT_IMPLEMENTED。
- 当前文档所述本地 LRU/缓存与精确版本重载，不等于跨进程 Outbox、全局事件顺序或分布式失效已经实现。

因此，后续规格必须区分：**已存在的本地运行时能力、OGM 的目标架构约束、因果迁移新增的证据身份契约**。不得将目标架构写成已实现事实。

## 2. 四种身份必须正交

### 2.1 Claim identity：稳定的目标因果问题

继续采用既有定义：

`entity_key = tenant_id + business_domain_id + SHA256(canonical(ClaimIdentityV1))`

ClaimIdentityV1 只描述目标 estimand 的语义身份：目标环境/人群、结果概念和测量定义、干预对比、estimand 类型、效应尺度、边际/条件定义、时间零点和随访窗、受限总体规则。

source 列表、数据快照、图/公式/proof、估计器、数值结果、ACL policy、运行 ID 不进入 ClaimIdentityV1。若其中某项改变了目标问题本身的语义，则必须映射回对应的 ClaimIdentityV1 字段，而不是靠版本号机械判断。

### 2.2 Revision identity：不可变证据版本

Revision 是某个 Claim 在一组精确依赖下的一次证据实现。推荐唯一约束：

`UNIQUE(claim_id, revision_manifest_hash)`

RevisionManifest 至少包含规范化后的：
- estimand contract hash；
- source environment set；
- graph set/hash、formula AST hash、proof certificate hash；
- formula term 到来源分布的绑定；
- dataset snapshot / prepared artifact hashes；
- concept/measurement/intervention mapping versions；
- assumption/sensitivity specification；
- estimator/software/container、sampling design、seed；
- identification/estimation/precision/transport 状态及原因码。

相同 manifest 的重试返回同一 revision；不同 manifest 产生新 revision。已发布 revision 不原地修改。并发 candidate 通过数据库唯一约束和乐观并发/显式竞争状态解决；不能由最后写入者覆盖先前 revision，也不能默认新 revision 自动 ACTIVE。

### 2.3 Run identity：一次执行/会话

OGM 草案中的 `TraceID + SessionRunID` 是运行注册表身份，不是 Claim 或 Revision 身份。

Run registry 只保存一次执行的上下文，例如：
- trace_id、session_run_id、tenant/domain/subject/purpose；
- 输入请求摘要、解析得到的 claim identity；
- 被读取的精确 claim_id + revision_id/version_pin；
- 运行时使用的 policy/dependency epoch；
- 产生的 candidate revision、工具调用和审计事件。

同一请求重试可以拥有新的 TraceID/SessionRunID，但必须复用相同的业务幂等键；反过来，同一个 TraceID 也不能让不同 Claim 或 Revision 混为一体。运行记录应可追踪，但不能成为科学证据身份的一部分。

### 2.4 Handle identity：授权后的版本固定读取句柄

对外/对模型暴露的 handle 至少固定：
`claim_id + revision_id/version_pin + view_kind`

主体、tenant、domain、purpose、sensitivity/desensitization view、policy version、dependency epoch 属于读取授权与缓存隔离上下文，不能通过 handle 本身授予权限。句柄是定位符，不是 capability token；任何持有 handle 的调用仍须重新授权。

## 3. 写入、revision 注册与事务边界

### 3.1 单一权威数据库内的原子写入

若 Claim、Revision、RevisionManifest 和 outbox 位于同一权威数据库，则一次发布事务应原子完成：
1. 校验 tenant/domain 和调用方授权（当前 CMR 内部 primitives 不提供此项外部认证）；
2. 按 ClaimIdentityV1 幂等创建/读取 Claim；
3. 按 (claim_id, manifest_hash) 幂等注册 Revision；
4. 写入不可变 manifest 和状态初值；
5. 写入 `REVISION_CREATED` / `DEPENDENCY_CHANGED` 等 outbox event；
6. 提交事务。

事务回滚时不得有事件对外发布。重复提交不得重复创建 claim/revision 或产生额外状态跃迁。

### 3.2 跨存储不是一个事务

若源数据、PostgreSQL、Redis、消息代理、对象存储或模型服务分属不同系统，不能宣称它们被一个本地事务原子提交。必须明确每个系统的权威性、提交点、补偿/重试策略和最终一致窗口。

Transactional outbox 的保证是：业务更新与“待发布事件”在同一数据库事务提交；relay 仍可能重复发布，因此消费者必须幂等。它不是跨所有系统的 exactly-once，也不自动保证 Redis、模型上下文和所有 Agent 同步完成。

### 3.3 事件契约

每个事件至少携带：
- event_id（全局唯一）；
- aggregate_type、tenant_id、domain_id、claim_id；
- revision_id（如适用）；
- aggregate_version 或单调递增 sequence；
- dependency_id + dependency_version（依赖变更事件）；
- event_type、occurred_at、causation_id/correlation_id；
- schema_version、必要的签名/来源校验信息。

消费者应同时按 event_id 去重，并按 aggregate_version/sequence 拒绝过期事件。不能仅靠时间戳排序；时钟偏差和并发提交会破坏这种假设。

## 4. ACL、依赖失效和缓存必须采用不同的时效策略

### 4.1 授权撤销是读取时强制闸门

每次最终读取/物化必须向权威授权源重新确认：
- subject、tenant、business domain；
- purpose、sensitivity/desensitization view；
- 当前 ACL policy version；
- 当前 lifecycle/operational availability；
- 精确 claim/revision scope。

缓存命中不能代替授权。授权服务不可用、policy epoch 无法确认或 tenant/domain 不匹配时，对受保护数据 fail closed。不能因为旧 cache entry 仍在就继续读取。

### 4.2 科学依赖失效采用单调 dependency epoch

对数据快照、图、公式、映射、假设等依赖变化，维护 scope-aware dependency epoch 或版本水位。缓存键至少包含：
`subject + tenant + domain + purpose + sensitivity_view + claim_id + revision_id + scope_hash + policy_version + dependency_epoch`

其中 subject/purpose/policy 变化必须改变授权视图；revision/scope/dependency epoch 变化必须阻止旧证据视图被当成当前版本。

### 4.3 关闭缓存回填竞态

只删除缓存 key 不足以防止并发读在失效后把旧值重新写回。建议：
1. 读取开始时获取当前 policy/dependency epoch；
2. 从权威库加载精确 revision 并检查 ACL/scope/lifecycle；
3. 写缓存前再次比较 epoch；若变化则丢弃本次回填并重试/拒绝；
4. 失效事件使用版本比较或 tombstone，旧事件不得降低缓存版本；
5. cache miss 和 cache hit 最终都必须经过权威版本/授权检查。

若系统无法提供强一致的撤权检查，就必须明确撤权传播延迟上界，并禁止在该窗口内用于敏感或高风险读取；不能声称“实时撤权”。

### 4.4 事件乱序和重复

- 同一 event_id 重放：无副作用。
- 较低 aggregate_version 到达：忽略，不回滚新状态。
- 相同版本但不同 payload/hash：视为完整性冲突，隔离并告警。
- 缺失中间版本：标记 gap，回源核对权威状态，不猜测补齐。
- 多个依赖同时变化：以依赖集合/epoch 对 revision 做一致快照；不能把不同时间点的依赖混成一个 manifest。

## 5. 状态变更不能混为一种“失效”

同一 revision 应至少区分：
- scientific/epistemic axes：identification、estimation、precision、transport assessment；
- operational availability：ACTIVE/RESTRICTED/SUSPENDED/SUPERSEDED/ARCHIVED/FROZEN；
- authorization decision：本次 subject/purpose 是否可读；
- cache/materialization state：当前物化是否命中、是否过期、是否需重建。

ACL 撤销通常改变本次授权结果/运行可用性，不自动证明科学识别失效；图或数据依赖被推翻则可能改变科学状态；缓存过期只表示物化不可用。四类事件应分别记录、分别传播。

## 6. 当前实现与目标规格的差距清单

| 能力 | 仓库文档确认的当前状态 | 因果迁移集成前要求 |
|---|---|---|
| tenant/domain entity key | CMR 文档已定义 | 将 ClaimIdentityV1 规范化摘要接入，不混入 run ID |
| immutable evidence revision | 因果迁移研究文档已定义 revision manifest 思路；CMR 通用实体有 version | 需明确不可变 revision registry 与唯一约束 |
| TraceID/SessionRunID registry | OGM 设计背景有此概念；本次检索的 CMR runtime 文档未证明已有此 registry | 作为独立运行时组件设计，不能声称已实现 |
| version-pinned handle | CMR 检索/物化契约已有 exact-version handle 方向 | 因果 handle 固定 claim + revision + view；仍逐次授权 |
| per-read ACL | CMR 文档已明确每次读取（含 cache hit）重验 | 需将 purpose/sensitivity/policy version 完整纳入因果视图 |
| local cache invalidation | 本地缓存和精确版本检查有定义 | 必须验证并发回填/版本单调性 |
| distributed invalidation | CMR 文档明确 NOT IMPLEMENTED | Outbox + idempotent consumer + versioned epoch/tombstone |
| atomic cross-store commit | CMR 文档明确 NOT IMPLEMENTED | 明确权威数据库事务和跨系统最终一致边界 |
| external mutation authorization | CMR 文档明确 NOT IMPLEMENTED | 外部 gateway 必须在开放 API/plugin 前完成主体/角色/用途授权 |
| global shared model context | 明确不成立 | 每次模型调用独立构造授权上下文 |

这张表是规格审计，不是代码实测结果；“文档已定义”不等于已通过生产级一致性或安全验证。

## 7. 因果 Claim/Revision 的规范写入与读取流程

### 写入
1. 解析并冻结 ClaimIdentityV1；不完整时不得猜测 scope。
2. 生成确定性 claim idempotency key。
3. 验证请求主体对 tenant/domain/purpose 的写入权限。
4. 规范化 RevisionManifest 并计算 hash。
5. 在权威数据库内用唯一约束幂等注册 claim/revision。
6. 将 candidate 状态、证明/数据依赖及 outbox event 同事务提交（若处于同一数据库）。
7. 异步消费者按事件 ID 和版本幂等传播；新 revision 经过识别/估计/精度/迁移/治理闸门后才能 ACTIVE。

### 读取
1. 从请求构造 ClaimIdentityV1 或显式候选匹配条件。
2. 解析精确 claim/revision，不默认选取“latest”。
3. 重新校验主体、tenant/domain、purpose、sensitivity、ACL policy。
4. 校验 revision scope、dependency versions/epoch、科学状态和 operational availability。
5. 生成只包含必要字段的 materialized view。
6. handle 固定 claim/revision/view；模型上下文仅携带授权摘要和句柄，不共享其他 Agent 的上下文。
7. 若任何权威状态不可验证，拒绝作为当前有效因果证据注入；可以在显式研究/诊断模式返回带状态的候选。

## 8. 必须进入未来统一验收的并发/故障场景

1. 同一 ClaimIdentityV1、同一 manifest 并发写入 N 次：只有一个 claim/revision。
2. 同一 claim、两个不同 manifest 并发：两个 candidate 均可追溯，不互相覆盖，不按最后写入者自动 ACTIVE。
3. 新 revision 提交成功但 relay 在发布后崩溃：重复事件不重复激活/失效。
4. revision 版本 12 的事件先于版本 11 到达：状态不得回退到 11。
5. 旧读请求在 dependency epoch 更新后尝试回填缓存：回填必须被拒绝。
6. ACL 撤销与 cache hit 并发：撤权后的新读取不得返回旧缓存内容。
7. ACL 服务不可用：受保护读取 fail closed。
8. 同一个 handle 被另一个 subject/tenant/purpose 使用：必须重新授权，不能复用先前主体的许可。
9. 数据依赖撤回只影响引用它的 formula terms/claim，不误伤无依赖的 claim。
10. 一个 claim 的受限 estimand 不能通过宽 scope cache key 被错误复用为原总体。
11. 同一事件不同 payload/hash：隔离为完整性冲突。
12. outbox 与主记录同事务回滚：不得出现已发布的“幽灵失效事件”。
13. 跨系统提交部分失败：可恢复、可审计，不得宣称全局原子成功。
14. Run ID 重试变化但业务请求相同：业务幂等仍生效；Run ID 不改变 claim/revision identity。
15. 相同数值结果但不同目标人群/效应尺度：不得错误合并。

## 9. 研究裁决与未决项

1. ClaimIdentityV1、RevisionManifest、Run registry、version-pinned Handle 必须保持四层正交。
2. OGM 的 Outbox/adapter/metrics 是目标架构要求；当前 CMR 文档明确分布式失效协调和跨存储原子提交尚未实现。
3. ACL 撤权、科学依赖失效、revision supersession 和 cache eviction 是四种不同事件。
4. 缓存必须采用版本单调性、回填竞态保护和读取时权威授权；仅“发一个删除缓存事件”不够。
5. 因果证据 revision 不能只依赖普通 memory entity 的可变 status 字段；必须保存不可变 manifest 和审计事件。
6. 外部 mutation authorization 未实现前，不得把当前内部 CMR primitives 暴露给不可信请求、模型生成工具调用或插件。

下一研究项：把上述写入/读取状态机进一步化为明确的事务时序图和故障矩阵，逐一标出线性化点、可见性窗口、恢复动作与fail-closed边界；仍保持研究优先，完成整套架构规格后再统一实现和测试。

---

## 参考资料

- ADGI 仓库：`docs/architecture/causal-memory-runtime-v1.md`（当前实现边界和缓存/ACL契约）。
- Chris Richardson, *Transactional Outbox*：同一数据库事务保存业务更新与 outbox 事件；relay 可能重复发布，消费者需幂等。https://microservices.io/patterns/data/transactional-outbox.html
- AWS Prescriptive Guidance, *Transactional outbox pattern*：双写问题、事务内 outbox、重复事件和顺序处理注意事项。https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/transactional-outbox.html

**冻结声明：** 本文是规格审计，不表示上述分布式事务、缓存协调、授权网关或故障恢复已经在 ADGI 中实现。
