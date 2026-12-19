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


## 10. 事务时序、线性化点与可见性契约

本节把第3–8节的原则收敛为可执行的时序约束。这里的“线性化点”只针对单个权威组件定义；跨数据库、消息代理、Redis和模型服务之间不宣称存在一个全局线性化点。

### 10.1 组件权威性与线性化点

| 操作 | 权威组件 | 线性化点 | 线性化后保证 | 不保证 |
|---|---|---|---|---|
| Claim幂等创建 | Claim权威DB | 唯一约束事务commit | 同一tenant/domain/key至多一个claim | 外部缓存立即可见 |
| Revision注册 | Revision权威DB | UNIQUE(claim_id, manifest_hash)事务commit | 同一manifest至多一个revision；manifest不可变 | revision自动可用/ACTIVE |
| Outbox事件入列 | 同一权威DB | 与业务记录同一事务commit | 不存在业务commit成功但outbox记录缺失的双写窗口 | relay只投递一次 |
| 事件消费 | 消费者自己的持久化存储 | inbox去重记录与projection更新的本地事务commit | 同一event重放无重复副作用；旧sequence不能覆盖新状态 | 所有消费者同时完成 |
| ACL撤权 | 权威Policy/ACL服务 | policy新版本提交生效 | 后续权威授权检查按新policy裁决 | 已发出的模型上下文被远程召回 |
| Dependency epoch推进 | 依赖注册权威DB | 新epoch与依赖版本绑定事务commit | 后续读取不能把旧epoch视为当前 | 各节点缓存瞬时清空 |
| Handle签发 | 读取网关 | 完成授权与版本检查后签发 | handle固定claim/revision/view定位信息 | handle自身授予访问权 |
| 模型上下文注入 | 每次模型调用的上下文构造器 | 请求发送前完成最后一次授权/版本闸门 | 本次发送只包含当时已授权的最小payload | 发送后可撤回模型已接收内容 |

若ACL服务和revision数据库不是同一事务域，不能声称“revision提交与ACL授权原子一致”。读取网关必须在发送上下文前使用权威ACL裁决；ACL不可达则fail closed。对已发出的上下文，撤权只能阻止后续读取/调用，不能假设可撤回已发送token。

### 10.2 Revision发布时序

规范顺序：

1. Gateway认证actor，并授权tenant/domain/purpose下的写操作；CMR内部trusted primitive不得直接暴露给模型或不可信调用方。
2. 规范化ClaimIdentityV1与RevisionManifest；对输入做schema/type/hash验证。
3. 在一个权威DB事务中：幂等upsert Claim、插入不可变Revision和manifest、分配aggregate sequence、写outbox event。
4. Commit是Claim/Revision及事件“已持久登记”的线性化点；此时revision初始状态必须是CANDIDATE/VERIFYING，而不是ACTIVE。
5. Relay读取outbox并至少一次投递。Relay崩溃可重发；不能因重复投递而创建第二个revision。
6. Consumer在自己的事务内先登记inbox(event_id)，再按aggregate sequence更新投影/依赖索引。两者必须同事务提交。
7. 完成识别、估计、精度、transport和治理闸门后，通过独立状态转换事件发布可用性变化；状态转换需检查revision仍是同一个manifest hash且未被suspend/supersede。
8. 读取端只在权威revision状态允许时使用它。投影延迟只影响可用性，不得把candidate当成active。

若第3步回滚：没有revision，也没有outbox事件。若第5步重复：inbox去重。若第6步后进程崩溃：inbox和投影同事务已提交则重放为空操作；未提交则重放正常处理。若第7步后收到旧的candidate事件：sequence/version检查必须阻止状态回退。

### 10.3 读取与缓存回填时序

每次读取按以下顺序：

1. 从请求明确解析claim identity；若只能模糊匹配，返回候选而非验证事实。
2. 从权威ACL服务读取当前policy decision/version；无法确认则拒绝。
3. 从权威revision registry读取精确revision、manifest hash、scope和operational state；不允许隐式latest。
4. 解析manifest依赖的精确版本，并取得一致dependency snapshot/epoch。
5. 构造cache key：subject、tenant、domain、purpose、sensitivity view、claim、revision、scope hash、policy version、dependency epoch。
6. cache hit仍须满足步骤2–4的权威检查；缓存仅加速payload物化，不是状态权威源。
7. cache miss时按manifest精确加载全部依赖；写缓存前再次读取policy version和dependency epoch。
8. 若任一版本在读取期间变化，丢弃加载结果，不得回填；重新开始或fail closed。
9. 最终发送给模型前，再执行一次授权/状态闸门；输出仅含最小摘要、状态、scope、version pin和引用句柄。

如果系统不能让步骤2/3/4/8的版本检查形成一致快照，就必须将读取结果标记为非强一致，并禁止其用于高风险自动决策。不得用“缓存已删除”代替这个协议。

### 10.4 ACL撤权与已签发handle的语义

- Handle只是一种版本固定定位符，不是Bearer capability。
- 撤权事务提交后，任何新的handle解析/读取必须按新policy拒绝。
- 旧handle可以继续存在于日志、对话或客户端，但不能绕过新的ACL检查。
- 对正在进行的读取：若最终发送前的policy version与初始检查不同，必须重做授权；不能沿用旧许可。
- 对已发送给模型的内容：系统无法保证从模型上下文中“远程删除”；必须限制后续调用、审计暴露范围，并按数据保留政策处理。
- 若要求撤权在所有副本即时生效，必须使用同步权威检查或等价的强一致授权服务；异步cache purge本身不满足要求。

## 11. 故障矩阵与恢复动作

| 故障点 | 持久状态可能性 | 恢复动作 | 读取/注入策略 |
|---|---|---|---|
| Claim/Revision事务提交前崩溃 | 无提交记录 | 安全重试相同幂等请求 | 不存在可读revision |
| DB已commit，客户端未收到响应 | claim/revision/outbox均已存在 | 用相同claim key与manifest hash重试并读回原revision | 仅按实际revision状态判断 |
| Outbox relay投递前崩溃 | outbox待发 | relay恢复后重发 | 依赖投影未就绪时可回源权威DB；否则暂不注入 |
| Relay已投递、未标记完成即崩溃 | 消息可能重复 | consumer inbox按event_id去重 | 不产生重复状态跃迁 |
| Consumer在inbox前崩溃 | 无消费提交 | 重放消息 | 不变 |
| Consumer在inbox与projection事务中崩溃 | 两者必须同事务回滚或同事务提交 | 重放；若已提交则去重 | 禁止inbox先提交、projection后提交的双写 |
| sequence较旧的事件晚到 | 权威状态较新 | 忽略旧事件并记录观测 | 继续使用权威最新状态 |
| 相同sequence不同payload/hash | 数据完整性不确定 | 隔离aggregate、告警、回源权威DB | 对该aggregate fail closed |
| 缺失sequence gap | 消费者无法证明投影完整 | 暂停投影推进，回源补齐/重建 | 不依赖不完整投影作高风险判断 |
| Dependency epoch在cache fill期间变化 | 回填内容可能过期 | 二次版本比较失败，丢弃并重试 | 旧payload不得注入 |
| ACL撤权与cache hit并发 | cache中仍有旧payload | 权威policy检查拒绝；异步清缓存仅作清理 | 撤权提交后的新读取fail closed |
| ACL服务不可用/超时 | 无法确认权限 | 不把缓存许可当fallback | 受保护内容fail closed |
| 部分依赖源不可用 | 无法取得完整manifest快照 | 不拼接不同时间点依赖；等待或返回不完整状态 | 不作为完整因果证据 |
| 新revision评估中途失败 | candidate持久存在 | 保留失败原因，可重试评估但不改manifest | 不得继承旧revision的ACTIVE |
| 旧revision superseded事件先于新revision投影 | 投影暂时不完整 | 按sequence回源；保留历史revision | 可审计读取，不作为当前结论 |
| 模型请求发送后发生撤权 | 已发送内容无法可靠召回 | 阻止后续调用、记录审计事件 | 不声称已撤回既有上下文 |

### 11.1 三个必须避免的错误实现

**错误A：先提交业务数据，再单独写outbox。** 两步之间崩溃会丢失事件。必须同库同事务，或明确使用可恢复的变更日志机制。

**错误B：consumer先记event_id，再更新projection。** 若两步非原子，崩溃会导致事件被判定已处理但projection未更新。inbox与本地projection必须同事务。

**错误C：ACL撤权只发异步cache delete。** 删除事件延迟期间，cache hit可能继续泄露数据。撤权必须由每次读取的权威policy检查拦截；异步删除只是资源清理。

### 11.2 一致性级别与允许用途

- **Strong-authorized read**：权威ACL、revision状态和依赖版本在最终注入前完成校验；可用于满足其他科学门槛的受控用途。
- **Projection-lagged read**：异步投影尚未追平，但回源权威存储可完成校验；可读但须标记投影延迟。
- **Stale/unverifiable read**：ACL/依赖版本/状态任一无法确认；禁止作为当前有效证据注入。
- **Historical audit read**：读取固定旧revision用于审计，必须单独标注历史用途，并仍执行当前ACL。

不能将最终一致性、幂等消费或版本化缓存单独宣传为端到端强一致；强一致只在明确的权威边界内成立。

## 12. 需要保持显式未决的实现前提

1. Claim/Revision/Outbox是否落在同一权威数据库，当前规格尚未决定；若不在同一事务域，必须重新定义可靠提交协议。
2. ACL权威源是否支持可线性化的policy version读取，当前CMR文档没有证明；在此之前不能承诺撤权的零延迟传播。
3. dependency epoch是按tenant/domain全局、按依赖类型，还是按claim依赖闭包分层，需根据失效扇出与存储成本确定；但无论选哪种，读取必须能证明manifest依赖版本一致。
4. 消费者projection是否允许最终一致，必须按用途分级；高风险用途不能依赖未校验的异步投影。
5. 现有SQLite CMR是单进程参考实现，不能仅凭其本地锁、事务和LRU行为推导出多进程/多节点保证。

**本节结论：** 先定义权威边界和线性化点，再谈缓存和事件；Outbox解决数据库双写，不解决全系统原子性；handle不授予权限；撤权靠读取时权威闸门，不靠异步删缓存；任何无法证明版本一致的读取都不得伪装成当前有效因果证据。


## 13. 撤权与模型请求发送之间的 TOCTOU 边界

第10.1/10.3节把“请求发送前最后一次授权检查”列为注入闸门，但这还不足以定义严格的即时撤权：**最后一次检查与外部模型服务实际接收请求之间仍存在时间窗口**。如果撤权在检查后、请求发送前提交，单纯的二次读取仍可能出现竞态；如果请求已经被网关接纳或发送，外部服务也未必支持撤回已接收内容。

### 13.1 必须区分三个时间点

- **Authorization decision**：权威Policy服务对某个主体/用途/数据范围作出允许或拒绝的时点。
- **Request admission**：受控Gateway把一个具体模型请求登记为已获准进入发送队列的时点。
- **Provider receipt**：外部模型服务实际收到请求的时点。

三者不是同一个线性化点。系统最多能在自身Gateway边界上严格排序授权与请求接纳；除非Provider提供可验证的接收侧撤权/取消协议，否则不能把Gateway的决定描述成Provider侧的原子授权。

### 13.2 Admission与Dispatch必须是两个独立Fence

本节按后续统一状态/事务规范更新。裸状态`ADMITTED`已废弃，不得用于新schema、API、队列协议或审计事件。

请求生命周期至少区分：

`PREPARED → EVALUATED → [HUMAN_PENDING → APPROVAL_COMMITTED] → ADMISSION_COMMITTED → DISPATCH_COMMITTED → SENT / SEND_UNKNOWN → COMPLETED`

并保留`APPROVAL_REJECTED`、`CANCELLED`、`EXPIRED`、`QUARANTINED`和`FAILED_BEFORE_HANDOFF`等明确分支。

**Admission Gate**在权威串行化边界内：
1. 固定claim/revision/view、payload digest、subject、tenant/domain、purpose、route和完整epoch vector/ASC绑定；
2. 校验当前ACL、revision/dependency/trust/purpose/use-class等适用硬闸门；
3. 原子比较当前所需epoch并消费一次性admission nonce；
4. 持久化`ADMISSION_COMMITTED`。这只允许请求进入受控待派发状态，不是发送许可。

**Dispatch Gate**必须位于受控egress边界，并且紧贴实际handoff：
1. 再次核对请求未取消、未过期、未隔离，完整适用epoch仍新鲜，kill switch未触发；
2. 校验精确payload digest、provider route、dispatch nonce及必要的审批/ASC绑定；
3. 原子消费dispatch nonce并提交`DISPATCH_COMMITTED` / handoff intent；
4. 由唯一受控egress组件执行网络handoff，随后按证据记录`SENT`、`PROVIDER_ACK`或`SEND_UNKNOWN`。

不得存在从`ADMISSION_COMMITTED`直接到`SENT`的路径；普通worker不得仅凭队列可见性、缓存ALLOW或旧epoch向量发送。应用worker不应持有可绕过受控egress的provider凭据。

### 13.3 撤权与线性化语义

Admission与撤权必须在同一适用权威排序域中竞争；Dispatch与撤权也必须在最后受控egress边界有明确排序。仅“发送前再查一次ACL”不能消除检查与网络handoff之间的竞态。

- 撤权先于Admission Gate：拒绝`ADMISSION_COMMITTED`。
- Admission先于撤权，但撤权先于Dispatch Gate：拒绝`DISPATCH_COMMITTED`，并取消/隔离未派发请求。
- Dispatch Fence先于撤权：本地handoff可能继续，Provider receipt可能晚于撤权响应；不得承诺远程召回。
- 若撤权成功语义要求所有旧scope未派发请求均已不可发送，撤权必须等待相关待派发请求取消/隔离或egress临界区drain；超时返回`REVOCATION_PENDING`，不能伪称已完成。
- 已发送内容只能按Provider明确支持的取消/删除接口处理；缓存失效和OGM句柄撤销不能撤回Provider已接收内容。

### 13.4 Request / Dispatch Ledger

每次模型注入至少保留最小化审计记录：
- request_id、trace_id、session_run_id；
- subject、tenant/domain、purpose、sensitivity view；
- claim_id、revision_id、manifest_hash、dependency epoch及适用完整epoch vector/ASC digest；
- payload_hash、provider route、admission nonce、dispatch nonce；
- `PREPARED / EVALUATED / APPROVAL_COMMITTED / ADMISSION_COMMITTED / DISPATCH_COMMITTED / HANDOFF_INTENT_COMMITTED / SENT / PROVIDER_ACK / SEND_UNKNOWN / CANCELLED / EXPIRED / QUARANTINED / FAILED_BEFORE_HANDOFF`事件及单调序号；
- admission_decision_id、dispatch_attempt_id、provider request ID（若有）、撤权/取消原因、时间戳和保留策略元数据。

Ledger默认不保存完整敏感payload；payload仍按最小化、加密、访问控制和保留期限处理。`DISPATCH_COMMITTED`不是Provider receipt；`SEND_UNKNOWN`不得当作确定失败。

### 13.5 新增故障验收场景

| 场景 | 必须满足的结果 |
|---|---|
| 最后一次ACL读取后、Admission Gate前发生撤权 | 请求不得`ADMISSION_COMMITTED` |
| Admission已提交，Dispatch前发生撤权 | 请求不得`DISPATCH_COMMITTED`；按策略取消/隔离 |
| Dispatch Fence与撤权并发 | 权威egress排序决定唯一结果并记录不可召回边界 |
| worker读取旧队列快照并尝试发送 | 不能绕过受控egress及当前epoch/nonce校验 |
| worker在Fence后暂停或崩溃 | 旧worker不能绕过egress fencing；恢复时不盲目重复handoff |
| Provider超时但可能已收到请求 | 标记`SEND_UNKNOWN`；只有Provider幂等/receipt语义可证明时才自动重试 |
| Provider无幂等键/状态查询 | 不得盲目重试；转人工/策略审批或at-most-once处理 |
| route/payload digest在准入后变化 | Dispatch Gate拒绝 |
| egress authority不可用 | consequential dispatch fail closed |
| 已SENT后撤权 | 阻止后续请求，记录已发送内容不可保证召回 |

### 13.6 对既有规格的最终修正裁决

1. Request admission是进入受控待派发队列的本地线性化点，不是Provider receipt，也不授予发送许可。
2. 发送前必须通过独立Dispatch Fence；不得从`ADMISSION_COMMITTED`直接跳到`SENT`。
3. 实际网络handoff必须由受控egress完成；若Fence与实际网络调用之间仍可被无界暂停，系统只能承诺本地permit消费顺序，不能声称Provider侧原子撤权。
4. 撤权确认分别说明阻止新Admission、取消待派发请求、等待本地egress drain和Provider侧取消的保证等级。
5. Ledger是审计和恢复依据，不是科学证据、ACL权威源或Provider receipt的替代物。

### 13.7 参考资料与证据边界

- Microsoft Learn, *Idempotent Consumer pattern*：消息可重复投递；去重标记与本地副作用应原子提交；顺序需额外机制。https://learn.microsoft.com/en-us/azure/architecture/patterns/idempotent-consumer
- AWS Prescriptive Guidance, *Transactional outbox pattern*：业务更新和outbox事件应在同一事务内；消费者需要幂等处理重复事件，并明确通知顺序。https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/transactional-outbox.html

上述资料支持Outbox/Inbox与幂等消费边界，不直接证明本文Admission Fence的具体实现；Admission Fence是针对“授权检查—模型请求发送”竞态提出的ADGI设计约束，必须在未来通过并发故障注入验证。


## 14. Verifier runtime conformance boundary

The [Verifier Runtime Conformance and Adoption Proof Contract v1](causal-transportability-verifier-runtime-conformance-and-adoption-proof-v1.md) defines RCT/RLR/VERX and fleet adoption evidence. These runtime identities must bind to the existing Run identity (TraceID + SessionRunID) without conflating Claim, Revision, Run or Handle. A validation receipt is not a memory ACL decision, and OGM global entity identity does not establish that a verifier shared or loaded the same model context. Runtime conformance and memory authorization remain separate controls.
