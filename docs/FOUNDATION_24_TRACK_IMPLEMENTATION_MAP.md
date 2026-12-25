# ADGI 技术基础 24 轨道实施映射与缺口台账

> **历史快照（2026-12-25）：** 本台账以 PR #2 当时的分支代码为基线。它用于回顾 24 个技术能力轨道的系统级覆盖，不是当前 Native Transformer 的架构、预训练语料或模型能力验收清单。使用前必须按当前代码重新核对每个状态。

**基线**：PR #2 当前分支；以实际仓库代码为准。  
**用途**：把《ADGI 技术基础能力训练总纲》的 24 轨道映射到现有架构，不另起一套系统。  
**状态定义**：  
- `PARTIAL`：已有可运行模块/测试，但覆盖不完整，不能称为掌握。
- `SCAFFOLD`：有数据/接口/流程骨架，没有对应领域的独立 oracle 和有效训练闭环。
- `MISSING`：未发现足以支撑该轨道的领域能力实现。
- `MASTERED`：本表不授予任何轨道此状态；必须逐项有独立未见任务、真实工具执行、边界/安全测试和重载证据。

## 1. 24 轨道现状映射

| # | 轨道 | 现有架构落点（代码证据） | 当前状态 | 最大缺口 / 下一项可验收工作 |
|---:|---|---|---|---|
| 1 | 数学与逻辑 | `problem_engine.py`、`dsl.py`、`synthesis.py`、`verifier.py`、`model_diagnostics.py` | PARTIAL | 补证明义务/不变量、数值误差、概率统计与复杂度任务；每类配独立可计算 oracle。 |
| 2 | 编程语言共同基础 | `language_core.py`、`grammar_induction.py`、`natural_language.py`、`nested_structure.py` | PARTIAL | 增加 lexer/AST/type/evaluation/exception/module 任务，不能把中文语义建模等同于通用编译器知识。 |
| 3 | Python | `foundation_oracles.py` 的 AST/compile 真实语法编译 oracle、`foundation_skill_synthesizer.py`、`foundation_skill_runtime.py` | SCAFFOLD | 已能真实编译但不执行 Python 源码；仍需受隔离的执行沙箱、标准库/并发/typing/资源生命周期 oracle；rule synthesizer 只归纳 JSON payload validator。 |
| 4 | JavaScript/TypeScript | 暂无领域专属 Runtime/oracle | MISSING | 建立 Node/TS 版本固定的编译与执行 oracle；覆盖事件循环、类型擦除、模块和运行时校验。 |
| 5 | C/C++ | 暂无领域专属 Runtime/oracle | MISSING | 建立编译器矩阵与 sanitizer 任务；隔离执行，覆盖生命周期、UB、别名、ABI 和并发。 |
| 6 | Java/JVM | 暂无领域专属 Runtime/oracle | MISSING | 建立 JDK/JVM 固定版本的编译/执行/诊断任务，覆盖内存模型、GC、JIT、类加载。 |
| 7 | Go/Rust | 暂无领域专属 Runtime/oracle | MISSING | 建立 Go race/vet 与 Rust cargo/clippy/test 工具链 oracle，覆盖取消、所有权、生命周期、Send/Sync。 |
| 8 | 数据结构与算法 | `synthesis.py`、`verifier.py`、`problem_engine.py`、`structure_competition.py` | PARTIAL | 扩展图/树/堆/并查集/DP/复杂度证明；以穷举小规模 oracle 和性质测试判定。 |
| 9 | 数据库与 SQL | `foundation_oracles.py` 的 SQLite 内存数据库、只读 SELECT、authorizer 白名单、VM 步数/结果行预算 | SCAFFOLD | 已有真实 SELECT 结果 oracle；尚无事务隔离/锁/死锁/索引计划/迁移回滚训练，再扩展 PostgreSQL。 |
| 10 | 操作系统 | 暂无 OS 专属任务执行器 | MISSING | 建 Linux 容器化实验任务，覆盖进程、线程、文件描述符、权限、内存和信号。 |
| 11 | 网络与协议 | 暂无协议级任务 oracle | MISSING | 建离线协议样本/本地 loopback 服务 oracle，覆盖 TCP/DNS/TLS/HTTP/超时/重试语义。 |
| 12 | 文件与数据格式 | `foundation_oracles.py` 的严格 JSON parser（拒绝重复键和 NaN/Infinity）、corpus/task JSON 契约 | PARTIAL | 扩展 Unicode、CSV/XML/YAML/ZIP/PDF/OOXML；每种格式用真实 parser/writer 做 round-trip 和恶意边界测试。 |
| 13 | 安全与隐私 | `foundation_skill_runtime.py` 白名单执行、`runtime.py` 权限/策略边界、`foundation_skill_ledger.py` 审计 | PARTIAL | 建威胁模型任务、注入/越权/路径穿越/供应链测试；验证拒绝路径和证据留存。 |
| 14 | Git/构建/依赖 | GitHub 仓库/PR/CI 工作流及版本化提交流程 | PARTIAL | 建 Git 对象/冲突/rebase/bisect/依赖锁定/SBOM 任务；用临时仓库和真实 Git CLI 判分。 |
| 15 | 测试与质量 | `tests/`、`.github/workflows/adgi-tests.yml`、`system_validation.py` | PARTIAL | 增加 Hypothesis 属性测试、mutation/fuzz、测试污染和 flaky 检测；记录分母、种子和缩减样本。 |
| 16 | 调试与可观测性 | `architecture_audit.py`、`system_validation.py`、Runtime 报告与审计记录 | PARTIAL | 增加日志/trace/profiling/资源预算任务；从症状到根因必须由复现和回归证明。 |
| 17 | 分布式系统 | 暂无分布式一致性/故障注入学习闭环 | MISSING | 建多进程模拟器和故障注入任务，覆盖幂等、重复投递、乱序、分区、补偿和恢复。 |
| 18 | 云原生 | 暂无容器/Kubernetes 专属验证器 | MISSING | 建 OCI 镜像与 Kubernetes manifest 校验/本地集群实验；覆盖探针、资源、RBAC、网络策略。 |
| 19 | 软件架构 | `runtime.py`、`capability_registry.py`、`architecture_audit.py` | PARTIAL | 增加契约演进、依赖倒置、事件驱动、DDD、迁移策略的架构决策任务；用依赖图和兼容性测试判定。 |
| 20 | AI/ML | `induced_*`、`adaptive_representation.py`、`autonomous_discovery.py`、ACS 实验体系 | PARTIAL | 不把现有结构归纳/实验报告当通用通用神经模型训练；补数据泄漏、校准、分布偏移、模型评估和可复现实验。 |
| 21 | RAG/Agent | `language_provider.py` + Runtime capability/policy boundary | PARTIAL | 已新增 OpenAI-compatible HTTP Provider 适配器与结构化语义 frame 契约；尚未配置真实模型凭证/服务，也无完整 RAG 检索链；补真实模型端到端语言基准、来源过滤、引用验证、工具权限和注入攻击测试。 |
| 22 | 工程交付 | `runtime.py`、`system_validation.py`、CI、PR Draft/冻结流程 | PARTIAL | 补需求—契约—实现—验收—发布—回滚—事故复盘全链条和 SLO 证据。 |
| 23 | 数据工程 | `foundation_task_generation.py`、`foundation_scenario_adapter.py`、`foundation_corpus.py`、license/provenance gates | PARTIAL | 补来源同步、schema 版本、血缘、增量重跑、质量分布、回填和跨 split 家族泄漏检测。 |
| 24 | 文档与办公自动化 | 尚无 Office/PDF 完整解析与写回验证闭环 | MISSING | 建 DOCX/XLSX/PPTX/PDF 真实读写 oracle，覆盖公式、样式、表格、分页、OOXML 和损坏检测。 |

## 2. 当前已经实际落地的基础框架

1. **数据入口**：课程和工程场景分别经 adapter 转换为统一任务候选；来源版本、记录哈希、许可证证据和 split family 进入门禁。
2. **质量门**：重复、字段契约、许可证、专家审查、独立验证、负例、SYNTHESIS_INPUT 血缘和 sealed custody 分开处理；零 eligible 不得报告为参数训练通过。
3. **技能产物**：FoundationSkill 采用声明式技能账本，含版本、父版本、证据、事件链、晋级、回滚、撤销。
4. **账本信任**：验证证据与事件快照分离；晋级状态必须由验证事件和晋级/回滚事件共同证明；外部 HMAC anchor 可由 Runtime 强制验证。
5. **执行边界**：Runtime 只执行已晋级、哈希验证的声明式算子；没有从技能 artifact 加载任意代码的通道。
6. **首个有界规则合成器**：只读 SYNTHESIS_INPUT 的 JSON payload validator 归纳器；VALIDATION 仅作筛选；SEALED_TEST 不接受、不读取；无自动晋级。
7. **语言理解层**：已新增 OpenAI-compatible HTTP Provider 适配器，支持远程 HTTPS API 和本地 Ollama/vLLM 兼容 endpoint；返回结构化语义 frame（言语行为、目标、实体、关系、约束、时间、指代、歧义和追问）。但当前没有配置真实 Provider/密钥，状态仍为 LIVE_PROVIDER_NOT_CONFIGURED；未配置时明确 unavailable。
8. **真实工具 oracle 起步**：JSON 使用严格标准库解析；Python 使用 AST + compile 做语法编译（明确不执行源代码）；SQLite 使用内存数据库执行只读 SELECT，并用 authorizer、VM 步数和结果行数限制副作用与资源。

## 3. 不允许混淆的能力状态

| 状态 | 必须具备的证据 | 当前可否据此宣称“掌握” |
|---|---|---|
| SOURCE_REGISTERED | 来源 URL、版本/commit、许可证状态 | 否 |
| KNOWLEDGE_AUTHORED | 原创概念、规则、正反例、边界和来源锚点 | 否 |
| TASK_GENERATED | 明确输入、输出、约束、难度、split family | 否 |
| SYNTHESIS_INPUT_INGESTED | 仅 SYNTHESIS_INPUT、来源/内容哈希和许可门通过 | 否 |
| CANDIDATE_INDUCED | 源示例血缘、生成器版本、可执行候选 | 否 |
| VALIDATION_SCREENED | 未见 VALIDATION 结果和失败样本 | 否 |
| INDEPENDENTLY_VERIFIED | 独立 oracle、负例、审查身份分离和可复算证据 | 否 |
| SEALED_EVALUATED | 外部 custodian、一次性解封、冻结 SHA 和未见组合 | 仅支持限定任务族结论 |
| PROMOTED | 以上门槛通过 + 人工审批 + 可回滚版本 | 仅支持该有界技能的部署声明 |
| MASTERED | 多来源、多任务、多难度、跨版本/跨域迁移、独立复测均通过 | 尚未授予任何轨道 |

## 4. 分阶段大批量实施顺序

### Wave A — 建立真实工具闭环（先做）
- JSON：标准库解析 + schema oracle + 正反例 + 嵌套/边界/恶意输入。
- Python：当前只做 AST/compile 语法 oracle；下一步固定 Python 版本、临时工作目录、受限子进程/容器沙箱；禁止把任意训练样本直接当可信代码执行。
- SQLite：已有每任务独立内存数据库和只读查询；下一步增加事务/锁/迁移/回滚 oracle。
- 将 oracle 输出保存为不可变 validation report；规则合成器与判卷器身份分离。
- 只有这三个轨道形成完整的 SYNTHESIS_INPUT→candidate→VALIDATION→independent oracle→expert review→promotion/rollback 后，才扩展其他领域。

### Wave B — 系统基础与工程诊断
- 算法/数据结构、Linux/进程线程、网络协议、Git/构建/依赖。
- 每个轨道先构造最小可运行 oracle，再扩任务，不以文档条数作为完成度。

### Wave C — 语言/平台矩阵
- JS/TS、C/C++、Java/JVM、Go/Rust；固定工具链版本，建立编译/执行/诊断矩阵。

### Wave D — 安全、分布式、云原生、办公格式、AI/ML/RAG
- 以真实故障、攻击边界、跨域组合任务为主，采用独立测试和可复现运行环境。

## 5. 全轨道统一验收

每个概念原子至少包含：定义/适用前提、正例、反例、易混淆项、代码/配置/日志、运行预测、实现或修复、失败归因、测试、边界/安全、版本差异、跨域迁移。

每条轨道按 L0–L7 报告；每个层级至少有独立任务族。指标必须分任务族报告 exact match、执行通过率、缺陷检出率、修复成功率、安全误报/漏报、拒答/不确定性校准、跨版本回归。任何数据量增长不得自动提升轨道状态。

**重要声明**：当前语料仍远未达到 10k/3M 目标；本表是现有架构落点和缺口，不是覆盖完成、参数训练完成或 AGI 能力声明。
