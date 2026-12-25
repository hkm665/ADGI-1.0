# 全面知识覆盖与质量升级要求（A + P1 架构约束）

> **历史系统架构补充（2026-12-25）：** A+P1 描述的是早期 ADGI Runtime 的控制与权限边界，不是当前 Native Transformer 的模型架构或预训练状态。24 个轨道仍是长期能力覆盖矩阵，不是基础语言模型的预训练语料规模目标。

本文件是技术基础知识与能力评测的强制补充。ADGI 的目标包含真实自然语言理解；24 个轨道是覆盖矩阵，不是通用神经模型预训练计划。

## 1. 能力架构边界

- ADGI 采用混合智能架构：外部 LLM 提供开放域语言理解/生成与潜在稠密表示；ADGI 保有可检查语义图、上下文/记忆、规则推理、证据、权限、工具执行和审计。不得把系统目标缩减为纯符号判定器。
- 外部 LLM Provider 负责自然语言语义理解与生成候选，输出必须包含结构化语义 frame；ADGI Runtime 独立验证 capability、schema、permission、policy 和用户确认。模型不能直接执行工具。
- 内部允许从有来源哈希的正反例合成有界声明式规则技能；它不更新通用模型参数，不生成模型 checkpoint。
- 现有字符级 BIO 感知机是中文技术跨度标注的窄任务组件，不代表通用语义理解；开放域语言理解必须依赖实际接通并验收的语言模型 Provider。
- Native Transformer 已有研究级 pilot 参数训练记录，但既有 2 层 pilot 未通过语言质量验收；12 层基础模型尚未完成验收，不存在生产可用 checkpoint。数学/因果模型、外部 Provider 能力与内部神经模型能力必须分开报告。

## 2. 全面性标准

逐项拆解成知识原子并记录状态和证据，至少覆盖：
- Python、JavaScript/ECMAScript、TypeScript、C、C++、Java/JVM、Go、Rust；逐步覆盖 C#/.NET、Kotlin、Swift、PHP、Ruby、R、Shell、汇编基础。
- SQL 标准与 SQLite、PostgreSQL、MySQL 等数据库方言；关系/NoSQL/缓存/搜索/数据仓库/数据工程。
- 数据结构、算法、离散数学、线性代数、概率统计、数值计算。
- 操作系统、计算机组成、编译器、运行时、内存、并发、文件系统、Linux、容器。
- 网络分层、TCP/IP、DNS、TLS、HTTP/1.1/2/3、QUIC、WebSocket、API 协议。
- 软件工程、架构、Git、Shell、构建、测试、CI/CD、可观测性、分布式系统、运维。
- 网络安全、应用安全、内存安全、身份权限、密码学基础、供应链和隐私。
- JSON/XML/YAML/CSV/Markdown/HTML/CSS/Unicode/HTTP 等格式和协议。
- Word/DOCX、Excel/XLSX、PowerPoint/PPTX、PDF 的结构、解析、生成、公式、样式、关系和验证。
- AI/ML 数学基础、经典机器学习、神经网络、Transformer、RAG、Agent、评测和安全。此项是知识/评测覆盖，不代表 ADGI 内部正在训练这些模型。

## 3. 权威来源与许可

逐个来源固定官方文档、规范、教程、参考手册、标准库/API 文档、迁移指南和安全公告版本，保留源 URL、版本、发布日期、许可证、文件哈希、抓取时间、归属和转换记录。

公开可访问不等于训练或再分发权利。对权利不明、标准组织或专有资料，只保留链接和原创解释；每个源文件单独检查许可证，不能把整个网站视为单一许可。

## 4. 领域深度与反例

每门语言覆盖语法、类型、表达式、作用域/生命周期、异常、模块、标准库、运行时、并发、I/O、测试、调试、性能、构建发布、版本迁移和安全风险。
每种数据库覆盖 SQL 语义、事务隔离、锁/MVCC、索引、执行计划、约束、备份恢复、权限审计、方言差异和故障恢复。
每种格式覆盖正式语法/Schema、编码、合法/非法输入、边界值、重复字段/键、扩展机制、互操作性、安全解析和真实 parser 测试。
每项算法覆盖前置条件、正确性依据、不变量、时间/空间复杂度、极端输入、反例、实现和测试。
每项系统机制覆盖状态模型、时序、资源边界、并发影响、失败模式、恢复路径和观测方法。

## 5. 任务数据与规则合成

- 语料分为 SYNTHESIS_INPUT、VALIDATION、SEALED_TEST；切分按概念族、题型族、代码模板族、文档来源和 split family 执行。
- SYNTHESIS_INPUT 仅用于合成候选规则，不代表模型参数训练。
- VALIDATION 必须是未见 family；其 run ID、数据哈希、报告哈希、工具版本和样本数不可变记录。
- SEALED_TEST 由独立 custodian 保管；不得进入合成、调参或普通 Runtime 查询。
- 每个知识点至少有解释、识别、生成、执行/预测、debug、边界/反例、跨域迁移任务。
- 自动生成数据只能作为辅助；关键概念必须由权威来源核对并经人工或高可信规则审阅。
- 答案必须由真实解释器、编译器、数据库、schema validator 或独立参考实现核验。
- 保存错误样本、修订历史、oracle 版本、数据哈希、评测报告和规则 artifact 版本；不保存不存在的模型 checkpoint。

## 6. 能力状态

`not_started -> source_mapped -> ingested -> task_generated -> rule_candidate_synthesized -> validation_screened -> independently_verified -> human_approved -> capability_deployed`

不得把 parser 通过、检索命中、候选生成或数据入库标记为 capability_deployed。对超出覆盖、版本不明或有多种合理解释的情况，必须拒绝/表达不确定。

## 7. 执行纪律

先建立来源与覆盖矩阵，再逐领域构建真实 oracle。JSON、Python compile、SQLite read-only 是首批起点，不代表 Python 执行或 SQL 全能力完成。每个阶段提交真实代码、任务、独立验证和回归证据。不得只交计划、只扩文档目录，也不得声称 ADGI 内部通用模型已训练。
