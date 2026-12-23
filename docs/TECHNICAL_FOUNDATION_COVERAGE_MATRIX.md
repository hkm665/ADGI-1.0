# ADGI 技术基础知识全量覆盖矩阵

**版本**：Technical Foundation Coverage Matrix v1.0  
**性质**：课程总纲与缺口验收标准，不代表所有知识内容已完成导入或模型已掌握。

## 0. 总原则

ADGI 的基础知识不能只由 25 个概念卡片代表。该语料只是启动样本。真正的基础课程必须覆盖：概念、形式定义、完整语法、语义、运行时、标准库/API、工程流程、错误模式、安全边界、版本差异、兼容性、测试和真实工具验证。

每个子主题都要拆成可学习的知识原子；每个原子都应有正例、反例、边界样例、错误样例、练习任务和独立评测任务。只登记标题或链接不算课程完成。

## 1. 编程语言与运行时

### Python
- 语言基础：词法、语法、缩进、标识符、关键字、字面量、表达式、语句、运算符优先级。
- 类型与对象：数值、字符串、bytes、None、bool、list/tuple/dict/set、切片、可变性、身份/相等、哈希、拷贝。
- 控制流：if/elif/else、for/while、break/continue、match、推导式、生成器表达式。
- 函数：参数种类、默认值、可变参数、关键字参数、作用域、闭包、装饰器、递归、生成器、协程。
- 模块包：import机制、模块搜索路径、包、相对导入、循环导入、虚拟环境、pip、依赖锁定、构建发布。
- 面向对象：类、实例、继承、MRO、属性、描述符、dataclass、抽象基类、协议。
- 运行时：引用计数/垃圾回收、异常模型、上下文管理器、迭代协议、GIL及版本变化、线程/进程/asyncio。
- 标准库：pathlib、os、sys、subprocess、json、csv、sqlite3、re、datetime、logging、argparse、typing、collections、itertools、functools、concurrent.futures、socket、http。
- 工程：PEP 8、类型注解、pytest/unittest、mock、coverage、profiling、logging、wheel/sdist、pyproject.toml。
- 安全：pickle不可信输入、命令注入、路径穿越、依赖供应链、秘密管理、反序列化风险。
- 版本兼容：至少明确项目目标版本，记录语法/标准库/typing变更。

### JavaScript / ECMAScript
- 词法语法、表达式、语句、自动分号插入、严格模式。
- primitive/object、原型链、属性描述符、this、闭包、作用域、模块。
- coercion、相等、迭代器、生成器、Symbol、Proxy、Reflect。
- Promise、async/await、事件循环、任务/微任务、异常传播。
- 浏览器与 Node.js 运行时差异、DOM、事件、Fetch、Streams、Web Workers。
- 包管理、ESM/CJS、npm、lockfile、测试、调试、性能、内存。
- 安全：XSS、CSRF、原型污染、依赖投毒、eval风险、CSP。

### TypeScript
- 类型系统、结构类型、类型收窄、控制流分析、泛型、条件/映射/模板字面量类型。
- interface/type、联合/交叉、never/unknown/any、可空性、声明文件、模块解析。
- tsconfig、编译目标、装饰器状态、JS互操作、类型擦除。
- 类型测试、运行时校验区别、边界和不可信数据校验。

### C
- 翻译阶段、预处理器、声明/定义、类型系统、表达式和整数提升。
- 数组/指针/函数指针、结构体/联合体/枚举、内存布局、对齐、位运算。
- 存储期、作用域、链接、生命周期、动态分配、所有权约定。
- 未定义/未指定/实现定义行为、严格别名、整数溢出、数据竞争。
- 标准库、文件I/O、错误处理、编译/链接、ABI、调试、sanitizers。
- 安全：缓冲区溢出、use-after-free、double-free、格式化字符串、整数截断。

### C++
- C++版本演进；对象模型、值类别、生命周期、构造/析构、拷贝/移动。
- RAII、智能指针、所有权、异常安全、模板、概念、泛型算法。
- STL容器/迭代器/算法、ranges、lambda、constexpr、模块。
- 并发内存模型、原子、锁、线程、协程、数据竞争。
- ABI、ODR、编译/链接、CMake、包管理、测试、sanitizers。
- 未定义行为、悬垂引用、迭代器失效、模板错误和性能陷阱。

### Java / JVM
- 语法、类型、泛型、异常、注解、反射、集合、Stream、I/O、NIO。
- JVM字节码、类加载、验证、运行时数据区、GC、JIT、内存模型。
- 并发、锁、volatile、原子类、Executor、CompletableFuture。
- 模块、构建工具、依赖管理、测试、日志、诊断、性能。
- Java SE 与具体 JDK 发行版/许可的区分；版本和兼容性。

### Go
- 声明、类型、方法、接口、组合、泛型、错误处理、defer、panic/recover。
- slice/map/channel、内存模型、goroutine、select、context、同步原语。
- 包、模块、版本、工具链、go test/vet/race、性能分析。
- 并发泄漏、数据竞争、nil接口、slice共享底层数组、错误包装。

### Rust
- 所有权、移动、借用、生命周期、可变性、别名规则。
- struct/enum、模式匹配、trait、泛型、trait object、生命周期省略。
- Result/Option、错误传播、迭代器、闭包、智能指针、unsafe边界。
- Send/Sync、线程、async/await、Pin、Future。
- Cargo、crate、feature、测试、文档、clippy、rustfmt。
- 内存安全保证的范围和 unsafe 的责任边界。

### Java之外的语言扩展
- C#/.NET：CLR、类型系统、LINQ、async、GC、NuGet、安全和版本。
- Kotlin：JVM互操作、空安全、协程、泛型和构建。
- Swift：值/引用语义、ARC、协议、并发、平台API。
- PHP、Ruby、R：运行时、包生态、常见服务端/数据分析模式。
- Bash/POSIX Shell：语法、变量、展开、引用、管道、退出码、信号、陷阱、脚本安全。
- 汇编与机器基础：寄存器、栈、调用约定、指令集、ABI、链接。

## 2. 数据、查询与存储

### SQL通用基础
- 关系模型、集合语义、NULL三值逻辑、数据类型、表达式。
- DDL/DML/DQL/DCL/TCL；约束、主外键、唯一、检查、默认值。
- SELECT、过滤、排序、分页、JOIN、子查询、集合运算、CTE、递归CTE。
- 聚合、分组、窗口函数、CASE、NULL处理、日期时间、字符串、数值精度。
- INSERT/UPDATE/DELETE、MERGE方言差异、RETURNING。
- 事务、ACID、隔离级别、锁、死锁、MVCC、并发异常。
- 索引、B-tree/hash/GIN/GiST等、执行计划、统计信息、优化器。
- 权限、角色、视图、存储过程、触发器、迁移、备份恢复、审计。
- SQL注入、最小权限、参数化查询、敏感数据保护。

### 数据库产品与数据工程
- SQLite、PostgreSQL、MySQL/MariaDB、SQL Server、Oracle的方言差异和版本。
- OLTP/OLAP、范式、反范式、数据仓库、星型模型、维度建模。
- Redis/key-value、文档数据库、列族、图数据库、搜索引擎。
- CDC、ETL/ELT、批流处理、消息队列、幂等、重试、数据质量。
- 分布式一致性、复制、分片、故障恢复、备份演练。
- 文件格式：CSV、JSON、JSONL、Parquet、Avro、Arrow；编码、压缩、schema演进。

## 3. 数据结构、算法与数学基础
- 复杂度：时间/空间、最坏/平均/摊还、渐近符号。
- 数组、链表、栈、队列、双端队列、哈希表、堆、优先队列。
- 树、二叉搜索树、平衡树、Trie、并查集、线段树、Fenwick树。
- 图：表示、遍历、连通性、拓扑排序、最短路径、最小生成树、网络流基础。
- 排序、搜索、双指针、滑动窗口、前缀和、二分、回溯、分治、贪心、动态规划。
- 字符串算法、正则表达式基础、位运算、随机算法。
- 正确性证明、不变量、边界分析、反例构造、测试复杂度。
- 离散数学：集合、关系、函数、逻辑、证明、组合、图论。
- 线性代数、概率统计、微积分、数值误差、优化基础。
- 算法选择的输入规模、数据分布、内存和延迟约束。

## 4. 计算机系统与基础设施
- 数字表示、二进制/十六进制、补码、浮点数IEEE 754、编码、端序。
- CPU、指令执行、缓存层次、内存、虚拟内存、分页、TLB。
- 进程/线程、调度、上下文切换、同步、死锁、竞争、IPC。
- 文件系统、目录、权限、inode、链接、挂载、缓存、日志、崩溃一致性。
- 操作系统调用、用户/内核态、信号、设备、驱动基础。
- 编译器、解释器、词法/语法/语义分析、IR、优化、链接、加载。
- 容器、虚拟机、namespace/cgroup、镜像、资源限制。
- 网络分层、以太网、ARP、IP、CIDR、路由、NAT、DNS、DHCP。
- TCP/UDP、拥塞控制、TLS、证书、HTTP/1.1/2/3、WebSocket、QUIC。
- Linux管理、systemd、日志、进程诊断、资源监控、权限与用户。
- 云计算基础、对象存储、负载均衡、弹性伸缩、区域/可用区、灾备。

## 5. 软件工程与交付
- 需求分析、规格、架构、模块边界、接口契约、状态机、错误模型。
- 可读性、模块化、SOLID适用边界、设计模式、重构、技术债。
- Git对象模型、commit/tree/blob/ref、分支、merge/rebase、冲突、tag、签名。
- Shell、Make、构建系统、依赖锁定、语义化版本、发布、回滚。
- 单元/集成/端到端/契约/属性/模糊/负载/压力/混沌测试。
- 测试数据设计、mock边界、覆盖率局限、回归、可复现性。
- CI/CD、制品、环境隔离、供应链、SBOM、签名、可追溯发布。
- 日志、指标、追踪、告警、SLO/SLI、事故响应、根因分析。
- API设计、REST、RPC、GraphQL、OpenAPI、版本兼容、幂等。
- 并发、分布式系统、重试、超时、熔断、限流、最终一致性。

## 6. 安全与隐私
- 威胁建模、攻击面、信任边界、最小权限、纵深防御。
- 认证/授权、会话、OAuth 2.0/OIDC、密钥管理、证书、密码哈希。
- 输入验证、输出编码、SQL注入、XSS、CSRF、SSRF、路径穿越、命令注入。
- 缓冲区错误、内存安全、反序列化、竞态、权限提升。
- TLS、加密基础、哈希、签名、随机数、密钥轮换。
- 依赖漏洞、恶意包、构建投毒、CI凭证、制品完整性。
- 隐私最小化、保留期限、脱敏、访问审计、数据分类。
- 安全编码、漏洞修复验证、CVE/CWE/CVSS理解；不把扫描器结果当作安全证明。

## 7. 格式、协议与办公文件
- JSON：RFC 8259、类型、编码、重复键处理、schema、序列化边界。
- XML：命名空间、DTD、XSD、XPath、XSLT、实体扩展风险、XXE防护。
- YAML：版本、缩进、标量解析、锚点/别名、重复键、标签、安全加载。
- CSV：RFC 4180常见约定、编码、引号、换行、转义、公式注入。
- Markdown：CommonMark/GFM差异、链接、表格、代码块、安全渲染。
- HTML：语义结构、表单、DOM、可访问性、表单安全。
- CSS：级联、继承、优先级、盒模型、布局、响应式、层叠层。
- HTTP：方法、状态码、头、缓存、内容协商、Cookie、CORS。
- URI/URL、MIME、UTF-8、Unicode规范化、时区、日期格式。
- Word/DOCX：OOXML包结构、段落、表格、样式、编号、页眉页脚、批注、修订、图片和关系。
- Excel/XLSX：工作簿/工作表、单元格、公式、引用、名称、数据验证、透视表、格式、日期序列、计算引擎差异。
- PowerPoint/PPTX：演示文稿结构、母版、版式、占位符、形状、图表、备注、媒体、关系。
- PDF：对象、页面树、字体、文本提取、表单、注释、标签结构、签名、加密、OCR、固定版式与可访问性。
- 文件转换：格式损失、字体替换、公式重算、页码/布局验证、打开后复核。

## 8. AI与机器学习基础（技术底座必备）
- 线性代数、概率统计、信息论、优化、数值稳定性。
- 监督/无监督/自监督/强化学习；训练、验证、测试分离。
- 线性/逻辑回归、树模型、集成学习、聚类、降维。
- 神经网络、反向传播、损失函数、优化器、正则化、初始化。
- Transformer、注意力、位置编码、tokenization、embedding。
- 预训练、微调、指令微调、偏好优化、蒸馏、量化、推理。
- 数据治理、数据去重、污染/泄漏、偏差、合成数据局限。
- RAG、向量检索、BM25、重排、上下文构建、引用和来源追踪。
- Agent工具调用、规划、状态、记忆、权限、安全、失败恢复。
- 评测：准确率、召回率、F1、校准、鲁棒性、迁移、工具成功率、人工评估。
- 模型安全：提示注入、数据外泄、工具滥用、越权、沙箱。
- 必须清晰区分检索知识、符号执行、监督学习、参数训练和通用推理能力。

## 9. 中文与国际化工程
- UTF-8/UTF-16、Unicode码点/字素/字节、规范化、组合字符。
- 中英文分词、标点、全半角、繁简、排序、大小写、区域格式。
- 时区、夏令时、货币、数字、日期、语言标签和本地化。
- 文件名、路径、终端、数据库排序规则和跨平台编码陷阱。

## 10. 每个知识原子的强制数据结构

必须具有：
`id, domain, subdomain, topic, version_scope, prerequisites, concept, formal_rules, syntax_or_schema, examples, counterexamples, boundary_cases, failure_modes, security_notes, compatibility_notes, practice_tasks, expected_outputs, evaluation_rubric, source_url, source_version, source_license, source_hash, attribution, split, review_status`。

不得只有一段自然语言简介。对于语言/协议/文件格式，至少包含可解析语法或规范约束；对于算法，包含前置条件、正确性依据、复杂度和反例；对于系统机制，包含状态/时序/资源边界；对于安全，包含威胁模型、错误模式和缓解措施。

## 11. 完整性门禁
- 覆盖矩阵每一项必须有状态：`not_started / source_mapped / ingested / task_generated / trained / independently_verified / mastered`。
- `mastered` 必须有跨模板 holdout、真实工具验证和无重大回归证据。
- 不能以文档页数、向量数量、训练步数或训练集准确率替代能力。
- 对标准/语言版本变化建立版本矩阵；旧版本不能被最新文档悄悄覆盖。
- 关键主题必须有至少一套合法、非法、边界、恶意输入和跨域组合测试。
- 高风险主题（内存、并发、事务、权限、网络、安全、数据格式）未通过专项门禁，不得让 Agent 自动执行相关高风险操作。
- 对不确定、版本未知、来源不明的知识必须允许 abstain / request clarification，禁止编造规范。
