# ADGI 技术基础知识与能力评测：研发执行基线

> **历史架构说明（2026-12-25）：** 本文的 A+P1 是早期系统运行时/控制层架构决策，不再定义 ADGI 当前的神经语言模型架构。当前 Native Transformer 已有预训练代码与研究级训练记录；此前 2 层 pilot 的生成质量未通过验收，12 层基础模型仍须完成真实训练和双语质量验收。不能再把内部神经训练状态笼统写成“从未训练”或把研究 checkpoint 当成合格模型。

**架构决策：A + P1。** ADGI 自身是符号化控制、验证、权限、执行和审计系统；不建设通用稠密向量表示空间，不声称内部训练了通用神经模型。语言理解/自然语言候选生成由可插拔外部 LLM Provider 提供，Provider 输出只作为不可信 intent draft。

## 1. 能力边界

- **语言理解层（必须交付）**：通过真实可运行的 LLM Provider 处理开放域自然语言，输出 speech act、user goal、entities、relations、constraints、temporal context、coreferences、ambiguities、clarification questions 和 response draft。外部模型的稠密表示由模型本身承载；ADGI 不必重复训练一个小型 embedding 模型，但必须保留可检查的语义结构并进行独立落地与校验。
- **ADGI 自主认知/控制层**：负责多轮上下文与长期记忆、语义图和指代/时间解析、事实与证据核验、任务规划、权限与策略判定、工具执行、拒绝、安全边界、反馈学习、审计和回滚。
- **内部规则合成**：允许从带来源哈希的正反例中合成有界、声明式规则/技能候选；这不是神经网络参数训练，也不产生模型 checkpoint。
- **窄任务参数化组件**：现有字符级 BIO 感知机仅用于中文技术跨度标注；不具备通用语义理解、稠密 embedding 或跨领域知识表示能力。
- **数学/因果模型**：代码中的 model 可以表示可检验的结构假设/状态模型，不得把它误称为神经语言模型。

Native Transformer 已进行过研究级参数训练并产生过 pilot checkpoint，但此前 2 层 pilot 的生成质量不合格；当前 12 层 bootstrap 尚未通过能力验收，也没有生产可用 checkpoint。真实 Provider 与内部 Native Transformer 的能力必须分别报告；外部 Provider 接通不等于内部模型已掌握语言能力。

## 2. 知识对象与来源

每个知识单元至少保存：
`knowledge_id, domain, topic, concept, rules, examples, counterexamples, prerequisites, source_provenance, version, confidence, capability_status, evaluation_evidence`。

知识入库不等于能力具备。公开可访问不等于授权复用；保留源 URL、版本/commit、许可证、证据 URL、文件哈希、抓取时间、归属和转换记录。

## 3. 端到端能力闭环

1. `foundation_curriculum_ingest`：来源、许可证、版本和知识对象校验；
2. `foundation_task_generate`：生成解释、识别、预测、生成、诊断、修复和迁移任务；
3. `foundation_oracle_run`：使用真实 JSON parser、Python compiler、SQLite 等工具获得可复算结果；
4. `foundation_skill_synthesize_candidate`：仅从 SYNTHESIS_INPUT 示例合成声明式规则候选；
5. `foundation_skill_screen_validation`：仅使用与来源示例 family 不重叠的 VALIDATION 进行筛选；
6. 独立 oracle 对候选执行独立判定，保存 run ID、工具/版本、输入集哈希、报告哈希和正反例；
7. 领域专家审查规范性与适用边界；
8. 人工审批后才可 promotion；任何技能可撤销、回滚；
9. Runtime 只加载哈希验证且已晋级的声明式技能。

SEALED_TEST 不进入规则合成或调参。当前本地 held-out 不等于外部独立盲测；盲测声明必须有独立 custodian 和外部锚。

## 4. Provider 配置与语言理解验收

环境变量：
- `ADGI_LLM_API_BASE`：OpenAI-compatible API 根地址；例如本地 Ollama 的 `http://127.0.0.1:11434/v1`，或远程 HTTPS endpoint。
- `ADGI_LLM_MODEL`：实际部署的模型名。
- `ADGI_LLM_API_KEY`：远程服务密钥，仅从环境变量读取；不得提交到仓库。loopback 本地模型可不设置。
- `ADGI_LLM_PROVIDER`：可选供应商标签。
- `ADGI_LLM_TIMEOUT_SECONDS`：可选超时，默认 30 秒。

适配器使用标准库 HTTP 客户端，调用 `/chat/completions` 并要求 JSON 结构化输出。当前只实现适配协议和 Mock/本地 HTTP 测试；尚未在本项目运行环境配置真实模型、密钥或完成真实模型端到端验收，因此 P1 状态为 **ADAPTER_IMPLEMENTED / LIVE_PROVIDER_NOT_CONFIGURED**，不得写成“已接入模型”。

语言理解验收不能只看能否返回 operation_hint。必须用真实模型测试：多轮上下文、中文口语、省略/指代、否定与反事实、问题/命令/陈述区分、时间约束、多个实体关系、歧义追问、跨句修正、工具意图与不应执行意图。要求记录语义 frame、错误类别、置信/拒答和模型版本。

## 5. 当前真实工具覆盖

- JSON：严格标准库解析，拒绝重复键和 NaN/Infinity。
- Python：AST + compile 语法检查；明确不执行源代码。
- SQLite：内存数据库只读 SELECT，authorizer 白名单、VM 步数和结果行数预算。
- 还未实现：隔离 Python 执行、SQLite 事务/锁/迁移回滚、JS/TS、C/C++、Java、Go/Rust、操作系统/网络/云原生/Office 等完整工具链。

## 6. 验收指标

按领域/任务族分别报告：知识覆盖、规则候选正确率、独立 oracle 通过率、反例拒绝率、未见 family 迁移率、误接受/误拒绝、修复成功率、安全拒绝准确率、证据完整率和回滚成功率。不得用语料条数、检索命中、编译成功或单次执行成功替代能力结论。

## 7. 执行顺序

**Wave A：** JSON / Python compile / SQLite read-only oracle；补 validation run 绑定、真实独立 oracle 和隔离执行边界。  
**Wave B：** Python 受限执行沙箱、SQLite 事务/锁/迁移回滚、Git/构建/依赖、数据结构与算法。  
**Wave C：** JS/TS、C/C++、Java/JVM、Go/Rust，固定工具链版本并建立真实编译/测试 oracle。  
**Wave D：** OS、网络、安全、分布式、云原生、Office 格式、AI/ML/RAG 的领域级 oracle 与迁移任务。

先完成闭环再扩数据规模；不以静态文档、接口存在或脚本能启动作为验收。
