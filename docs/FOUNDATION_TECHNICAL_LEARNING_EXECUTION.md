# ADGI 技术基础知识与能力评测：研发执行基线

**架构决策：A + P1。** ADGI 自身是符号化控制、验证、权限、执行和审计系统；不建设通用稠密向量表示空间，不声称内部训练了通用神经模型。语言理解/自然语言候选生成由可插拔外部 LLM Provider 提供，Provider 输出只作为不可信 intent draft。

## 1. 能力边界

- **外部语言层（P1）**：负责自然语言理解、候选解释和文本生成。Provider 可以替换；无配置时返回 unavailable。模型不能选择/执行 capability，不能越过权限、policy 或用户确认。
- **ADGI 控制层**：负责契约解析、事实/证据核验、权限与策略判定、工具执行、拒绝、安全边界、审计和回滚。
- **内部规则合成**：允许从带来源哈希的正反例中合成有界、声明式规则/技能候选；这不是神经网络参数训练，也不产生模型 checkpoint。
- **窄任务参数化组件**：现有字符级 BIO 感知机仅用于中文技术跨度标注；不具备通用语义理解、稠密 embedding 或跨领域知识表示能力。
- **数学/因果模型**：代码中的 model 可以表示可检验的结构假设/状态模型，不得把它误称为神经语言模型。

统一状态声明：`parameter_training_status=NOT_TRAINED`、`model_checkpoint=null`。除非未来单独立项并真实接入参数训练后端，否则不改变此声明。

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

## 4. 当前真实工具覆盖

- JSON：严格标准库解析，拒绝重复键和 NaN/Infinity。
- Python：AST + compile 语法检查；明确不执行源代码。
- SQLite：内存数据库只读 SELECT，authorizer 白名单、VM 步数和结果行数预算。
- 还未实现：隔离 Python 执行、SQLite 事务/锁/迁移回滚、JS/TS、C/C++、Java、Go/Rust、操作系统/网络/云原生/Office 等完整工具链。

## 5. 验收指标

按领域/任务族分别报告：知识覆盖、规则候选正确率、独立 oracle 通过率、反例拒绝率、未见 family 迁移率、误接受/误拒绝、修复成功率、安全拒绝准确率、证据完整率和回滚成功率。不得用语料条数、检索命中、编译成功或单次执行成功替代能力结论。

## 6. 执行顺序

**Wave A：** JSON / Python compile / SQLite read-only oracle；补 validation run 绑定、真实独立 oracle 和隔离执行边界。  
**Wave B：** Python 受限执行沙箱、SQLite 事务/锁/迁移回滚、Git/构建/依赖、数据结构与算法。  
**Wave C：** JS/TS、C/C++、Java/JVM、Go/Rust，固定工具链版本并建立真实编译/测试 oracle。  
**Wave D：** OS、网络、安全、分布式、云原生、Office 格式、AI/ML/RAG 的领域级 oracle 与迁移任务。

先完成闭环再扩数据规模；不以静态文档、接口存在或脚本能启动作为验收。
