# ADGI 技术基础学习：研发执行交接

**版本**：Foundation Learning Execution Brief v1.0  
**目的**：把成熟的计算机与软件技术基础知识真正纳入 ADGI 底层学习架构；不是再做一轮中文句子识别实验。

## 一、交付物与当前状态

- `knowledge/foundation/technical_foundations_seed_v1.json`：原创基础语料，25 个教学单元，覆盖 Python、JavaScript、TypeScript、C、C++、Java、Go、Rust、SQL、JSON、XML、YAML、CSV、数据结构、算法、操作系统、网络、Git、Shell、HTML/CSS、电子表格和 Office 文档。
- 本文件：底层集成、训练和验收要求。
- 本交付是知识源材料，不是训练完成的模型权重；入库不等于学会。

## 二、必须先纠正的架构边界

当前已有的中文字符级 BIO 感知机只适合中文技术短语跨度识别，不能代表编程语言知识模型。不得将它的训练分数、词典命中或静态 parser 通过率冒充 Python/SQL/算法能力。

研发应在当前 ADGI 架构上增量实现统一知识对象、训练接口、评测接口和 Runtime 调用。不要推翻现有架构，也不要只增加一个文档检索接口。

## 三、要接入底层的知识对象

每个知识单元至少保存：
`knowledge_id, domain, topic, concept, rules, examples, counterexamples, prerequisites, source_provenance, version, confidence, learned_status, evaluation_evidence`。

知识对象应能被 Runtime、规划器、代码任务、工具调用和自我纠错共同查询。知识版本和来源哈希必须可追溯。

## 四、需要形成的 Runtime 闭环

复用现有同类能力，不要重复造接口；至少实现以下等价流程：

1. `foundation_curriculum_ingest`：校验并导入课程和来源；
2. `foundation_task_generate`：为每个知识点生成解释、识别、代码生成、阅读理解、错误修复和组合迁移任务；
3. `foundation_model_train`：实际训练模型/学习器，生成可持久化 checkpoint；
4. `foundation_model_evaluate`：独立评估 validation 和 holdout；
5. `foundation_weakness_analyze`：按领域和知识点定位薄弱项；
6. `foundation_targeted_retrain`：仅使用训练数据和获准反馈补学；
7. `foundation_regression_gate`：阻止新版本破坏旧能力；
8. `foundation_capability_query`：让其他 ADGI 能力可调用已学知识及证据。

必须能从 checkpoint 重新加载模型，再经 ADGI Runtime 执行任务；不能只测训练进程内存中的对象。

## 五、每个领域必须学习的任务

- 概念解释：定义、适用条件、边界和反例；
- 结构识别：语法树、类型、控制流、查询或文档结构；
- 生成：代码、SQL、配置和文档；
- 阅读理解：预测输出、状态变化、查询结果和复杂度；
- 错误诊断修复：定位错误、给出修复并解释原因；
- 组合迁移：使用未见过的变量名、数据、表达和知识组合解决任务。

必须加入空值、异常、越界、类型错误、并发竞争、事务回滚、权限不足、格式错误和安全风险等负例。

## 六、真实工具验证

- Python：固定版本 CPython，AST/compile；安全沙箱内运行单元测试；
- JS/TS：固定 Node.js 与 TypeScript compiler，编译并运行测试；
- C/C++：固定 GCC/Clang 与标准版本，编译、运行受控测试；
- Java：固定 JDK，编译和单元测试；
- Go：go test / go vet；
- Rust：cargo check / cargo test；
- SQL：至少 SQLite 内存数据库执行，按目标方言扩展 PostgreSQL 等；
- JSON/XML/YAML/CSV：固定 parser/schema validator，覆盖合法、非法和边界；
- Shell/Git：临时容器与临时仓库验证退出码、文件状态和历史变化；
- HTML/CSS：结构解析、可访问性检查；
- Office：生成 DOCX/XLSX/PPTX/PDF 后重新打开解析，验证结构、内容和公式。

所有不可信代码都必须在限制 CPU、内存、时间、文件系统和网络的沙箱运行。

## 七、数据与评测纪律

- 按知识点/模板族划分 train、validation、holdout；最终 holdout 永远不能参与训练、调参或补学。
- 固定随机种子，记录语料哈希、代码版本、模型配置、环境、训练日志、checkpoint 哈希。
- 分领域报告概念准确率、语法/编译通过率、执行测试通过率、错误修复率、组合迁移率和安全边界识别率。
- 建议初始门槛：语法/编译 ≥98%，概念语义 ≥90%，错误修复 ≥85%，未见组合迁移 ≥85%，安全边界 ≥98%，旧回归集无重大退化。
- 未达门槛必须标记 `learning_incomplete`，不得标记 `mastered`。不得为追求通过率而修改留出集或弱化断言。

## 八、执行顺序

**第一阶段：** 把本语料导入 ADGI 的长期知识对象和 Runtime，建立来源/版本/哈希账本。  
**第二阶段：** Python + JSON + SQL 先完成端到端闭环：语料→任务→训练→checkpoint→重新加载→Runtime 调用→独立评测→薄弱项补学→回归。  
**第三阶段：** 扩展 JS/TS、C/C++、Java、Go、Rust、Git/Shell、数据结构、算法、OS/网络。  
**第四阶段：** 扩展 XML/YAML/CSV、HTML/CSS、Word/Excel/PowerPoint/PDF。  
**第五阶段：** 跨领域组合迁移任务。

不要一次性把 21 个领域登记后就声称全部学会；必须逐领域训练和验收。

## 九、必须回交的证据

1. 核心代码改动和 Runtime 注册；
2. 可复现语料、任务集及来源/许可证清单；
3. 训练脚本、配置、日志和 checkpoint；
4. 独立 validation/holdout 报告；
5. 分领域能力矩阵及失败样本；
6. 从 checkpoint 重新加载并经 ADGI Runtime 调用的端到端测试；
7. 专项和全量回归结果（含环境、命令、通过/失败数）；
8. 后续补学清单和知识版本升级机制。

**执行要求：** 在当前仓库架构上增量实施；先把 Python、JSON、SQL 三个领域真正学会并验证，再扩展其他领域。不要以计划、接口、静态检查或知识入库替代训练和能力验收。
