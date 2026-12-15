# ADGI 技术语料扩充包 v2：豆包执行交接

**状态：语料已提交；尚未导入 Runtime、尚未训练模型、尚未证明掌握。**

## 本次新增材料

1. `knowledge/foundation/technical_foundations_expanded_v2.json`
   - 54 个原创技术知识单元，覆盖 25 个领域。
   - 每单元包含概念解释、规则、正例/反例、练习、预期答案和验证方向。
   - 原创文本按 CC0-1.0 发布；不包含第三方原文复制。
2. `knowledge/foundation/technical_foundation_source_catalog_v2.json`
   - 32 个权威来源/数据源条目。
   - 明确区分 approved_reuse、review_required、link_only；许可证不明确的只保留链接和原创解释。
3. 原有 `TECHNICAL_FOUNDATION_COVERAGE_MATRIX.md`、`technical_foundation_sources_v1.json` 和 `FOUNDATION_TECHNICAL_LEARNING_EXECUTION_ADDENDUM.md` 继续作为总纲和约束。

## 先做数据审查，不要把“条数”当质量

- 逐条审查 54 个知识单元的事实准确性、示例可运行性、答案完整性、版本适用性和边界条件。
- 目前状态标为 `needs_domain_expert_review`，不得跳过专家复核直接标记 mastered。
- 现有单元是高密度扩展样本，不等于 Python/SQL/网络等领域的完整教材。
- 需要补充完整语法、API、协议、标准库、工程实践、版本迁移、安全、故障排查和大量多样化练习。
- 对来源目录逐文件核验许可证；The Stack、Stack Exchange、Linux man-pages 等不得整包无筛选下载或复制。

## 必须完成的训练实验

A. **数据管线**
- 校验 JSON schema、ID 唯一、字段完整、重复/近重复、来源许可状态。
- 生成数据集 manifest：每条记录的 ID、来源、版本、许可证、SHA-256、转换记录。
- 按概念族、代码模板族、文档来源分组切分 train/validation/holdout，禁止近重复跨集合泄漏。

B. **实际学习**
- 先确认当前 ADGI 是否存在适用于语义/代码知识的参数训练器。
- 中文字符跨度识别器不能充当 Python/SQL 技术知识模型。
- 若当前没有可用神经训练模型，应如实报告并建立可插拔训练适配器；不得把 RAG 检索、词典或 parser 叫作模型训练。
- 将知识单元扩展成解释、分类、代码生成、代码阅读、输出预测、错误定位、修复、安全判断、跨领域迁移任务。
- 训练必须产出可持久化 checkpoint、配置、日志、数据哈希；重新加载 checkpoint 后再评估。

C. **独立验证**
- Python：固定 CPython 版本，compile/pytest 和安全沙箱执行。
- SQL：SQLite 内存库执行；PostgreSQL 方言另设容器环境。
- JavaScript/TypeScript：Node.js 与 tsc。
- C/C++：GCC/Clang 编译与 sanitizer。
- Java、Go、Rust：对应官方编译器和测试工具。
- JSON/XML/YAML/CSV：真实解析器、schema 与恶意输入测试。
- OS/网络/安全/算法：可执行模拟、属性测试或独立参考实现。
- 评测集不得回流训练；记录各领域错误类型、迁移成绩和安全边界识别率。

D. **补学与晋级**
- 依据错误分类生成针对性补学样本；补学只能使用训练区或明确授权反馈。
- 任何 holdout 样本不得用于提示词调优、训练、补学或规则修补。
- 只有重载 checkpoint 后在独立 holdout、跨模板迁移和安全测试均达门槛，才可提升学习状态。
- 保存旧版本回归，防止新增训练破坏原有能力。

## 本轮交付的准确表述

可以说：新增 54 个原创知识单元和 32 个权威来源条目，已进入仓库分支。

不可以说：ADGI 已掌握 25 个领域、已经完成技术预训练、The Stack 已下载、模型能力已提升或全量评测通过。

## 下一阶段优先级

1. 先完成语料审校和自动质量门。
2. 在 ADGI 现有架构内完成知识对象、来源追踪、任务生成和 Runtime 接入。
3. 明确训练器能力边界；选择真实可训练的模型/适配器完成小规模基准实验。
4. 扩大语料规模时优先提高每个概念的深度和任务多样性，不要用模板改写堆数量。
5. 完成训练、checkpoint 重载、独立评测、错误补学和回归闭环后，再扩展更多领域。
