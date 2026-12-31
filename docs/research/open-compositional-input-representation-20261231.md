# ADGI 开放式组合输入表示研究（2026-12-31）

## 状态与边界

- 类型：架构研究方案 / 文献与代码审查；不是已验证的新模型。
- 分支：`chatgpt/open-compositional-representation-research-20261231`
- 基线：`chatgpt/tokenizer-model-ablation-20261231`
- 当前阶段：研究设计；尚未改动训练模型、生产 tokenizer、checkpoint 格式或推理路径。
- 约束：从随机初始化研究；不加载外部预训练权重；正式训练与实验必须在 Get Hope / GitHub 云端执行；所有候选保持独立、可复现和可回滚。

## 1. 研究问题

当前常见结构把离散 token ID 直接映射到固定查表矩阵：

`E \in R^{V \times d}`

其中 `V` 是词表大小，`d` 是 Transformer 隐藏宽度。ADGI 当前 native Transformer 的实际实现也是 `nn.Embedding(vocab_size, d_model)`，并在配置允许时将 LM head 与 token embedding 权重绑定；当前 Byte-BPE tokenizer 通过固定 merge 列表把 UTF-8 字节片段映射为固定 ID。

本研究要回答：

1. 能否不为每一个词/短语/新 token 保存一行独立的可学习向量？
2. 能否从通用的基础符号流组合出表示，让未见过的新词、新短语和新领域内容仍可编码？
3. 能否由模型按上下文和信息复杂度动态决定组合边界，而不是永久固定 BPE 词表？
4. 能否降低整体参数、内存、序列计算或训练成本，同时不损害真实语言建模质量？

重要澄清：取消 `V × d` 的 token 查表，不等于 Transformer 可以完全不需要向量维度。标准 Transformer 的注意力、残差和前馈层仍需要统一的隐藏宽度 `d_model`。本研究首先尝试去除“每个 token 一条独立 embedding”的刚性，不把“每个位置的隐藏状态维度”误当成同一问题。若要让隐藏宽度本身动态变化，需要另一个非标准网络计算研究，不能假定它更简单或更高效。

## 2. 当前 ADGI 实现基线审查

审查分支：`chatgpt/tokenizer-model-ablation-20261231`

- `adgi/native_transformer.py`：`token_embedding = nn.Embedding(config.vocab_size, config.d_model)`；输入 token ID 通过该矩阵查表。若 `tie_embeddings=True`，`lm_head.weight` 与 `token_embedding.weight` 共享参数。
- `adgi/native_tokenizer.py`：`ByteBPETokenizer` 从 256 个 UTF-8 字节基础符号和特殊 ID 起步，通过训练得到固定 merge 列表；每个 merge 产生一个固定 token ID 和对应字节片段。
- 这意味着当前参数表的大小随词表线性增长；扩大词表同时改变输入查表和输出分类空间。
- 已有容量诊断显示，OASST1 pilot 的 4,096 BPE 比 1,024 BPE 更省 token，但 tokenizer 元数据也从 7,618 bytes 增至 39,304 bytes。该结果只证明这个小型语料上的压缩差异，不证明语言能力更强；中文 validation 仅 32 篇，不能作通用双语结论。
- 已有 12 层、d_model=128 词表对照属于固定宽度下的词表比较，不能回答组合表示或动态分段是否更好。

## 3. 文献与技术路线比较

### A. 直接字节建模（tokenizer-free byte LM）

输入和预测目标直接使用 UTF-8 字节，不需要训练固定 BPE 词表。基础输入表只需覆盖 256 个字节值（加控制符），输出分类空间也保持很小。

优点：
- 对新词、新拼写、新领域字符串天然可编码；
- 不需要因词表增长而增加 token embedding 行；
- 对语言和领域的预先分区依赖较少；
- 字节流可严格往返，边界不依赖语言专用词典。

缺点：
- 字节序列比子词序列长，注意力和训练步数可能明显增加；
- 单字节局部语义弱，模型需要自行组合局部结构；
- 直接使用普通全局 Transformer 可能把节省下来的 embedding 参数换成更高的序列计算成本。

参考：ByT5 展示了标准 Transformer 直接处理字节的可行性，并讨论参数、FLOPs、推理速度的权衡；它不是“字节模型天然更快”的证据。
- Xue et al., 2022, https://arxiv.org/abs/2105.13626

### B. 哈希/组合式 token embedding

通过 token 的字符、字节 n-gram 或多个哈希函数，从较小的共享参数表中生成 token 表示，而不是为每个完整 token 保存独立向量。

优点：
- 新 token 可以通过其组成内容计算表示；
- 参数规模不必随完整词表线性增长；
- 可作为低风险过渡方案，保留现有 token 化和 Transformer 主体。

缺点：
- 哈希冲突会让不同 token 共享部分参数；
- 若完全依赖形态/字符，可能把拼写相似但语义无关的内容混在一起；
- 仍可能保留固定 tokenizer 和固定输出词表，不能单独解决动态分段与开放式生成；
- HashFormers 的证据主要来自多项分类任务的预训练/微调比较，不能直接推断其对 ADGI 自回归开放域生成的收益。

参考：Xue & Aletras, EMNLP 2022, HashFormers.
- https://aclanthology.org/2022.emnlp-main.536/

### C. 字节 + 动态 patch / 分层潜表示

先接收原始字节，再由轻量局部编码器形成上下文表示；模型动态把相邻字节组合为不同长度的 patch，高层 Transformer 主要在这些 patch 上计算，解码端再回到字节预测。边界可以根据下一字节熵、局部可预测性或可学习压缩目标决定，而不是固定 BPE merge 表。

这是当前最值得 ADGI 深入研究的主路线。

关键依据：
- BLT（ACL 2025）使用字节输入和按下一字节熵动态变化的 patch，把更多计算分配给更难预测的位置；论文报告了最高 8B 参数、4T 训练字节的 FLOP 控制规模研究。其结果支持“动态 patch 可替代固定词表作为计算单位”，但并不意味着小模型直接复制即可获得相同收益。
- ByteFlow（ICLR 2026）将动态边界建模为基于 latent coding rate 的压缩选择，并使用 Top-K 保持静态计算图。论文提出了另一种端到端自分段思路；该机制复杂度、稳定性和复现成本需要单独审查，不能未经实验直接移植。

参考：
- BLT, https://aclanthology.org/2025.acl-long.453/
- ByteFlow, https://arxiv.org/abs/2603.03583

### D. 当前不建议作为主线的做法

- 单纯扩大 BPE 词表：可降低序列长度，但仍然依赖固定 token-ID 到 embedding 行的一对一表；不能解决用户提出的可增长、开放式组合表示目标。
- 仅用哈希替换 embedding：可减小查表参数，但冲突、输出头和固定分词边界仍在；适合作为对照组，不是最终目标。
- 让每个 token 使用任意不同长度的向量直接进入标准 Transformer：注意力矩阵乘法、残差相加、批处理和 KV cache 都要求兼容形状；若不先投影到共同空间，标准 Transformer 不能直接执行。动态维度可能让系统更复杂，而不是更简单。
- 把中文、英文、数字、学科等划进固定 ID 区间：会把人为类别固化为模型边界，与开放式扩展目标冲突。

## 4. ADGI 候选架构：开放式组合输入表示（OCIR，暂定名）

暂定架构不是一个新的固定词表，而是一个分层的计算流程：

1. **基础原码流**：以 UTF-8 byte 作为文本的无损基础输入单位；控制符独立编码。编号只表示基础符号，不给语言、语义或知识领域分配固定 ID 区间。
2. **局部组合器**：轻量模块读取短字节窗口，学习局部字符/子词结构；它可以利用字节嵌入、局部卷积/状态空间混合或短窗口注意力。第一阶段优先选择实现最简单、可测量的局部模块。
3. **动态边界选择器**：根据局部预测不确定性/压缩收益决定哪些位置需要形成 patch。边界是输入相关的，不写入永久词典；高可预测片段可合并，信息复杂或边界敏感的位置保留更细粒度。
4. **组合表示**：每个 patch 由内部字节状态聚合而来，形成送入全局 Transformer 的 latent vector。该向量维度在同一模型内仍是共同的 `d_model`，但它不来自“该 patch ID 的专属 embedding 行”。
5. **全局学习器**：现有 decoder-only Transformer 主体先保持不变，学习 patch 之间的长距离关系、语言结构和上下文。
6. **字节解码器**：根据全局状态预测下一个字节或局部字节片段，保证任意新字符串都能输出，不要求它属于训练时固定的词表。

扩展方式：
- 新词、新短语和新领域字符串通过基础字节流和上下文组合即可表示；
- 若以后需要缓存高频 patch，可以建立可选、可淘汰的运行时 cache，但 cache 不能成为模型理解或生成的必要条件；
- 学到的 patch 边界可以随模型训练改进，不把 token ID 当成永久语义身份；
- 语义标签、语言标签等若需要，只能作为可扩展、可重叠的辅助元数据，不得作为固定 ID 分区。

## 5. 关键理论与工程风险

1. **序列长度成本**：字节输入可能让序列显著变长。必须比较完整端到端 FLOPs、tokens/bytes per second、显存和训练墙钟时间，不能只比较 embedding 参数。
2. **边界学习稳定性**：模型早期还不会预测语言结构，动态边界可能抖动或塌缩。需要 warm-up、边界正则/熵约束或先固定局部编码器的消融，但每种稳定手段都要独立对照。
3. **压缩目标投机**：边界模块可能通过过度合并或过度切分降低辅助损失，却损害下游语言预测。必须用最终 byte-level NLL/BPB 和生成质量作主门槛。
4. **字节级生成合法性**：任意字节序列不一定是合法 UTF-8。评估要区分合法输出、尾部不完整码点和内部非法序列；不能把 decode(errors='replace') 后的可显示字符串当作正确生成。
5. **局部组合信息丢失**：池化/压缩可能丢掉顺序、标点、数字和代码中的细粒度信息。必须有精确 byte reconstruction 和字符级/代码级 probe。
6. **训练数据问题**：架构实验不能弥补语料规模、许可、语言覆盖和来源多样性不足。OASST1 当前 pilot 只能作内部工程验证，不得作为生产级通用语言能力证据。
7. **输出目标问题**：若采用字节级输出，输出分类头很小，但自回归步数可能增加；若采用 patch 输出，必须有无损/概率正确的展开机制，并处理多种分段对应同一文本的概率质量。
8. **参数公平性**：比较模型时要同时给出总参数、embedding/输出参数、训练 FLOPs、已见 UTF-8 字节数、实际 optimizer steps；不能只按 epoch 或 token 数宣称公平。

## 6. 建议实验矩阵（先设计，尚未运行）

### Phase 0：数据与测量协议

- 固定 train/validation/test 文档级隔离，保留来源家族隔离；
- 增加独立中文和英文 held-out，不把当前 32 篇中文 validation 当成充分样本；
- 所有路线使用相同原始文本字节和相同数据来源；
- 记录精确 UTF-8 bytes、有效预测目标字节数、模型参数、训练 FLOPs、峰值内存、吞吐和训练时间；
- 训练/验证/盲测提示完全隔离，禁止用测试数据拟合 tokenizer、边界模型或缓存。

### Phase 1：最小机制验证（不做能力宣称）

从随机初始化比较：
- B0：当前 Byte-BPE + per-token embedding（已有 baseline）；
- B1：纯 byte embedding + byte-level output head + 12 层 global Transformer；
- B2：byte embedding + 轻量局部组合器 + 固定长度 patch（只用于隔离“局部压缩”效果）；
- B3：byte embedding + 动态 patch 边界 + 同一个全局 Transformer；
- B4：哈希/组合式 token embedding 对照（沿用 BPE 边界，只替换 embedding 生成方式）。

所有实验先使用相同的小规模模型预算和固定原始字节预算做机制检查；再用 FLOP-matched 方案比较系统效率。不得把不同 token 数下的同 epoch 视为等预算。

### Phase 2：稳定性与泛化

- 至少 3 个随机种子；若方差较大则增加到 5 个；
- 比较训练早期、中期、后期的边界分布、平均 patch 长度、边界熵、局部重构率和 collapse；
- 对未见过的名字、拼写、缩写、混合语言、代码、数字、标点和新领域术语做组合泛化测试；
- 测试输入分割变化后，输出文本概率/质量是否稳定；
- 评估模型扩充或修改 patch 策略后能否从 checkpoint 安全恢复。

### Phase 3：真实自然语言能力

主指标：
- 按语言、来源、领域分别报告 byte-level validation NLL / bits-per-byte；
- 盲测生成可读性、指令遵循、上下文一致性、重复循环、UTF-8 有效性；
- 人工盲审与自动指标分开报告；
- 以同等训练 FLOPs 和同等数据字节暴露作为两套对照，不只报 epoch；
- 任何路线若压缩更好但语言建模/生成退化，不判定为胜出。

## 7. 当前研究判断

- **主研究方向**：字节级基础原码 + 学习式动态 patch + patch latent 进入全局 Transformer + byte-level 解码。
- **低风险对照**：HashFormers 类组合/哈希 embedding，帮助判断“只去掉每 token 独立 embedding”能否产生收益。
- **不应先做**：动态可变宽度 hidden vector；它不是移除 token embedding table 的必要条件，且与标准 Transformer 的张量形状契约冲突。
- **不应做出结论**：目前没有 ADGI 云端 OCIR 实验数据；文献结果不是 ADGI 自身验证。当前 128 维也不能因用户提出新方向就直接弃用，需作为固定宽度 baseline 和预算参数继续受控比较。
- **下一步**：先实现 B1 的纯字节输入/输出正确性与测量基线，再实现 B2 固定 patch，最后引入 B3 动态边界。B4 哈希 embedding 作为单独对照，不与动态边界同时改动。

## 8. 外部参考

1. Xue et al. (2022), ByT5: Towards a token-free future with pre-trained byte-to-byte models. https://arxiv.org/abs/2105.13626
2. Xue & Aletras (2022), HashFormers: Towards Vocabulary-independent Pre-trained Transformers. https://aclanthology.org/2022.emnlp-main.536/
3. Pagnoni et al. (2025), Byte Latent Transformer: Patches Scale Better Than Tokens. https://aclanthology.org/2025.acl-long.453/
4. Deng et al. (2026), ByteFlow: Language Modeling through Adaptive Byte Compression without a Tokenizer. https://arxiv.org/abs/2603.03583

## 9. 验收门槛

本研究从“方案”升级为“实验结果”前，必须满足：
- 文档和代码在 Get Hope 仓库可追溯；
- 实验从随机初始化，运行在云端 Actions，保存配置、commit SHA、run ID、日志摘要和可复核 artifacts；
- 证明原码输入/输出可逆，不以替换字符掩盖非法字节；
- 每条路线有独立参数、FLOPs、数据暴露和资源账本；
- 有语言分层 held-out 和独立盲测；
- 不把压缩率、训练 loss 或单次样例当成自然语言能力通过；
- 未经用户明确授权不合并、不发布、不切换生产模型。
