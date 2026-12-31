# OCIR Phase 0/1：原码基线与动态组合实验协议（2026-12-31）

## 决策摘要

本阶段不直接把动态 patch 机制塞进现有 12 层模型。先建立可审计的纯原码基线，再逐步增加组合机制。原因是只有这样才能区分收益来自：
- 去掉固定 BPE / 每 token embedding 行；
- 局部组合压缩；
- 动态边界选择；
- 更大的有效上下文或不同数据暴露量。

**主线顺序：B1 纯字节 → B2 固定 patch → B3 动态 patch。** B4 哈希组合 Embedding 单独做低风险对照。每次只增加一个机制。

## A. 现有实现的实际接口约束

在基线分支 `chatgpt/tokenizer-model-ablation-20261231` 检查：

1. `adgi/native_transformer.py` 中 `ADGINativeTransformer` 的 token 输入是 `nn.Embedding(config.vocab_size, config.d_model)`，输出层是 `nn.Linear(config.d_model, config.vocab_size)`；tied embeddings 时二者共享权重。
2. 同一文件内已经存在简单 `ByteTokenizer`，使用 PAD/BOS/EOS/UNK + 256 byte IDs（共 260 类），但 `decode` 当前使用 `errors="replace"`，不适合当作严格字节正确性验收接口。
3. `adgi/native_data.py` 的 `build_text_dataloaders` 在未传 tokenizer 时默认使用 `ByteTokenizer`，所以底层 block dataset/collator 可以处理 260 类 byte IDs；但 `adgi/native_pretrain.py` 的 fresh-training 分支会主动训练并传入 `ByteBPETokenizer`，因此当前标准 fresh pretraining CLI 默认仍是 BPE。resume/checkpoint-store 分支虽识别 `kind="byte-utf8-v1"`，却没有现成的 fresh-byte CLI 初始化契约。
4. `ByteTokenizer` 目前没有与 BPE tokenizer 对称的 `to_metadata/from_metadata` 稳定序列化接口；checkpoint 保存、恢复、数据指纹和 tokenizer 身份校验必须补齐，不能只靠模型配置里的 `vocab_size=260` 猜测。
5. 现有模型输出完整 `vocab_size` logits。纯字节基线的输出空间可以固定为 260 类，避免 1024/2048/4096 BPE 词表输出头；但需要明确控制符、byte ID、loss mask 和生成终止契约。
6. 当前 byte decoder 的替换解码会把非法 UTF-8 隐藏成 U+FFFD。研究路径必须同时记录原始输出 bytes、严格 UTF-8 decode 结果、错误位置和是否在不完整码点处结束，不能仅检查 decode 后文本。

## B. B1：纯字节模型（必须先做）

### 数据契约

- 原始训练文本严格编码为 UTF-8 bytes；不做 Unicode normalization，不做语言专属切词，不学习 merge 表。
- byte 值 0..255 映射到 token ID 4..259；PAD/BOS/EOS/UNK 使用独立保留 ID。文档边界、EOS 语义和跨文档拼接必须显式固定。
- train/validation/test 先按文档及来源家族隔离，再编码成 bytes；不允许在全语料上拟合任何 tokenizer 或压缩表。
- 统计原始 UTF-8 bytes、目标 byte 数、文档数、语言分布和来源分布。每个 held-out 语言桶都要报告 bytes，不能仅报样本篇数。
- 不把一个 Unicode 字符的多个 UTF-8 bytes 当成多个独立“字符”来解释；训练单位是 byte，语言质量仍按 decoded text / task 测试。

### 模型和公平性

- 先保持 12 层 decoder-only Transformer 主体不变，固定 `d_model`、heads、FFN、RoPE、优化器和随机种子，避免同时改深度、宽度和输入机制。
- B0 对照使用同一原始文本、同一文档拆分、同一模型主体和训练预算的现有 Byte-BPE 路线。
- 至少做两种公平预算报告：
  1. **等原始字节暴露**：每个模型看到相同数量的 UTF-8 train bytes；
  2. **等训练 FLOPs**：按实测或 profiler 估计的前向+反向 FLOPs 匹配，不能用 epoch 或 optimizer step 代替。
- 记录总参数、Embedding 参数、输出头参数、训练 FLOPs、bytes/sec、peak RSS/VRAM、训练墙钟时间、每个语言的 BPB 和 next-byte NLL。
- 由于纯 byte 模型序列长度较长，必须测真实吞吐和内存，不可仅凭 embedding 从 V×d 缩小到 260×d 就声称总体更高效。

### UTF-8 正确性

- tokenizer round-trip 必须满足 `decode(encode(text), errors="strict") == text`，对随机 Unicode、混合中英、emoji、组合字符、罕见字、代码和二进制边界 fixture 做测试。
- 训练标签覆盖每一个目标 byte 恰好一次；EOS/PAD 不计入 byte BPB 分母。
- 生成评估保存原始 bytes；分别统计完整合法 UTF-8、内部非法序列、尾部不完整码点、EOS 终止、max-length 截断。
- 可选研究 UTF-8 有限状态约束解码，但必须同时报告 unconstrained 与 constrained 结果；约束只能保证字节序列合法，不能作为语言质量改善证据。
- 不得用 `errors="replace"` 的可视化字符串替代合法性指标。

## C. B2：固定 patch 机制隔离

只有 B1 端到端字节训练链路和指标可靠后才做。

- 将连续字节按固定 K（例如 2/4/8 bytes）组成 patch；patch 表示由共享局部 encoder 从实际字节内容计算，不建立 patch ID 到独立 embedding 行的永久查表。
- 使用轻量 byte-local encoder 和 byte decoder；global Transformer 只在 patch latent 上运行。
- 保留 byte-level next-byte 目标，避免 patch 重构/分类目标改变任务定义。
- 先使用固定 stride，故意不引入学习边界；这样可独立测量“减少 global Transformer 步数”的效果。
- 记录 padding、尾块、跨 UTF-8 字符边界、跨文档边界处理。patch 边界允许落在 UTF-8 多字节字符内部，因为模型输入是 byte；输出端必须恢复原始字节顺序。

## D. B3：动态 patch 机制

B2 有效且没有信息损失后，再引入动态边界。

### 候选方案 1：BLT entropy patching

- 使用轻量 next-byte entropy model 估计每个位置的不确定性；
- 高不确定性处形成更细的计算单元，低不确定性区域合并成长 patch；
- patching 必须是 autoregressive/incremental：生成下一个字节时，不能依赖尚未生成的未来字节来决定当前 patch。
- 训练时与推理时的边界决策必须一致或有严格可证明的近似关系。
- 单独测 entropy drift、阈值、平均 patch 长度和分布，避免模型通过全长 patch 或全短 patch 塌缩。

### 候选方案 2：ByteFlow coding-rate chunking

- 根据 latent coding rate / 压缩代价学习边界；
- 论文使用 Top-K 选择保持静态计算图。对 ADGI 的复现需要验证 Top-K 是否导致边界选择不连续、训练梯度估计偏差和小 batch 不稳定。
- 不应直接复制论文超大规模训练配置；先缩小到可验证的机制任务，确认局部编码、下采样、上采样、byte decoder 的梯度和损失路径正确。

### 主指标

- 最终 byte-level NLL / BPB；
- 等 FLOPs 下语言验证质量；
- 平均 bytes/patch、patch 长度 p50/p90/p99、边界熵；
- global Transformer steps / raw byte；
- 每秒原始 bytes、峰值内存、训练墙钟时间；
- 中文、英文、混合文本、代码和新词盲测生成质量；
- 原始 byte reconstruction / UTF-8 validity。

不以 patch 压缩率、平均 patch 长度或辅助 coding-rate loss 单独判定胜出。

## E. B4：哈希/组合式 Embedding 对照

- 固定现有 Byte-BPE 边界，仅把 `token_id -> embedding row` 替换为 token 内部 byte/n-gram 通过共享哈希表/组合器计算的表示。
- 至少比较单哈希、多哈希、字符/byte n-gram 与不含形态先验的 byte-composition。
- 记录哈希冲突率、共享参数量、token embedding 生成开销、训练和推理吞吐。
- 需要检查输入 embedding 和输出分类头：即使输入 embedding vocabulary-independent，若输出仍是 V 类 LM head，生成端仍然依赖固定词表。不能将“输入不依赖词表”误称为完整 tokenizer-free 自回归模型。
- HashFormers 原始证据主要来自多个文本分类任务 fine-tuning；ADGI 必须自行做 next-byte / next-token 自回归预训练与生成评估。

## F. 风险审查与停止条件

1. **短数据规模不可支撑架构胜负结论**：现有 OASST1 pilot 仅作代码链路和内部诊断。用户在 Issue #1 中要求先满足足够真实语料、来源/许可记录和文档级隔离；没有达到前不得宣称通用语言能力。
2. **byte BPB 的比较口径必须一致**：所有模型对同一原始 byte 序列计分，避免按不同 tokenizer token loss 直接比较。
3. **训练预算不能偷换**：相同 epoch、step、token 数不等于相同 bytes 或 FLOPs。
4. **压缩与能力可能冲突**：若 patch 让 BPB 或生成质量下降，即使 FLOPs 更少也不判为胜出。
5. **新词可编码不等于新词可理解**：byte fallback 保证可表示，不保证模型拥有相关知识或能正确推理。
6. **小模型架构失效不代表路线规模化失效，规模论文成功也不代表小模型能复现**：必须限定结论到测试规模和语料。
7. **不更改现有主训练线**：B1/B2/B3 使用隔离实验分支和独立 checkpoint schema；不得覆盖 BPE checkpoint，不得自动迁移/转换为生产 checkpoint。

## G. 当前推荐实施顺序

1. 先新增纯字节训练数据适配器与严格 byte tokenizer 契约测试；不动现有默认 BPE。
2. 新增纯字节云端 workflow，使用与 BPE baseline 相同 commit-pinned 数据和文档拆分。
3. 先做小预算 correctness/smoke（仅验证 loss、byte accounting、checkpoint resume、strict UTF-8），明确标记非能力实验。
4. 运行 B0/B1 等 bytes 对照，再做 FLOP-matched 对照。
5. B1 结果可复核且数据规模合格后，做 B2 固定 patch；B2 成立后才做 B3 动态 patch。
6. B4 哈希 Embedding 作为独立支线，不能与 B3 同时变更。
7. 所有候选 PR 保持 Draft/Open/Unmerged，等待用户明确授权后才可合并或替换主线。

## 参考证据与外推边界

- ByT5 (2022) 表明标准 Transformer 可直接处理 bytes，但强调 byte 序列更长，需要架构/计算权衡。https://arxiv.org/abs/2105.13626
- BLT (ACL 2025) 将 bytes 动态组成 patches，以 next-byte entropy 分配计算；论文报告到 8B 参数、4T bytes 的 FLOP-controlled scaling study。其局部模型、entropy model、patch packing 和训练预算均是系统设计的一部分，不能简化为“加个动态切分器”。https://aclanthology.org/2025.acl-long.453/
- HashFormers (EMNLP 2022) 报告 vocabulary-independent embedding 的内存优势，但任务证据主要是 GLUE 等分类 fine-tuning；不能直接证明自回归开放域生成能力。https://aclanthology.org/2022.emnlp-main.536/
- ByteFlow (ICLR 2026) 使用 latent coding rate 学习分段，并以 Top-K 维持静态计算图；其论文结果支持研究压缩驱动分段，但复现复杂度、规模与 ADGI 小模型条件不同。https://proceedings.iclr.cc/paper_files/paper/2026/hash/eaf5d2cdb582c058a078d4fdf52a20f9-Abstract-Conference.html

## H. B1 实现状态（2026-12-31）

本节记录代码落地，不代表云端测试已通过或模型能力已成立。

### 已提交的代码变化

- `ByteTokenizer` 增加稳定身份 `utf8-byte-v1`、`kind=byte-utf8-v1` 和 `vocab_size=260` 元数据，以及 `from_metadata` 恢复接口。
- `ByteTokenizer.decode` 增加 `errors="strict"|"replace"|"ignore"` 选择，默认仍为 replace 以避免改变旧调用行为；研究验收必须显式使用 strict。超出 0..259 的 ID 现在 fail closed。
- 新增 `ByteTokenizer.audit_decode`：保留原始 bytes 的 hex 与长度，记录 special token IDs、严格 UTF-8 错误位置/原因，并区分内部非法序列和尾部不完整码点。
- `adgi/native_pretrain.py` 新增 `--tokenizer-type byte`。新训练时不拟合 BPE merge 表，直接使用固定 260 类 UTF-8 byte tokenizer；默认仍为 `bpe`，不改变既有训练入口行为。
- Resume 与 checkpoint-store 恢复路径能够根据 tokenizer metadata 重建 ByteTokenizer；旧有 `kind=byte-utf8-v1` 元数据兼容分支保留。
- 新增 `tests/test_native_byte_tokenizer.py`，覆盖中英混合、emoji、组合字符、罕见字、代码、多文字系统的 strict round-trip、元数据往返、非法 UTF-8、非法 ID 和 CLI 默认行为。
- 新增 `.github/workflows/native-byte-pretraining-correctness.yml`，设计为独立正确性 smoke：小型合成语料、2 层小模型、最多 2 optimizer steps，仅检查训练入口/Checkpoint 契约，不作为语言能力证据。
- 将 byte tokenizer contract test 加入 `adgi-tests.yml` 的 focused job，并仅为本研究分支开启 push 触发，以便云端回归。

### 当前云端验证状态

- ADGI test suite run：`52935771262`，commit `1858b539332b597130ddc50bef1fb7cb82c2c72a`。focused 和 full-suite 两个 job 均 SUCCESS；后续新增 generation evaluator / BPE-byte baseline contract tests 在专用 workflow run `52938392306` 中通过。最新提交上的完整 ADGI suite run `52938551049` 正在运行。
- 专用纯字节 workflow 首次 smoke run `52935931692` 失败于测试脚本的 checkpoint 检查，而非训练本身：`--max-steps 2` 在 epoch 中间停止；trainer 只在 epoch 边界写 checkpoint，因此不会生成该文件。已修正为完成完整 epoch。
- Fresh byte-mode smoke：run `52936200197` SUCCESS。完整 epoch，`global_step=4`；参数量 27,104；tokenizer 为 `utf8-byte-v1`，vocab_size 260；Checkpoint 存在且 metadata、corpus manifest 和 model vocab_size 断言通过。artifact ID：`18316928620`。
- End-to-end resume smoke：run `52936415796` SUCCESS。先 fresh train 到 global_step 4，再从 checkpoint 恢复训练至 global_step 8；恢复后的 tokenizer identity 仍为 `utf8-byte-v1`、vocab_size 260。六项 byte tokenizer contract tests 全部通过；native data tests 也通过。
- Raw-byte generation audit：run `52936842240` SUCCESS。8 项 byte tokenizer contract tests 和 22 项 native data tests 全部通过；完成 fresh training、实际生成、checkpoint resume 和 artifact 上传。模型从随机初始化 checkpoint 生成 24 个 byte IDs，原始输出为 `bd` 重复 24 次；strict UTF-8 检查报告 `valid_utf8=false`、`invalid_reason="invalid start byte"`，并保留完整原始 hex。该结果说明审计能识别非法输出；这是 2 层、27,104 参数、仅 1 epoch smoke 模型的预期负面生成样本，不是语言能力测试，也不能据此判断正式模型质量。artifact ID：`18317957309`。
- 生成评估器现已按 checkpoint metadata 同时恢复 BPE / ByteTokenizer，记录 raw byte hex、严格 UTF-8 有效性、尾部截断和 byte-level repetition metrics；新增 4 项对应测试。
- 新增 BPE/byte BPB 评估器和真实语料比较 runner，新增 2 项测试覆盖相同文本在两种 tokenizer 下的 UTF-8 byte accounting，以及两类 checkpoint 的 BPB 计算。专用 correctness run `52938392306` 中：8 项 ByteTokenizer、4 项 generation audit、2 项 BPE/byte BPB、22 项 native data tests 全部通过。
- 这只是 tiny correctness smoke：2 层、d_model 32、27,104 参数、合成语料。它证明入口、编码、checkpoint 保存/恢复的工程链路可运行，不证明自然语言能力、效率或生产可用性。
- PR #376 仍 Draft/Open/Unmerged；无生产默认值切换、无合并、无发布或部署。

### 尚未完成

1. 工程正确性门槛已通过：focused/full-suite、fresh byte training、checkpoint resume、strict raw-byte generation audit。
2. BPE/byte 真实语料比较 runner 已实现：`scripts/run_byte_bpe_baseline.py`；手动云端 workflow 已创建：`.github/workflows/native-byte-bpe-baseline.yml`，默认对照 `bpe-4096,byte`。比较协议见 `docs/research/ocir-byte-bpe-comparison-protocol-20261231.md`。
   - BPB 口径复核发现并修正了一个关键偏差：next-token loss 从 block[1:] 开始，旧评估分母却把 block[0] 的上下文 token bytes 也计入；现在通过 `target_content_bytes` 只统计实际计分目标的 UTF-8 内容字节，并排除 EOS 等控制 token。新增断言覆盖 byte 与 BPE 两种 tokenizer 的 target-byte 分母。
   - 修正后的专用 correctness workflow run `52939518111`（commit `d7b7afafdc4a51762254d67cc8a6239477e8cdac`）SUCCESS：ByteTokenizer、generation audit、BPE/byte BPB、native data 测试全部通过。该 run 包含 target-byte 分母修正及相应断言。之后的 workflow path-filter / 文档更新触发了新一轮 CI；最新完整 ADGI suite 尚在队列中。
3. 真实语料对照已通过研究分支 push 自动启动：run `52939784030`，commit `463155298e86f19f7358e9d2592af2a13f5f2c82`。CPU PyTorch 安装、baseline contract tests 和 OASST1 pilot artifact 下载均已成功；当前正在从零训练 12 层 BPE-4096 与纯 byte 两个模型。训练和评估尚未完成，因此暂时没有可报告的 BPB 或性能结论。完成后保存 checkpoint、BPB、raw-byte exposure、optimizer steps、context-byte coverage、wall time 与 RSS。
4. OASST1 4,047 文档 pilot 只适合第一轮内部比较，不能作为生产级通用语言能力证据；独立中文盲测、byte-matched generation budget 和人工审阅仍需保留。
5. B2 固定 patch 只有在 B1 对照指标可复核后再启动；B3 动态 patch 继续后置。

## 当前结论

当前 ADGI 的首个可执行目标不是立刻做动态 patch，而是把纯 byte B1 变成真正可训练、可验证、可复现的云端基线。它能回答“去掉固定 BPE 后模型是否仍能学习、代价如何”；B2/B3 才回答“学习式组合能否补回 byte 级序列成本并进一步改善计算分配”。在 B1 之前实现 B3 会同时引入输入粒度、压缩、边界学习、解码多个混杂变量，结果失败也无法定位原因。
