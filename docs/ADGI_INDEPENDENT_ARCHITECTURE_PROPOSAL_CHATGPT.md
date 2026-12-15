# ADGI 独立技术路线提案（ChatGPT 方案）

- **提案编号**：ADGI-ARCH-PROPOSAL-CHATGPT-001
- **版本**：v1.0（2026-12-16）
- **负责人**：ChatGPT（独立架构提案方）
- **评审对象**：ADGI 通用模型核心架构；与豆包及其他参与方提案并列评审
- **适用范围**：Native Transformer、长上下文计算、认知状态、压缩预训练、MoE、记忆与算力优化
- **状态**：独立提案，待评审；不是已批准的最终架构
- **重要声明**：本文件提出目标结构和验证计划，不把现有 PR 中的原型、静态估算或未运行测试描述为已验证收益。

---

## 0. 核心主张（一页摘要）

我建议 ADGI 采用**全分辨率可信主路径 + 可学习的分层认知通信 + 多速率压缩研究路径 + 独立证据回取平面**的组合架构，而不是在“全序列 dense attention”与“先压缩再计算”之间二选一。

1. **主干**：保留 80 层共享 Transformer 作为统一深层计算主干。80 层必须是实际实例化的 80 个 block，而不是配置标签。宽度、注意力头数、FFN/MoE 结构应由目标硬件和质量实验确定，不在没有证据时永久锁定某个小宽度。
2. **全上下文控制路径**：所有有效原始 token 都必须进入可审计的完整计算路径；分块只改变 attention 的局部计算边界，不得丢 token、跳层或以检索代替计算。该路径是质量基线和事实保真控制组。
3. **跨块认知通信**：PICE 类 request-local latent exchange 作为可训练通信机制，研究每 4/8 层等间隔，但必须和“末端融合”基线同数据、同参数预算、同训练 token 预算对照。PICE 不因已经有代码就自动成为默认架构。
4. **压缩预训练**：HCCP 不应直接替代全分辨率主路径。先做因果边界明确的 continuation/reconstruction 目标，学习压缩表示如何服务后续预测；所有压缩路径都要保留 source span 和可回取证据。压缩表示不等价于原始 token 已经经过 80 层。
5. **认知状态**：LCSI 不应只是额外拼接的一组向量。它应成为可读、可写、可更新、可遗忘、可冲突标记的状态平面；状态更新要受 request/tenant 隔离、来源追踪、版本与置信度约束。
6. **动态算力**：先做硬件 profiling 和算子级优化，再研究 token/chunk/expert 动态计算。任何动态跳层/跳 token 都是独立实验臂，不得污染全 token × 全层控制路径。
7. **证据与记忆**：lossless context intake、manifest、byte-span、哈希校验、ACL 与精确回取是独立可信平面；retrieval 可辅助回答和验证，但不能悄悄缩减主路径应计算的上下文。

**推荐的最终方向**：全分辨率路径作为 correctness anchor；PICE 作为跨块认知通信候选；HCCP 作为可选的训练/推理多速率候选；KV/权重/激活压缩作为独立资源轴。通过统一基准评审后，才决定是否组合进入生产主干。

---

## 1. 目标与非目标

### 1.1 目标

- 建立可扩展到 80 层及更深的 ADGI 原生 Transformer 主干。
- 支持至少 600 KiB 的请求上下文容量；在 ByteTokenizer 最坏情况可对应约 614,400 token。实际 token 数由 tokenizer 决定。
- 明确区分“原始 token 被完整计算”“压缩表示被深层计算”“原文被外部检索”三种语义。
- 让长上下文中的远距离信息通过可训练机制参与深层推理，而非只在最后做一次不可解释的平均池化。
- 将认知状态、MoE、长期记忆和证据回取纳入统一接口与训练目标。
- 在目标硬件上提升有效吞吐和单位能耗质量，而不是只追求 GPU utilization、理论 MAC 降幅或参数压缩率。
- 保证精确数字、代码、JSON、否定信息、顺序信息和冲突事实可以被保留、定位、核验。

### 1.2 非目标

- 不承诺单卡在任意硬件上以低延迟处理 614,400 token；必须给出资源配置和降级策略。
- 不把 80 层、600 KiB 或某个压缩比本身当成智能水平证明。
- 不把 BM25、向量检索或摘要当成完整上下文计算。
- 不默认 PICE、HCCP、MoE、低秩、稀疏或量化任何一项一定优于基线。
- 不允许压缩块内未来 token 泄漏到预测该块内部较早 token 的条件表示。
- 不为追求吞吐而丢弃有效 token、跳过强制层覆盖，除非进入单独标注的动态计算实验臂。

---

## 2. 总体架构

### 2.1 五个平面

| 平面 | 核心职责 | 主要模块 | 必须保持的边界 |
|---|---|---|---|
| A. 原始输入与证据平面 | 无损接收、切块、校验、来源定位 | Context Intake、Manifest、SHA-256、Byte Span、ACL | 原文可重建；检索不替代主计算 |
| B. 全分辨率计算平面 | 所有有效 token 进入完整深层主干 | Tokenizer、Chunk Scheduler、80L Transformer、MoE | token coverage × layer coverage 可审计 |
| C. 认知通信平面 | 跨 chunk、跨层传递全局状态 | LCSI、PICE、Request-local Latent Bank | 请求隔离、mask 正确、可训练、可追溯 |
| D. 多速率压缩平面 | 学习短/中/长期表示和低成本继续预测 | HCCP、reconstruction、continuation、distillation | 与全分辨率路径独立对照；因果性明确 |
| E. 资源执行平面 | 在硬件约束下安排计算、缓存和并行 | Micro-batching、Checkpoint、KV/Weight/Activation compression、Kernel backend | 实测决定默认；质量不回退 |

### 2.2 数据流

**可信全分辨率路径：**

1. 接收原始请求字节，校验编码与长度。
2. 生成 lossless manifest，记录 chunk byte ranges、哈希和来源元数据。
3. 重建完整文本后一次性 tokenization，避免 BPE 在 intake chunk 边界被重置。
4. 生成连续 token chunks；记录原始 token index、position、mask、source byte span。
5. 按 micro-batch 将 chunk 送入共享 Transformer。每个有效 token 必须覆盖全部 80 层。
6. 可选地在指定 layer boundary 运行 PICE 状态读取/写入；PICE 不允许跨 request 混合。
7. 汇总认知状态并通过既有 LCSI 接口供下游生成读取。
8. 正常生成；精确事实核验可通过 manifest 回取原文 span。

**压缩研究路径：**

1. 从同一原始 token 序列构造压缩表示。
2. 压缩器输出 latent slots、来源 token ranges、因果可用时间点和质量/置信度信息。
3. continuation target 只能读取其之前已可用的压缩状态；同块双向摘要不得预测同块内部 token。
4. 同时训练 reconstruction 与 continuation，防止只学到平滑摘要而丢失可预测细节。
5. 与全分辨率路径做蒸馏或多任务对齐，但不得把压缩路径标记为全 token 全层覆盖。

---

## 3. 核心算法提案

### 3.1 80 层分块主干

令输入 token 序列为 (X=(x_1,\ldots,x_N))，chunk 长度为 (C)，chunk 数为 (M=\lceil N/C\rceil)。第 (m) 个 chunk 为连续区间 (X_m)。

每个 chunk 经共享参数的 80 层 Transformer：
[
H_m^{(0)}=Embed(X_m),\qquad
H_m^{(l+1)}=Block_l(H_m^{(l)}),\quad l=0,\ldots,79.
]

要求：
- 对所有有效 token (i)，存在完整的 80 次 block evaluation 记录。
- padding 不计为有效 token，不参与 attention、pooling、MoE dispatch 或 loss。
- position encoding 使用全局 token position，不能每个 chunk 都从零开始。
- chunk 顺序和位置变化必须能在适当任务上影响全局状态；但不能用简单的“输出不同”代替长程任务质量测试。
- 最终 chunk 融合不得把所有 token 细节假设为无损保留；必须记录 latent bottleneck 容量和信息损失。

### 3.2 跨块认知状态通信（PICE 候选）

设每个请求维护 (K) 个全局 latent：
[
G_r^{(s)}\in\mathbb{R}^{K\times d},
]
其中 (r) 是 request，(s) 是交换阶段。每隔 (q) 层执行一次通信。

对 chunk (m) 在该阶段的 hidden states (H_m)，通过 masked compressor 得到局部摘要：
[
Z_{r,m}^{(s)}=Compress(H_{r,m}^{(s)}, position_m, mask_{r,m}).
]

同一 request 的有效 chunk summaries 聚合：
[
\widetilde G_r^{(s)}=CrossAttn(Q=G_r^{(s)},K=Z_r^{(s)},V=Z_r^{(s)},mask).
]
[
G_r^{(s+1)}=Norm(G_r^{(s)}+\gamma_s\widetilde G_r^{(s)}).
]

下一层区间内，chunk hidden states 可通过 cross-attention 读取 (G_r^{(s+1)})。

**约束：**
- 同一阶段所有 chunks 必须先完成当前层区间，再统一更新 request latent；不能出现 chunk 顺序依赖的异步更新，除非另设明确实验。
- mask 必须覆盖左 padding、内部 padding、末尾 padding 和全 padding chunk。
- request/tenant 间 latent 完全隔离。
- 交换位置编码必须能区分 chunk 次序。
- 初始 gate 为零可让主干起步接近 identity，但必须检查 gate 与投影层梯度何时真正启动；不能只检查“梯度不是 None”。
- (q=0) 对应无周期交换的控制基线；建议先测 (q\in\{8,4\})，(q=2) 作为高通信成本实验。
- 不默认 PICE 胜出：只有在长程任务质量有统计显著提升、资源成本可接受时才晋级。

### 3.3 认知状态（LCSI 的目标演进）

我建议把 LCSI 状态明确定义为带来源的状态对象，而不只是 tensor：
[
S=(V, M, P, C, T, A),
]
其中：
- (V)：state vectors；
- (M)：有效性 mask；
- (P)：来源位置/byte spans；
- (C)：置信度或证据强度；
- (T)：版本、时间和有效期；
- (A)：访问控制/请求作用域标签。

状态更新分成五类：
1. **WRITE**：写入新状态，必须附来源和任务上下文。
2. **READ**：按任务查询，受 ACL 和 token budget 限制。
3. **UPDATE**：新证据更新旧状态，保留版本链。
4. **CONFLICT**：互相矛盾时并存标记，不在 MVP 自动合并。
5. **FORGET/ARCHIVE**：按策略衰减、归档或失效，不静默删除来源。

训练目标可以组合：
[
L=L_{next}+\lambda_{retr}L_{retrieval}+\lambda_{state}L_{state}
+\lambda_{cons}L_{consistency}+\lambda_{prov}L_{provenance}.
]
各项权重必须消融，不预设统一最优值。早期先保证 next-token 主目标稳定，再逐步加入状态目标。

### 3.4 HCCP 压缩预训练

建议将 HCCP 分为独立实验轴：

- **HCCP-S**：序列长度压缩（block/stride latent）。
- **HCCP-RC**：重建 + continuation 双目标。
- **HCCP-MR**：多速率表示，浅层保留局部细节、深层使用低分辨率状态。
- **HCCP-D**：teacher/student 蒸馏，约束压缩路径与全分辨率路径的行为差异。

推荐损失：
[
L_{HCCP}=\alpha L_{recon}+\beta L_{continuation}
+\eta L_{distill}+\mu L_{boundary}.
]

因果规则：
- 每个 latent slot 必须记录 source token range。
- 一个 block 内双向汇聚出的 slot 只能用于预测该 block 之后的 target。
- 需要预测块内 token 时，必须使用 boundary-aligned partial-block states 或严格因果压缩器。
- 每个 next-token target 恰好被监督一次；不得重叠或遗漏。
- 精确字符串、代码、JSON、数字、否定词和实体关系应设置专门保真任务。

**晋级门槛**：压缩路径在固定训练预算下达到预设质量下限，并在目标硬件上实测降低延迟/显存/能耗；否则保留为辅助分支，不进入默认主干。

### 3.5 MoE 与动态计算

MoE 的价值是条件化参数容量，不等于免费加速。建议：
- 专家路由按有效 token 执行，padding 不参与路由。
- 记录每层 expert load、router entropy、overflow、dropped tokens（目标应为零或显式定义）。
- aux loss 的全局统计范围要明确：跨 chunk、跨 microbatch 的 token weighting 不能悄悄改变目标定义。
- 先做固定 top-k 专家基线，再评估共享专家、层级路由和负载均衡。
- Mixture-of-Depths / token skipping / early exit 作为独立实验，不能替代 full token × full layer 控制组。

---

## 4. 计算、显存与硬件成本

### 4.1 复杂度口径

对 (N=614,400)、(C=2,048)、(M=300)、(L=80)、(d=256)、(d_{ff}=704)、8 个 query heads：

- 分块局部 attention 的 token-pair 数约为 (M C^2)，相较同长度 dense attention 的 (N^2) 约减少 (M=300) 倍；这只是 attention pair 数，不是端到端加速比。
- 仅按三组 SwiGLU linear maps 粗估：
[
MAC_{FFN}\approx 3LNd d_{ff}\approx 26.6T.
]
- Q/K/V/O projection、attention score/value、norm、RoPE、PICE、tokenizer、padding、latent fusion、内存搬运等需分项统计。
- 所有 MAC 估算必须注明实际执行 token slots、有效 token 数、padding slots、batch、dtype 和是否包含 MoE experts。

上述是公式估算，不是 GPU FLOPs、延迟或能耗实测。

### 4.2 PICE checkpoint memory

单个全请求 hidden boundary：
[
614400\times256\times2\ bytes=300\ MiB
]
（BF16，单请求）。

若每 (q) 层一个 checkpoint range，理论保留边界输入下限约为：
- interval 8：10 个 ranges，约 2.93 GiB；
- interval 4：20 个 ranges，约 5.86 GiB；
- interval 2：40 个 ranges，约 11.72 GiB。

这是特定实现假设下的 retained boundary input 下限，不是峰值 VRAM。还未包含权重、优化器、latent、autograd metadata、attention/FFN workspace、allocator fragmentation、临时副本。必须实测 allocated/reserved peak。

### 4.3 资源优化优先级

建议按以下顺序，而不是同时把所有压缩手段叠加：

1. **Profiler 定位**：PyTorch profiler、Nsight Systems/Compute；确认 SDPA 实际 kernel、HBM 读写、kernel launch、occupancy、SM utilization。
2. **算子执行**：fused RMSNorm/rotary/MLP、FlashAttention-compatible SDPA、减少不必要的 K/V materialization；每项都做数值 parity。
3. **调度**：chunk micro-batching、短尾 chunk 策略、动态 batch、CPU/GPU pipeline；统计 padding waste。
4. **训练内存**：activation checkpoint、selective recompute、optimizer state sharding、activation offload；比较重计算与通信成本。
5. **权重/激活压缩**：BF16→FP8/INT8、低秩、结构化稀疏；必须使用目标硬件真正加速的 kernel。
6. **多卡序列并行**：Ulysses/Ring/sequence parallel，明确 All-to-All / ring communication 与计算重叠；单卡 chunk microbatch 不可冒称多卡序列并行。

### 4.4 硬件实测要求

至少报告：
- GPU 型号、显存、驱动、CUDA、PyTorch、kernel backend；
- 参数量、有效 token 数、执行 token slots、padding 比；
- BF16/FP16/FP8/INT8 精度；
- warmup、同步、重复次数、随机种子；
- tokens/s、step time、p50/p95 latency；
- peak allocated/reserved VRAM、host RAM、HBM throughput；
- SM occupancy/utilization、kernel launch count；
- 能耗或可获得的功率/能量代理指标；
- 训练和推理分开报告，短上下文和 600KiB 压力测试分开报告。

---

## 5. 训练路线

### Phase T0：正确性基线
- 先固定 tokenizer、数据格式、position、mask、loss masking。
- 验证 80 层真实实例化、forward/backward、checkpoint/resume。
- 验证全 token × 全层 coverage 和小模型 dense control parity。
- 先用小模型确认算法语义，再扩大模型；小模型通过不等于大模型质量已验证。

### Phase T1：全分辨率预训练
- 以标准 causal next-token objective 为主。
- 训练数据按语言、代码、结构化数据和任务类型做可审计切分。
- 训练/验证/测试严格去重，防止近重复泄漏。
- 记录 NLL/PPL、代码执行/单测、JSON schema、精确复制与长程依赖指标。

### Phase T2：认知通信
- 对照 A0：末端融合；A1：PICE interval 8；A2：interval 4；A3：interval 2。
- 参数量和训练 token 预算尽可能匹配；额外参数/算力单独列账。
- 先验证 gate、latent reader、reducer 的有效梯度和训练稳定性。
- 观察长程证据整合、跨段指代、否定/冲突事实和顺序推理。

### Phase T3：压缩预训练
- 单独训练 HCCP-S / HCCP-RC / HCCP-MR / HCCP-D。
- 逐步增加压缩率，不一次从 1x 跳到高倍数。
- 将压缩表示用于后续 continuation，不把同块双向 summary 泄漏到同块早期 target。
- 以相同训练 FLOPs/token budget 与全分辨率基线比较。

### Phase T4：联合微调
- 仅把通过单项门槛的 PICE/HCCP/LCSI 模块组合。
- 先冻结主干训练 adapter，再小学习率联合微调，最后按消融决定是否继续。
- 保留可回滚 checkpoint 和模块开关。

### 优化器与恢复
- 采用成熟 AdamW 类优化器作为初始对照；再评估 fused optimizer、分片 optimizer。
- 记录 optimizer、scheduler、RNG、sampler、数据游标、scaler、模块状态和版本。
- checkpoint 必须可在中断后恢复到相同训练状态；验证跨设备/跨精度恢复误差。

---

## 6. 推理路线

- **短上下文**：可走普通 causal Transformer 路径，避免 manifest/chunk 机制造成不必要开销。
- **长上下文**：lossless intake → whole-request tokenization → chunked full-resolution encoder → 可选 PICE → LCSI conditioned generation。
- **多 prompt 复用**：同一请求上下文可编码一次并广播给多个 target prompt，但必须区分 context encoding batch 与 target prompt batch。
- **缓存**：分别定义 token cache、chunk hidden cache、latent state cache、KV cache；每个缓存要绑定 model version、tokenizer version、context hash、ACL/version pin。
- **降级**：资源不足时明确拒绝、排队、降低并发或采用已验证的压缩模式；不得静默删 token 或假称全上下文已计算。
- **故障**：manifest/hash 失败、mask 无效、latent batch 不匹配、OOM、checkpoint mismatch 均 fail closed，并提供可诊断错误。

---

## 7. 与现有 ADGI 模块的接口决策

| 模块 | 本提案态度 | 必须保持/调整 |
|---|---|---|
| Native Transformer | 保留为统一主干 | 80 层 profile 必须真实构造；layer-range API 不能破坏原 forward/cache |
| FullContextComputer | 保留为 correctness anchor | 保证全 token × 全层覆盖；优化 chunk batching 和成本统计 |
| Lossless Context Intake | 保留 | 原文可重建、byte span 精确、manifest 可校验 |
| LCSI | 保留并深化 | 从裸 latent tensor 演进为带来源、mask、版本、作用域的认知状态 |
| PICE | 候选实验，不设默认 | 与末端融合同条件对照；checkpoint memory 和通信成本实测 |
| HCCP | 独立压缩实验轴 | 明确 causal contract；保留全分辨率 control |
| MoE | 保留候选 | 路由统计、overflow、aux loss scope、padding 处理必须透明 |
| KV 压缩 | 独立资源轴 | 不与 input token compression 混淆 |
| 参数低秩/稀疏/量化 | 独立资源轴 | 以目标硬件 kernel 实测为准 |
| Retrieval / Memory | 辅助证据和长期状态 | 不替代应进入主干的原始上下文；ACL 每次读取重新验证 |

---

## 8. 主要风险与反例

1. **末端 latent bottleneck 丢信息**：平均池化可能丢失精确数字、顺序、否定和局部细节。需设置精确抽取和反事实测试。
2. **PICE 过度通信**：interval 越小，通信、latent compression 和 checkpoint 边界成本越高；可能质量收益不足以抵消成本。
3. **PICE 门控停滞**：零初始化 gate 可保护初始主干，但如果 gate 长期接近零，新增模块可能形同虚设。
4. **压缩因果泄漏**：块内双向 latent 用于预测块内 token 会泄漏未来信息。
5. **压缩不可逆**：高压缩比可能抹掉罕见代码符号、数字、拼写和实体关系。
6. **MoE 负载失衡**：少数专家过载、router collapse、token overflow 会抵消稀疏计算收益。
7. **理论稀疏不等于硬件加速**：非结构化 sparse kernel 可能比 dense kernel 更慢。
8. **小模型实验外推失败**：小 hidden size / 短序列通过不代表 80 层、600KiB、真实 GPU 通过。
9. **上下文容量与可用显存冲突**：训练 checkpoint boundary memory 可能成为主要限制，必须提供 batch/interval/dtype frontier。
10. **检索幻觉**：检索结果不完整时，模型可能把“未检索到”误判为“原文不存在”；必须保留来源和覆盖率。
11. **状态冲突覆盖**：新旧记忆若自动覆盖，会导致历史事实或约束丢失；MVP 应并存冲突并显式解决。
12. **指标被优化**：只追 tokens/s 或 GPU utilization 会鼓励丢 token、跳层或降低质量；必须使用质量-资源 Pareto。

---

## 9. 实施拆分与回滚

| 里程碑 | 交付 | 晋级条件 | 回滚 |
|---|---|---|---|
| M0 统一接口 | tokenizer/manifest/position/mask/coverage contract | 全量正确性测试通过 | 回到现有 Native forward |
| M1 全分辨率基线 | 80L full-context encoder + benchmark | coverage、梯度、资源可测 | 保留原 baseline |
| M2 PICE 候选 | interval 8/4 研究路径 | 长程质量显著提升且资源可接受 | exchange_interval=0 |
| M3 LCSI 状态 | 来源、版本、ACL、冲突状态 | 状态任务和隔离测试通过 | 只用短期 latent |
| M4 HCCP 候选 | causal compressor + RC objective | 因果、保真、质量/资源门槛通过 | 回到全分辨率路径 |
| M5 硬件优化 | fused kernels、checkpoint、parallel | parity + 目标硬件实测收益 | 关闭单项 backend |
| M6 联合主干 | 选择通过评审的模块组合 | 复现实验和消融均通过 | 模块级开关回滚 |

所有实验均保留配置、commit SHA、数据版本、随机种子、硬件信息和日志。任何默认行为变更必须有 ADR。

---

## 10. 统一验收与评审规则

### 10.1 固定比较条件

- 同一 tokenizer、数据集与 train/validation/test split；
- 同一模型层数、参数预算或明确报告参数差异；
- 同一训练 token/FLOPs 预算；
- 同一硬件、精度、batch、随机种子；
- 至少 3 个随机种子；资源昂贵时先做筛选实验，再对候选做完整复验；
- 训练与推理分开比较；短上下文与 600KiB 压力测试分开比较。

### 10.2 质量指标

- NLL/PPL；
- 长上下文跨 chunk 检索与推理；
- 多跳证据整合、跨段指代、顺序依赖；
- 精确数字、代码、JSON、符号和 byte-span 还原；
- 否定信息、互相矛盾事实、时间先后；
- 代码编译/单测/执行结果；
- 事实来源可追溯率和 unsupported claim rate。

### 10.3 资源指标

- tokens/s、step time、p50/p95 latency；
- peak allocated/reserved VRAM、host RAM；
- HBM throughput、SM utilization、kernel launch count；
- 训练成本、推理成本、能耗；
- padding waste、checkpoint boundary memory、通信 bytes；
- 失败率、OOM frontier、并发容量。

### 10.4 决策规则

- **Correctness gate**：任何 token coverage、因果性、request isolation、mask 或梯度错误，直接不晋级。
- **Quality gate**：候选不能在关键精确任务上出现不可接受回退；长程质量收益须在多 seed 上可复现。
- **Efficiency gate**：必须在目标硬件上有实际吞吐/延迟/显存/能耗改善，理论 MAC 降低不够。
- **Complexity gate**：若收益微小但引入大量状态、接口和运维复杂度，优先保留简单基线。
- **Promotion gate**：只有通过上述门槛的模块才允许改变默认路径。

---

## 11. 与其他提案的比较矩阵（待补齐）

| 决策维度 | ChatGPT 本提案立场 | 豆包提案 | 其他参与方 |
|---|---|---|---|
| 80 层主干 | 保留统一共享主干，宽度由实验定 | 待提交 | 待提交 |
| 600KiB 上下文 | 全分辨率路径作为正确性锚点；压缩独立实验 | 待提交 | 待提交 |
| 跨 chunk 交互 | PICE 候选，对照末端融合 | 待提交 | 待提交 |
| HCCP | 因果 continuation + reconstruction，多速率消融 | 待提交 | 待提交 |
| LCSI | 带来源/版本/ACL 的可更新状态平面 | 待提交 | 待提交 |
| MoE | 条件参数容量；不宣称自动加速 | 待提交 | 待提交 |
| KV/权重压缩 | 独立实验轴，硬件 kernel 实测 | 待提交 | 待提交 |
| 动态计算 | 保留全覆盖控制组，动态路径单独评估 | 待提交 | 待提交 |
| 默认架构决策 | 统一评审后形成 ADR | 待提交 | 待提交 |

---

## 12. 本提案的明确结论

我不建议现在把 PICE 或 HCCP 任何一个直接定为 ADGI 唯一主路线，也不建议因为“全上下文”就忽略其显存、计算和通信成本。

我建议把 ADGI 的长期架构目标定义为：

**一个 80 层共享深层主干，拥有可审计的全分辨率上下文计算控制路径；通过可训练的 request-local 认知状态实现跨块通信；通过因果安全的多速率压缩学习降低长序列资源成本；通过无损证据平面保证精确事实可追溯；最终由统一 benchmark 决定哪些模块进入默认路径。**

这是一条组合路线，但不是把所有技术无条件叠加。各模块必须先独立证明价值，再通过接口组合；任何不能证明质量收益或真实资源收益的复杂机制，都应保留为可选实验或被淘汰。

**待评审问题**：
1. 全分辨率路径是否应作为长期 correctness anchor，还是允许压缩主路径成为默认？
2. PICE 应采用保留 hidden states、重计算，还是分层 checkpoint/offload 的混合策略？
3. HCCP 的第一项主实验应选 boundary-aligned continuation，还是 reconstruction + continuation 联合目标？
4. LCSI 是否应从 tensor API 升级为带 provenance/version/ACL 的状态对象？
5. 80 层模型的宽度、FFN/MoE 比例和参数预算应由目标硬件基准反推，还是先固定研究配置？
6. 动态深度/动态 token 计算是否可以作为未来主干方向，还是只保留为独立加速臂？

评审结束后，建议由各方共同形成 ADR，列出采用项、拒绝项、组合接口、证据、剩余风险和重新评估触发条件。
