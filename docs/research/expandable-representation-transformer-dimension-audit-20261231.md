# ADGI 动态表示容量：Transformer 维度依赖审计（2026-12-31）

## 审计范围

本审计基于分支 `chatgpt/expandable-token-representation-research-20261231` 当前父基线代码，检查：

- `adgi/native_transformer.py`
- `adgi/native_moe.py`
- `adgi/native_training.py`
- `adgi/native_checkpoint_store.py)

这是静态源码审计，不是训练实验；没有修改模型实现，没有测量 FLOPs，也没有声称某候选机制已经有效。

## 1. 审计结论

当前 ADGI Native Transformer 的 `d_model` 是整个主干的统一宽度契约，不是仅仅决定 Token Embedding 行向量长度的一个局部参数。若想让每个 token/上下文位置拥有不同数量的有效表示容量，必须处理主干中多处依赖。

关键结论：

1. **输入 embedding 不是唯一耦合点。** Token embedding、context-type embedding、注意力 Q/K/V/O、RMSNorm、SwiGLU/MoE、残差流、LCSI 状态向量、最终归一化和输出头都使用或要求统一宽度。
2. **变长向量无法直接进入当前主干。** 现有 attention、residual、normalization 和 FFN 都以 `[batch, sequence, d_model]` 稠密张量为契约。
3. **只做 mask 不等于节省计算。** 如果投影矩阵仍按最大宽度执行完整稠密 GEMM，最多只是降低部分激活值，不能据此宣称 FLOPs 或延迟下降。
4. **真正的按位置动态容量比按 token ID 固定容量更能表达上下文差异，但也更难执行。** 同一词项可能在不同上下文有不同语义/信息量；固定词项容量无法充分反映这种变化。
5. **模型扩展与 checkpoint/optimizer 恢复是高风险耦合。** 当前恢复路径严格比较模型配置和 state-dict key/shape，并预检 optimizer state；改变参数形状或新增模块需要明确的迁移协议。
6. 因此第一版不应尝试“任意长度向量直接进入 Transformer”。最可控的候选是：**每个位置有可变数量的稀疏系数/块，但通过一个明确的计算接口与主干协作**；再验证是否能把稀疏性传递到主干算子，而非在入口处立即稠密化。

## 2. 维度依赖清单

| 子系统 | 当前依赖 | 动态容量影响 |
|---|---|---|
| Token embedding | `nn.Embedding(vocab_size, d_model)` | 直接查表固定宽度；若按 token 类型分配不同宽度，batch embedding 需要分桶/稀疏存储或统一投影 |
| Context type embedding | `nn.Embedding(context_types, d_model)` | 所有类型向量与主干宽度相同；不能独立变长 |
| Attention Q/K/V | 输入线性层输出 `n_heads × head_dim`、`n_kv_heads × head_dim` | 当前要求输入统一 `d_model`；head_dim 由 `d_model / n_heads` 决定 |
| Attention O projection | 将拼接后的多头结果映射回 `d_model` | 输出必须与 residual 流同宽 |
| RoPE | 每头维度必须为偶数；频率表依赖 head_dim | 动态 head_dim 会影响旋转频率、缓存兼容和 checkpoint |
| RMSNorm | 归一化权重长度为 `d_model` | 参数形状固定；动态宽度需分块/掩码归一化定义 |
| Residual stream | `x = x + attention(x)` 与 `x = x + FFN(x)` | 相加两侧形状必须一致；不同位置不同宽度不能直接相加 |
| SwiGLU | `d_model → d_ff → d_model` 的 gate/up/down 投影 | 输入和输出宽度固定；只压缩中间激活不等于表示维度动态 |
| MoE | Router 输入宽度为 `d_model`，专家输入/输出也回到 `d_model` | top-k 专家路由是专家稀疏，不是每个 token 的表示维度稀疏；不能混为一谈 |
| LCSI pooled state | cognitive state vectors 形状要求 `[batch, state_sequence, d_model]` | 外部状态必须与主干宽度一致 |
| LCSI cross-attention | Q/K/V 按当前 d_model 和 heads reshape | 状态输入、注意力头与输出投影均依赖统一宽度 |
| LCSI record encoder | token/type embedding 相加，位置编码长度为 d_model，MLP 输出 d_model | 记录编码器同样固定宽度 |
| Final norm | `RMSNorm(d_model)` | 最终隐藏态宽度固定 |
| LM head | `Linear(d_model, vocab_size)`，可与 token embedding 权重绑定 | 输出 logits 依赖共同隐藏宽度；动态输入要定义投影或分块输出计算 |
| KV cache | 每层保存固定 head 数、head_dim、序列长度的 K/V 张量 | 动态容量若影响 K/V 宽度，缓存结构、拼接、批处理和续写一致性都要重做 |

## 3. 关键源码证据

### 配置与注意力

- `NativeTransformerConfig.validate()` 要求 `d_model % n_heads == 0`，并要求 `head_dim = d_model // n_heads` 为偶数以支持 RoPE。
- `GroupedQueryAttention.__init__()` 中 Q/K/V/O 投影的输入/输出维度由 `d_model`、`n_heads`、`n_kv_heads` 固定决定。
- 前向将 Q/K/V reshape 为固定头数和 head_dim；RoPE 频率 buffer 同样按 head_dim 初始化。
- K/V cache 沿 sequence 维拼接，head 数和每头维度必须与已缓存张量完全相同。

### FFN、归一化和残差

- `RMSNorm` 有长度为 `d_model` 的可学习权重。
- `SwiGLU` 使用 `d_model → d_ff` 的 gate/up 投影和 `d_ff → d_model` 的 down 投影。
- Transformer block 在 attention 和 FFN 后都直接执行残差相加，因此每个子层输出必须回到共同的 `d_model`。
- `NativeTopKMoE` 的 router 和每个 expert 都显式验证/使用固定宽度。MoE 的 top-k 只选择专家，不会自动令隐藏表示变成变宽或稀疏维度。

### 上下文状态与输出

- `context_type_embedding` 与 token embedding 都使用 `d_model`，上下文前缀通过相加后拼接进主干。
- LCSI 的 pooled/cross-attention 状态输入均验证最后一维等于 `d_model`；记录编码器也生成 `d_model` 宽向量。
- `final_norm` 和 `lm_head` 仍依赖 `d_model`；tied embedding 时输入 embedding 与输出头共享同一权重矩阵。

### 训练、优化器和 checkpoint

- `train_native_transformer()` 在没有外部 optimizer 时对 `model.parameters()` 一次性创建 AdamW。
- AdamW 为参数张量保存逐参数状态；训练中直接替换/扩展参数形状，不能假定旧 optimizer state 可安全沿用。
- `save_native_checkpoint()` 保存 `model.config.to_dict()`、完整 `model.state_dict()`、optimizer state、trainability 标记、训练状态、数据源状态和 RNG 状态。
- `load_native_checkpoint()` 对保存配置和目标配置做架构比较；对 state-dict keys 做完整匹配；在真正修改模型前先用 optimizer 副本预检 optimizer state。
- EWC 的 Fisher/anchor 也是按参数名和参数形状验证；模型扩展时必须定义旧参数锚点迁移、新参数初始化和重要性状态缺省策略。
- durable checkpoint store 会保存模型配置和 checkpoint 状态摘要；动态结构需要版本化的架构 manifest，而不能仅靠改一个 `d_model` 数字。

## 4. 按 token 类型 vs 按上下文位置

### 按 token 类型分配容量

优势：
- 可把高频词项的容量配置做缓存；
- 词项表示表的内存可按需增长；
- 便于静态参数预算和词项级统计。

局限：
- 同一词项在不同语境中的语义、句法角色和信息贡献可能不同；
- 对 byte/tokenizer-free 输入，基础 byte ID 只有极小的固定集合，按 ID 分配宽度几乎无法表达词/短语层面的容量；
- 如果先把所有词项编码成固定 BPE ID，方案又依赖固定词表，削弱开放组合目标；
- 词项宽度不同仍不能直接进入标准 residual stream。

### 按上下文位置分配容量

优势：
- 同一个符号/词项可以随上下文复杂度改变有效表示；
- 与动态 patch、局部不确定性、上下文组合更自然衔接；
- 不需要把 token ID 当作永久语义身份。

局限：
- 每个位置需要容量门控/稀疏索引；
- batch 中不同位置激活模式不同，可能产生分桶、padding 和 kernel 调度开销；
- 若在进入主干前统一投影成 dense d_model，表示层参数/存储可能节省，但主干 FLOPs 不一定减少。

**审计建议：第一轮以“按上下文位置”作为研究变量；保留按 token 类型作为后续对照，不同时做。** 这只是研究优先级建议，仍需实验验证。

## 5. 候选计算契约

### R1：位置相关的稀疏系数/块 + 固定宽度工作空间

每个位置仅激活若干共享基底块/系数；组合器生成共同宽度 latent vector 供现有 Transformer 使用。

- 优点：最容易与现有主干和 checkpoint 兼容；可独立研究表示参数/输入编码成本。
- 缺点：若组合器最终稠密输出完整 d_model，主干计算不减少；只能先验证表示参数、内存或输入侧计算收益。
- 必须报告组合器成本和稠密化成本。

### R2：稀疏性贯穿主干的 block-sparse Transformer

注意力投影、FFN、残差和必要的 KV cache 都消费/维护活动块，不在入口处立即稠密化。

- 优点：只有这类设计才可能把按需表示容量转化为主干实际 FLOPs/内存收益。
- 缺点：需要新的 block-sparse kernels、活动块对齐规则、归一化定义、残差合并规则和 cache schema；复杂度高。
- 应先从一个最小 block-sparse FFN/投影层原型开始，而不是同时重写所有 Transformer 层。

### R3：分桶执行的多宽度子网络

按位置活动容量分桶，执行不同宽度的投影/子网络，再合并到下一阶段。

- 优点：可以使用不同形状的稠密 GEMM，可能比任意元素稀疏更易实现。
- 缺点：分桶、重排、padding、动态 shape 编译和小 batch 利用率会产生额外成本；跨桶注意力与 residual 仍需明确定义。

## 6. 建议的最小实验顺序

1. **不训练，先做成本核算**：选定最大工作宽度和块大小，推导每层参数量、活动乘加、KV cache、门控与索引成本。
2. **输入侧 R1**：保持 Transformer 主干完全不变，只研究位置级动态系数/块组合器。此阶段只能报告输入侧参数/内存/延迟，不能宣称主干 FLOPs 节省。
3. **局部主干 R2 原型**：只在一个 FFN 或 QKV 投影上实现真实块稀疏算子；与同形状 dense、mask-only 两个对照比较。
4. **端到端验证**：只有局部原型显示稳定净收益后，才扩展到 residual、attention、KV cache 和 checkpoint。
5. **渐进增长**：最后再研究从小容量增加到更大容量时的权重/优化器/EWC/恢复迁移；不要把动态增长和动态激活在第一轮同时引入。

## 7. 需要明确的否决标准

- mask-only 或稀疏索引实现的真实 FLOPs/延迟不降：否决计算节省主张。
- 动态容量门控塌缩到固定宽度：不能称为按需分配。
- 位置级门控无法稳定适应同一 token 的不同上下文：回退为固定容量基线或改进门控目标。
- 新容量增长导致旧参数、optimizer、EWC 或 checkpoint 无法无损迁移：禁止作为持续训练主路径。
- 质量相同条件下总成本不降，或同等成本下质量下降：不判定为优于固定宽度方案。

## 8. 当前结论

当前主干可以作为可靠的固定宽度 baseline，但不是直接承载变长向量的结构。动态表示研究的真正技术难点在于**让可变容量变成可执行的稀疏计算契约**，并保证 residual、attention、KV cache、训练状态与 checkpoint 一致。

下一项工作应是独立的复杂度/张量形状核算和局部稀疏算子原型，不应直接改写整个 Transformer，也不应将本研究与 OCIR 的 byte/BPE/patch 变量合并。
