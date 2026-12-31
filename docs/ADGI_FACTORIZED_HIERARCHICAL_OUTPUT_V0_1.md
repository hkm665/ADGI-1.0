# ADGI 因子化分层输出实验 v0.1

## 目标

在 ADGI 自然语言表达编码表上，研究如何让模型输入和输出共享表达身份，同时避免为每个表达单独保存完整隐藏维度的 Embedding/输出权重。

该实验直接使用调用方提供的 ADGI 码表索引，不经过传统 Tokenizer，也不把传统 Token ID 转换成 ADGI 编号。

## 表示与概率定义

表达 s 所属组为 g(s)，身份向量为 z_s，组共享投影为 P_g：

```text
E(s) = P[g(s)] z[s]
local_logit(s | g,h) = (h P[g]) · z[s] + b[s]
P(s | h) = P(g(s) | h) P(s | g(s), h)
```

输入 Embedding 和组内输出 Logit 使用同一份 z[s] 与 P[g]。组路由器另有参数。组编号是模型侧计算组织，不是词性或句法标签，也不规定表达在自然语言中的永久角色。

训练时计算所有组的路由概率，但只计算目标表达所属组的组内 Softmax。目标 log-prob 与完整分层概率分布中的对应项严格一致。完整分布和精确祖先采样路径保留，便于验证和生成。

## 参数成本

因子化分层参数量：

```text
V*r + G*D*r + G*D + G + V
```

稠密共享 Embedding 参照（包含组路由和偏置）：

```text
V*D + G*D + G + V
```

其中 V 为表达数，D 为 Transformer 隐藏维度，r 为身份维度，G 为组数。参数收益依赖 V、D、r、G；组数过多或身份维度过高会抵消收益，必须按实际规模计算，不能只报告低秩本身。

## 本地验证结果

测试命令：

```bash
python test_adgi_factorized_hierarchical_head.py
```

小规模 float64 测试：V=113、D=48、r=12、G=4。

- 输入查表与物化 Embedding 一致：PASS
- 目标表达 log-prob 与完整分布对应项一致：PASS
- 完整词表概率归一化：PASS，最大误差 2.22e-16
- 对隐藏状态、身份向量、组投影、路由器和偏置的梯度等价：PASS
- 祖先采样输出范围：PASS
- 稠密参照参数 5,733；因子化分层参数 3,969；减少 30.77%

## 大词表微基准

配置：V=8,192、D=512、r=64、G=64，CPU 单线程，5 次预热、21 次计时取中位数。

| Batch | 稠密完整分布参考 (ms) | 精确目标组 NLL (ms) | 比值 |
|---:|---:|---:|---:|
| 1 | 5.470 | 0.531 | 10.30x |
| 16 | 8.896 | 2.308 | 3.85x |
| 64 | 22.949 | 6.299 | 3.64x |
| 256 | 80.080 | 9.967 | 8.03x |

**重要限制：** 两条路径计算量不同。目标组 NLL 只计算训练目标所属组的组内 Softmax，稠密参考则物化全部表达概率。比值只是内核微基准，不能称为同等工作量加速，更不能称为端到端 Transformer 训练加速。

## 尚未验证

1. 分组是否对真实自然语言表达有帮助。微基准使用取模分组，只隔离计算路径，不证明聚类质量。
2. 与现有 ADGI 自然语言模型接口、ADGINativeTransformer、预训练和 checkpoint 生命周期的集成。
3. 同一语料、同一模型规模、同一优化器、同一训练预算下的验证 NLL、训练吞吐、峰值内存和生成延迟。
4. 低秩身份维度对语义区分、未见表达组合泛化和多语言翻译的影响。
5. GPU 和不同批量场景的真实性能。

## 下一验收门

在同一 ADGI 编码语料上，对比稠密共享基线与因子化分层候选；保持 Transformer 主体、数据划分、优化器、训练 Token 预算和随机种子一致。分组至少比较随机静态分组、表达向量静态聚类、周期性重聚类。只有质量不下降且端到端成本确实下降，才考虑集成。


## 原生固定宽度模型的直接权重共享消融（2026-12-31）

已将 exact weight tying 接入 `ADGINativeCodeLanguageModel`，训练参数为
`tie_embeddings`，常规与流式训练 CLI 均提供 `--tie-embeddings`。默认关闭，保持旧模型结构与
旧 checkpoint 配置兼容。

开启后，以下输入表与输出分类器权重引用同一 Parameter，而不是初始化相同的两份参数：

- special code embedding ↔ special output weight
- dictionary code embedding ↔ dictionary output weight
- Unicode high-byte embedding ↔ high-byte output weight
- Unicode middle-byte embedding ↔ middle-byte output weight
- Unicode low-byte embedding ↔ low-byte output weight

分类器 bias、kind router、Transformer 参数和 Unicode 前序字节条件化 embedding
仍然独立。共享的是同一信息单元组件的输入/输出权重，不是整个输入向量与输出概率函数。

训练入口默认仍不共享；需要显式传入 `tie_embeddings=True` 或 CLI
`--tie-embeddings`。模型配置会记录开启状态，checkpoint resume 会据此拒绝
结构不匹配的恢复。默认关闭时不写入新增配置键，以兼容既有 untied checkpoint。

新增结构测试检查五组权重对象身份、数据存储指针、参数去重、反向传播梯度，以及
默认 untied 行为。GitHub Actions 尚需完成后才能确认该实现通过。

该改动只证明参数共享接线正确，不证明共享能提升语言建模质量或降低端到端成本。
必须在相同真实语料、固定数据划分、12 层模型、优化器、训练预算和随机种子下，
比较 tied/untied 的验证 NLL、Unicode 指标、训练吞吐、峰值显存、参数量和生成质量。
