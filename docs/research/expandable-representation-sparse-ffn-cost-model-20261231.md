# Block-sparse SwiGLU 原型：计算量边界与性能实验计划（2026-12-31）

## 当前代码原型的定义

`adgi/experimental_sparse_ffn.py` 实现固定掩码下的位置级 block-sparse SwiGLU residual 更新。对于每个位置，活动坐标集合记为 I，活动坐标数为 k；共享表示宽度为 W，FFN 中间宽度为 H。

该原型对每个位置执行：
- gate/up 投影只读取活动输入列：(W_g[:,I])、(W_u[:,I])；
- SwiGLU 激活仍产生完整 H 维中间状态；
- down 投影只读取活动输出行：(W_d[I,:])；
- 只把增量写回活动坐标，其他残差坐标保持原值。

因此它研究的是“共享隐藏状态的活动坐标子集”，而不是动态改变 FFN 中间宽度 H。H 暂时固定，避免同时改变两个容量变量。

## 计算量推导

忽略 bias（当前 native SwiGLU 同样使用 bias=False）、激活函数、归一化和内存搬运：

稠密 SwiGLU 每个 token 的主要 MAC 数近似为：

[
C_{dense}=2WH+HW=3WH
]

活动 k 个输入/输出坐标时，紧凑投影的主要 MAC 数近似为：

[
C_{sparse}=2kH+kH=3kH
]

理想算术比例：

[
\frac{C_{sparse}}{C_{dense}}=\frac{k}{W}
]

例如活动坐标为总宽度的四分之一时，理论上的三组线性投影 MAC 数是稠密路径的四分之一。**这不是端到端加速比**，也不是当前 Python 原型的实测结果。

额外成本至少包括：
- 每个位置的活动块索引生成；
- gate/up/down 权重列/行 gather；
- 活动模式分组或逐位置调度；
- 小矩阵 GEMM 利用率损失；
- 临时张量、scatter/index_add；
- 前向和反向中的索引及内存流量；
- FFN 前 RMSNorm 仍读取完整 W 维；
- attention、embedding、输出头目前仍是完整宽度。

## 当前参考实现为什么可能很慢

原型使用每个位置一个紧凑矩阵计算，便于验证数学等价和梯度路径，但会带来大量小 GEMM/算子调度。GPU 上可能因 kernel launch 和低利用率而比 dense 慢很多。

后续性能实现应比较：

1. **Per-position reference**：当前实现，作为正确性 oracle。
2. **Grouped-by-mask**：把活动掩码相同的位置聚成批次，批量执行紧凑 GEMM；记录掩码组数量、padding 和重排成本。
3. **Block-sparse kernel**：如果目标硬件和框架支持，再实现专用块稀疏算子。
4. **Dense baseline**：完整稠密 SwiGLU。
5. **Fixed-small-width baseline**：统一 k 维度的紧凑稠密 SwiGLU。

## 性能实验必须控制的变量

每组至少记录：
- W、H、block_size、每位置 k 分布；
- batch、sequence length、dtype、device；
- 活动 mask 的唯一模式数量与每种模式的 token 数；
- 前向、反向分别耗时；
- gather/index、分组/排序、GEMM、scatter 分项耗时；
- 峰值显存和临时张量大小；
- MAC 理论值与实际执行路径；
- dense/sparse 输出误差和梯度误差。

使用 warmup、多次重复和同步计时；分别报告中位数和分位数，不以单次计时下结论。不同容量方案要在相同平均活动容量下比较，并控制任务质量。

## 必须回答的关键问题

1. mask 模式重复率是否足够高，使分组 GEMM 有效？
2. 当每个位置的活动模式几乎都不同时，重排/调度成本是否吞掉算术节省？
3. 小 batch 与长 sequence 的性能趋势是否相反？
4. 前向有收益时，反向是否仍有收益？
5. 在同等平均 k 下，动态掩码是否比固定小宽度有质量收益，足以抵消路由复杂度？

## 通过门槛

- 正确性测试全通过；
- dense/sparse 输出和梯度误差在预设容差内；
- 至少在目标部署硬件的一组代表性 batch/sequence 设置中，计入全部开销后有稳定收益；
- 对照 fixed-small-width，质量/成本曲线有实际优势；
- 若未达成，保留参考原型并否决性能主张，不把它接入正式模型。

## 当前状态

- 已有固定掩码 reference kernel 与单元测试。
- GitHub Actions 对应 PR 检查已触发，结果待完成。
- 尚无性能测量、训练收益或真实 Transformer 集成证据。


## Pre-norm integration boundary and reactivation

The native Transformer block applies `ffn_norm(x)` before `SwiGLU`, then adds the FFN output to the original residual stream. The prototype now takes `residual` and `ffn_input` separately. This prevents a misleading equivalence in which the normalized tensor would accidentally be used as the residual output.

The fixed-mask tests additionally cover two sequential local FFN updates: a coordinate inactive in the first layer remains unchanged in that layer, then can be selected and updated by a later layer. This establishes the intended reactivation semantics at the isolated FFN level only; it does not yet establish cross-position attention behavior or a complete Transformer implementation.


## Native implementation alignment and current omissions

The audited `SwiGLU` in `adgi/native_transformer.py` uses three bias-free linear layers:
`d_model -> d_ff` for gate and up, then `d_ff -> d_model` for down, with
`SiLU(gate) * up`. The prototype matches this projection/activation structure
and accepts the pre-normalized FFN input separately from the residual stream.

The reference function intentionally does not apply the Transformer block's
dropout. Its exact comparison therefore corresponds to dropout disabled (the
native config default), or to comparing the pre-dropout FFN branch. A later
integration experiment must preserve dropout placement and RNG behavior rather
than silently treating this reference function as a drop-in block replacement.

Attention, Q/K/V, residual attention updates, KV cache, and output projection
remain full-width and are not represented in this local FFN benchmark. Any
end-to-end claim must include those costs and test complete-block behavior.

## Next phase after correctness

The focused cloud suite passed on commit
`50262e19df8c35b88d7ac290097cdb1580422897` (17 tests: 9 FFN and 8 RMSNorm).
The workflow trigger was subsequently expanded to research-branch pushes; the
workflow-only commit `37832a4a4fb5db137f00076f3bf5f684ddc9ac1a` also passed
the focused cloud job.

A grouped-by-mask execution candidate has now been added as
`block_sparse_swiglu_residual_grouped`. It batches positions with identical
block masks, while explicitly retaining the `torch.unique`, grouping, gather,
GEMM, scatter, and backward costs. Tests compare its outputs and gradients to
the per-position reference for repeated and all-distinct mask patterns.

The focused cloud correctness run for this candidate is pending. Once it passes,
the next task is a measured comparison against the current per-position
reference, dense full-width SwiGLU, and fixed-small-width dense baseline. If mask
diversity is high, grouped execution may be worse than the reference or dense
path; that is an expected falsification outcome, not a test failure.


## Preliminary benchmark harness scope

`scripts/benchmark_expandable_sparse_ffn.py` currently measures CPU forward and
backward latency for three paths: dense masked SwiGLU, the per-position sparse
reference, and grouped-by-mask sparse execution. It sweeps the number of
distinct active-mask patterns and checks numerical agreement before timing.
This first harness does **not** yet include the fixed-small-width baseline,
GPU timing, full Transformer timing, or training-quality measurements. Its
results are only an initial CPU kernel-level diagnostic and must not be
presented as deployment acceleration.


## First CPU microbenchmark result (W=128, H=256)

The first cloud CPU run used batch=2, sequence=32 (64 positions), block_size=16,
active_coordinates=64 (50% of width), float32, and one CPU thread. Median
forward latency in milliseconds:

| Unique mask patterns | Dense masked | Grouped sparse | Per-position sparse |
|---:|---:|---:|---:|
| 1 | 0.184 | 0.229 | 3.050 |
| 4 | 0.184 | 0.426 | 3.084 |
| 16 | 0.184 | 1.206 | 3.096 |
| 32 | 0.184 | 2.296 | 3.075 |

Backward median latency in milliseconds:

| Unique mask patterns | Dense masked | Grouped sparse | Per-position sparse |
|---:|---:|---:|---:|
| 1 | 0.671 | 0.673 | 13.890 |
| 4 | 0.659 | 1.363 | 14.501 |
| 16 | 0.658 | 4.065 | 14.140 |
| 32 | 0.675 | 7.769 | 16.445 |

This preliminary result falsifies any claim that the current grouped reference
is faster than dense at 50% active width on this CPU setup. Grouping greatly
reduces the overhead of the per-position Python reference, but does not beat
dense masked execution; increasing mask diversity makes it progressively
slower. This is one CPU runner/configuration only, not a GPU or deployment
conclusion.

The workflow now sweeps active block counts 1, 2, and 4 (12.5%, 25%, and 50%
of width) to test whether lower active capacity changes the result. The
benchmark still does not include fixed-small-width or end-to-end model quality.
