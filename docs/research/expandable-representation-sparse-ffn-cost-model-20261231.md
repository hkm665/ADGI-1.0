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


## Active-capacity sweep: two cloud CPU runs

Two successful cloud runs executed the expanded sweep (19 correctness tests plus
benchmark) with W=128, H=256, B=2, T=32, block_size=16, float32, and one CPU
thread. The actual unique-mask counts were 1/4/8/8 at 12.5% active, 1/4/16/28
at 25%, and 1/4/16/32 at 50%.

The important comparison is the grouped-sparse / dense-masked latency ratio.
Across the two runs:

| Active fraction | Unique masks | Forward ratio, run 1 | Forward ratio, run 2 |
|---:|---:|---:|---:|
| 12.5% | 1 | 0.62x | 1.09x |
| 12.5% | 4 | 1.24x | 2.33x |
| 12.5% | 8 | 2.04x / 1.99x | 3.86x / 3.91x |
| 25% | 1 | 0.75x | 1.24x |
| 25% | 4 | 1.30x | 2.70x |
| 25% | 16 / 28 | 4.16x / 7.05x | 7.92x / 13.08x |
| 50% | 1 | 1.00x | 1.54x |
| 50% | 4 | 1.84x | 3.18x |
| 50% | 16 / 32 | 5.07x / 9.65x | 9.13x / 15.28x |

Ratios above 1 mean grouped sparse was slower than dense. The single-pattern
12.5% and 25% cases looked faster in one run but did not reproduce in the
second. Thus **there is no stable CPU speedup demonstrated**. Increasing mask
diversity consistently hurts grouped execution, and the per-position reference
is substantially slower than dense.

Backward measurements show the same broad pattern: occasional first-run
wins at low activity and one mask do not reproduce; grouped execution becomes
increasingly slower as the number of mask groups rises. Per-position backward
is much slower than dense.

## Decision from current evidence

- Keep both sparse implementations as correctness/research references only.
- Do not describe the grouped candidate as a performance optimization.
- Do not connect it to NativeTransformer.
- The current Python-level grouping strategy is not a viable speed path based
  on these CPU runs.
- If research continues, the next meaningful candidate is a fused/block-sparse
  kernel that avoids Python loops, repeated `torch.unique`, per-group weight
  gathers, and repeated scatter. It must be compared on target GPU hardware
  against dense and fixed-small-width baselines.
- If such a kernel is not feasible or does not produce repeatable end-to-end
  benefit, reject this branch of dynamic sparse FFN as an efficiency path.

Runs: `52945276082` and `52945252731`, both successful. These are two cloud CPU
measurements, not GPU or production evidence.


## Fixed-width compact dense baseline added

The benchmark harness now includes `fixed_width_compact`: a compact dense
SwiGLU using the same number of input/output coordinates as the dynamic sparse
case, but using one fixed coordinate subset for every position. It measures
whether per-position mask selection and grouping overhead buy anything beyond
simply running a smaller dense FFN.

This is a compute-kernel baseline, not a quality-equivalent model comparison:
the fixed subset and dynamic masks expose different coordinates. A later
training-quality comparison must give both models equal parameter/compute
budgets and allow the fixed-width baseline to learn its coordinate basis fairly.
The benchmark therefore checks fixed-baseline shape/finiteness, but does not
assert output equality with the dynamic-mask reference.

The next cloud run adds fixed-width compact forward/backward latency to the
existing dense-masked, per-position sparse, and grouped-sparse measurements.


## Fixed-width baseline: cloud CPU measurements

The focused GitHub Actions run `52945825769` completed successfully on head
`2121f57ac18f2a11d2a0a5ffaa386ac1aa94128f`. Compilation succeeded and all
19 focused tests passed. The benchmark added fixed-width compact dense SwiGLU
and measured forward/backward medians on the same CPU setup:
W=128, H=256, B=2, T=32 (64 positions), block_size=16, float32, one CPU
thread. Times below are milliseconds.

| Active coordinates | Active fraction | Unique masks | Dense forward | Fixed compact forward | Grouped sparse forward | Per-position forward |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 12.5% | 1 | 0.1094 | 0.0414 | 0.1118 | 1.8498 |
| 16 | 12.5% | 4 | 0.1109 | 0.0415 | 0.2338 | 1.8701 |
| 16 | 12.5% | 8 | 0.1099 | 0.0415 | 0.3848 | 1.8809 |
| 16 | 12.5% | 8 | 0.1108 | 0.0413 | 0.3859 | 1.9061 |
| 32 | 25% | 1 | 0.1078 | 0.0496 | 0.1293 | 2.0820 |
| 32 | 25% | 4 | 0.1094 | 0.0497 | 0.2690 | 2.1919 |
| 32 | 25% | 16 | 0.1104 | 0.0500 | 0.7862 | 2.1526 |
| 32 | 25% | 28 | 0.1092 | 0.0496 | 1.3123 | 2.1681 |
| 64 | 50% | 1 | 0.1091 | 0.0678 | 0.1633 | 2.7206 |
| 64 | 50% | 4 | 0.1094 | 0.0679 | 0.3359 | 2.7308 |
| 64 | 50% | 16 | 0.1084 | 0.0688 | 0.9703 | 2.7042 |
| 64 | 50% | 32 | 0.1093 | 0.0685 | 1.7408 | 2.7232 |

Corresponding backward medians:

| Active coordinates | Unique masks | Dense backward | Fixed compact backward | Grouped sparse backward | Per-position backward |
|---:|---:|---:|---:|---:|---:|
| 16 | 1 | 0.4167 | 0.2546 | 0.4175 | 8.9793 |
| 16 | 4 | 0.4242 | 0.2718 | 0.9442 | 9.0229 |
| 16 | 8 | 0.4227 | 0.2658 | 1.5572 | 9.0302 |
| 16 | 8 | 0.4275 | 0.2718 | 1.5631 | 9.0086 |
| 32 | 1 | 0.4129 | 0.2934 | 0.4688 | 9.9478 |
| 32 | 4 | 0.4206 | 0.3015 | 1.0439 | 10.0199 |
| 32 | 16 | 0.4213 | 0.3033 | 3.0394 | 9.9728 |
| 32 | 28 | 0.4278 | 0.3097 | 4.9495 | 10.0320 |
| 64 | 1 | 0.4093 | 0.3715 | 0.5604 | 12.0666 |
| 64 | 4 | 0.4209 | 0.3741 | 1.2531 | 12.1811 |
| 64 | 16 | 0.4128 | 0.3804 | 3.6111 | 12.1794 |
| 64 | 32 | 0.4170 | 0.3709 | 6.6047 | 12.2823 |

### Interpretation and decision

- On this CPU microbenchmark, fixed-width compact dense is faster than
  grouped dynamic sparse in every measured forward and backward case.
- Fixed-width compact is also faster than full-width dense in this kernel
  microbenchmark, as expected from using fewer coordinates. This does not
  establish equal model quality or justify globally shrinking the Transformer.
- Grouped sparse latency degrades sharply as unique mask count rises; the
  per-position reference is orders of magnitude slower than compact dense.
- The dynamic route therefore has not demonstrated a compute-efficiency
  advantage over the simpler fixed-width alternative. The current Python
  dynamic sparse execution path is rejected as a performance implementation.
- This does **not** reject the broader idea of expandable representations:
  dynamic capacity may still offer a quality, allocation, or continual-growth
  advantage, but those are separate hypotheses requiring controlled model
  training/evaluation.
- This remains a CPU kernel microbenchmark, not a target-GPU, complete
  Transformer, end-to-end training, or quality-equivalence result.

Run: `52945825769` (success; 19/19 focused tests plus benchmark).
