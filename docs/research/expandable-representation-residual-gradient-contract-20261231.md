# 动态表示容量：残差保留语义与梯度路径（2026-12-31）

## 结论

当前最值得验证的局部语义是：**未激活坐标跳过当前 FFN 的输入/输出投影，但原始残差值保留，后续层可以重新激活它。**

这不是永久缩短向量，也不代表完整 Transformer 已经实现动态宽度。尤其要区分独立 FFN 输入和真实 Pre-Norm 输入：RMSNorm 会引入跨坐标梯度耦合。

## 1. 统一记号

- (r_i^{(l)} \in \mathbb{R}^{W})：位置 i 的完整残差流；
- (u_i^{(l)}=N(r_i^{(l)}))：Pre-Norm 后的 FFN 输入；
- (m_i^{(l)} \in \{0,1\}^{W})：位置 i 的活动坐标掩码；
- (F^{(l)})：SwiGLU FFN 变换；
- (D_m=\mathrm{diag}(m))。

按块选择时，同一块内掩码位相同。块大小为 b 时，活动坐标数 (k_i=b\sum_j a_{ij})。

## 2. 三种处理方式

### A. 清零后替换状态

[
r_i^{(l+1)}=m_i^{(l)}\odot F^{(l)}(r_i^{(l)})
]

inactive 旧值会丢失，不适合作为默认残差语义。

### B. 清零输入后执行完整变换

[
r_i^{(l+1)}=F^{(l)}(m_i^{(l)}\odot u_i^{(l)})
]

若 F 仍是 dense GEMM，计算量没有因此减少；输出也可能写入所有坐标。

### C. 只更新活动坐标，保留其余残差（当前优先验证）

[
r_i^{(l+1)}=r_i^{(l)}+
m_i^{(l)}\odot F^{(l)}(m_i^{(l)}\odot u_i^{(l)})
]

- active 坐标接收 FFN 增量；
- inactive 坐标在当前 FFN 子层不被写入，残差值保留；
- 后续层可用不同掩码重新激活先前 inactive 坐标。

这是局部 FFN 契约，不是完整 attention 的最终公式。Self-attention 跨位置混合还需定义 Q/K/V 的活动坐标和输出写回规则。

## 3. 梯度路径：必须区分两种情形

### 3.1 独立 FFN 输入

若 (u) 被视为独立输入张量，且掩码固定，则：

[
\frac{\partial r_{next}}{\partial r}=I
]

inactive 残差坐标只有恒等残差路径；inactive 的 u 坐标因输入掩码而没有当前 FFN 分支梯度。这是隔离算子单元测试所验证的语义。

### 3.2 真实 Pre-Norm：(u=N(r))

此时总导数为：

[
\frac{\partial r_{next}}{\partial r}
=I+D_m J_F D_m J_N
]

其中 (J_N) 是归一化 N 对完整残差 r 的 Jacobian。RMSNorm 的均方统计跨越完整隐藏宽度，因此 inactive 残差坐标可能通过归一化尺度影响 active FFN 输入，收到间接 FFN 梯度。

所以不能把“隔离算子中 inactive residual 的梯度为恒等梯度”直接外推成“完整 Pre-Norm block 中总梯度必定为恒等梯度”。这两者不同。

后续必须比较两种独立设计：
1. 沿用全宽 RMSNorm，再对归一化输入做活动坐标选择；
2. 研究只在活动子空间计算归一化统计。

第二种会改变模型的归一化语义，不能在未实验前当成等价优化。

## 4. G0 固定掩码测试

当前测试覆盖：
- sparse compact 路径与 dense masked 方程的前向等价；
- 对输入、gate/up/down 参数的梯度对照；
- 独立 FFN 输入时 inactive residual 的恒等梯度；
- inactive FFN 输入坐标没有当前 FFN 分支梯度；
- 零活动容量时输出严格等于 residual；
- 前一层 inactive 的坐标可在后一层重新激活；
- Pre-Norm RMSNorm 可能使 inactive residual 总梯度偏离 1；
- 非法 mask、宽度和 block_size 输入检查。

G0 通过只证明局部算子定义与梯度路径，不证明速度、训练收益或完整 Transformer 集成正确。

## 5. G1 学习活动掩码

只有 G0 正确后，才比较 soft gate、hard block selection、fixed/random mask。记录门控额外 FLOPs、反向成本、块利用率、掩码切换频率和门控塌缩情况。Soft gate 的稠密训练耗时不能代表 hard sparse 推理速度。

## 6. 风险与测量

- 门控长期偏爱少数块，其他块持续休眠；
- 休眠块缺少 FFN 分支梯度，首次重新激活时分布突变；
- RMSNorm、attention、KV cache、output head 仍可能保留全宽成本；
- gather/scatter、索引、分组、padding 与小 GEMM 调度可能抵消算术节省。

必须记录活动块分布、连续休眠深度、首次激活损失变化、梯度范数、前向/反向耗时、峰值显存和验证集质量。

## 7. 验收与否决

进入 G1 前：
1. sparse 与 dense masked 前向/梯度对照通过；
2. inactive residual 保留与重新激活测试通过；
3. 独立 FFN 输入与 Pre-Norm 梯度耦合分别测试；
4. 不把 mask-only dense 计算宣称为稀疏加速。

最终性能主张必须计入门控、gather、分组、padding、scatter 和反向开销，并与 dense 及相同平均活动容量的固定小宽度基线比较。

若真实稀疏执行没有稳定收益，或质量/旧能力保持不达标，就不接入正式模型。

## 当前状态

固定掩码局部 FFN 原型和云端单测已建立。尚无性能测量、训练收益或完整 Transformer 集成证据。PR #377 保持 Draft、未合并。
