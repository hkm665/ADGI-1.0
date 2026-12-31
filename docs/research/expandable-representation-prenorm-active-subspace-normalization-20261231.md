# Pre-Norm 下的活动子空间归一化：候选定义与公平对照（2026-12-31）

## 为什么必须单独研究

当前 NativeTransformer 的 FFN 路径是：

`residual -> RMSNorm(full d_model) -> SwiGLU -> residual add`

位置级 FFN 稀疏化如果只在 RMSNorm 之后 gather 活动坐标，虽然 FFN 投影可能只读取 k 个坐标，但 RMSNorm 仍扫描完整 W 个坐标，并且它的均方统计把 inactive residual 坐标耦合进 active FFN 输入梯度。

因此，动态表示容量若要有明确的“只使用活动子空间”语义，必须研究归一化统计是否也限制在活动坐标内。不能把两种方案当成等价实现。

## 两种归一化定义

设位置残差向量为 r，活动坐标集合为 A，活动数 k，RMSNorm 可学习缩放参数为 gamma，epsilon 为 eps。

### N-full：全宽 RMSNorm（兼容现有模型）

[
s_{full}=\sqrt{\frac{1}{W}\sum_{j=1}^{W}r_j^2+\epsilon}
]

[
u_i=\gamma_i r_i/s_{full},\quad i\in A
]

然后只将 A 中的 u 输入稀疏 FFN。其特点：
- 与当前 RMSNorm 的统计定义一致；
- inactive 坐标仍影响全宽尺度，因此有跨坐标梯度耦合；
- 归一化仍需读取 W 个坐标，不能宣称这一部分节省了 O(W) 计算。

### N-active：活动子空间 RMSNorm（改变模型语义）

当 k>0：

[
s_A=\sqrt{\frac{1}{k}\sum_{j\in A}r_j^2+\epsilon}
]

[
u_i=\gamma_i r_i/s_A,\quad i\in A
]

当 k=0 时不计算 FFN 更新，直接返回原残差。其特点：
- 归一化统计只读取活动坐标；
- inactive residual 坐标不通过归一化统计耦合到当前 FFN 分支；
- 归一化统计随活动集合和 k 改变，模型语义与预训练全宽 RMSNorm 不同；
- k 越小，均方估计的样本数越少，尺度可能更不稳定；
- 需要处理不同活动集合下的 gamma、epsilon、dtype 和数值稳定性。

## 不能混淆的结论

1. N-active 不等于“把全宽 RMSNorm 的输出 mask 一下”；前者改变统计分母和参与统计的坐标集合。
2. N-active 的归一化成本可以随 k 缩小，但 gather/index 及 kernel 调度成本仍需测量。
3. 若活动集合由学习门控决定，门控可能通过改变归一化尺度影响 FFN 输出；其梯度与离散路由策略需要单独处理。
4. 不应在未做质量实验前，将 N-active 作为现有模型的无损替换。

## 隔离实验矩阵

先用同一组残差向量、相同活动掩码、相同 gamma/epsilon 和相同 FFN 权重比较：

- R0：dense 全宽 RMSNorm + dense SwiGLU（原始参考）；
- R1：全宽 RMSNorm + 活动坐标 gather + sparse SwiGLU；
- R2：活动子空间 RMSNorm + 相同 sparse SwiGLU；
- R3：固定 k 的 compact dense RMSNorm/FFN，作为固定小宽度基线。

第一阶段只比较数值与梯度语义，不训练门控。记录：
- 活动坐标输出的均值、方差、RMS；
- 不同 k 与不同活动集合下的尺度分布；
- 对 residual、gamma、FFN 权重的梯度；
- inactive residual 的 FFN 间接梯度；
- forward/backward 数值稳定性；
- 各方案实际读取元素数、MACs 与运行时开销。

第二阶段才在相同训练数据、初始化、优化器、训练步数和活动容量预算下比较验证集 NLL/困惑度、旧能力保持与收敛稳定性。

## 预先声明的验收规则

- R1 必须与“全宽 RMSNorm 后再 mask”的数学参考路径前向/反向一致。
- R2 必须与活动集合定义的 N-active 数学参考路径前向/反向一致。
- 若 R2 只降低归一化读数，却使验证质量明显下降或尺度/梯度不稳定，不视为胜出。
- 动态方案必须与 R3 在相同平均活动容量下比较；不能只与全宽 R0 比。
- 性能结论必须计入掩码生成、gather、归一化、FFN、scatter 和反向成本。

## 当前状态

这是实验定义文档，不是实验结果。当前没有证据表明 N-active 比 N-full 更好。下一步应先为两种归一化写独立的数值/梯度测试，再决定是否进入小规模训练。
