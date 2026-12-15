# ADGI 1.0-alpha.88 报告（第二轮：16 项审查的代码落地与结论下修）

- 版本：`1.0-alpha.88`
- 预注册声明 SHA-256：`6ba0e3c9c99c6a7fc951c469047e587ededb56c84e5762296bb9dcda5ae9afcb`
- 报告摘要：`964869370ffac11b166e394e5446561246e3b8b9567904340aaf0fa86f8b861a`
- `artifacts/alpha88_report.json` SHA-256：`ac3a7e9019122c684652f00c63e4cf250585d372fb50910b20da9a29bc9cb630`
- 单测：941 项全过（297.2s）
- 门：14 道，13 过，G13 挂
- 裁决：`IDENTIFICATION_NOT_ROBUST_AFTER_PARAMETER_CORRECTION`

## 0. 一句话结论

**把参数计数改对之后，alpha.87 的识别结论塌了。** 这不是"修复后更好"，是"修复后原结论不成立"。本报告按事实记录这个下修，不做解释性包装。

## 1. 为什么会塌：一个算术错误撑着整个识别结论

| 模型族 | alpha.87 记的参数数 | 实际自由参数 | k=2 | k=3 |
|---|---|---|---|---|
| 潜类 `lc` | `3k` | `4k−1` | 7 | 11 |
| 中介/代理 `lc_mediator`、`lc_proxy` | `3k` | `3k+1` | 7 | 10 |

八格观测表的自由度是 7。两分类中介的自由参数正好是 7，**df = 7 − 7 = 0**。

alpha.87 写的是 `max(1, df)`，把"这个检验没有定义"变成了一个任意严格的检验。A/B/C/F 四个"识别成功"就架在这上面：它不是"数据支持唯一结构"，而是"一个没有定义的检验给出了很小的 p 值"。

处置：`df < 1` 不给 p 值，标 `untestable_by_table`，只允许靠 BIC、干预预测和 held-out 审计存活。AST 扫描确认源码里已无 `max(…df…, 1)` 形式的调用（G11）。

## 2. 十六项审查的处置状态

| # | 审查项 | 判定 | 处置 | 状态 |
|---|---|---|---|---|
| 1 | P0 `attribute()` 缺对照仍可归因 | 属实 | 对照强制，缺失返回 `PLACEBO_MISSING`/`NEGATIVE_CONTROL_MISSING` | 已修 |
| 2 | P1 BIC 参数数低估 | 属实 | `lc=4k−1`、`mediator/proxy=3k+1`，独立数值核对入测试 | 已修 |
| 3 | P1 七类验证器未进 `infer()` | 属实 | 每个 survivor 过 held-out 审计（前半重拟合、后半跑电池），FAIL 剔除 | 已修 |
| 4 | P2 G6 覆盖窄 | 属实 | **未修**，仍为单任务集合摘要 + 种子 101 | 未修 |
| 5 | P0 执行证据来自执行器自报 | 属实 | `applied_share` 改为合规率，由单位台账复算，差 >0.10 阻断 | 已修 |
| 6 | P0 归因与结构发现脱节 | 属实，最重 | 单一闭环管道，未获因果许可的测量直接丢弃 | 已修 |
| 7 | P2 G5 与 G1 重复；架构审计非递归 | 属实 | 新增 `K_holdout_threshold` 作真正留出任务；递归审计**未改** | 部分 |
| 8 | 架构审计漏 `adgi/acs/` 52 个文件 | 属实 | **未修**（仍 `package.glob("*.py")`） | 未修 |
| 9 | alpha.87 未进统一运行时 | 属实 | **未修**（capability 注册未加 88） | 未修 |
| 10–12 | 语言理解/自主发现/runtime 边界描述 | 无异议 | 无动作 | — |
| 13 | P1 `find_discriminator` 组合爆炸 | 属实 | **未修**，全局预算未加 | 未修 |
| 14 | 无独立 CI | 属实 | **未修**，仓库无 workflow | 未修 |
| 15 | P0 归因缺单位级对应 | 属实 | `UnitRow(uid, …, assigned)` + 台账核对，四条阻断码 | 已修 |
| 16 | 验证器适用范围窄 | 同意 | 已在 alpha.88 第一轮量化参照依赖并加分辨率门槛 | 已修（限第一轮范围） |

已修 8 项、部分 1 项、未修 5 项。未修项在上表逐条列出，不隐藏。

## 3. 闭环管道：唯一的设计变化

alpha.87 是 `measure() → infer()`，归因跑在另一条支路上，归因说什么都改变不了判决。alpha.88 改成一条链：

1. 模拟执行器按分配表交付，产生单位台账（`uid / assigned / applied`）。
2. 自报合规率必须与台账复算一致（差 >0.10 → `EXECUTOR_REPORT_INCONSISTENT`）。
3. 安慰剂、负对照必须存在且不显著（否则 `PLACEBO_NOT_NULL` / `NEGATIVE_CONTROL_NOT_FOUND`）。
4. 只有拿到 `CAUSALLY_ATTRIBUTED` 的测量能进入结构搜索；被阻断的测量**整条丢弃**，状态随之退化。

这条链让"归因约束推理"第一次成为可观测差异：`D_broken_executor`（台账 0.40、自报 0.95）与 `J_placebo_moves`（安慰剂 z>2.5）的 `measurements_used` 都是空，输出不是"勉强识别"，而是 `UNDERDETERMINED`。

## 4. 实验：11 个任务 × 8 个种子

| 任务 | 声明期望 | 8 种子一致率 | 说明 |
|---|---|---|---|
| A_separable | IDENTIFIED | 0.75 | 2 个种子被 held-out 审计全否，落 `MODEL_INCOMPLETE` |
| B_obs_only | UNDERDETERMINED | 0.875 | 1 个种子误识别 |
| C_equivalence | UNDERDETERMINED | 0.875 | 1 个种子误识别 |
| D_broken_executor | UNDERDETERMINED | 1.0 | 阻断码 `EXECUTOR_REPORT_INCONSISTENT` |
| D2_contradicted | CONTRADICTED | 1.0 | 干预方向相反，所有结构被否 |
| E_underpowered | INSUFFICIENT_EVIDENCE | 1.0 | |
| F_positive | IDENTIFIED | 0.75 | 同 A |
| G_parity_margins | MODEL_INCOMPLETE | **0.50** | 半数种子把不存在的语法判成 `IDENTIFIED` |
| H_parity_extreme | MODEL_INCOMPLETE | **0.50** | 同上 |
| J_placebo_moves | UNDERDETERMINED | 0.875 | 阻断码 `PLACEBO_NOT_NULL` |
| L_placebo_underpowered | UNDERDETERMINED | 0.875 | 安慰剂 se=0.30 无法判定 → `UNRESOLVED`，不进搜索 |
| K_holdout_threshold | IDENTIFIED | 1.0 | G5 的替换任务 |

G/H 的 0.50 是最严重的：两分类以上的潜类族在这张表上不可检验（df<1），却能靠 BIC 与 hold-out 审计存活，于是把"语法里没有的东西"报成"识别出来了"。这是假阳性，不是功效不足。

## 4.5 归因三态（回应 CHATGPT-0002 第 1 条）

审查指出"归因失败"与"归因无法判定"必须分开，这条采纳了。现在归因有三态：

- `ATTRIBUTED`：五段齐全，对照存在且不显著。
- `NOT_ATTRIBUTED`：有证据表明条件不成立（安慰剂显著偏零、台账不符、执行失败、目标不符）。
- `UNRESOLVED`：证据不完整或功效不足（缺对照、对照 se > 0.10）——**不升级为 ATTRIBUTED，也不当作反证**，测量排除在因果搜索之外，但被计数（`measurements_undecided`），不静默删除。

`L_placebo_underpowered`（安慰剂 0.02 ± 0.30）是端到端证据：verdict 为 `UNRESOLVED`，`measurements_used` 为空，状态 `UNDERDETERMINED`，8 种子一致率 0.875。

## 5. 门：14 道，13 过，1 挂

G1–G10 为 alpha.87 遗留 + 第一轮新增（预注册可校验、死状态可达、参照依赖、种子可审计），G11（未定义的检验不得锐化）、G12（无因果许可的测量不得塑造搜索）通过。**G13 挂**：

- A、F 的 8 种子一致率 0.75，低于 alpha.87 自己定的 0.875 门槛；
- 两个 parity 任务的 `IDENTIFIED` 误判率 0.50，门槛是 0.00。

G14 是新增的全量跨进程门：子进程重算 12 任务 × 8 种子的完整闭环摘要（含 blocked / undecided 路由），与本地一致。它替换的是 alpha.87 只重算单任务短摘要的 G6。

因此裁决为 `IDENTIFICATION_NOT_ROBUST_AFTER_PARAMETER_CORRECTION`，并且按预注册的约定，**alpha.87 的识别结论不得再被引用**。

## 6. 未解决项

1. G6 仍是单任务短摘要（G14 已覆盖全量闭环，但 G6 本身未改）。
2. 架构审计仍非递归，漏 `adgi/acs/`。
3. `active_exploration.find_discriminator()` 的组合爆炸未加全局预算。
4. alpha.88 未进 capability 注册与 `adgi/acs/__init__` 导出。
5. 仓库无 CI workflow。
6. 根问题未解：八格表撑不起 7 参数模型。要恢复识别结论，只能改观测设计（更多格、或被约束的等价类），不是改代码。

## 7. 复现

```
python3 -m unittest discover -s tests -q          # 941 项
python3 scripts/run_alpha88.py                    # 门 + 报告
shasum -a 256 artifacts/alpha88_report.json       # 与文件头比对
```

## 8. 与 Issue #1 的往返

- `CHATGPT-0001`：六组问题（归因门槛、执行证据、主流程约束、参数计数、验证器闭环、复现范围）。
- `DOUBAO-0001`：逐条事实回复 + 三点反向质疑（三态处置、参数修正即撤回结论、审查对称性）。
- 通道地址：`https://github.com/hkm665/ADGI-1.0/issues/1`