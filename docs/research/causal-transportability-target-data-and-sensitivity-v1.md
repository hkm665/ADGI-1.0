# 因果迁移研究：目标数据等级、部分识别与敏感性分析 v1

- 状态：研究规格补充；不代表算法已实现或经实验验证。
- 范围：补充 Transportability Compiler 的 T0–T4 数据契约、部分识别边界与敏感性参数。
- 冻结：仅文档研究；不改代码、不新增测试、不追 CI、不创建 PR。

## 1. 本轮发现：现有 T0–T4 定义存在语义不一致

现有 framework 与 identification matrix 对 T2/T3 的描述不完全一致：一处把 T2 写成完整目标观察数据、T3 写成少量标签/部分干预；另一处把 T2 写成有限目标标签、T3 写成完整目标观察数据。更根本的问题是把“数据类型”与“样本量/数据质量”混在同一等级。

必须修正：T0–T4 只表示目标端可用数据的**信息类型**；样本量、测量质量、代表性、缺失率、设计效力和统计功效另设正交质量维度。不得因样本少就改变数据等级。

### 统一数据等级契约

| 等级 | 目标端可用信息 | 可支持的操作 | 不能自动支持 |
|---|---|---|---|
| T0 | 无目标数据 | 在明确图假设下做符号识别；列出理论所需数据 | 目标分布、经验支持域、目标校准 |
| T1 | 目标无标签协变量 X | 估计目标 X 分布、可观测支持域；在已识别的条件效应可迁移时标准化 | 检查目标结果机制、隐藏效应修饰、直接估计目标效应 |
| T2 | 目标有结果标签 Y，但缺少可靠的处理 A 信息或缺乏处理变异 | 目标预测校准、结果测量/分布漂移检查；在特定设计下估计部分结果机制 | 仅凭 P(Y,X) 识别 ATE 或反事实效应 |
| T3 | 目标观察数据 (X,A,Y) | 在目标观察数据的混杂控制、positivity、consistency 等假设成立时识别目标效应；可与来源证据融合 | 未测混杂、无支持区域、测量/版本不一致不会因数据完整而自动消失 |
| T4 | 目标端随机化或明确的干预数据 | 对已测试干预直接估计目标效应，并与来源进行对照 | 小样本不确定性、未测试干预/子群、干扰和版本差异 |

补充规则：
- “有限目标标签”不是独立数据等级，而是样本量/精度属性，可能出现在 T2、T3 或 T4。
- 目标端有 Y 不等于有 A；预测校准证据不能偷换成干预效应证据。
- T4 表示存在随机化/干预信息，不表示随机化实施正确或数据足够精确。
- 若目标样本只覆盖特定子群，必须把 target population 与 estimand 限定到该子群，不能默认代表全体目标总体。

## 2. 多源互补的严格最小例子

考虑目标图中的因果链 X → Z → Y。X 是处理，Z 是中间状态，Y 是结果。目标域只能观察，两个来源域各自可以做实验。目标 query 为：

P_T(y | do(x))

在 Bareinboim & Pearl (2013) 的特定两张 selection diagrams 下：
- Source A 满足将 P_T(z | do(x)) 从 A 直接迁移的图条件；
- Source B 满足将 P_T(y | do(z)) 从 B 直接迁移的图条件；
- 任一 source 单独都不能直接迁移完整的 P_T(y | do(x))；
- 通过目标图中的 do-calculus 分解，可得：

P_T(y | do(x)) = Σ_z P_A(z | do(x)) P_B(y | do(z))

这不是概率链式法则对任意环境的无条件恒等式。它依赖论文 Figure 2 对应的完整 selection diagrams、干预可用性和 do-calculus 条件。公式中的两个因子分别有独立来源：
1. P_A(z | do(x))：由 Source A 对 X 的干预分布提供；
2. P_B(y | do(z))：由 Source B 对 Z 的干预分布提供。

Compiler 必须保存公式树，而不是只保存最终数值：
- root estimand：P_T(y | do(x))
- factor 1：P_T(z | do(x)) ← Source A
- factor 2：P_T(y | do(z)) ← Source B
- composition：对 Z 求和
- proof provenance：目标图的分解步骤、Source A/B 各自直接迁移的图条件
- validity：变量定义、干预版本、支持域、测量、随机化与数据版本

如果 Source A 缺少对 X 的干预分布，或 Source B 缺少对 Z 的干预分布，或相应选择图条件不成立，不能继续输出完整点识别结果。若只有部分因子可识别，可研究部分识别；不能以模型预测补齐并冒称公式识别。

## 3. 点识别、部分识别、敏感性分析必须分开

### 3.1 点识别（point identification）

在给定因果图与假设下，所有与已观察/干预分布相容的 SCM 都给出同一个目标 estimand。此时存在唯一 transport formula。

### 3.2 部分识别（partial identification）

现有数据与假设不能确定唯一数值，但可以把目标量限制在一个可证明的集合/区间内：

θ_T ∈ [L, U]

区间必须来自明确的逻辑约束、图约束、观测分布和已声明参数边界，而不是任意置信区间或模型集成的 min/max。应同时报告区间宽度和目标人群/子群范围。

### 3.3 敏感性分析（sensitivity analysis）

对不可直接验证的识别假设，引入可解释的偏离参数，展示目标结论随偏离程度如何变化。敏感性参数不是从数据“自动估出来”的真相；它需要领域知识、外部证据、预设范围或决策者认可。

### 3.4 抽样不确定性（sampling uncertainty）

置信区间描述在既定识别假设与数据生成/抽样设计下，有限样本估计的不确定性。它不能修复结构性不可识别，也不能把未测混杂或不支持区域变成可识别。

因此报告层必须分别保留：
- identification set / partial-identification interval；
- sensitivity region over user-specified assumptions；
- sampling confidence interval conditional on each assumption setting；
- model/graph uncertainty set。

禁止把这些压成一个“confidence score”。

## 4. 一个可审计的未测效应修饰敏感性例子

设 U ∈ {0,1} 是未测效应修饰因素。来源随机试验可估计两个层内风险差/均值差：
- τ_0 = E[Y(1)-Y(0) | U=0, S=1]
- τ_1 = E[Y(1)-Y(0) | U=1, S=1]

在“层内因果效应跨环境不变”的条件假设下，目标 ATE 为：

τ_T = (1-p_T) τ_0 + p_T τ_1

其中 p_T = P_T(U=1)。若目标端未测 U，但可辩护地给出 p_T ∈ [p_L,p_U]，则：

τ_T ∈ [
  min{(1-p_L)τ_0+p_Lτ_1, (1-p_U)τ_0+p_Uτ_1},
  max{(1-p_L)τ_0+p_Lτ_1, (1-p_U)τ_0+p_Uτ_1}
]

例：τ_0=0.10，τ_1=0.30，目标中 U=1 的比例只能限定为 [0.20,0.60]，则 τ_T ∈ [0.14,0.22]。这是给定层内效应可迁移和 p_T 区间假设后的部分识别区间，不是由数据本身无条件识别的点估计。

若 τ_0、τ_1 也无法从来源估计，或 U 的定义/测量跨环境不一致，则上式不能直接使用；需要进一步对层内效应差异设界，或者退回更宽的 Manski 型界/不可识别状态。

## 5. 通用偏离参数：把 S-admissibility 的不可信程度显式化

在可观测协变量 X 上，令来源条件效应为 τ_S(x)，并定义未测环境效应修饰造成的偏离：

δ(x) = τ_T(x) - τ_S(x)

若目标 X 分布可观测，且领域知识允许给出逐层界限
δ_L(x) ≤ δ(x) ≤ δ_U(x)，则：

E_T[τ_S(X)+δ_L(X)] ≤ ATE_T ≤ E_T[τ_S(X)+δ_U(X)]

该表达是敏感性/部分识别模板，不是无需假设的通用 transport formula。必须记录：
- δ 的效应尺度；
- δ 的范围由谁、基于什么证据给出；
- 是否允许随 X 变化；
- 对未测效应修饰、测量误差和机制漂移分别建模还是合并；
- 结果是否跨越业务决策阈值；
- 何种新数据可以收窄 δ 的范围。

更正式的实现可采用 bias-function sensitivity analysis，直接参数化参与者与非参与者潜在结果分布差异，不要求先指定每一个未测变量的具体身份。但必须忠实实现其设计与假设，不能把任意 δ 设定说成论文算法。

## 6. 效应尺度冲突：不可把差异尺度的“稳定”混成同一个结论

对二元结果，条件风险差稳定、条件风险比稳定、边际风险差稳定、边际风险比稳定是不同主张。相对效应（如 risk ratio）可迁移，并不一般推出差值效应（risk difference）可迁移；反向也不成立。非可折叠尺度还会使条件与边际参数不同。

因此 Estimand Contract 必须固定：
- outcome 类型与单位；
- contrast（risk difference / risk ratio / odds ratio / hazard ratio 等）；
- conditional 或 marginal；
- target population 与时间窗；
- 是否允许效应修饰及在哪个尺度上定义。

估计器不得在拟合后才选择最有利的效应尺度。

## 7. Transfer Gate 的细化决策

| 图识别 | 数据/支持 | 不确定性/敏感性 | 允许输出 |
|---|---|---|---|
| 唯一点识别 | 通过 | 区间精度满足预设要求，敏感性范围仍支持结论 | TRANSPORTABLE 或 CONDITIONALLY_TRANSPORTABLE |
| 唯一点识别 | 通过 | 区间太宽或敏感性范围跨越决策阈值 | INSUFFICIENT_EVIDENCE |
| 唯一点识别 | 目标部分区域无支持 | 可限定到有支持子群 | PARTIALLY_TRANSPORTABLE（必须改写目标总体） |
| 唯一点识别失败，但有可证明界限 | 数据满足界限条件 | 原estimand的部分识别区间有信息量 | identification_status=PARTIALLY_IDENTIFIED；对原estimand不得自动标PARTIALLY_TRANSPORTABLE。若另行定义有支持的受限目标总体，必须创建新estimand并单独评估迁移状态 |
| 唯一点识别失败，且无有效界限 | 不足 | 无法缩小目标量集合 | UNIDENTIFIED |
| 来源间图/测量/估计冲突 | 未解决 | 冲突可能改变公式或目标量 | CONFLICTED |
| 目标效应可识别且偏离超过预设等价界限 | 通过 | 统计证据足够 | NON_TRANSPORTABLE |

注意：NON_TRANSPORTABLE 不等于 UNIDENTIFIED。前者表示目标量可估计且证据显示不满足迁移等价要求；后者表示现有证据无法唯一确定目标量。

### 7.1 部分识别与受限迁移的状态映射

- 原目标总体的识别集合非单点：identification_status=PARTIALLY_IDENTIFIED；保留原estimand。是否有决策用途由识别区间宽度、损失函数和决策阈值另行判断。
- 仅对有支持子群得到点识别：创建新的受限estimand（例如ATE_T,R），其父项指向原estimand；只有新estimand自身通过识别、估计和精度门槛，才可标PARTIALLY_TRANSPORTABLE。
- 对原目标总体给出部分识别区间，不等于已经识别出某个可迁移子群；对受限子群的点估计，也不意味着原目标总体的缺失部分已解决。
- 支持区域R必须在查看目标效应估计前，依据数据设计、变量定义、支持规则和预先声明的诊断阈值确定；不能按结果好坏挑选R。
- 连续变量的经验支持诊断依赖有限样本和估计方法。必须报告support estimator、带宽/阈值、敏感性及不确定性；不得把样本中没有观测到某点直接解释为总体密度严格为零。

## 8. ADGI 证据包必须增加的字段

在既有 TransportabilityEvidence 基础上增加：
- target_data_tier_definition_version；
- target_data_quality_profile（sample size、coverage、missingness、measurement quality、sampling frame）；
- identification_type：POINT / PARTIAL / NONE；
- identification_set：symbolic set 或 numeric interval；
- sensitivity_parameters：name、scale、range、rationale、owner、pre-registration time；
- sensitivity_surface：结果随参数变化的函数/网格；
- sampling_uncertainty_method 与 clustering/resampling unit；
- effect_scale_contract；
- target_population_restriction；
- decision_threshold_crossing；
- evidence_needed_to_narrow_interval。

任何部分识别区间都必须保留其推导假设与目标范围。任何敏感性结果都必须保留参数来源和预设时间，防止观察结果后反向挑选有利参数。

## 9. 研究结论与后续缺口

1. T0–T4 已按目标端信息类型统一；样本量与质量独立记录。
2. 多源互补的最小例子必须以 selection diagrams + do-calculus 分解为核心，公式每个因子都要绑定来源。
3. “无法点识别”不等于完全没有信息；部分识别与敏感性分析可在显式约束下给出范围。
4. 置信区间不能替代识别证明；敏感性区间也不能伪装成统计置信区间。
5. 现有 PR269/PR270 的确定性/区块级系数审计仍不足以覆盖上述问题，继续冻结，不把它们升级为完整迁移算法。

下一研究增量应专门审查：多源 meta-transportability 的输入数据契约与公式求值器如何避免来源混淆、变量语义错配、干预版本错配和目标数据泄漏；之后再研究图不确定性下的多模型识别集合。仍先写理论规格，待完整后统一实施。

## 10. 核心文献

- Bareinboim E, Pearl J. (2013). Meta-Transportability of Causal Effects: A Formal Approach. AISTATS / PMLR 31, 135–143. https://proceedings.mlr.press/v31/bareinboim13a.html
- Dahabreh IJ et al. (2020). Sensitivity analysis using bias functions for studies extending inferences from a randomized trial to a target population. Statistics in Medicine. https://pmc.ncbi.nlm.nih.gov/articles/PMC10219839/
- Dahabreh IJ et al. (2026). Global Sensitivity Analysis for Studies Extending Inferences From a Randomized Trial to a Target Population. Statistics in Medicine. https://doi.org/10.1002/sim.70083
- Dahabreh IJ, Robertson SE, Steingrimsson JA. (2024). Learning about treatment effects in a new target population under transportability assumptions for relative effect measures. European Journal of Epidemiology. https://pmc.ncbi.nlm.nih.gov/articles/PMC11663256/
- Adamson B et al. (2026). Transportability Analyses in Comparative Effectiveness Research: A Conceptual Framework and Methodological Principles Endorsed by ISPE. Pharmacoepidemiology and Drug Safety. https://doi.org/10.1002/pds.70396


## Experimental validation update — T1 covariate-only target input

ADGI-CT-EXP-001 tested a T1 target interface: the estimator received source (X,A,Y) and target X only; an independently generated target randomized oracle was held out from the estimator and used only to score the simulation. Under observed effect modification and conditional effect invariance, standardization met the preregistered bias/RMSE/coverage criteria. Under a hidden effect modifier U with source/target prevalence shift, the X-only point estimate failed severely; an explicit assumption-bounded sensitivity interval recovered the known target effect. Exact structural support failure produced no point estimate.

See [experiment protocol](../../experiments/causal_transportability/EXPERIMENT_PROTOCOL.md) and [results](causal-transportability-experiment-001-results-v1.md). This experiment does not justify generalizing T1 point transport beyond the tested assumptions.


## Experimental evidence update — continuous T1 modifier and overlap/measurement gates

CT-EXP-002 compared standardization, inverse-odds weighting and doubly robust estimation with target covariate-only input. It found severe weight instability under strong source/target shift and a separate measurement-error failure where ESS remained high despite biased estimates and undercoverage. This supports treating target support/overlap, measurement validity, model assumptions and sampling uncertainty as distinct evidence dimensions. See [CT-EXP-002 results](causal-transportability-experiment-002-results-v1.md) and [protocol](../../experiments/causal_transportability/EXPERIMENT_PROTOCOL_EXP002.md). The ESS threshold used in this experiment is benchmark-specific and must not be copied as a universal production cutoff.


## Experimental evidence update — raw overlap gate invariant

CT-EXP-003 shows that fixed weight caps can improve finite-sample RMSE under severe shift while introducing bias. Critically, capping can increase the apparent ESS: in the small-source scenario median capped ESS at cap=10 was 104.7 while median raw ESS was only 26.4. Therefore overlap eligibility must be computed from raw pre-mitigation weights; transformed-weight ESS is diagnostic only and cannot clear an abstention gate. See [CT-EXP-003 results](causal-transportability-experiment-003-results-v1.md).


## Experimental evidence update — measurement calibration is not a free correction

CT-EXP-004 tested classical additive Gaussian measurement error at SD 0.10/0.20/0.30 with validation sample sizes 0/250/1,000. Validation estimates of the error SD were close to the generating value. SIMEX consistently reduced absolute bias, but validation-calibrated SIMEX improved RMSE in only 2 of 6 cells with a validation sample and worsened it in 4; variance increased enough to offset bias reduction. Thus calibration evidence must bind its population/domain representativeness and uncertainty, while correction choice must be assessed on bias and variance together. No validated SIMEX interval coverage claim is available. See [CT-EXP-004 report](causal-transportability-experiment-004-results-v1.md).


## Experimental evidence update — uncertainty cannot repair unsupported overlap (CT-EXP-005)

In CT-EXP-005, median raw ESS fell to 42.6 under severe shift and 24.1 under severe shift with small source data; raw ESS<100 occurred in 98% and 100% of runs. Normal influence-function intervals under-covered substantially (cross-fit coverage 68% and 45%). Corrected bootstrap intervals achieved 95% and 97% empirical coverage in this synthetic benchmark, but mean widths expanded to 6.26 and 14.89. This supports a strict separation: uncertainty quantification can expose how little is known, but cannot turn unsupported overlap into a transport PASS. The ESS=100 rule is benchmark-specific only. Oracle density ratios were used, so learned selection-model uncertainty remains open. See [CT-EXP-005 report](causal-transportability-experiment-005-results-v1.md).


## Experimental evidence update — learned selection-model uncertainty (CT-EXP-006; execution pending)

CT-EXP-006 is designed to test density-ratio estimation rather than oracle weights. It compares an exactly specified Beta log-ratio classifier against a deliberately misspecified linear domain classifier, in-sample and cross-fitted, with source/target bootstrap resampling and complete refitting. Raw ESS is computed from learned, untruncated weights and remains independent of bootstrap interval coverage; no clipping is used. This is a frozen synthetic benchmark design, not a result or production threshold. **Results remain pending successful cloud execution.**

## Experimental evidence update — learned selection-model uncertainty (CT-EXP-006 final)

CT-EXP-006 used learned domain-classifier density ratios rather than oracle weights. Under severe shift, median raw ESS was 35.0–50.7 and 98.3% of runs fell below the benchmark ESS<100 diagnostic; with a smaller source sample, median raw ESS was 21.6–25.7 and all runs fell below it. Bootstrap intervals were very wide (mean width 2.26–2.76 severe; 6.06–6.86 small-source), and empirical coverage ranged 88.3–96.7% across 60 outer replicates. This demonstrates that full-pipeline uncertainty propagation does not repair lack of support. The exact Beta classifier and misspecified linear classifier behaved differently, but neither establishes a universally preferred selection model. The raw-overlap gate remains independent of interval coverage; ESS=100 is benchmark-specific only. See [CT-EXP-006 report](causal-transportability-experiment-006-results-v1.md).



## Experimental evidence update — multivariate correlated covariate shift (CT-EXP-007)

CT-EXP-007 moved beyond one-dimensional Beta shifts to four correlated Gaussian covariates. Because source and target shared covariance, the linear logistic domain classifier was correctly specified for their mean-shift density ratio. Median raw ESS was approximately 1,830–1,862 under moderate shift, 243–284 under severe shift, and 85–107 under severe shift with n_source=700. Under the small-source severe scenario, the quadratic cross-fit variant had RMSE 0.5733 and mean bootstrap interval width 1.9513, while linear variants had RMSE about 0.224–0.228. Thus richer feature expansion can increase nuisance-estimation variance without improving transport. Cross-fitting was also not uniformly beneficial. The benchmark ESS<100 diagnostic is not a production threshold; raw overlap remains separate from bootstrap coverage. The experiment does not test covariance shift or non-Gaussian support. See [CT-EXP-007 report](causal-transportability-experiment-007-results-v1.md).


## Experimental evidence update — multivariate covariance shift (CT-EXP-008)

CT-EXP-008 used four-dimensional zero-mean Gaussian source/target populations with differing covariance matrices and full common support. It compared linear (misspecified for the Gaussian covariance-shift density ratio) and quadratic (contains the exact log-ratio form) domain classifiers inside an augmented inverse-odds weighted target ATE estimator. Across moderate, severe and severe-small-source scenarios, median raw ESS ranged approximately 265–2,393; ESS<100 occurred in 0–6% of small-source runs and 0% otherwise. RMSE ranged 0.0383–0.0432 (moderate), 0.0564–0.0704 (severe), and 0.1156–0.1272 (small source). Cross-fitting was not uniformly beneficial.

Crucial limitation: the arm-specific quadratic outcome regression was correctly specified for this DGP. The doubly robust estimator can remain consistent through the outcome nuisance even when the domain ratio is misspecified. Thus the results do not isolate ratio-model misspecification; they show finite-sample nuisance variance tradeoffs in a correct-outcome setting. The more complex quadratic classifier reduced raw ESS and often increased RMSE. The 50×30 design yields coarse coverage estimates only; bootstrap intervals do not establish overlap or model validity. See [CT-EXP-008 report](causal-transportability-experiment-008-results-v1.md) and [protocol](../../experiments/causal_transportability/EXPERIMENT_PROTOCOL_EXP008.md).

The next benchmark must factorially vary outcome-model correctness and ratio-model correctness, with a ratio-dependent weighting-only diagnostic. This is necessary before attributing performance differences to the selection/density-ratio model itself.


### Post-run implementation audit clarification

The runner's `crossfit` flag is passed to `_weights()` only. The outcome regressions in `_outcomes()` are fitted once on the full source sample in every variant; they are not cross-fitted and their residuals are not out-of-fold. Therefore labels such as `linear_crossfit` and `quadratic_crossfit` mean **domain-classifier cross-fitting only**, not a fully cross-fitted augmented estimator. This does not invalidate the recorded execution or its descriptive metrics, but it narrows their interpretation further. The experiment provides no evidence about full nuisance cross-fitting or its orthogonality/inference benefits. Future protocols and result tables must name this factor explicitly and independently vary ratio-model fitting and outcome-model fitting. The report's primary results should be read with this clarification.


## Experimental evidence update — CT-EXP-009: nuisance correctness, tails and finite-sample transport

CT-EXP-009 completed with a fully preserved 1,800-row factorial artifact. Under its synthetic randomized-treatment DGP, AIPW with both nuisances wrong showed material bias (about -0.032 moderate, -0.047 severe and -0.048 severe-small-source). Making either the outcome contrast or density ratio correctly specified substantially reduced bias, consistent with the population double-robustness identity. This is not a guarantee of finite-sample efficiency: in severe-small-source, the correctly specified quadratic ratio reduced median ESS from about 696 to 340 and increased IPW RMSE from about 0.087 to 0.152. Cross-fitting was not uniformly beneficial.

The severe covariance pair has infinite population E_S[w²], even though source and target have common full Gaussian support. Hence finite empirical ESS, successful bootstrap refits and nominal-looking coverage in 30 replicates do not prove finite-variance inference. The 30×30 design is exploratory; coverage increments are 3.33 percentage points and bootstrap percentile tails are poorly resolved. The result report re-scores raw estimates and intervals against exact analytic target ATEs (0.477 moderate; 0.503 severe), removing small Monte Carlo oracle noise. No ESS production threshold or clipping rule is inferred. See [CT-EXP-009 report](causal-transportability-experiment-009-results-v1.md), [Gaussian overlap audit](causal-transportability-gaussian-overlap-second-moment-audit-v1.md), and [protocol](../../experiments/causal_transportability/EXPERIMENT_PROTOCOL_EXP009.md).
