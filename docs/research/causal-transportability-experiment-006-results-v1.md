# ADGI-CT-EXP-006：学习型密度比估计与完整不确定性传播

日期：2026-12-20  
分支：`chatgpt/causal-transportability-exp006-20261220`  
正式云端运行：[GitHub Actions #50577186680](https://github.com/hkm665/ADGI-1.0/actions/runs/50577186680)（SUCCESS）  
执行 commit：`c6c4c1a071a2bf557c6cf5d84093ffd3ae5de6c0`  
Runner Git blob：`7c30ad7f0daa1da4f5eddc09cce77941b2634eb2`（云端 exact-blob verification passed）  
Artifact：`17346181921`（原始逐次结果与provenance；保留期至2027-01-19）  
Runtime：Python 3.12.16 / NumPy 2.5.5 / Linux x86_64。

## 1. 研究问题与设计

EXP-005使用oracle density ratio。本实验改为从source/target样本学习domain classifier，研究selection-model估计误差如何进入权重、估计量与区间。

比较四种ratio拟合方式：
- `exact_beta`：logistic domain classifier，特征 `[1, log(X), log(1-X)])，对本实验Beta-to-Beta密度比DGP正确设定；
- `misspecified_linear`：特征 `[1, X]`，故意错设；
- 两种模型分别采用in-sample和5-fold cross-fitting。

每个变体在三个场景各运行60次外层重复；每次执行40次source/target分层Bootstrap，并完整重拟合ratio classifier与outcome regressions。Bootstrap必须保持与点估计相同的ratio拟合模式；同一原始bootstrap sampling unit的副本必须固定在同一个ratio cross-fitting fold。所有Bootstrap重估计均成功（40/40）。

估计器为augmented inverse-odds weighted target ATE；source treatment randomized，P(A=1)=0.5；outcome regression使用degree-4 polynomial。权重不做clipping。Raw ESS使用学习得到的、未截断权重计算。

## 2. 正式结果

### Moderate shift

Source n=1,800，target n=1,800，真值0.2683。四种模型的RMSE为0.0556–0.0583，Bias为−0.0045至+0.0113；median raw ESS为1,007–1,127，所有变体均未触发本基准ESS<100诊断门。Bootstrap覆盖率为90.0%或93.3%，平均区间宽度约0.211–0.217。

### Severe shift

Source n=1,800，target n=1,800，真值0.2775。

| Ratio model / fitting | Bias | RMSE | Bootstrap coverage | Mean CI width | Median raw ESS | ESS<100 |
|---|---:|---:|---:|---:|---:|---:|
| exact_beta / cross-fit | −0.0964 | 0.6392 | 91.7% | 2.763 | 35.0 | 98.3% |
| exact_beta / in-sample | −0.0952 | 0.6349 | 90.0% | 2.562 | 37.9 | 98.3% |
| linear / cross-fit | +0.0504 | 0.6189 | 88.3% | 2.323 | 50.4 | 98.3% |
| linear / in-sample | +0.0592 | 0.6019 | 88.3% | 2.260 | 50.7 | 98.3% |

尽管Bootstrap区间很宽，经验覆盖率仍低于名义95%（本轮60次重复下的描述性结果）。四种变体的raw ESS均在约98.3%的重复中低于100。错设模型在该DGP中呈现不同方向的偏差，但并未解决弱重叠。

### Severe shift + small source

Source n=600，target n=2,200，真值0.2775。

| Ratio model / fitting | Bias | RMSE | Bootstrap coverage | Mean CI width | Median raw ESS | ESS<100 |
|---|---:|---:|---:|---:|---:|---:|
| exact_beta / cross-fit | −0.0682 | 1.7689 | 93.3% | 6.855 | 21.6 | 100% |
| exact_beta / in-sample | +0.0740 | 1.5186 | 96.7% | 6.062 | 23.5 | 100% |
| linear / cross-fit | −0.3452 | 1.5591 | 90.0% | 6.514 | 24.3 | 100% |
| linear / in-sample | −0.3216 | 1.5668 | 91.7% | 6.117 | 25.7 | 100% |

即使部分Bootstrap区间在60次重复中覆盖率达到或接近95%，区间平均宽度仍达到约6.1–6.9，RMSE很高，raw ESS在所有重复中低于100。不能把宽区间覆盖解释为获得可用迁移结果。

## 3. 研究结论

1. **把density ratio从oracle改为学习型后，selection-model uncertainty确实进入结果。** 正确设定的Beta log-ratio classifier在moderate shift表现稳定，但在severe shift下仍受到极端权重与低ESS限制。
2. **模型设定错误会改变偏差方向与大小，但不能单凭本实验认定某种模型普遍更好。** severe shift下linear错设模型RMSE略低于exact_beta，但Bias、coverage与权重诊断仍不支持将其视为更可靠的通用估计器。
3. **Cross-fitting不是普遍性能修复。** 本实验中其对moderate shift影响很小；severe shift和small-source下，RMSE并未稳定优于in-sample。
4. **Bootstrap传播不确定性，但不创造overlap。** severe场景中区间非常宽，经验覆盖率仍未稳定达到名义95%；raw ESS门必须独立保留。Bootstrap coverage不能清除ABSTAIN。
5. **Bootstrap实现一致性已修复并测试。** 点估计与其Bootstrap refit使用同一ratio fitting mode；重复sampling unit固定fold，避免同一原始行跨训练/held-out folds泄漏。首轮有缺陷run的Bootstrap coverage/CI-width指标全部作废；本报告只使用修正后的Run 50577186680。

## 4. 复现、边界与未覆盖问题

云端workflow的exact runner blob验证、py_compile、focused tests、正式模拟和artifact上传全部SUCCESS。Provenance绑定执行commit与runner blob。该run是本实验专用workflow成功，不代表全仓库CI或生产认证。

外推限制：
- 仅一维Beta covariate shift、source randomized treatment；
- 未测试treatment confounding、高维covariates、concept shift、非Beta分布、模型调参/选择不确定性或真实世界数据；
- 60次outer replicates与40次bootstrap resamples不足以给出精确的coverage校准结论，覆盖率每次变化约1.67个百分点；
- ESS=100仅是本合成基准诊断阈值，不能直接成为生产阈值；
- 无weight clipping；未来任何截断/稳定化都不得替代raw-weight overlap gate。

因此，CT-EXP-006关闭了EXP-005中“oracle density ratio未纳入selection-model estimation”的特定实验缺口，但没有关闭现实数据下的selection model有效性、confounding、高维支持域和生产策略校准问题。Implementation Readiness仍为 **NOT READY FOR IMPLEMENTATION FREEZE**。
