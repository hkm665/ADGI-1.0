# CT-EXP-010 Methodological Note — Estimator-Specific Moments, AIPW Residual Tails and Heavy-Tail Inference

## Status

This is a theory and protocol-design note derived from the exact CT-EXP-009 source/target Gaussian covariance matrices and its randomized-treatment outcome DGP. It does not modify EXP-009's frozen runner, estimator, artifact or results. Numerical moment boundaries below are deterministic matrix calculations, not Monte Carlo estimates.

## 1. Do not assign the true density-ratio moment condition to every doubly robust estimator

Let (w^*(x)=dP_T(x)/dP_S(x)), let (w_0(x)) be the probability limit of the fitted ratio nuisance, and let (m_a(x)) be the probability limit of the outcome nuisance. For the source randomized treatment (e(x)=1/2), the AIPW estimating contribution can be written

[
phi_{S,0}=w_0(X)left{rac{A}{e(X)}[Y-m_1(X)]-rac{1-A}{1-e(X)}[Y-m_0(X)]ight}.
]

The target empirical plug-in contribution is based on (m_1(X)-m_0(X)) for target observations.

Conditionally on (X=x), define residual means (r_a(x)=mu_a(x)-m_a(x)) and residual variances (sigma_a^2(x)=operatorname{Var}(Ymid A=a,X=x,S)). Under randomized treatment,

[
E[phi_{S,0}^2mid X=x]
=w_0(x)^2left{
rac{sigma_1^2(x)+r_1(x)^2}{e(x)}
+rac{sigma_0^2(x)+r_0(x)^2}{1-e(x)}
ight}.
]

The conditional mean is (w_0(x)[r_1(x)-r_0(x)]); subtracting its squared value gives the conditional variance. Therefore a sufficient and, when the conditional variance is bounded away from zero in the tail, necessary source-side finite-variance condition is

[
E_Sleft[w_0(X)^2left{
rac{sigma_1^2(X)}{e(X)}
+rac{sigma_0^2(X)}{1-e(X)}
ight}ight]<infty,
]

together with integrability of the residual-mean component and finite variance of the target plug-in (m_1(X)-m_0(X)) under (P_T).

**Important estimator-specific distinction:**
- If the ratio nuisance is consistently estimated, (w_0=w^*), the true density-ratio second moment enters the source residual variance.
- If the outcome contrast is correct but the ratio nuisance converges to a deliberately misspecified (w_0), the AIPW population bias can still be zero, and the residual variance depends on (w_0^2), not automatically on ((w^*)^2). A lighter-tailed misspecified ratio can yield finite variance, but this does not make it a correct density ratio or establish robustness to outcome-model error.
- If the outcome model is correct and one uses a pure g-computation estimator (mathbb P_T[m_1-m_0]), the weighted residual correction can be omitted. This may avoid the heavy ratio tail, but sacrifices double robustness and makes inference depend directly on outcome-model correctness.
- A finite variance for one fitted estimator does not establish a finite semiparametric efficiency bound for the unrestricted transport problem.

For EXP-009, the outcome noise is independent Gaussian with variance one in both arms and (e=1/2). When (m_a=mu_a), the conditional variance of the source residual correction is exactly (4w_0(X)^2). Hence if the ratio nuisance is correctly specified, finite source-side variance requires (E_S[(w^*)^2]<infty), which fails in the severe scenario. This conclusion is specific to the non-degenerate homoskedastic noise and the correctly learned ratio path; it must not be generalized to every DR implementation regardless of its nuisance limits.

## 2. General Gaussian q-th moment boundary

For nonsingular zero-mean Gaussian source and target distributions,

[
P_S=N(0,Sigma_S),qquad P_T=N(0,Sigma_T),qquad w=f_T/f_S,
]

the q-th ratio moment for (q>1) is

[
E_S[w^q]=int f_T(x)^q f_S(x)^{1-q},dx.
]

Combining Gaussian exponents shows that this integral is finite if and only if

[
M_q=qSigma_T^{-1}-(q-1)Sigma_S^{-1}succ0.
]

At a singular boundary it diverges; positive definiteness is strict. The familiar second-moment test is the special case (q=2). Since (M_1=Sigma_T^{-1}succ0), some moment above one always exists for these nonsingular Gaussian pairs, even when the second moment is infinite.

For the exact CT-EXP-009 covariance matrices, numerical eigenvalue root-finding gives the upper q-moment boundaries:

| Scenario | Largest q boundary | Consequence |
|---|---:|---|
| Moderate | approximately 5.71271 | (E_S[w^q]) finite for (1<q<5.71271); diverges at/above boundary |
| Severe | approximately 1.87460 | (E_S[w^q]) finite for (1<q<1.87460); second moment already infinite |

The severe and severe-small-source scenarios share the same covariance pair, so they share the same population moment boundary. Reducing sample size changes finite-sample behavior, not this population threshold.

For EXP-009's independent Gaussian outcome noise, (E_S[|wepsilon|^q]=E_S[w^q]E[|epsilon|^q]). Thus the correctly ratio-weighted residual contribution has finite q-th absolute moment only below the same q boundary. This gives a sharper diagnostic than a binary “ESS passes/fails”: the severe design has a nontrivial interval of moments above one but below two. It is compatible with a finite mean and infinite variance; it does not by itself prove a particular stable-law limit or tail-index estimate for the fitted estimator.

## 3. What the moment boundary does and does not imply

- (E_S[w]=1) by the density-ratio identity; the population target mean can remain well-defined while (E_S[w^2]=infty).
- A finite first absolute moment supports a law-of-large-numbers route under suitable iid/integrability conditions; it does not give a (sqrt n) Gaussian central limit theorem.
- Infinite second moment invalidates the ordinary finite-variance CLT argument for the correctly weighted residual component. The actual estimator limit may depend on tail regular variation, nuisance estimation, dependence and target-sample contributions; do not infer a stable law from the q-boundary alone.
- Cross-fitting separates nuisance fitting from evaluation and can control overfitting/remainder terms. It cannot change (M_q), make a population moment finite, or by itself restore root-n normality.
- Ordinary n-out-of-n percentile bootstrap is not automatically valid for infinite-variance means or heavy-tailed asymptotically linear statistics. Under specific regular-variation and domain-of-attraction conditions it may be inconsistent; m-out-of-n bootstrap or subsampling can sometimes work with justified tuning and rate normalization. Neither is a universal drop-in fix, and tail-index estimation adds uncertainty.
- The 30×30 EXP-009 bootstrap is descriptive finite-sample evidence only. Successful bootstrap refits are not a proof of bootstrap consistency.

## 4. Inference paths and their trade-offs

| Path | What it can provide | What it gives up / must prove |
|---|---|---|
| Correct outcome g-computation | Avoids the explicit density-ratio residual term; may have ordinary variance if target prediction has finite variance | No protection against outcome-model misspecification; model extrapolation/transport invariance must be justified |
| AIPW with a bounded or lighter-tailed misspecified (w_0) | Can retain zero population bias when outcome contrast is correct; may have finite estimator variance | Not robust to outcome misspecification unless ratio is also correct; nuisance-limit and remainder conditions must be explicit |
| Correct-ratio AIPW | Preserves the canonical transport correction and double robustness | Severe design has infinite ratio second moment with non-degenerate residual noise; conventional root-n inference is not justified by standard finite-variance theory |
| Robust tail-aware inference | May provide inference under a specified heavy-tail domain of attraction | Requires explicit tail model, rate, tuning, diagnostics and coverage validation; cannot be asserted from ESS alone |
| Trimming / clipping / winsorization | Can control empirical extremes and create finite-variance procedures | Changes estimator and generally introduces bias; must define the target, truncation rule and sensitivity/bias bound |
| Target-population restriction | Defines a population with better overlap/moments, if such a region exists | Changes estimand to a restricted target population; must report excluded target mass and selection rule |
| Partial identification / sensitivity bounds | Can preserve uncertainty when point identification or stable estimation is not supportable | Requires explicit outcome/range/transport assumptions and reports a set, not a fabricated point estimate |

## 5. Target restriction: the estimand must be explicit

For a prespecified region (Omega), define target retained mass (p_T(Omega)=P_T(XinOmega)) and restricted target distribution

[
P_T^Omega(X)=P_T(Xmid XinOmega).
]

The restricted target ATE is

[
psi_T^Omega=E_T[	au(X)mid XinOmega],
]

with density ratio

[
w_Omega(x)=rac{dP_T^Omega}{dP_S}(x)
=rac{mathbf 1(xinOmega)w^*(x)}{p_T(Omega)}
]

when the support condition holds. This is not the original (psi_T). A compiler must bind (Omega), how it was selected, (p_T(Omega)), excluded target mass, the restricted estimand and the new ratio-moment diagnostics into a new Claim revision.

A valid restriction protocol must:
1. choose (Omega) using prespecified scientific/business criteria or an explicitly nested discovery/validation process, not optimize it against favorable outcomes;
2. verify source support on the retained target region;
3. calculate or bound retained target mass and uncertainty;
4. recompute (E_S[w_Omega^q]) and the estimator-specific weighted residual moments;
5. report both (psi_T^Omega) and the difference from the original target estimand when identifiable/bounded;
6. abstain if retained mass is too small, region selection is unstable, or required moments remain unbounded.

A restriction does not automatically solve the problem. A bounded region can improve Gaussian tail behavior, but the boundary, retained mass and resulting estimand must be disclosed.

## 6. Partial identification without silently changing the population

If the original target population must be retained, do not quietly trim extreme weights and continue calling the result the same ATE. Instead consider:
- a partially identified set under explicit bounds on outcomes/effect modifiers or transport deviations;
- sensitivity functions for effect differences between source and target;
- a target-mass decomposition into an overlap-supported region and an unsupported/unstable remainder, with the latter bounded using defensible outcome limits;
- data collection or a target randomized/labelled sample to identify the unresolved contribution.

If (Y) or (	au(X)) has no credible finite range or other tail restrictions, a finite informative bound for the unresolved target remainder may not exist. “Partial identification” is not a license to invent a narrow interval.

## 7. Required typed diagnostics for the Transportability Compiler

Do not compress these into one overlap score:

1. `SUPPORT_ABSOLUTE_CONTINUITY`: whether target support is dominated by source support.
2. `RATIO_MOMENT_ORDER_Q`: q and the proof/estimate of (E_S[w^q]) finiteness.
3. `WEIGHTED_RESIDUAL_MOMENT_Q`: q-moment of the actual estimator residual contribution using its fitted nuisance limit and conditional residual variance.
4. `TARGET_PLUGIN_VARIANCE`: variance/integrability of (m_1-m_0) under target distribution.
5. `NUISANCE_REMAINDER_RATE`: estimator-specific product-rate and empirical-process conditions.
6. `TAIL_DOMAIN_EVIDENCE`: assumed/estimated tail family, uncertainty and validation scope.
7. `INFERENCE_METHOD_VALIDITY`: theorem/assumption bundle for CLT, robust interval, subsampling or bootstrap.
8. `RESTRICTED_ESTIMAND_BINDING`: exact region, target retained mass and new estimand if restriction is used.
9. `PARTIAL_IDENTIFICATION_SET`: assumptions, bounds, identified set and unresolved target mass.
10. `FINITE_SAMPLE_DIAGNOSTICS`: ESS, maximum weight, quantiles and failure rates, explicitly marked as sample diagnostics rather than population moment proofs.

A positive support result cannot imply finite moments. A correct nuisance label cannot imply low variance. A finite empirical ESS cannot prove finite population moments. A valid identification result cannot imply a valid confidence interval.

## 8. Proposed acceptance tests for the next experiment

- For Gaussian pairs, verify analytic (M_q) positive-definiteness decisions against numerical integration/simulation at q values below and above the computed boundary.
- Verify q=2 reduces exactly to the existing second-moment criterion.
- Construct a correctly specified outcome model with non-degenerate noise and true ratio weights; demonstrate finite mean but infinite second moment in the severe design without claiming finite-sample simulations “prove infinity.”
- Compare correct-ratio AIPW, outcome-only g-computation and a prespecified lighter-tailed misspecified-ratio AIPW; separately report bias, variance, target estimand and model assumptions.
- Verify that changing (Omega) changes the estimand identity and Claim revision; no report may label (psi_T^Omega) as the unrestricted target ATE.
- Evaluate ordinary bootstrap and at least one tail-aware alternative only under a stated tail model and predeclared tuning; report failure and coverage with adequate outer repetitions.
- Preserve full failed-run denominators and raw replicate-level output.

## 9. Conclusion

Double robustness is a bias/identification property under assumptions, not a blanket finite-variance or inference guarantee. The relevant moment condition belongs to the actual weighted residual contribution of the estimator, which depends on the fitted ratio nuisance and conditional outcome residual variance. For the exact EXP-009 severe Gaussian pair, the true ratio has finite moments only up to q approximately 1.87460, while its second moment is infinite. This makes the distinction between mean existence, finite variance and inferential calibration explicit.

No clipping, trimming, target restriction, alternative bootstrap, production threshold or implementation freeze is authorized by this note. Those require a separately versioned protocol and experiment.


## 10. Exact estimand accounting for target restriction

Let a prespecified region \(\Omega\) retain target mass \(p=P_T(X\in\Omega)\), with \(0<p<1\). Define

\[
\psi_\Omega=E_T[\tau(X)\mid X\in\Omega],\qquad
\psi_{\Omega^c}=E_T[\tau(X)\mid X\notin\Omega].
\]

The original unrestricted target ATE obeys the exact identity

\[
\psi_T=p\psi_\Omega+(1-p)\psi_{\Omega^c}.
\]

If \(\psi_\Omega\) is identified/estimated and the excluded-region effect is only known to satisfy \(\psi_{\Omega^c}\in[L,U]\), then the original estimand remains partially identified by

\[
\psi_T\in[p\psi_\Omega+(1-p)L,\;p\psi_\Omega+(1-p)U].
\]

The interval width is \((1-p)(U-L)\). For a defensible effect bound \(|\tau(X)|\le B\), the excluded-region contribution gives width \(2B(1-p)\). This is a genuine bound on the **original** target ATE, unlike reporting \(\psi_\Omega\) as if it were the original ATE.

If \(p\) is estimated rather than known, uncertainty in \(p\), \(\psi_\Omega\), and the complement bound must be propagated jointly; plugging in a point estimate of p while ignoring its uncertainty is not valid. If no credible finite L/U exists, the resulting bound may be uninformative or unbounded. The system must say so rather than fabricate a narrow interval.

For Gaussian EXP-009, source and target have common full support. A restriction to \(\Omega\) is therefore not repairing a literal support violation; it is controlling a high-weight / high-variance region. The scientific interpretation must state this distinction.

## 11. A rigorous bias bound for normalized weight clipping

Clipping changes the target distribution implicitly. Let the true density ratio satisfy \(E_S[w]=1\), choose a prespecified threshold \(c>0\), and define

\[
r_c(x)=\min\{w(x),c\},\quad
Z_c=E_S[r_c(X)],\quad
q_c(x)=r_c(x)/Z_c.
\]

The normalized clipped-weight estimator targets the tilted distribution \(Q_c\) with density \(q_c\) relative to source, not the original target distribution \(P_T\). Define the discarded ratio mass

\[
\delta_c=E_S[(w-c)_+]=1-Z_c
=E_T[(1-c/w)_+].
\]

Because \(\tfrac12 E_S|w-q_c|\le\delta_c\), the total-variation distance obeys \(TV(P_T,Q_c)\le\delta_c\). If the conditional treatment effect is known to lie in \([L,U]\), then

\[
|E_T[\tau(X)]-E_{Q_c}[\tau(X)]|
\le (U-L)\,\delta_c.
\]

This is an explicit, distribution-level clipping-bias bound. It is useful only when:
1. the effect range \([L,U]\) is scientifically defensible over the entire target support;
2. \(\delta_c\) is known or estimated with a valid uncertainty bound;
3. the threshold c and normalization are predeclared or selected in a properly nested validation design;
4. variance/inference for the clipped estimator is separately established.

The bound does **not** make clipping unbiased. It does not bound finite-sample nuisance-estimation error, model misspecification, or confidence-interval error. If tau is unbounded and no alternative tail restriction exists, this TV bound does not yield a finite numerical bias bound. Unnormalized clipping has a different target functional and must not be conflated with the normalized Hájek form.

A useful compiler output is therefore a pair, not a single “clipped estimate”: (i) estimate under \(Q_c\), and (ii) an explicit sensitivity interval for the original \(P_T\) estimand using the bound above. If \(\delta_c\) is not credibly bounded, report the changed estimand without claiming a bound on the original one.

## 12. Decision contract: when each output is allowed

| Evidence condition | Permitted scientific output |
|---|---|
| Original target estimator has justified identification and inference conditions | Point estimate with the matching inferential procedure |
| A prespecified retained region is identified, excluded-region effect has defensible bounds | Original-target partial-identification interval plus separately labelled restricted-region estimate |
| Normalized clipping is used and effect range plus discarded ratio mass are bounded | Clipped-distribution estimate plus explicit original-target sensitivity interval |
| Restricted estimate is available but excluded-region contribution is unbounded | Restricted estimand only; original target ATE remains unidentified/unbounded |
| Tail family, moment order or inference validity is unknown | Descriptive estimate / sensitivity analysis / abstention; no nominally calibrated CI claim |
| Target mass, effect bounds, or selection mechanism are not sufficiently evidenced | Defer or collect target data |

The compiler must preserve estimand identity through Claim/Revision lineage: \(\psi_T\), \(\psi_\Omega\), and \(E_{Q_c}[\tau]\) are distinct estimands. Changing region, threshold, normalization, or effect bounds creates a new revision and a new validation record.

## 13. Additional acceptance tests

- Numerically verify \(TV(P_T,Q_c)\le\delta_c\) for finite discrete distributions and Gaussian Monte Carlo approximations; test equality/near-equality edge cases.
- Verify the clipping bias bound for every bounded-effect test fixture and confirm that it fails closed when no defensible effect range is supplied.
- Verify the target-mass decomposition and interval width \((1-p)(U-L)\); propagate uncertainty in p rather than silently fixing it.
- Verify \(\psi_\Omega\), normalized clipped \(Q_c\) estimand, and unrestricted \(\psi_T\) have distinct immutable estimand IDs.
- Verify an unknown/unbounded excluded-region effect yields an unbounded original-target interval rather than a fabricated point estimate.
- Verify data-adaptive threshold/region selection uses nested sample splitting or an explicitly pre-registered selection rule and accounts for selection uncertainty.


## 14. Finite-sample uncertainty for discarded ratio mass

For a fixed, prespecified clipping threshold \(c>0\), define

\[
\delta_c=1-E_S[\min\{w(X),c\}],\qquad w=dP_T/dP_S.
\]

This is the target mass removed by clipping, expressed on the source scale. It is also \(E_T[(1-c/w(X))_+]\). The identity is exact, but estimating it with a fitted density ratio introduces a second uncertainty source that must not be hidden.

### 14.1 Independent evaluation bound

Fit a nonnegative ratio estimate \(\widehat w\) on training data independent of an evaluation sample \(X_1^S,\ldots,X_n^S\sim P_S\). Set

\[
\widehat\delta_c=1-\frac1n\sum_{i=1}^n\min\{\widehat w(X_i^S),c\}.
\]

Because \(x\mapsto\min(x,c)\) is 1-Lipschitz and bounded in \([0,c]\), if a separate valid procedure supplies, with probability at least \(1-\alpha_{fit}\), an upper bound

\[
E_S[|\widehat w(X)-w(X)|]\le\varepsilon_w,
\]

then Hoeffding's inequality and a union bound give, with probability at least \(1-\alpha_{fit}-\alpha_{eval}\),

\[
\delta_c\in
\left[
\max(0,\widehat\delta_c-\varepsilon_w-h),
\min(1,\widehat\delta_c+\varepsilon_w+h)
\right],
\quad
h=c\sqrt{\frac{\log(2/\alpha_{eval})}{2n}}.
\]

This is a finite-sample bound conditional on the stated L1 ratio-error certificate. It is **not** distribution-free merely because the evaluation summand is bounded. If no defensible \(\varepsilon_w\) certificate exists, the evaluation-sampling term alone does not bound the true discarded mass; report a model-dependent estimate/sensitivity analysis, not a certified interval.

The training/evaluation split is essential to this simple statement. Cross-fitting can use multiple held-out folds, but its dependence and aggregation must be reflected in the proof (or handled conservatively with fold-wise error allocation); it is not valid to call an arbitrary in-sample plug-in interval a Hoeffding confidence bound.

### 14.2 Target-mass uncertainty for a fixed region

For a fixed region \(\Omega\), an independent target sample gives indicators \(1\{X_j^T\in\Omega\}\), so \(p=P_T(\Omega)\) is a binomial proportion. Use an exact binomial interval (for example, Clopper–Pearson) or another prespecified valid interval. Propagate its uncertainty jointly with the interval for \(\psi_\Omega\) and the excluded-region effect range. Do not substitute \(\widehat p\) as if it were known.

If \(\Omega\) is selected using data, select it on a discovery split and evaluate p and all reported coverage quantities on an independent target holdout. If selection among several candidate regions uses the holdout itself, use a valid simultaneous/selective procedure; ordinary pointwise binomial intervals no longer automatically cover the selected region.

### 14.3 What is and is not certified

A finite-sample \(\delta_c\) interval plus a defensible effect range yields a bound on the **distributional clipping bias** through \((U-L)\delta_c\). It does not by itself certify:
- the ratio-error bound \(\varepsilon_w\);
- causal identification or correctness of the effect range;
- uncertainty in the clipped estimator;
- nuisance estimation, selection or model misspecification beyond the stated bounds;
- nominal coverage of a final confidence interval for the original target ATE.

These must remain separate typed evidence fields. An empirical ESS or a small observed maximum weight cannot replace the ratio-error certificate or prove a population tail bound.

## 15. Additional finite-sample acceptance tests

- With known synthetic w and independent evaluation draws, verify empirical coverage of the Hoeffding-plus-L1 interval over repeated runs.
- Inject controlled ratio-estimation errors with known \(E_S|\widehat w-w|\); verify the interval widens by the declared \(\varepsilon_w\) and fails closed when the certificate is absent.
- Verify that reusing training observations as evaluation observations is rejected by the protocol validator unless a separate dependence-valid proof is supplied.
- For fixed \(\Omega\), verify exact target-mass interval coverage; for data-selected \(\Omega\), verify discovery/evaluation separation or simultaneous correction.
- Propagate uncertainty in \(p\), \(\psi_\Omega\), L/U and \(\delta_c\) into the original-target partial-identification interval; test worst-case endpoint combinations and preserve unbounded endpoints.
- Ensure finite-sample ESS, max observed weight, fitted ratio calibration, L1 ratio-error certificate and population q-moment claims remain distinct outputs.


## 16. Conditional L1 density-ratio certificate from bounded logistic risk

The L1 certificate required in Section 14 cannot be obtained distribution-free for arbitrary \((P_S,P_T)\). A useful **conditional** certificate is available under an explicit bounded-ratio and model-approximation contract.

Assume mutually absolutely continuous distributions and known constants

\[
0<m\le w(x)=dP_T/dP_S(x)\le M<\infty
\]

on the declared evaluation domain. Form a balanced domain-classification problem with label D=0 for source and D=1 for target. Its Bayes posterior is

\[
\eta(x)=P(D=1\mid X=x)=\frac{w(x)}{1+w(x)}.
\]

Let \(a=m/(1+m)\), \(b=M/(1+M)\). Restrict every candidate classifier \(f\) to \([a,b]\), and use logistic log-loss. Define the balanced population risk

\[
R(f)=\tfrac12 E_S[-\log(1-f(X))]
+\tfrac12 E_T[-\log f(X)].
\]

Let \(\mathcal F\) be a finite, prespecified class of K candidate functions and let \(\widehat f\) be its empirical risk minimizer on independent source and target training samples of sizes \(n_S,n_T\). Define its approximation error

\[
\varepsilon_{app}=\inf_{f\in\mathcal F}R(f)-R(\eta).
\]

Each loss is bounded by

\[
B=\max\{-\log a,-\log(1-b)\}.
\]

By Hoeffding and a union bound, with probability at least \(1-\alpha\),

\[
R(\widehat f)-R(\eta)
\le \varepsilon_{app}
+B\left[
\sqrt{\frac{\log(4K/\alpha)}{2n_S}}+
\sqrt{\frac{\log(4K/\alpha)}{2n_T}}
\right]
=:\mathcal E_\alpha.
\]

The conditional logistic excess risk is Bernoulli KL divergence. By Pinsker's inequality, KL(Ber(eta)||Ber(f)) >= 2(eta-f)^2. Thus

\[
E_{P}[(\widehat f-\eta)^2]
\le \tfrac12\{R(\widehat f)-R(\eta)\},
\quad P=\tfrac12(P_S+P_T).
\]

Map the fitted posterior to a density ratio \(\widehat w=\widehat f/(1-\widehat f)\). Since the derivative of this map is at most \((1+M)^2\) on [a,b], and \(E_S[g]\le2E_P[g]\) for nonnegative g,

\[
E_S[|\widehat w-w|]
\le 2(1+M)^2\sqrt{\mathcal E_\alpha/2}
\]

with probability at least \(1-\alpha\). This supplies the \(\varepsilon_w\) term in Section 14 **only if** the stated ratio bounds and approximation-error bound are themselves justified.

### 16.1 Critical limitations

- The ratio envelope \([m,M]\) must be justified on the exact declared domain; observed min/max weights do not prove it.
- \(\varepsilon_{app}\) is not measured by training loss. It needs a valid structural assumption, an external approximation certificate, or a separately justified function-class approximation bound. Otherwise this result is conditional and cannot be advertised as a fully data-certified L1 bound.
- A finite prespecified class is used here for a transparent bound. Infinite classes require a valid complexity control (e.g. VC-subgraph/pseudodimension or another uniform-convergence result) with the same bounded-loss and approximation caveats.
- Severe Gaussian EXP-009 has an unbounded density ratio, so no finite global M exists. This certificate cannot be applied globally to that scenario. On a prespecified compact region, a local envelope may hold, but it certifies only that region; excluded target mass and its causal contribution remain separate.
- A lower envelope m>0 is also required for the displayed bounded log-loss argument. If only an upper envelope is known, a different one-sided or tail-sensitive proof is required.
- The certificate concerns the density ratio in L1 under source measure. It does not establish causal identification, outcome-model validity, tail moments beyond the stated domain, or confidence-interval coverage.

## 17. Impossibility boundary and compiler statuses

Without restrictions on the distribution pair or density-ratio function class, finite samples cannot provide a nontrivial distribution-free upper confidence bound for \(E_S|\widehat w-w|\): two distributions can agree arbitrarily closely on observed samples while differing in a low-probability region with large likelihood ratio. The missing tail mass can dominate the L1 error while remaining unseen. Therefore no empirical calibration plot, finite maximum observed weight, ESS, or held-out log-loss alone proves global L1 accuracy.

The compiler must distinguish:
- `L1_RATIO_BOUND_CERTIFIED_CONDITIONAL`: envelope and approximation assumptions are explicit, versioned and accepted; the finite-sample bound is computed.
- `L1_RATIO_BOUND_LOCAL_ONLY`: certificate applies only to a declared region; residual domain is not certified.
- `L1_RATIO_BOUND_MODEL_DEPENDENT`: empirical/model diagnostics exist but no accepted approximation certificate.
- `L1_RATIO_BOUND_UNAVAILABLE`: no defensible envelope or function-class guarantee.
- `L1_RATIO_BOUND_INVALIDATED`: data, domain, model class, fitting procedure or assumptions changed.

Only the first status can be inserted as a certified \(\varepsilon_w\) into Section 14, and only over its exact domain and snapshot. Local-only certification must retain an explicit residual-mass component. None of these statuses alone establishes transportability or licenses a causal decision.

## 18. Additional acceptance tests

- On bounded-ratio synthetic distributions with known m/M and a correctly specified finite class, verify empirical coverage of the stated L1 upper bound.
- Inject known nonzero approximation error; verify that omitting \(\varepsilon_{app}\) causes a test failure and including it restores the declared bound.
- Verify that empirical extrema, ESS, held-out calibration and log-loss cannot set the envelope or approximation certificate automatically.
- On severe Gaussian EXP-009, verify global bounded-ratio certification is rejected; on a fixed compact Omega, permit only a domain-scoped certificate and preserve residual target mass.
- Change the ratio domain, snapshot, classifier class, fitting split, or envelope version and verify the old certificate is invalidated.
- Verify that local L1 certification cannot be silently promoted to global \(\delta_c\) certification or global causal transportability.


### 18.1 Proof audit correction — ERM oracle inequality factor

A line-by-line audit of the finite-class ERM argument found that the first displayed Hoeffding expression omitted the factor 2 from the standard empirical-risk-minimization oracle inequality. Since
\[
R(\widehat f)-R(f^*)\le
2\sup_{f\in\mathcal F}|\widehat R(f)-R(f)|,
\]
the valid bound is
\[
\mathcal E_\alpha=\varepsilon_{app}
+2B\left[
\sqrt{\frac{\log(4K/\alpha)}{2n_S}}+
\sqrt{\frac{\log(4K/\alpha)}{2n_T}}
\right].
\]
The downstream Pinsker and inverse-odds steps are unchanged; substitute this corrected, larger \(\mathcal E_\alpha\) into the L1 bound. This correction is conservative and does not alter EXP-009 data, results, or runner.
