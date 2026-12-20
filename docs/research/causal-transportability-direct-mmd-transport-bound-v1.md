# Causal Transportability — Direct MMD Transport Bound Without Density-Ratio Estimation

**Status:** Research contract and theorem; not production implementation.  
**Track:** CT-EXP-015.  
**Scope:** Bound target-versus-source average treatment-effect shift directly from two covariate samples, without fitting a density ratio.  
**Non-goal:** This does not by itself establish causal identification, conditional-effect invariance, overlap, or decision authorization.

## 1. Why this route matters

Importance weighting estimates the Radon–Nikodym derivative \(w=dP_T/dP_S\). When this ratio is heavy-tailed or has infinite second moment, weighted estimators can have unstable or infinite variance. A different question is whether the *effect functional* changes much between source and target covariate distributions.

If the conditional treatment-effect function belongs to a bounded-norm function class, distributional discrepancy can bound the change in its expectation without ever estimating \(w\). This is a functional transport bound, not a density-ratio estimate.

## 2. Causal objects and invariance assumption

Let \(X\) denote pre-treatment covariates, and let
\[
\tau_S(x)=E_S[Y(1)-Y(0)\mid X=x],\qquad
\tau_T(x)=E_T[Y(1)-Y(0)\mid X=x].
\]
The source and target ATEs are
\[
\psi_S=E_{P_S}[\tau_S(X)],\qquad
\psi_T=E_{P_T}[\tau_T(X)].
\]

The base transport assumption is conditional-effect invariance on the declared target domain:
\[
\tau_T(x)=\tau_S(x)=\tau(x).
\]
This is a causal assumption. Covariate distribution similarity does not prove it. Source treatment assignment must identify \(\tau_S\) or at least \(\psi_S\); for example, a randomized source trial with consistency, no interference and valid treatment assignment.

## 3. RKHS discrepancy theorem

Let \(\mathcal H_k\) be an RKHS with measurable positive-definite kernel satisfying
\[
\sup_x k(x,x)\le\kappa^2.
\]
Assume the shared conditional effect belongs to this RKHS and
\[
\|\tau\|_{\mathcal H_k}\le B_\tau.
\]
Define maximum mean discrepancy
\[
\operatorname{MMD}_k(P_T,P_S)
=\|\mu_T-\mu_S\|_{\mathcal H_k},
\quad
\mu_P=E_P[k(X,\cdot)].
\]
By the reproducing property and Cauchy–Schwarz,
\[
|\psi_T-\psi_S|
=|E_{P_T}\tau-E_{P_S}\tau|
\le B_\tau\operatorname{MMD}_k(P_T,P_S).
\]

Thus, if \(\psi_S\in[L_S,U_S]\) and a valid upper confidence bound for MMD is \(D_U\), then under conditional-effect invariance and the RKHS norm bound:
\[
\psi_T\in[L_S-B_\tau D_U,\ U_S+B_\tau D_U].
\]
This is an interval for the original target ATE. It does not estimate a clipped or restricted target.

## 4. Finite-sample MMD upper confidence bound

Given independent covariate samples \(X^S_1,\ldots,X^S_{n_S}\sim P_S\) and \(X^T_1,\ldots,X^T_{n_T}\sim P_T\), define the empirical mean embeddings and biased/V-statistic MMD:
\[
\widehat D=
\left\|\frac1{n_T}\sum_i k(X_i^T,\cdot)
-\frac1{n_S}\sum_j k(X_j^S,\cdot)\right\|_{\mathcal H_k}.
\]
Each feature vector has norm at most \(\kappa\). A transparent conservative bound can be derived using the Hilbert-space empirical mean embedding and McDiarmid's inequality, without relying on an ambiguous library-specific Pinelis convention. For one sample of size \(n\), let \(F=\|\widehat\mu-\mu\|_{\mathcal H_k}\). Since \(E[F^2]\le\kappa^2/n\), we have \(E[F]\le\kappa/\sqrt n\). Replacing one observation changes \(F\) by at most \(2\kappa/n\). McDiarmid therefore gives
\[
P\left(F>\frac{\kappa}{\sqrt n}+t\right)
\le \exp\left(-\frac{nt^2}{2\kappa^2}\right).
\]
Split the total failure budget equally across source and target samples. With probability at least \(1-\alpha\),
\[
D\le D_U:=\widehat D+
\kappa\left[\frac1{\sqrt{n_T}}+\sqrt{\frac{2\log(2/\alpha)}{n_T}}\right]+
\kappa\left[\frac1{\sqrt{n_S}}+\sqrt{\frac{2\log(2/\alpha)}{n_S}}\right].
\]
This is deliberately conservative. It uses \(\|k(x,\\cdot)\|=\sqrt{k(x,x)}\le\kappa\), independent iid samples from the intended source and target covariate distributions, and a kernel fixed independently of these evaluation samples. The \(\kappa/\sqrt n\) terms bound the expected embedding error; the square-root terms bound deviations.

If the source ATE interval has coverage \(1-\alpha_S\), and the MMD upper bound has coverage \(1-\alpha_M\), the combined target interval has coverage at least \(1-\alpha_S-\alpha_M\) by a union bound. Independence between these two intervals is not required for this coverage statement, though the sampling designs and conditioning must be correctly represented.

## 5. Conditional-effect drift sensitivity

If invariance is not accepted, write
\[
\tau_T(x)=\tau_S(x)+\delta(x).
\]
Then
\[
\psi_T-\psi_S
=\{E_T\tau_S-E_S\tau_S\}+E_T\delta.
\]
If a defensible external or design-based bound \(|E_T\delta|\le\Gamma\) is available, then
\[
\psi_T\in[L_S-B_\tau D_U-\Gamma,
U_S+B_\tau D_U+\Gamma].
\]
A pointwise bound \(|\delta(x)|\le\gamma\) implies \(\Gamma=\gamma\), but this is an assumption requiring evidence, not something inferred from MMD. If no finite \(\Gamma\) is justified, the target interval must remain unbounded in that dimension.

## 6. Alternative function classes and Wasserstein

If \(\tau\) is \(L\)-Lipschitz under metric \(d\), Kantorovich–Rubinstein duality gives
\[
|E_T\tau-E_S\tau|\le L W_1(P_T,P_S).
\]
This also avoids density-ratio estimation. However, empirical \(W_1\) can converge slowly in high dimensions and requires a justified metric, moment/tail conditions and a valid finite-sample confidence bound. MMD and Wasserstein bounds are not interchangeable; each encodes a different function class and geometry.

Other integral probability metrics can be used only when their witness function class contains the effect function with a certified norm/range bound. A small discrepancy in an arbitrary classifier metric does not bound ATE shift.

## 7. What this does not prove

- Small MMD does not prove support overlap or absolute continuity. MMD may be finite even for disjoint supports.
- A characteristic kernel with population MMD zero identifies equality of distributions, but a finite-sample upper bound is not proof of exact equality.
- A bounded RKHS norm for \(\tau\) is a substantive smoothness/complexity assumption. It cannot be inferred merely because a fitted model uses that kernel.
- The norm bound \(B_\tau\), kernel, feature scaling and covariate domain must be fixed or selected with valid post-selection control. Choosing a kernel after seeing the same data invalidates a naive fixed-kernel confidence statement.
- The bound controls the shift of the expectation of the *shared effect function*. It does not establish that the source effect is identified, that target outcomes are measured correctly, or that unmeasured effect modifiers are absent.
- It does not directly bound the finite-sample error of an estimated \(\tau\) function. The source ATE interval must independently have valid coverage.
- If target covariates are selectively missing, sampled under a different frame, or measured under a different mapping, the MMD comparison is not for the intended \(P_T\) until that discrepancy is addressed.

## 8. Relationship to heavy-tailed density ratios

The MMD route does not require \(E_S[w^2]<\infty\), nor does it construct \(w\). It can therefore remain mathematically meaningful in EXP-009 severe Gaussian settings where the global ratio second moment is infinite.

But it replaces the ratio-moment assumption with a different requirement: the true conditional effect must lie in a bounded-norm RKHS (or another declared witness class), and its norm bound must be credible. This is not a free robustness improvement. If the effect function is rough or the chosen kernel makes \(B_\tau\) enormous, the interval can be vacuous.

## 9. Compiler contract

Record separate typed evidence:
- `SOURCE_ATE_IDENTIFICATION`
- `SOURCE_ATE_INTERVAL`
- `TARGET_COVARIATE_SAMPLE_FRAME`
- `MMD_KERNEL_ID_AND_VERSION`
- `MMD_KERNEL_SELECTION_PROCEDURE`
- `MMD_EMPIRICAL_VALUE`
- `MMD_UPPER_CONFIDENCE_BOUND`
- `RKHS_EFFECT_NORM_BOUND`
- `CONDITIONAL_EFFECT_INVARIANCE`
- `EFFECT_DRIFT_BOUND`
- `TARGET_ATE_TRANSPORT_INTERVAL`
- `SUPPORT_AND_MEASUREMENT_DIAGNOSTICS`

Do not collapse these into one transportability score. A missing RKHS norm bound or unaccepted effect-invariance assumption blocks the corresponding target interval, even if MMD is numerically small.

## 10. Acceptance tests

1. On a synthetic bounded-kernel problem with known \(P_S,P_T,\tau\in\mathcal H_k\), verify the deterministic inequality \(|\psi_T-\psi_S|\le B_\tau D\).
2. Across repeated independent samples, verify the stated MMD upper confidence bound has at least nominal coverage within Monte Carlo error.
3. Verify source ATE and MMD confidence budgets combine with union-bound coverage.
4. Use a constant treatment effect; verify the distribution-shift term is exactly zero regardless of covariate shift.
5. Use an RKHS effect with known norm; verify the bound holds under large source-target covariate shift, including cases with infinite density-ratio second moment.
6. Use a small-MMD pair with an effect function outside the assumed RKHS ball; verify the system refuses to claim the theorem applies.
7. Use disjoint source/target supports; verify MMD output is not mislabeled as overlap or support certification.
8. Add target effect drift \(\delta\); verify the \(\Gamma\) sensitivity term is required and correctly propagated.
9. Select kernel bandwidth adaptively on the evaluation samples; verify fixed-kernel coverage is not claimed without selection correction or a separate split.
10. Change kernel, scaling, target sample frame or RKHS norm cap; verify prior certificates are invalidated or scoped.

## 11. Research decision

This is a promising density-ratio-free *functional* transport certificate. It should be evaluated as a separate estimator/inference path, not silently substituted into AIPW. The next experiment should use known Gaussian distributions and analytically controlled effect functions, compare MMD/RKHS and Wasserstein/Lipschitz bounds against ratio-based AIPW, and include effect misspecification, kernel selection, high-dimensional covariates and target-effect drift. No production threshold or implementation-freeze claim is made.


## Implementation hardening: omitted drift is not zero drift

The executable interval helper now treats an omitted `drift_bound` as unrestricted target effect drift and returns the full real line. It no longer silently substitutes `Gamma=0`. A finite interval requires an explicit nonnegative drift bound; the exact-invariance benchmark passes `drift_bound=0.0` explicitly and documents that as a DGP truth, not a fact inferred from MMD. The certification gate separately rejects a target certificate when conditional-effect invariance is not accepted and no finite drift bound is supplied. This is a fail-closed API correction: a small MMD value cannot fill in a missing causal invariance premise. Deterministic tests cover omitted drift, explicit zero drift, positive bounded drift, and the existing refusal gate. Code/test commits: `d498a8bd48f7591d5e0326218846c042a79b1911`, `3925a8ec6844ceefa7c8f39d9556069c14f43227`, `e71ac3cda619213a530d7e62de46f70218910010`. Latest focused CI run #73 is pending at the time of this note.
