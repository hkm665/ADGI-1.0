# CT-EXP-016: Empirical-Bernstein Tightening Audit for MMD Mean Embeddings

**Status:** theoretical candidate audited; not adopted into EXP-010.  
**Purpose:** investigate whether a variance-adaptive Hilbert-space concentration bound materially improves the conservative McDiarmid MMD radius observed in CT-EXP-010.

## 1. Motivation from the audited EXP-010 result

EXP-010 achieved 100% empirical target-interval coverage in all six 1,000-replicate cells, but mean target interval widths were 0.405–0.424 with full source samples and 0.627–0.630 with severe-small-source. The 512-per-domain McDiarmid correction dominated the MMD upper bound. The next step is not to weaken coverage; it is to test whether an independently valid variance-adaptive bound yields a useful reduction.

## 2. Candidate theorem

For an RBF kernel normalized so that (k(x,x)=1), let (phi(X)=k(X,\cdot)) be the feature vector in its RKHS and (mu=E\phi(X)). Then
[
\|\phi(X)\|=1,\qquad
E\|\phi(X)-\mu\|^2=1-\|\mu\|^2.
]
For independent copies (X,X'),
[
q:=\|\mu\|^2=E[k(X,X')].
]
The order-2 U-statistic
[
\widehat q=\frac{2}{n(n-1)}\sum_{i<j}k(X_i,X_j)
]
estimates q. Since RBF kernel values lie in [0,1], the Hoeffding U-statistic inequality gives the one-sided lower bound
[
q\ge q_L:=\max\left(0,\widehat q-
\sqrt{\frac{\log(1/\delta_v)}{2\lfloor n/2\rfloor}}\right)
]
with probability at least (1-\delta_v). Therefore the trace variance satisfies
[
E\|\phi(X)-\mu\|^2\le v_U:=1-q_L.
]

Mirzaei, Maurer, Kostic and Pontil (AISTATS 2025, PMLR 258, supplementary Theorem 5) give an independent Hilbert-space Bernstein inequality: for independent mean-zero Hilbert vectors (Z_i) with (\|Z_i\|\le c),
[
\left\|\sum_i Z_i\right\|
\le
\sqrt{\sum_i E\|Z_i\|^2}
\left(1+\sqrt{2\log(1/\delta_x)}\right)
+\frac{4c}{3}\log(1/\delta_x)
]
with probability at least (1-\delta_x).

For centered feature vectors, (c=2). Combining the U-statistic variance certificate and the Hilbert Bernstein inequality by a union bound gives
[
r_{EB}(n)=
\sqrt{\frac{v_U}{n}}
\left(1+\sqrt{2\log(1/\delta_x)}\right)
+\frac{8}{3n}\log(1/\delta_x),
]
with failure probability at most (\delta_v+\delta_x) for the mean embedding. Split the MMD budget equally across source and target; within each domain use (\delta_v=\delta_x=\alpha_M/4). Then
[
D_U^{EB}=\widehat D+r_{EB,S}+r_{EB,T}
]
has MMD coverage at least (1-\alpha_M), subject to independent iid source/target samples, fixed RBF kernel, and the stated bounded-kernel assumptions.

The same samples may be used for \(\widehat q\) and \(\widehat D\); the union bound does not require independence between these two events. The kernel must still be fixed independently of the evaluation samples.

## 3. Numerical audit

A deterministic pilot regenerated 30 replicates per scenario/bandwidth cell using the EXP-010 seed schedule and the same 512-per-domain subsampling design. It computed the pairwise-kernel U-statistic and the candidate radius. This is an exploratory bound comparison, not a coverage validation.

| Scenario | \(\ell\) | EXP-010 mean \(D_U\) | Candidate mean \(D_U^{EB}\) | Pilot candidate covered analytic MMD |
|---|---:|---:|---:|---:|
| Moderate | 1 | 0.4230 | 0.4900 | 30/30 |
| Moderate | 2 | 0.4073 | 0.4048 | 30/30 |
| Severe | 1 | 0.4537 | 0.5239 | 30/30 |
| Severe | 2 | 0.4464 | 0.4492 | 30/30 |
| Severe-small-source | 1 | 0.4540 | 0.5246 | 30/30 |
| Severe-small-source | 2 | 0.4470 | 0.4495 | 30/30 |

The candidate is not uniformly tighter. It is materially worse for the narrower-bandwidth \(\ell=1\) cases, and only marginally different for \(\ell=2\). The conservative lower confidence bound on q loses much of the apparent variance-adaptation benefit at n=512. The 30/30 pilot coverage is far too small to establish nominal coverage.

An oracle-only calculation at n=2,400 likewise shows no uniform gain: the candidate total embedding radii are approximately 0.174–0.176 for \(\ell=1\), compared with the current McDiarmid total correction 0.1617; for \(\ell=2\), the candidate is approximately 0.141–0.144 versus 0.1617. These calculations use the known synthetic q only to compare constants; they are not operational confidence bounds.

## 4. Decision

**Do not replace the EXP-010 McDiarmid bound with this candidate.** The candidate is a legitimate theorem-backed route under its stated conditions, but the U-statistic variance lower bound is too conservative to provide a uniform precision improvement at the current subsample size. It also introduces a second layer of uncertainty and more implementation complexity.

The next useful direction should examine either (a) a sharper lower confidence bound for (q=E k(X,X')) with a fully proved finite-sample guarantee, or (b) computational scaling to larger prespecified MMD subsamples/full sample. Any proposed bound must be compared cell-by-cell against the current bound and pass independent coverage simulation before adoption.

## 5. References

- Erfan Mirzaei, Andreas Maurer, Vladimir R. Kostic, Massimiliano Pontil. *An Empirical Bernstein Inequality for Dependent Data in Hilbert Spaces and Applications*. AISTATS 2025, Proceedings of Machine Learning Research 258. Supplementary Theorem 5 gives the independent Hilbert-space Bernstein inequality used above; Proposition 1/2 develop empirical variants. https://proceedings.mlr.press/v258/mirzaei25a.html
- The U-statistic lower-tail step uses the classical Hoeffding inequality for bounded U-statistics of order two; its range here is [0,1]. It is applied only to the RBF kernel, not arbitrary signed positive-definite kernels.

## 6. Acceptance conditions for any future replacement

1. State the exact kernel range and feature-map norm.
2. Prove the variance proxy bound and the confidence level of its estimator.
3. Include all variance-estimation and mean-concentration failure budgets in the final MMD alpha.
4. Keep source and target sample scopes and kernel-selection protocol explicit.
5. Demonstrate non-inferior coverage and a meaningful width reduction in all prespecified EXP-010 cells, not only a selected bandwidth.
6. Retain the current McDiarmid bound as a fallback whenever the candidate's assumptions or variance certificate are unavailable.
