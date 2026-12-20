# CT-EXP-018: Hilbert Empirical-Bernstein MMD Bound — Theorem Audit

**Status:** theorem statement and RKHS mapping audited; implementation not yet approved.  
**Scope:** independent follow-on to CT-EXP-016's U-statistic variance-certificate candidate. This document does not modify frozen EXP-010 results or replace the current McDiarmid bound.

## 1. Why this is a distinct candidate

CT-EXP-016 tested a two-stage construction: estimate the RKHS trace variance through a lower confidence bound on E[k(X,X')], then insert that variance upper bound into a Hilbert Bernstein inequality. The pilot did not show a uniform gain.

Martinez-Taboada & Ramdas, *Empirical Bernstein in Smooth Banach Spaces* (arXiv:2409.06060, v2; subsequently published in Annals of Applied Probability), supplies a different route: a directly self-normalized, Hilbert-valued empirical-Bernstein confidence ball. It does **not** require estimating the population variance and plugging it into an oracle inequality. Its variance proxy is an online sum of predictable residual norms, with the correction built into a nonnegative-supermartingale proof.

Primary source: https://arxiv.org/abs/2409.06060  
Published article: https://doi.org/10.1214/25-AAP2277

## 2. Exact theorem and constants

The paper's Theorem 1 (Section 4) assumes:
- observations X_t in a (2,D)-smooth separable Banach space;
- E[X_{t+1} | F_t] = μ;
- ||X_t|| <= B almost surely;
- predictable weights λ_t in (0, 0.8].

Define ψ_E(λ) = -log(1-λ)-λ, μbar_0 = 0, and
μbar_i = (sum_{j=1}^i λ_j X_j)/(sum_{j=1}^i λ_j).

The process
cosh( ||sum_{i=1}^t λ_i(X_i-μ)||/(4BD) )
× exp( - sum_{i=1}^t [ψ_E(λ_i)/(4B)^2] ||X_i-μbar_{i-1}||² )
is a nonnegative supermartingale.

By Ville's inequality, Corollary 1 gives, with probability at least 1-α, simultaneously for all t:
|| (sum_{i=1}^t λ_i X_i)/(sum_{i=1}^t λ_i) - μ ||
<= D × { (1/(4B)) sum_{i=1}^t ψ_E(λ_i)||X_i-μbar_{i-1}||²
         + 4B log(2/α) } / (sum_{i=1}^t λ_i).

For a Hilbert space, D=1. For a normalized RBF kernel with k(x,x)=1, the RKHS feature vector X_t=φ(x_t)=k(x_t,·) has ||X_t||=1, so B=1. More generally, if sup_x k(x,x)<=κ², B=κ. The theorem's confidence ball is centered at the **weighted** embedding μbar_n, not the ordinary empirical embedding.

## 3. Fixed-n batch tuning from the paper

For a fixed sample size n, Section 4.1 proposes predictable weights:
λ_t = min( sqrt( 2(4B)^2 log(2/α) / (σhat²_{t-1} n) ), c1 ),
where
σhat²_t = [ c2 B² + sum_{i=1}^t ||X_i-μbar_{i-1}||² ]/(t+1),
with c1 in (0,0.8] and c2 in (0,1]. The paper suggests c1=1/2 or 3/4 and c2=1/4.

Indexing matters: λ_t uses σhat²_{t-1}, which depends only on observations through t-1; it is therefore predictable. The positive c2 B² term prevents a zero denominator during low-variance/small-n starts. This is not the same as the naive sample variance, and no oracle-variance substitution is permitted.

The paper's Proposition 1 establishes asymptotic sharpness of the resulting radius for iid observations with σ>0. That asymptotic statement is not a finite-sample width guarantee and must not be used as one.

## 4. RKHS implementation mapping

The required online residual can be computed exactly from kernel evaluations without constructing feature vectors.

Let w_j = λ_j/(sum_{r< i} λ_r) for j<i, so μbar_{i-1}=sum_{j<i} w_j φ(x_j). Then:
||φ(x_i)-μbar_{i-1}||²
= k(x_i,x_i)
  - 2 sum_{j<i} w_j k(x_i,x_j)
  + sum_{j<i} sum_{r<i} w_j w_r k(x_j,x_r).

For the normalized RBF kernel, k(x_i,x_i)=1 and all terms are available from the Gram matrix. Numerically clamp only tiny negative roundoff to zero; a materially negative residual square must raise an error. Maintain cumulative weighted sum, cumulative λ, and cumulative residual sum. Do not materialize a full n×n Gram matrix unless the declared cap and memory budget justify it; blockwise row access or cached Gram blocks are acceptable.

At each domain independently:
1. Process observations in a frozen, value-independent order.
2. Before seeing x_t, compute λ_t from σhat²_{t-1}; then observe x_t.
3. Compute the weighted residual norm and update μbar_t and σhat²_t.
4. Return the weighted mean embedding μbar_n and the exact Corollary-1 radius r_n(α).

For source and target radii r_S and r_T, choose α_S+α_T<=α_MMD. A union bound then gives:
MMD(P_S,P_T) <= ||μbar_S-μbar_T||_H + r_S(α_S)+r_T(α_T)
with probability at least 1-α_MMD, assuming each domain's sample sequence satisfies the theorem. No independence between the two domain events is needed for the union bound, though the domain sampling design must still justify each within-domain conditional-mean assumption.

## 5. Important integration consequences and unresolved proof checks

1. **Center changes:** the candidate center is a data-adaptively weighted mean embedding. The implementation must compute weighted empirical MMD, not attach the new radii to the old ordinary V-statistic center.
2. **Ordering:** a deterministic or prespecified random permutation independent of feature values is acceptable for iid data. Sorting by covariates, kernel scores, outcomes, or target results is not.
3. **Kernel choice:** bandwidth/kernel must be frozen independently of the evaluation observations, or a valid selection correction must be added. If multiple bandwidths are tried, the same alpha cannot be silently reused.
4. **Sample assumptions:** verify iid sampling or the stated constant conditional-mean condition for each source/target stream. Clustering, adaptive sampling, repeated units, and time drift need separate treatment.
5. **Separable RKHS:** continuous kernels on separable covariate domains provide a standard sufficient condition cited by the paper. Confirm the actual declared input space and kernel implementation satisfy it.
6. **Finite-sample utility:** Proposition 1 is asymptotic. The exact finite-n Corollary-1 radius must be compared directly with McDiarmid across every frozen scenario, bandwidth, and cap.
7. **Outer confidence accounting:** retain α_source and α_MMD as disjoint budgets. Within α_MMD, split across source/target. If selecting the smaller of this candidate and the old bound, allocate additional failure probability so both candidate bounds hold simultaneously before taking the minimum.
8. **Causal boundary:** a tighter MMD confidence bound remains only a covariate-discrepancy statement. It does not establish support overlap, effect-function RKHS norm, conditional-effect invariance, or a finite drift bound Γ.

## 6. Proposed implementation gate

Do not replace production code yet. First implement this candidate as an isolated function with tests for:
- direct finite-dimensional feature vectors versus Gram-only residual calculations;
- exact weighted-center agreement;
- λ predictability and the 0.8 cap;
- zero/near-zero residual variance and n=1;
- nonnegative residual checks and invalid inputs;
- deterministic permutation reproducibility;
- equivalence of the confidence radius to a direct transcription of Corollary 1;
- source/target alpha allocation and outer confidence accounting.

Then run a small paired pilot on the frozen EXP-010 DGP. If it is not uniformly competitive, do not adopt it. If it is promising, preregister a formal paired experiment and preserve McDiarmid as fallback. No formal run is authorized by this audit.

## 7. Source locations audited

- Theorem 1 and Corollary 1: arXiv PDF pp. 7–8.
- Fixed-n predictable tuning and Proposition 1: arXiv PDF p. 8.
- RKHS examples: arXiv PDF p. 10.
- Separability discussion: arXiv PDF p. 4.
