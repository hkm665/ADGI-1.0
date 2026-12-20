# MMD Concentration Tightening Research Plan

**Status:** theory-audit plan; no replacement bound implemented  
**Motivation:** CT-EXP-010 formal run #11 showed conservative but wide target intervals.  
**Related experiments:** CT-EXP-010 fixed-512; CT-EXP-017 nested-cap scaling.

## 1. Empirical finding that motivates this work

In the completed 6,000-row CT-EXP-010 artifact, the current distribution-free McDiarmid MMD upper bound averaged approximately 0.407–0.454 while the analytic population MMD was approximately 0.037–0.086 across the six scenario/bandwidth cells. The mean upper-bound/population-MMD ratio was approximately 5.2–11.1. The MMD correction contributed about 0.163–0.182 to total target interval width. Target coverage was 1,000/1,000 in each cell under the exact conditional-effect-invariance DGP, but the equal-source target intervals were approximately 1.67–1.75 times as wide as source intervals.

This is evidence of conservatism and limited statistical utility under the tested synthetic conditions. It is not evidence that the theorem is wrong, nor does it justify weakening its confidence guarantee.

## 2. Current bound and source of width

For a bounded kernel with sup_x k(x,x) <= kappa^2, the current implementation uses the triangle inequality over the two empirical kernel mean embeddings and a distribution-free Hilbert-space concentration correction:

D_U = D_hat + kappa * [1/sqrt(nS) + c_alpha/sqrt(nS) + 1/sqrt(nT) + c_alpha/sqrt(nT)],
where c_alpha = sqrt(2 log(2/alpha_MMD)).

This bound uses a worst-case norm envelope. It does not adapt to the observed dispersion of feature vectors in each domain. The formal artifact confirms that the correction remains large even when the population MMD is modest.

## 3. Candidate research track: empirical-Bernstein confidence for Hilbert means

A promising direction is to replace the worst-case Hoeffding/McDiarmid radius for each kernel mean embedding with a valid variance-adaptive Hilbert-space confidence radius.

For each domain independently, define the RKHS-valued feature vector Z_i = phi(X_i) = k(X_i, .). For a bounded kernel, ||Z_i|| <= kappa. The target object is mu = E[Z]; the sample mean is mu_hat. A candidate empirical-Bernstein theorem would produce a high-probability bound of the form:

||mu_hat - mu|| <= radius(n, delta, empirical_variance, kappa).

The empirical variance must itself be incorporated using the theorem's valid correction; simply substituting the sample variance into an oracle Bernstein inequality is not valid. For iid observations, the RKHS sample variance can be expressed using kernel evaluations and computed without constructing an explicit infinite-dimensional feature vector.

If valid radii r_S(delta_S) and r_T(delta_T) are established, then by the triangle inequality:

MMD(P_S,P_T) <= MMD(P_hat_S,P_hat_T) + r_S(delta_S) + r_T(delta_T).

Use delta_S + delta_T <= alpha_MMD for the two-domain union bound. The resulting MMD upper bound must preserve the existing outer union-bound coverage with the source ATE interval. Kernel selection must remain prespecified or use a separate selection correction.

### Candidate literature

1. Martinez-Taboada, D. & Ramdas, A. (2026). *Sharp Empirical Bernstein Inequalities for the Variance of Bounded Random Variables*. Proceedings of the 43rd International Conference on Machine Learning, PMLR 306, 86837–86878. The paper states that its empirical-Bernstein methods extend to separable Hilbert spaces. https://proceedings.mlr.press/v306/martinez-taboada26a.html
2. Martinez-Taboada, D. & Ramdas, A. (2024). *Empirical Bernstein in Smooth Banach Spaces*. arXiv:2409.06060. The work develops data-dependent variance bounds in 2-smooth separable Banach spaces, including Hilbert spaces. https://arxiv.org/abs/2409.06060
3. Pinelis, I. & Sakhanenko, A. (1986). *Remarks on inequalities for large deviation probabilities*. Hilbert-space Bernstein-type concentration is a classical comparison baseline; exact theorem and constants must be checked before implementation.

These references motivate a proof audit; they do not by themselves establish that a specific formula can be inserted into the current MMD theorem unchanged.

## 4. Proof obligations before code

1. State the exact iid Hilbert-valued theorem, all constants, confidence parameter convention, and boundedness/variance assumptions.
2. Confirm whether the theorem bounds ||sum(Z_i-EZ_i)|| or the sample mean, and convert constants without losing factors of n.
3. Define an observable RKHS variance estimator from Gram-matrix entries; prove the estimator's confidence correction is valid.
4. Verify the feature map is measurable and the RKHS is separable (or state sufficient conditions for the RBF kernel on the declared covariate space).
5. Allocate failure probability across source and target embeddings and combine with the source ATE interval without reusing alpha.
6. Preserve independence and sample-frame assumptions; do not assume the empirical MMD statistic is an unbiased estimate of population MMD.
7. Keep the existing distribution-free bound as a fallback and report both bounds. Select the smaller upper bound only if both are individually valid at their allocated confidence levels and the selection logic is mathematically covered (e.g. both bounds hold simultaneously by splitting alpha).
8. Test adversarial low-variance/high-variance and non-Gaussian feature distributions, plus small-n behavior where empirical variance may be zero.

## 5. Experimental acceptance criteria

- The candidate bound must be proven before it is treated as a confidence bound.
- Under the same frozen DGP, compare empirical coverage and interval width against the current bound using paired replicates and prespecified alpha.
- No undercoverage beyond the preregistered Monte Carlo tolerance; include Wilson intervals for coverage.
- Report MMD upper-bound width separately from source ATE width.
- Include heavy-tail covariates only where the bounded-kernel assumptions remain valid; bounded RBF features do not imply causal identification or effect invariance.
- Include a negative control with conditional-effect drift: the MMD confidence bound may remain small while causal transfer is invalid. The certification gate must refuse a finite target certificate unless a defensible drift bound Gamma is supplied.

## 6. Do not do

- Do not replace the current theorem with a normal approximation to empirical MMD.
- Do not use a bootstrap percentile as a distribution-free upper confidence bound without a separate proof.
- Do not estimate variance and treat it as known.
- Do not choose the kernel/bandwidth after inspecting target results and then reuse unadjusted coverage.
- Do not interpret smaller MMD as proof of effect invariance, overlap, or identification.
- Do not alter the frozen CT-EXP-010 or CT-EXP-017 DGPs after observing their results.

## 7. Relationship to ADGI

The eventual ADGI causal-transport module should expose separate typed evidence for (a) observed covariate discrepancy, (b) finite-sample discrepancy upper bound, (c) RKHS effect norm bound, (d) causal effect invariance or drift sensitivity, and (e) source identification. A tighter statistical bound improves precision only for item (b); it cannot fill missing evidence in (c)–(e). The LLM may explain the evidence and propose sensitivity analyses, but it must not convert a small MMD into an unearned causal-transfer certificate.
