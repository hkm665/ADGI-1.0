# EXP-010 Protocol — Direct MMD/RKHS Transport Under Infinite Ratio Variance

**Protocol status:** Proposed and preregistration-ready; not executed.  
**Research track:** CT-EXP-015.  
**Purpose:** Test a density-ratio-free target ATE interval based on an RKHS effect-function bound, including a Gaussian scenario where the true density ratio has infinite second moment.  
**No change:** EXP-009 runner, protocol, artifacts and results remain frozen.

## 1. Primary hypotheses

H1. Under exact conditional-effect invariance and a correctly declared RKHS norm bound, the MMD transport inequality covers the target ATE.

H2. The finite-sample MMD upper confidence bound combined with a valid source ATE interval achieves at least its declared conservative coverage (subject to Monte Carlo error in the audit).

H3. In the severe Gaussian covariance-shift scenario, the MMD route remains finite and valid even though the true density ratio has infinite second moment.

H4. If the effect function is deliberately moved outside the declared RKHS ball, or target conditional effects drift without a valid \(\Gamma\), the compiler must refuse to issue the corresponding certified target interval.

This experiment tests a particular functional transport assumption; it does not prove that the assumption is generally true in real applications.

## 2. Covariate distributions

Reuse the exact EXP-009 Gaussian covariance matrices, not their earlier mislabeled “equicorrelation” descriptions.

- Source: \(P_S=N(0,\Sigma_S)\), unit diagonal and off-diagonal covariance 0.35.
- Moderate target: diagonal (1.2, 0.9, 1.1, 0.8), all off-diagonal covariance 0.45.
- Severe target: diagonal (1.8, 0.65, 1.5, 0.7), all off-diagonal covariance 0.30.

Retain scenarios:
- moderate: \(n_S=n_T=2400\);
- severe: \(n_S=n_T=2400\);
- severe-small-source: \(n_S=700,n_T=2400\).

The severe pair has \(E_S[w^2]=\infty\) under the previously audited exact covariance matrices. EXP-010 must recompute and assert the matrix condition from the actual serialized matrices before interpreting the scenario.

## 3. Effect function and RKHS truth

Use a fixed Gaussian RBF kernel:
\[
k_\ell(x,z)=\exp(-\|x-z\|^2/(2\ell^2)),
\]
which satisfies \(k(x,x)=1\), so \(\kappa=1\).

Set the shared conditional effect to one kernel section:
\[
\tau(x)=\beta k_\ell(x,0),\quad \beta=0.20.
\]
By the RKHS section property, \(\|\tau\|_{\mathcal H_k}=|\beta|=0.20\), exactly. The primary kernel bandwidth is \(\ell=1\); \(\ell=2\) is a separately reported sensitivity arm, with its own matching effect function and exact truth. Bandwidth is fixed before sampling and is never selected by observed MMD.

Potential outcomes:
\[
Y(0)=\epsilon_0,\qquad Y(1)=\tau(X)+\epsilon_1,
\]
where independent \(\epsilon_a\sim N(0,1)\). Treatment is assigned by a randomized fixed 1:1 allocation in source. No interference and consistency hold by construction. Target conditional effects equal source conditional effects in the primary arm.

The exact ATE under any zero-mean Gaussian covariance \(\Sigma\) is:
\[
\psi(\Sigma)=\beta\,|I+\Sigma/\ell^2|^{-1/2}.
\]
This is the analytic oracle; no Monte Carlo truth approximation is used.

## 4. Exact population MMD oracle

For zero-mean Gaussian source and target, the squared RBF MMD is:
\[
D^2=
|I+2\Sigma_T/\ell^2|^{-1/2}
+|I+2\Sigma_S/\ell^2|^{-1/2}
-2|I+(\Sigma_S+\Sigma_T)/\ell^2|^{-1/2}.
\]
Use this only as an audit oracle for the known synthetic DGP. The operational estimator must use empirical source/target covariate samples and must not access the population covariance matrices.

## 5. Empirical MMD upper bound

Compute biased empirical MMD:
\[
\widehat D=\|\widehat\mu_T-\widehat\mu_S\|_{\mathcal H_k}.
\]
With \(\kappa=1\), use the following conservative bound, derived explicitly from \(E\|\widehat\mu-\mu\|\le1/\sqrt n\) and McDiarmid's inequality:
\[
D_U=\widehat D+
\left[1/\sqrt{n_T}+\sqrt{2\log(2/\alpha_M)/n_T}\right]+
\left[1/\sqrt{n_S}+\sqrt{2\log(2/\alpha_M)/n_S}\right].
\]
For each sample, replacing one kernel feature vector changes the empirical embedding error norm by at most \(2/n\); McDiarmid gives tail \(\exp(-nt^2/2)\). Allocate \(\alpha_M/2\) to each sample. Primary \(\alpha_M=0.025\). The implementation must unit-test this derivation and use iid source/target covariate samples and a kernel fixed independently of evaluation data; do not silently substitute a different concentration formula.

## 6. Source ATE interval

Use the randomized fixed allocation difference in arm means. Because \(0\le\tau(X)\le\beta\), Hoeffding's lemma makes the centered effect term sub-Gaussian with variance proxy \(\beta^2/4\). Adding independent Gaussian noise of variance 1 gives arm-1 outcomes a valid sub-Gaussian proxy \(1+\beta^2/4\); arm-0 outcomes have proxy 1. Conditional on the fixed randomized arm counts, the difference in arm means is therefore sub-Gaussian with proxy
\[
V_{SG}=\frac{1+\beta^2/4}{n_1}+\frac{1}{n_0}.
\]
Use the finite-sample two-sided interval
\[
[L_S,U_S]=[\widehat\psi_S-r_S,\widehat\psi_S+r_S],
\quad r_S=\sqrt{2V_{SG}\log(2/\alpha_S)},
\]
with \(\alpha_S=0.025\). This has at least \(1-\alpha_S\) coverage under the stated independent sampling and fixed-allocation design. Also report a prespecified studentized interval as a secondary efficiency diagnostic, but do not use it as the formal guaranteed interval unless its coverage is separately established.

The target interval is:
\[
[L_T,U_T]=[L_S-\beta D_U,\ U_S+\beta D_U].
\]
Combined coverage is at least \(1-\alpha_S-\alpha_M=0.95\) by the union bound under the protocol assumptions.

## 7. Estimator comparison

Compare:
1. MMD/RKHS target interval (primary density-ratio-free route).
2. EXP-009-style AIPW with correctly specified ratio nuisance, with explicit recognition that severe population residual variance is infinite.
3. AIPW with outcome model correctly specified and lighter-tailed ratio misspecified, reported as a different nuisance path and not as an equivalent certificate.
4. Source ATE alone, to quantify the added transport uncertainty.

Do not rank estimators solely by observed RMSE. Report interval coverage, width, failure rate, empirical MMD, exact population MMD, exact target truth, source interval width, target interval width and whether each theorem's assumptions actually hold.

## 8. Adversarial arms

- **Effect outside RKHS ball:** use a deliberately rough effect function and retain the original \(B_\tau\). The compiler must not issue a certified interval.
- **Unbounded/unknown norm:** remove the accepted norm cap; the MMD number may be reported descriptively but cannot produce a target ATE certificate.
- **Conditional-effect drift:** add a known target-only \(\delta(x)\). With a valid declared \(\Gamma\), widen interval by \(\Gamma\); without it, report unidentified drift contribution.
- **Kernel selection leakage:** choose bandwidth on the same evaluation samples and verify fixed-kernel coverage is not claimed. A separate discovery split or multiplicity correction is required.
- **Support separation:** introduce a target component outside source support and verify MMD is not mislabeled as absolute-continuity/support certification.
- **Target sampling-frame bias:** sample target covariates under a biased frame and verify the certificate is scoped to the observed frame, not the intended target population.

## 9. Replication and reproducibility

Use at least 1,000 outer replicates per scenario for the first validation pass; bootstrap is not the primary inference mechanism. Fix and publish seed schedule, exact matrix serialization, kernel formula, numerical precision, source treatment allocation, and all failed runs. Preserve per-replicate raw rows and a machine-readable provenance manifest. Report Monte Carlo uncertainty for estimated coverage.

A separate independent implementation must recompute:
- analytic ATE oracle;
- analytic population MMD oracle;
- exact source variance;
- empirical MMD and confidence-bound formula on selected raw replicates;
- target interval endpoints and coverage.

## 10. Stop conditions

Do not start a formal run if:
- RKHS norm calculation or kernel convention is ambiguous;
- concentration constants are not independently verified;
- source ATE interval implementation does not match the stated randomization design;
- any arm silently changes kernel, bandwidth, effect function, covariance, or target estimand;
- adversarial invalid assumptions are accidentally reported as certified.

No clipping, trimming, or density-ratio estimator is modified by this protocol. EXP-010 is a new DGP and independent experiment, not a reinterpretation of EXP-009.


## 11. Independent mathematical preflight (deterministic, before runner)

The protocol's analytic formulas were independently evaluated from the exact serialized 4×4 covariance matrices.

### Positive definiteness and EXP-009 tail condition

- Source covariance eigenvalues: (0.65, 0.65, 0.65, 2.05).
- Moderate target eigenvalues: approximately (0.389449, 0.541170, 0.705559, 2.363821).
- Severe target eigenvalues: approximately (0.373311, 0.684690, 1.336049, 2.255950).
- For severe, the minimum eigenvalue of \(2\Sigma_T^{-1}-\Sigma_S^{-1}\) is approximately -0.0970354, confirming infinite density-ratio second moment. Moderate minimum eigenvalue is approximately 0.3452814.

### Exact ATE and population MMD oracle values

| Kernel bandwidth | Source ATE | Moderate target ATE | Moderate MMD | Severe target ATE | Severe MMD |
|---|---:|---:|---:|---:|---:|
| \(\ell=1\) | 0.0540324 | 0.0570602 | 0.0452145 | 0.0476767 | 0.0862719 |
| \(\ell=2\) | 0.1297457 | 0.1309774 | 0.0368196 | 0.1223624 | 0.0852072 |

For \(\beta=0.20\), the population MMD transport allowances \(\beta D\) are respectively 0.0090429 / 0.0172544 for moderate/severe at \(\ell=1\), and 0.0073639 / 0.0170414 at \(\ell=2\). The exact target-source ATE shifts are smaller than these allowances in all four cases, as required by the theorem. These are deterministic oracle checks, not empirical coverage results.

### Finite-sample conservatism warning

At \(n_S=n_T=2400\), \(\alpha_M=0.025\), the McDiarmid correction added to empirical MMD is 0.161683 (before multiplying by \(B_\tau=0.20\)); hence it adds 0.032337 to the target ATE half-width. With \(n_S=700,n_T=2400\), the correction is approximately 0.2305 and adds approximately 0.0461 to the target half-width. The source ATE sub-Gaussian radius at 2,400 total source units with 1:1 allocation and \(\alpha_S=0.025\) is approximately 0.12116.

These valid finite-sample bounds are expected to be conservative and may yield wide intervals at EXP-009-sized samples. The primary experiment therefore evaluates coverage and width separately; it must not claim practical precision merely because coverage is valid. A larger-sample scaling arm may be added only as a separately preregistered extension, not by silently changing these frozen cells.


## 11. Computational implementation clarification

The primary runner uses a prespecified random subsample of at most 512 source covariates and 512 target covariates for the empirical MMD calculation. The MMD concentration correction uses these actual subsample sizes, not the full trial sample sizes. The source ATE interval uses the full randomized source trial. This preserves the finite-sample validity of the MMD upper bound while keeping the 1,000-replicate exact-kernel simulation computationally tractable. The subsample size and random seed schedule are fixed before the run. The population MMD remains available as a synthetic analytic audit oracle only; it is never supplied to the estimator.

The runner's primary formal outputs are per-replicate raw rows, summary coverage and width, analytic ATE/MMD truth, and a provenance manifest. It does not claim the empirical MMD subsample estimates the full-sample MMD without error; the confidence correction explicitly accounts for its sample size.


## 12. Execution-scope clarification for the first runner

The first EXP-010 runner validates the primary invariant-effect MMD/RKHS interval only. It reports the source-only interval as a baseline and the MMD-transported interval; it does **not** implement or claim the AIPW comparison, target-effect-drift simulation, support-separation simulation, adaptive-kernel selection experiment, or full adversarial DGP matrix listed as future research arms in Sections 7–8. The deterministic unit tests exercise the compiler refusal gates for an uncertified RKHS norm and unbounded effect drift. The remaining adversarial simulation arms require a separately reviewed protocol extension and must not be inferred from this run.

The formal runner's two bandwidths are distinct DGPs: each replicate's observed source outcomes are generated using the same bandwidth-specific effect function whose exact source/target ATE is scored. This avoids reusing an outcome sample generated under a different effect function across bandwidth analyses.


## 13. Separately preregistered scaling extension proposal (CT-EXP-017)

The 512-per-domain MMD subsample is frozen for the primary EXP-010 result. A scaling extension may compare prespecified caps 512, 1,024, 2,048 and full available covariates (2,400 in moderate/severe; 700 source and 2,400 target in severe-small-source). The existing McDiarmid formula must use actual source and target subset sizes independently. For normalized RBF, alpha_M=0.025, B_tau=0.20, equal per-domain n=512 versus n=2,400 changes the added transport half-width from 0.070011 to 0.032337; complete pairwise kernel work grows approximately 21.97-fold. In severe-small-source, use c(700)+c(2,400), not an equal-n approximation. The source ATE interval is unaffected by MMD subset size.

This extension is proposed, not yet implemented or executed. It must first pass blockwise-versus-reference MMD equivalence tests, unequal-sample-size correction tests, deterministic index/seed checks and runtime benchmarks. It then requires a separately labelled 1,000-replicate run, raw rows, provenance and independent coverage/width audit. Do not overwrite or relabel the frozen primary EXP-010 artifact.


## 14. CT-EXP-017 implementation status

An isolated scaling utility has been added at `experiments/causal_transportability/run_mmd_exp010_scaling.py`, with deterministic tests at `tests/test_mmd_exp010_scaling.py` and a dedicated focused workflow at `.github/workflows/causal-transportability-exp010-scaling.yml`. The utility creates nested value-independent sample prefixes across prespecified caps, uses separate source/target corrections for unequal sample sizes, and records the exact complete-kernel pair-count proxy. The dedicated workflow validates only this utility and does not rerun or replace the frozen EXP-010 primary artifact. Its status must be checked before claiming validation. The formal 1,000-replicate scaling extension is implemented and separately gated; it remains unexecuted.


## 15. CT-EXP-017 formal scaling extension: batch protocol

A separate resumable extension is implemented; it does not replace the frozen 512-subsample EXP-010 primary run. The formal design is 1,000 global replicates per scenario/bandwidth, with 10 disjoint batches of 100 replicate indices. Each batch covers all 3 scenarios × 2 bandwidths × 4 prespecified cap pairs, producing 2,400 raw rows per batch and 24,000 rows total. Caps are nested and selected by deterministic value-independent permutations within each source/target replicate. Source randomized-trial outcomes and target covariates are generated once per scenario/bandwidth/replicate and reused across caps, preserving paired comparisons. Global replicate IDs are 0–999; batch b owns [100b,100(b+1)). The data seed remains seed + scenario_index*1,000,000 + int(ell*1000)*10,000 + replicate; MMD index permutations use data_seed+91,337 and +1 for source and target. The aggregation gate requires all 10 batch provenance records, matching rows/summary SHA-256 digests, 24,000 unique scenario/ell/replicate/cap keys, 24 groups and exactly 1,000 replicate IDs per group. Coverage summaries include Wilson 95% Monte Carlo intervals. Formal execution is opt-in via workflow_dispatch input run_formal=true; ordinary pushes run deterministic tests, a five-replicate integration pilot and runtime benchmark only. No formal 1,000-replicate result exists until that opt-in workflow completes and the aggregate artifact passes validation.


### 16. Batch pipeline pilot gate

The batch implementation passed Actions run 50587840840: 10/10 deterministic tests plus a five-replicate end-to-end pilot. The pilot emitted 120 raw rows (3 scenarios × 2 bandwidths × 4 caps × 5 replicates), 24 groups with five rows each, and a valid provenance manifest. Independent audit verified unique keys, correct batch range and matching SHA-256 digests for rows and summary; the downloaded ZIP digest also matched GitHub artifact metadata. This is a pipeline integrity pilot only, not formal statistical evidence. The 1,000-replicate extension remains gated behind explicit workflow_dispatch run_formal=true.


## 17. EXP-010 fixed-512 formal run and workflow trigger correction

The original fixed-512 EXP-010 runner completed a 1,000-replicate simulation in each of six scenario/bandwidth cells (6,000 raw rows) in Actions run #11 (`50601058072`, commit `e71ac3cda619213a530d7e62de46f70218910010`). Its artifact and independent raw-row checks are documented in [CT-EXP-010 formal results](../../docs/research/causal-transportability-exp010-formal-results-v1.md). This is the original EXP-010 formal run, not the CT-EXP-017 cap-scaling extension described above.

The run exposed an unsafe trigger configuration: the previous `.github/workflows/causal-transportability-exp010.yml` launched the 1,000-replicate formal job on every qualifying push. It now runs focused tests on push and requires an explicit `workflow_dispatch` boolean input `run_formal=true` for the formal-simulation job. Actions run #12 (`50601258715`) verified the push behavior: focused tests SUCCESS, formal-simulation SKIPPED. Do not treat the EXP-010 fixed-512 result as evidence for CT-EXP-017 scaling or for causal mechanism drift; the primary DGP still assumes exact conditional-effect invariance.


## 18. CT-EXP-018 predictable observation order and subsample index schedule

The Hilbert empirical-Bernstein candidate uses a predictable recursion. Within each domain, the observation sequence used by the recursion must be fixed independently of observed feature values. The frozen CT-EXP-018 pilot/runner constructs this sequence through deterministic random subsampling without replacement; it does not sort selected observations by covariates, outcomes, residuals, or kernel values.

For each cell and replicate:

1. Generate the replicate data with the already frozen data_seed.
2. Initialize an explicit NumPy Generator(PCG64(data_seed + 91,337)).
3. Draw source indices first with choice(n_source, size=min(512,n_source), replace=False).
4. Draw target indices second from the same generator with choice(n_target, size=min(512,n_target), replace=False).
5. Preserve each returned index array's order when selecting feature rows. Do not sort the indices after drawing.
6. Apply the same ordered source/target subsamples to both the McDiarmid reference and Hilbert-EB candidate, preserving the paired comparison.

The selection helper accepts only source/target sample counts, the subsample cap, and the replicate seed. Feature values cannot affect selection membership or within-sample order. The generator and index sequence are now explicit in code rather than relying on the implicit default generator choice. A fixed-seed regression test freezes the PCG64 sequence for a small reference case and checks no-replacement uniqueness and exact repeatability.

Changing the random generator, seed offset, draw order (source versus target), no-replacement rule, or post-draw row ordering changes the predictable sequence and is a protocol change. Such a change requires a new versioned protocol and a new simulation artifact; do not silently alter it within the frozen study. This section documents the current sequence and does not authorize or initiate the formal 30,000-replicate study.
