# CT-EXP-018 Hilbert Empirical-Bernstein Theorem-to-Code Audit

**Status:** formula/assumption mapping completed; candidate remains NOT ADOPTED pending the preregistered empirical gates and separate review.

**Implementation:** experiments/causal_transportability/hilbert_empirical_bernstein.py

**Primary reference:** Diego Martinez-Taboada and Aaditya Ramdas, *Empirical Bernstein in Smooth Banach Spaces*, The Annals of Applied Probability 36(3), 2199–2236 (June 2026), DOI: 10.1214/25-AAP2277. The detailed equation-level audit below uses the publicly accessible arXiv:2409.06060v3 text (25 Sep 2026), especially Theorem 1, Corollary 1, and Section 4.1 fixed-sample-size confidence sets: https://arxiv.org/abs/2409.06060.

## 1. The theorem used

The paper's Theorem 1 assumes a sequence \(X_t\) in a \((2,D)\)-smooth Banach space with constant conditional mean
\[
\mathbb E[X_{t+1}\mid\mathcal F_t]=\mu,
\qquad \|X_t\|\le B,
\]
and any predictable \(\lambda_t\in(0,0.8]\). For
\[
\psi_E(\lambda)=-\log(1-\lambda)-\lambda,
\qquad
\bar\mu_t=\frac{\sum_{i=1}^t\lambda_iX_i}{\sum_{i=1}^t\lambda_i},
\]
Corollary 1 gives, with probability at least \(1-\alpha\), simultaneously in \(t\),
\[
\left\|\bar\mu_t-\mu\right\|
\le
D\,\frac{
\frac{1}{4B}\sum_{i=1}^t\psi_E(\lambda_i)
\|X_i-\bar\mu_{i-1}\|^2
+4B\log(2/\alpha)}
{\sum_{i=1}^t\lambda_i}.
\]

For the fixed-sample-size setting, Section 4.1 proposes
\[
\lambda_t=
\min\left\{
\sqrt{\frac{2(4B)^2\log(2/\alpha)}
{\widehat\sigma_{t-1}^2 n}},
c_1
\right\},
\qquad
\widehat\sigma_t^2=
\frac{c_2B^2+\sum_{i=1}^t\|X_i-\bar\mu_{i-1}\|^2}{t+1},
\]
with \(c_1\in(0,0.8]\), \(c_2\in(0,1]\). The paper suggests \(c_1=1/2\) or \(3/4\), and \(c_2=1/4\).

## 2. Mapping to the RBF-RKHS MMD problem

| Theoretical object | CT-EXP-018 instantiation | Audit result |
|---|---|---|
| Banach/Hilbert space | Real RKHS of the fixed RBF kernel on separable \(\mathbb R^4\) | Continuous kernel on a separable domain gives a separable RKHS. |
| Smoothness \(D\) | \(D=1\) | Correct for a Hilbert space. |
| Observation \(X_i\) | Feature vector \(\phi(X_i)=k(X_i,\cdot)\) | Correct mean-embedding observation. |
| Norm bound \(B\) | \(B=1\), since \(\|\phi(x)\|^2=k(x,x)=1\) | Exact for the normalized RBF kernel used. |
| Conditional mean | Fixed domain mean embedding \(\mu_P=\mathbb E_P[\phi(X)]\) | Holds for iid domain observations; random subsampling of an iid array with indices independent of feature values preserves the iid marginal sequence. |
| Predictable \(\lambda_t\) | Fixed-\(n\) tuning with past residual sum only | Correct filtration order: \(\lambda_t\) is computed before using \(X_t\). |
| Residual | \(\|\phi(X_t)-\bar\mu_{t-1}\|^2\), computed from Gram blocks | Algebraically correct. |
| Confidence radius | \(D[(\sum\psi_E(\lambda_t)r_t^2)/(4B)+4B\log(2/\alpha)]/\sum\lambda_t\) | Matches Corollary 1 exactly. |
| MMD center | Distance between the source and target weighted RKHS means | Correct by the three-block Gram identity. |
| Two-domain confidence | \(\alpha_s=\alpha_{\mathrm{MMD}}/2\), \(\alpha_t=\alpha_{\mathrm{MMD}}/2\) | Union bound gives joint failure probability at most \(\alpha_{\mathrm{MMD}}\). |

The implementation's zero-based loop uses denominator \(t+1\), which is the paper's one-based denominator \(t\). It computes \(\lambda_t\) before adding the current residual, so the tuning sequence is predictable. The Gram recursion for the weighted mean and residual is equivalent to the corresponding explicit feature-space operations.

## 3. Code-level formula audit

The implementation lines correspond as follows:

- The expression -log1p(-lambda) - lambda implements \(-\log(1-\lambda)-\lambda\).
- The variance proxy \((c_2B^2+\text{prior residual sum})/(t+1)\) implements the fixed-\(n\) empirical variance proxy using only prior residuals.
- The raw tuning value \(\sqrt{2(4B)^2\log(2/\alpha)/(\widehat\sigma_{t-1}^2n)}\), capped at \(c_1\), implements Section 4.1.
- The radius \(D[(\sum\psi_E(\lambda_t)r_t^2)/(4B)+4B\log(2/\alpha)]/\sum\lambda_t\) implements Corollary 1.
- The three-block Gram expression computes \(\|\sum_iw_i\phi(x_i)-\sum_jv_j\phi(y_j)\|\) from \(K_{ss},K_{tt},K_{st}\).
- The MMD routine uses the triangle inequality and splits the total MMD error budget equally across the two domain embeddings.

The current candidate call uses the paper's suggested \(c_1=0.5,c_2=0.25\), \(B=1,D=1\), and a fixed bandwidth per preregistered cell.

## 4. Required causal bridge (separate from the concentration theorem)

The concentration theorem certifies uncertainty around each domain's mean embedding. It does **not** by itself establish causal identification or transportability.

The target ATE bridge additionally requires:
1. source ATE identification by the randomized source design;
2. the same conditional treatment-effect function across source and target, or an explicit finite drift bound;
3. the effect function to belong to the selected RKHS with certified norm at most \(\beta=0.20\).

For the frozen synthetic DGP,
\[
\tau(x)=0.20\exp(-\|x\|^2/(2\ell^2))
=0.20\,k(x,0),
\]
so the RKHS norm is exactly \(0.20\), because
\[
\|k(\cdot,0)\|_{\mathcal H}^2=k(0,0)=1.
\]
Under exact conditional-effect invariance, the MMD inequality yields
\[
|\operatorname{ATE}_t-\operatorname{ATE}_s|
\le 0.20\,\operatorname{MMD}(P_s,P_t).
\]
The experiment's zero drift is a planted DGP premise, not something inferred from MMD. If invariance is not accepted and no finite drift bound is supplied, the target interval must remain unbounded; the existing negative-control test checks this.

The source ATE interval is a separate sub-Gaussian argument. Since \(\tau(X)\in[0,\beta]\), Hoeffding's lemma gives centered treatment-effect noise proxy \(\beta^2/4\). Adding independent \(N(0,1)\) outcome noise gives treated-outcome proxy \(1+\beta^2/4\); the control outcome has proxy \(1\). With independent randomized treatment/control groups, the difference-in-means proxy is
\[
v=\frac{1+\beta^2/4}{n_1}+\frac{1}{n_0},
\]
so the two-sided radius is \(\sqrt{2v\log(2/\alpha_{source})}\). This matches source_ate_interval in the frozen DGP, where the 1:1 randomized allocation has even arm sizes.

## 5. Boundaries and remaining API hardening

- The runner creates all Gram blocks through rbf_gram; the RBF construction supplies the positive-semidefinite Gram property. The generic Gram-input API checks shape, symmetry, finiteness, and diagonal norm bounds, but does not perform an \(O(n^3)\) full PSD eigendecomposition. External callers must therefore supply genuine Gram matrices; the current research runner satisfies this construction precondition.

The numerical path now exposes the count and minimum raw value of residual-square roundoff clips, the count and minimum raw value of weighted-mean norm-square clips, and the raw weighted-center squared distance plus its clip flag. Materially negative residual or mean-norm squares below \(-10^{-9}\), and materially negative weighted-center squared distance below \(-10^{-8}\), fail closed rather than being silently clipped. Small negative residuals within tolerance are counted explicitly.
- The theorem is for a fixed domain distribution (or the stated constant conditional-mean martingale condition). It does not cover adaptive domain drift unless the stochastic assumptions are separately established.
- The two domain confidence balls and their union bound do not validate the causal assumptions in Section 4.
- The pilot and five-replicate smoke are engineering checks only. The 30,000-replicate preregistered study has not run, and the candidate is not adopted.

## 6. Existing verification

The existing tests include an explicit finite-dimensional feature-space reference for the full predictable-lambda sequence, residuals, weighted center, and radius; they also test the two-domain alpha split, normalized RBF diagonal, same-sample center distance, and failure of the causal invariance gate when drift is unbounded. The formula mapping above is a source-level audit against arXiv:2409.06060v3, not an empirical coverage result.


## 7. CI verification of theorem-level tests

The dedicated CT-EXP-018 workflow now runs the theorem implementation test module alongside the runner and analytic-truth tests. GitHub Actions Run #46 (50613709414, workflow/test commit 34be95e73393dd7947fe1346efa342d8965bbdcf) passed:
- 22 tests total, including the independent explicit-feature reference for the full predictable-lambda sequence, residuals, weighted center, and Corollary-1 radius;
- the independent Gaussian analytic-truth audit;
- five replicates in each of the six cells;
- complete raw-row validation and Artifact upload.

The formal 30,000-replicate job was SKIPPED. The passing tests establish agreement between the Gram implementation and explicit finite-dimensional calculations for the tested cases; they do not prove the theorem assumptions for arbitrary external Gram matrices or establish empirical coverage. The generic Gram API's positive-semidefinite input requirement remains a caller precondition, while the CT-EXP-018 runner constructs its Gram blocks using the RBF kernel routine.


## 8. Near-duplicate/high-correlation numerical stress test

The implementation now reports numerical clipping diagnostics rather than hiding them: residual-square clip count and minimum raw residual, weighted-mean norm-square clip count and minimum raw norm, and raw weighted-center squared distance plus its clip flag. It raises on materially negative residual/mean-norm squares below -1e-9 and materially negative weighted-center squared distance below -1e-8.

GitHub Actions Run #52 (50614090079, tested commit 0d95c873ad8cbc66ecee10665a44e77f6060777e) passed all 23 tests, the 5×6 Smoke, full artifact validation, and upload; formal remained SKIPPED. The deterministic 96-observation stress test reported:

| RBF bandwidth | Residual clips | Minimum raw residual square | Weighted mean norm clips | Raw weighted-center squared distance | Center clipped |
|---:|---:|---:|---:|---:|---|
| 1,000,000 | 20 / 96 | -8.881784197001252e-16 | 0 | 0.0 | no |
| 1,000 | 0 / 96 | 3.433571660327317e-08 | 0 | 0.0 | no |
| 0.001 | 0 / 96 | 1.0 | 0 | 0.0 | no |

The 20 clips in the nearly rank-one, near-duplicate case are at machine-roundoff scale (about \(8.9\times10^{-16}\)), far inside the \(10^{-9}\) fail-closed threshold. No weighted-mean norm was clipped, and no weighted-center distance was clipped in any case. The tests also enforce a maximum 25% residual-clip fraction in these stress cases. This is a targeted numerical stress test, not a proof of stability for arbitrary Gram matrices or all sample sizes.


## 9. Large-n recurrence reference test

A second deterministic test exercises sample sizes 512, 1,024, and 2,048 under both near-rank-one/high-bandwidth and near-identity/low-bandwidth RBF Gram matrices. At checkpoints \(t\in\{1,2,8,32,128,n/2,n\}\), it independently recomputes the prior weighted mean norm and current residual from the explicit Gram quadratic forms, then compares them with the online recurrence. It also recomputes the final weighted mean norm directly as \(w^\top K w\).

Run #53 (50614279136, tested commit cd3dd3080e9b5fd1f405b352e3205355caafbde2) passed all 24 tests, the 5×6 Smoke, full artifact validation, and upload; formal remained SKIPPED. The largest observed errors were:

| Sample size | Bandwidth | Maximum checkpoint residual error | Final mean-norm absolute error | Residual clips | Mean-norm clips |
|---:|---:|---:|---:|---:|---:|
| 512 | 1,000,000 | \(8.88\times10^{-16}\) | \(6.66\times10^{-16}\) | 0 | 0 |
| 512 | 0.001 | 0 | \(2.39\times10^{-18}\) | 0 | 0 |
| 1,024 | 1,000,000 | \(1.44\times10^{-15}\) | \(9.99\times10^{-16}\) | 0 | 0 |
| 1,024 | 0.001 | 0 | \(6.51\times10^{-19}\) | 0 | 0 |
| 2,048 | 1,000,000 | \(8.10\times10^{-15}\) | \(6.66\times10^{-15}\) | 0 | 0 |
| 2,048 | 0.001 | 0 | \(8.67\times10^{-19}\) | 0 | 0 |

No clipping occurred in these six large-n cases. These direct comparisons support numerical consistency of the Gram recurrence through n=2,048 for the tested constructions; they do not prove a uniform error bound for arbitrary inputs.

## 10. Runtime and memory scaling artifact

The existing EXP-010 focused workflow also completed its 30-replicate exploratory pilot and the separate larger-cap runtime smoke. The formal EXP-010 1,000-replicate job was SKIPPED. Downloaded benchmark Artifact 17361730400 has ZIP SHA-256 5416b3c5eb5735d95f2db646bded7f0c684a3800a07a983b395d4659d31adc59, matching the GitHub artifact digest.

For dimension 8 and bandwidth 1.5, the benchmark reported:

| Per-domain cap | Three Gram blocks | Elapsed seconds | RSS high-water after (KiB) |
|---:|---:|---:|---:|
| 512 | 6 MiB | 0.042237 | 54,000 |
| 1,024 | 24 MiB | 0.220567 | 95,716 |
| 2,048 | 96 MiB | 0.888813 | 227,056 |

The Gram storage follows the expected \(3n^2\cdot8\)-byte scale for source, target, and cross blocks. Runtime is approximately quadratic over these measured caps, with the 2,048 case completing below one second on this particular GitHub-hosted runner. This is a hardware-specific engineering measurement, not a production latency guarantee or a coverage result.


## 11. Streaming/blockwise prototype and equivalence

A research-only prototype was added in experiments/causal_transportability/hilbert_eb_streaming_prototype.py. It computes each domain's predictable-lambda sequence from one kernel row at a time, then computes the cross-domain weighted inner product in source-by-target blocks. It retains the feature arrays and one cross block, not the three full \(n\times n\) Gram matrices. The preregistered runner and candidate selection remain unchanged; this prototype is not yet adopted.

The test suite compares the streaming implementation against the full-Gram implementation for two bandwidth regimes and block sizes 1, 7, and 16. It checks lambda sequences, residuals, weights, radii, weighted mean norms, center distance, and MMD upper bound. A separate allocation-shape test verifies that the streaming path never constructs full source, target, or cross Gram blocks.

## 12. Streaming versus full-Gram benchmark

EXP-010 focused workflow Run #41 (50614961647, tested commit 13317d4ab6517ba61b67824f52ba4da5bb28bf21) passed 29 tests, the exploratory pilot, the scaling benchmark, and both Artifact uploads. The formal EXP-010 simulation was SKIPPED. Downloaded benchmark Artifact 17361557813 has ZIP SHA-256 a412309656a7de9f7e1effe4dbc012d8a64c0785f92c79010657d835b0b7f2d2, matching the GitHub artifact digest.

For the same data, dimension 8, bandwidth 1.5, and block size 128:

| Per-domain cap | Full Gram bytes | Streaming estimated feature + max block bytes | Estimated memory ratio | Full-Gram seconds | Streaming seconds | Center abs difference | Upper abs difference |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 6 MiB | 0.5625 MiB | 9.375% | 0.025584 | 0.032811 | \(1.80\times10^{-16}\) | \(1.67\times10^{-16}\) |
| 1,024 | 24 MiB | 1.125 MiB | 4.6875% | 0.138262 | 0.078707 | 0 | 0 |
| 2,048 | 96 MiB | 2.25 MiB | 2.34375% | 0.776354 | 0.223690 | \(1.47\times10^{-15}\) | \(1.50\times10^{-15}\) |

At n=2,048, the prototype's estimated feature-plus-largest-kernel-block storage is about 42.7 times smaller than the three full Gram blocks, while the measured center and upper-bound differences remain at floating-point noise scale. In this run, streaming was slightly slower at 512, and faster at 1,024 and 2,048. Timings are hardware- and workload-specific; the memory figures are explicit array-size estimates, not measured peak RSS for the streaming path.

## 13. Small-bandwidth diagonal cancellation correction

The first multi-seed/conditioning sweep exposed a real mismatch at very small RBF bandwidth: the streaming recurrence used the mathematical diagonal \(k(x,x)=1\), while the full-Gram routine could produce diagonal values slightly below one because of floating-point cancellation in \(\|x\|^2+\|x\|^2-2x^\top x\). At bandwidth \(10^{-4}\), this amplified residual differences to around \(10^{-6}\). The issue was not addressed by relaxing the equivalence tolerance.

The full within-domain RBF Gram constructor now explicitly sets its diagonal to exactly 1 when called with one sample array. This is the exact normalized RBF kernel value and aligns the Gram path with the streaming recurrence. The test now requires exact unit diagonal. After this correction, the multi-seed/conditioning sweep passed, including bandwidths \(0.5\), \(10^6\), and \(10^{-4}\), across three deterministic seeds and block sizes 1, 7, and 16. CT-EXP-018 Run #59 (50614961673) passed 27 tests and its Smoke/validator/upload; EXP-010 Run #41 passed 29 tests, the 30-replicate exploratory pilot, and the updated benchmark. Both formal jobs remained SKIPPED.

The streaming implementation remains a research prototype. It is not wired into the preregistered CT-EXP-018 runner, and the formal study's statistical design and sample-size parameters remain unchanged.


## 14. Large-common-offset RBF cancellation correction

A further numerical audit found that forcing the within-domain diagonal to one does not by itself make the norm-expansion distance formula stable. For coordinates with a large common offset, \(\|x\|^2+\|y\|^2-2x^\top y\) can catastrophically cancel even when the true pairwise distance is moderate. A deterministic counterexample with points separated by 0.25, shifted by \((10^8,-10^8)\), and RBF bandwidth 0.2 caused the previous implementation to return an all-ones Gram matrix instead of the nontrivial translation-invariant kernel matrix.

The RBF constructor now retains the fast norm/matrix-multiplication path for well-conditioned pairs, but identifies pairs whose computed squared distance is at or below \(\sqrt{\epsilon_{\rm machine}}\) times the norm-expansion scale and recomputes only those distances from direct coordinate differences. The direct recomputation is processed one source row at a time, avoiding both an \(n\times m\) cancellation-scale matrix and an \(n\times m\times d\) coordinate-difference temporary. The exact within-domain unit diagonal remains enforced.

New regression tests verify within-domain and cross-domain translation invariance under the large common offset, and compare the streaming MMD result with the full-Gram reference on shifted samples. These tests are designed to prevent a false impression of streaming/full-Gram equivalence when both paths share the same unstable kernel constructor. CI verification passed in EXP-010 Run #43 and CT-EXP-018 Run #61.


## 15. Large-offset regression CI and refreshed benchmark

EXP-010 focused workflow Run #45 (50616729355, tested commit a0b4114debe368e007f0b5e66b20a1174bd8c722) passed 32 tests, including the high-dimensional/duplicate-point translation-invariance test, the exploratory paired pilot, and the refreshed scaling benchmark. The formal simulation was SKIPPED.

Downloaded benchmark Artifact 17361804571 has ZIP SHA-256 b070e818cdaaf9968b5abf1650edf47bf8428af2a16c6002b4f12d5f1fd41363, matching the GitHub artifact digest. The artifact JSON was parsed after download and confirmed the expected three caps, finite outputs, normalized weights, and Gram/streaming agreement.

After changing cancellation fallback to process one source row at a time, the benchmark (dimension 8, bandwidth 1.5, block size 128) was:

| Per-domain cap | Full Gram bytes | Streaming estimated feature + max block bytes | Estimated memory ratio | Full-Gram seconds | Streaming seconds | Center abs difference | Upper abs difference |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 6 MiB | 0.5625 MiB | 9.375% | 0.061580 | 0.066093 | \(1.80\times10^{-16}\) | \(1.67\times10^{-16}\) |
| 1,024 | 24 MiB | 1.125 MiB | 4.6875% | 0.216461 | 0.206388 | 0 | 0 |
| 2,048 | 96 MiB | 2.25 MiB | 2.34375% | 1.019568 | 0.632400 | \(1.47\times10^{-15}\) | \(1.50\times10^{-15}\) |

Streaming was slightly slower at 512, approximately comparable at 1,024, and faster at 2,048 in this single run. The estimated memory ratios are explicit feature-plus-largest-kernel-block array sizes, not measured per-method peak RSS. These figures supersede the earlier benchmark values for prior RBF distance implementations.
## 16. CT-EXP-018 smoke verification of the robust RBF distance path

CT-EXP-018 workflow Run #61 (50616436385, tested source commit 0d9659ff5abd24475be0b3ba2f8339a23c0adb8b) completed successfully: 29 tests passed, the 5-replicate-per-cell engineering smoke completed, independent in-workflow validation passed, and the formal 30,000-replicate coverage job was SKIPPED.

Downloaded Artifact 17362102989 has ZIP SHA-256 a40690495b057e31414dce4e8494049918ee37dd02e79ea20aec5bae411d7ad5, matching the GitHub artifact digest. Post-download inspection confirmed exactly 30 raw rows across six cells, five replicates per cell, and validator status VALIDATED_COMPLETE_AND_RECOMPUTED. An independent post-download script separately reconstructed all replicate seeds, four coverage flags from interval endpoints and analytic truths, candidate target interval endpoints from source ATE estimate/radius plus \(\beta\) times the candidate MMD upper bound, and both width identities. All checks passed with 30 unique (cell, replicate) keys and zero discrepancies.

This confirms the robust-distance correction did not break the CT-EXP-018 engineering smoke or its artifact arithmetic. It remains a smoke result only; it is not evidence of finite-sample coverage or candidate adoption.


## 17. High-dimensional large-offset and duplicate-point stress test

The RBF regression suite now also tests 64-dimensional source/target samples with duplicate points, a common coordinate offset of \(10^{12}\), and bandwidth 1.25. It compares source, target, and cross-domain Gram matrices before and after the same translation at \(10^{-11}\) tolerance, and requires exact unit diagonals. EXP-010 Run #45 passed this test as part of 32 tests.

The cancellation fallback was then refactored to process suspect columns one source row at a time. This removes the full cancellation-scale matrix and the full pair-index arrays while preserving the bounded temporary of one row's suspect coordinate differences. CT-EXP-018 Run #62 (50616716539) passed 29 tests, the 5×6 engineering smoke, independent validator, and artifact upload after this refactor; formal coverage remained SKIPPED.

CT-EXP-018 Run #63 (50616729419, commit a0b4114debe368e007f0b5e66b20a1174bd8c722) passed 30 tests including the new high-dimensional stress test, 5×6 engineering smoke, and independent validation. Downloaded Artifact 17362193136 has ZIP SHA-256 76bcb305d2e1438fea6f82747d7d8c7a86284db2bfe0de17f5e9b8722feccfd2, matching GitHub digest. The downloaded ZIP contains 30 rows, six cells, five replicates per cell, and validator status VALIDATED_COMPLETE_AND_RECOMPUTED. An independent post-download check reconfirmed all 30 deterministic seeds, candidate MMD and target-ATE coverage flags, target interval endpoint formula, and uniqueness of (cell, replicate), with zero discrepancies. Formal 30,000-replicate coverage remained SKIPPED.


## 18. Extreme finite-bandwidth arithmetic

A final edge-case audit found that evaluating the RBF exponent as \(d^2/(2\ell^2)\) can underflow or overflow in the intermediate \(\ell^2\), even when the bandwidth itself is finite and valid. For very small bandwidths, duplicate points can therefore produce \(0/0\) and NaN instead of kernel value 1.

The implementation now computes \(\sqrt{d^2}/\ell\) first and then squares the scaled distance inside the exponential, with floating-point overflow/underflow contained. A regression test covers bandwidths \(10^{-200}\) and \(10^{200}\), including exact duplicate points. It checks finite output, exact unit similarity for duplicates, zero similarity for separated points at tiny bandwidth, and the expected all-ones limit at huge bandwidth.

EXP-010 Run #47 (50616907286, commit 68319a5ff44f416349bd444756e64d489f204265) passed 33 tests, the paired exploratory pilot, and the updated benchmark; formal simulation was SKIPPED. Downloaded benchmark Artifact 17361864718 has SHA-256 fb9569167322df64dd7f1335074648799cb5c2d8989dda64b76adf8b8c0c86d0, matching GitHub digest. Latest benchmark values after the row-wise cancellation fallback and scaled-exponent change:

| Per-domain cap | Full Gram bytes | Streaming estimated feature + max block bytes | Estimated memory ratio | Full-Gram seconds | Streaming seconds | Center abs difference | Upper abs difference |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 6 MiB | 0.5625 MiB | 9.375% | 0.084452 | 0.092557 | \(1.80\times10^{-16}\) | \(1.67\times10^{-16}\) |
| 1,024 | 24 MiB | 1.125 MiB | 4.6875% | 0.302447 | 0.291188 | 0 | 0 |
| 2,048 | 96 MiB | 2.25 MiB | 2.34375% | 1.294329 | 0.821737 | \(1.96\times10^{-15}\) | \(1.97\times10^{-15}\) |

Streaming was slightly slower at 512, approximately comparable at 1,024, and faster at 2,048 in this single run. This remains an engineering microbenchmark, not a general performance guarantee.

CT-EXP-018 Run #65 (50616907296, same tested commit) passed 31 tests and the 5×6 engineering smoke; independent validator and upload succeeded, while the formal coverage job was SKIPPED. Downloaded Artifact 17362775119 has SHA-256 508515b0da86f7746fb0c41fd133cefbecd8d516028669c8bfd962fd691c59bc, matching GitHub digest. Post-download validation confirmed 30 rows, six cells, five replicates per cell, and VALIDATED_COMPLETE_AND_RECOMPUTED status. No formal coverage conclusion was generated.


## 19. Finite coordinates near floating-point overflow

The finite-input contract exposed one remaining numerical edge case: finite coordinates near \(10^{200}\) can have overflowing squared norms, and opposite-sign coordinates near \(10^{308}\) can overflow during direct subtraction. The norm-expansion path could consequently produce non-finite intermediate distances even though the RBF kernel value is well-defined.

The RBF constructor now detects rows with non-finite norm-expansion intermediates as well as cancellation-suspect pairs. It recomputes only those pairs from direct coordinate differences, divides by the bandwidth before squaring, and uses a scaled Euclidean norm. If the coordinate subtraction itself overflows, it scales the operands first and subtracts in standardized coordinates. This preserves a finite standardized distance for inputs such as \(+10^{308}\) and \(-10^{308}\) with bandwidth \(10^{308}\), whose kernel similarity is exactly \(\exp(-2)\).

The new regression test covers:
- adjacent representable values around \(10^{200}\), where squared norms overflow but the standardized pairwise distance is small;
- opposite-sign \(10^{308}\) coordinates with bandwidth \(10^{308}\), checking \(\exp(-2)\);
- \(10^{200}\) versus zero with bandwidth \(10^{-200}\), checking safe kernel underflow to zero;
- finite outputs and exact unit diagonal for within-domain Gram matrices.

The first version of the new test had an incorrect expected value: it asserted zero for the pair \(+10^{200}\), \(-10^{200}\) at bandwidth \(10^{200}\), whereas the correct standardized distance is 2 and the kernel value is \(\exp(-2)\). EXP-010 Run #49 (50617305951) and CT-EXP-018 Run #67 (50617305894) initially exposed this test-fixture error. The expectation was corrected to the analytic value; no implementation tolerance was relaxed.

After correction, EXP-010 Run #50 (50617305951, commit 6c6861537b4f0e297679811546dacef438286c99) passed all 34 focused tests, the 30-replicate-per-cell exploratory pilot, the scaling benchmark, and both Artifact uploads. The formal EXP-010 simulation was SKIPPED. Downloaded pilot Artifact 17362616996 has SHA-256 d05111178cea007ed1517a01fc0ec9afc9a5a2e82ba557c397ef360cf86ebdf0; benchmark Artifact 17362358362 has SHA-256 f688eca917232d3cd5826dc8db161176ba3773dc7fdd6656d4d40e92a409b1e2. Both match their GitHub artifact digests.

The updated benchmark at dimension 8, bandwidth 1.5, and block size 128:

| Per-domain cap | Full Gram bytes | Streaming estimated feature + max block bytes | Estimated memory ratio | Full-Gram seconds | Streaming seconds | Center abs difference | Upper abs difference |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 6 MiB | 0.5625 MiB | 9.375% | 0.096487 | 0.071673 | \(1.80\times10^{-16}\) | \(1.67\times10^{-16}\) |
| 1,024 | 24 MiB | 1.125 MiB | 4.6875% | 0.263664 | 0.216973 | \(1.67\times10^{-16}\) | \(2.22\times10^{-16}\) |
| 2,048 | 96 MiB | 2.25 MiB | 2.34375% | 0.923569 | 0.670474 | \(1.47\times10^{-15}\) | \(1.50\times10^{-15}\) |

In this run, streaming was faster at all three caps. The memory ratio remains an explicit feature-plus-largest-block array-size estimate, not a measured peak-RSS comparison; elapsed times remain specific to this runner.

CT-EXP-018 Run #68 (50617305894, same tested commit) passed compilation, all engineering smoke steps, independent validation, and Artifact upload; the formal 30,000-replicate study was SKIPPED. Downloaded Artifact 17363005280 has SHA-256 0c5453336e1565f505159479f26004967b5a287105717f04f06fd15a9cef3056, matching the GitHub digest. The archive contains 30 raw rows across six cells, five replicates per cell, with validator status VALIDATED_COMPLETE_AND_RECOMPUTED, recomputed coverage flags and seed mapping, and no coverage decision because formal=false.

The robust RBF constructor remains subject to ordinary finite-precision limitations when the input coordinates themselves have already lost information before entering this function. The tests establish stable handling of the represented floating-point values; they do not recover precision absent from those values. Streaming remains a research prototype and is not connected to the frozen formal runner.


## 20. Predictable observation order: determinism is not permutation invariance

A theorem-to-code audit of the streaming prototype identified an important operational distinction. The predictable weight at step \(t\) is computed from residuals through step \(t-1\); consequently the recursion is defined relative to an observation sequence. The implementation must preserve the caller-supplied sequence and must not silently sort observations by feature values or by a statistic derived from them.

The streaming functions now state this contract explicitly: within each domain, row order is the predictable-process order and must be fixed independently of observed feature values. Repeated execution on the same ordered arrays is deterministic. Permuting rows can change prefix residuals, predictable lambdas, weights, and the final bound; this is not a streaming/full-Gram discrepancy, because both implementations use the same supplied order. Cross-domain block_size changes only how the cross-Gram weighted inner product is accumulated; it must not reorder observations or change either domain's predictable sequence.

A new regression test checks exact repeatability for a fixed sequence and deliberately verifies that a nontrivial row permutation changes the residual sequence. This test prevents a future “permutation invariance” optimization from silently changing the theorem's predictable filtration.

This is also a study-design requirement, not merely an API detail. Any ordering policy used in a statistical study must be specified before examining feature values and applied consistently. If a data pipeline sorts, groups, or filters observations based on observed covariates, outcomes, residuals, or kernel similarity before the predictable recursion, the theorem's predictability assumptions require a separate audit. The current CT-EXP-018 preregistered runner remains unchanged and still uses the frozen full-Gram path; the streaming prototype is not approved for formal inference.


### Section 20 CI and artifact verification

EXP-010 Run #52 (50617705377; tested code/test commit a2981fcc97e98387073131d57e42d8cf37fc4bd8) passed all 35 focused tests, including the new predictable-order test, the 30-replicate-per-cell exploratory pilot, the larger-cap numerical/runtime smoke, and both artifact uploads. The formal EXP-010 simulation was SKIPPED. Downloaded pilot Artifact 17362985873 has SHA-256 83d8217bc70cfdd6508561853f6538c4ca09e04f163a6394b56833d2f5ae3f0d; downloaded scaling Artifact 17362453438 has SHA-256 2f68fddabfc703044ffd2e4dd0a44e7841ec92c22ba2468e12fd6a0fc0d1c889. Both match GitHub's published artifact digests.

The latest scaling artifact reports:

| Per-domain cap | Full-Gram seconds | Streaming seconds | Streaming estimated bytes / full-Gram bytes | Center absolute difference | Upper absolute difference |
|---:|---:|---:|---:|---:|---:|
| 512 | 0.097760 | 0.089603 | 9.375% | \(1.80\times10^{-16}\) | \(1.67\times10^{-16}\) |
| 1,024 | 0.290485 | 0.237540 | 4.6875% | \(1.67\times10^{-16}\) | \(2.22\times10^{-16}\) |
| 2,048 | 0.820844 | 0.700544 | 2.34375% | \(1.47\times10^{-15}\) | \(1.50\times10^{-15}\) |

The pilot artifact is explicitly labeled EXPLORATORY_NOT_FORMAL_COVERAGE_VALIDATION. It has 30 replicates per cell and lists its limitations, including that Monte Carlo coverage at this replicate count is not certification. Its observed 100% sample coverage in the reported cells is not a finite-sample guarantee and is not evidence to adopt the candidate.

CT-EXP-018 Run #69 (50617700368; code/test commit 00cc5364b4a01fa5999815bfb365a3b9a2a64c01) passed compile, 5×6 engineering smoke, independent artifact validation, and upload; the formal 30,000-replicate study was SKIPPED. Its engineering smoke Artifact 17362249441 has GitHub digest 3c396d8f9ffa1ea770f0971ab9b64fd9675c77d5ada7d5f0788107efd43a8bcd. The documentation-only follow-up commit does not change the tested implementation or test suite.


## 21. Frozen CT-EXP-018 subsample index generation

The pipeline audit confirmed that the Hilbert-EB pilot selects covariate rows with a seeded no-replacement draw and preserves the returned index order; it does not sort selected rows by their observed values. To remove reliance on an implicit default bit-generator choice, this is now explicit as NumPy Generator(PCG64(data_seed + 91,337)), drawing source indices first and target indices second from the same generator. The helper accepts only sample counts, the cap, and the data seed, so feature values cannot influence either membership or within-sample order.

A regression test freezes a reference PCG64 sequence for seed 20261220, source size 100, target size 80, and cap 10:
- source indices: [4, 81, 43, 25, 29, 54, 61, 71, 59, 50]
- target indices: [64, 9, 10, 33, 47, 68, 41, 26, 15, 69]

The test also checks deterministic repetition and no-replacement uniqueness. EXP-010 Run #55 (50618028447; final tested commit f9c5ef2c9251fc127f8b6c5540abf46c953d404e) passed all 36 focused tests, including the frozen index sequence, then passed the 30-replicate-per-cell exploratory pilot, larger-cap runtime/numerical smoke, and both artifact uploads. CT-EXP-018 Run #72 (50617998053; same tested commit) passed compilation, 5×6 engineering smoke, independent validator, and upload; the formal 30,000-replicate study was SKIPPED.

Downloaded pilot Artifact 17363265524 SHA-256 is d6b8e18c9e18f02bd3d210c31cc5bf455e562aa97d31281ee55e49e2aad8a58e, matching GitHub's digest. Scaling Artifact 17362359711 SHA-256 is 158c654834b49a44f596dc97595eee6161c5795968319fb104b6dfaa1056eaea, also matching GitHub's digest. The pilot JSON has six cells, 30 replicates per cell, subsample cap 512, and the explicit EXPLORATORY_NOT_FORMAL_COVERAGE_VALIDATION label.

A byte-level comparison of the pilot JSON generated before and after replacing default_rng with explicit PCG64 found identical content SHA-256 (7e605b4dae629ba388986a5f115a2cc24b104d7a4f1b9a8fc195cc402c2c24be; 216,229 bytes). Thus the explicit generator specification preserves the existing selected indices and all paired pilot outputs; it makes the ordering reproducible and auditable without changing the experiment's observed results. This does not constitute a formal coverage conclusion or authorize candidate adoption.

## 22. CT-EXP-018 adaptivity and cell-schedule audit

The frozen pilot/coverage path was re-read from the actual runner and DGP code. The following choices are fixed before each replicate is generated and are not selected from observed evaluation features, outcomes, residuals, or interval widths:

- **Scenario/cell schedule:** the three scenario definitions are crossed with the two bandwidth arms. The replicate seed contains `scenario_index`, so relying only on Python dictionary insertion order would make an innocuous reorder silently remap every later scenario's random stream. The pilot now names `PRESPECIFIED_SCENARIO_ORDER` and `PRESPECIFIED_BANDWIDTHS` explicitly, checks that the scenario key set matches the frozen schedule, and iterates those constants. A regression test freezes both tuples. The current order is unchanged, so existing cell labels and seed mapping are preserved.
- **Bandwidth:** each cell uses its fixed `ell` value (1.0 or 2.0); neither pilot nor formal runner estimates bandwidth from the evaluation sample, MMD, outcomes, or candidate widths.
- **Sample sizes and subsample cap:** scenario sample sizes are constants in `SCENARIOS`; the formal runner rejects anything other than 5,000 replicates/cell, root seed 20261220, and cap 512. The smoke-mode flexibility is engineering-only and does not change formal parameters.
- **Subsample membership/order:** source and target indices are drawn without replacement by the explicit PCG64 helper from counts, cap, and `data_seed` only. No feature or outcome values enter the selection helper. Source indices are drawn before target indices; the returned order is preserved for the predictable recursion.
- **Preprocessing:** the inspected path applies no fitted scaler, feature selection, outcome-driven transformation, kernel centering, or sample-dependent bandwidth selection before the kernel calculation. Covariance matrices, the effect function, kernel family, and kernel bandwidth are fixed DGP definitions.
- **Randomization:** source treatment uses a fixed 1:1 allocation count followed by a seeded permutation; treatment assignment is not selected using covariates or outcomes.

**Audit boundary:** this is a source-level audit of the frozen synthetic runner, not a proof of independence properties of a pseudorandom generator and not evidence that real-world data pipelines are non-adaptive. Any future data-dependent filtering, sorting, feature transformation, bandwidth tuning, scenario selection, or cap change requires a separately reviewed protocol/version and must not be introduced silently.

The explicit scenario/bandwidth schedule is a defensive reproducibility fix, not a statistical-method change. Since the constants preserve the existing insertion order and values, the intended cell sequence and seed formula are unchanged. Formal 30,000-replicate execution remains unrun and unauthorized; CT-EXP-018 remains NOT ADOPTED, with McDiarmid retained as fallback.

## 23. Independent Gaussian truth oracle: frozen numerical anchors

The existing analytic-truth audit derives Gaussian expectations through covariance eigenvalues and products of \\(1+\\lambda_j/s\\) terms, whereas the DGP helper computes determinant expressions. To prevent both paths from drifting together while still agreeing with each other, the analytic-truth test now also checks all six cells against rounded numerical anchors frozen in the preregistration document:

| Cell | Source ATE | Target ATE | Population MMD |
|---|---:|---:|---:|
| moderate, \\(\\ell=1\\) | 0.0540324 | 0.0570602 | 0.0452145 |
| severe, \\(\\ell=1\\) | 0.0540324 | 0.0476767 | 0.0862719 |
| severe-small-source, \\(\\ell=1\\) | 0.0540324 | 0.0476767 | 0.0862719 |
| moderate, \\(\\ell=2\\) | 0.1297457 | 0.1309774 | 0.0368196 |
| severe, \\(\\ell=2\\) | 0.1297457 | 0.1223624 | 0.0852072 |
| severe-small-source, \\(\\ell=2\\) | 0.1297457 | 0.1223624 | 0.0852072 |

The regression tolerance is \\(8\\times10^{-7}\\), matching the seven-decimal precision of these published anchors. This test is a regression guard, not a substitute for the independent formula derivation or a simulation-coverage result. The source ATE is common across scenarios because the source covariance and effect function are unchanged; severe-small-source changes only the source trial sample size, not the population truth.

## 24. Failure artifact ordering and replay-integrity audit

The failure path previously preserved rows and one terminal exception, but its validator only checked row identity-field presence and count. It did not prove that the JSONL was an exact prefix of the preregistered cell/replicate schedule; duplicate rows, out-of-order rows, a wrong seed, or a row from a later cell could pass the failure-artifact validator. It also treated all failures as replicate failures, although preflight and post-replicate summary phases have different valid row-prefix semantics.

The failure manifest now carries an explicit phase and nullable cell/replicate/seed coordinates. The runner marks preflight before the independent analytic-truth audit, replicate while generating records, and runner_summary after all replicate rows have been checkpointed. The failure validator independently checks:

- failure/summary agreement on root seed, requested replicate count, and subsample cap;
- allowed failure phases and non-empty exception details;
- every partial row's cell, integer replicate range, and deterministic seed mapping;
- exact ordered-prefix membership across the six frozen cells and replicate IDs;
- exact agreement among JSONL, manifest, and failed-summary row counts;
- failure position equals the next expected replicate, or that a preflight failure has no rows, or that a runner-summary failure preserves the complete row set.

New negative tests inject duplicate, out-of-order, wrong-seed, and cross-cell records; a separate test covers a preflight failure before any replicate exists. Partial artifacts remain diagnostic only: no coverage summaries or gate decisions are produced, and no retry/resume is performed. This validator audit does not make process-kill/runner-host loss magically catchable; an uncatchable termination may leave only whatever files were flushed before termination, and workflow-level always-upload remains the preservation mechanism.

## 25. Stale-output isolation across repeated runner invocations

A final failure-path review found a separate rerun hazard: the runner removed an old partial JSONL but did not remove prior summary, complete raw rows, or failure manifest before starting. If a caller reused an output directory and the next invocation was interrupted before rewriting those files, stale outputs from the previous invocation could be mistaken for the current attempt. The runner now removes all four invocation-owned outputs (summary, complete rows, partial rows, failure manifest) before any computation. A regression test pre-populates all four with stale sentinel content, injects a replicate failure, and verifies that only current-invocation failure outputs remain and no old complete rows survive. Workflow jobs already use fresh directories; this change hardens direct/local reruns and future orchestration. It does not change the frozen experiment parameters or retry policy.

## 26. Workflow interruption sentinel and fail-closed artifact validation

The workflow previously treated a missing runner summary as a diagnostic-only condition and returned success from the validation step. The runner step would normally already have failed, but this was not fail-closed: an abnormal orchestration path could leave no summary while the validation step itself remained green. The workflow now exits non-zero whenever the summary is absent.

Both the engineering-smoke and formal runner steps create `runner_interrupted.marker` immediately before invoking Python. After Python returns normally, the shell removes the marker only when the run succeeded or when the runner produced its structured failure summary and manifest. If the shell/runner is terminated before this post-run classification, the marker remains in the artifact directory as evidence that the runner did not complete its normal handoff. The validator reports the missing summary as an error and the upload step remains `if: always()`.

The marker is an orchestration sentinel, not a Python-generated failure manifest and not proof of the exact cause of interruption. It cannot guarantee artifact upload after complete host loss or a job-level hard timeout that prevents subsequent steps from executing. A structured Python exception remains represented by the existing failure manifest; partial JSONL may still end in a truncated line after abrupt termination and must not be interpreted as valid data. The workflow retains that raw diagnostic file, but no coverage decision may be derived from an interrupted or invalid artifact.

A regression test checks that both execution modes create and conditionally clear the sentinel, missing summaries fail validation, artifact upload remains unconditional, and the formal-dispatch default remains false. This is a workflow-integrity change only: no DGP, seed, replicate count, statistical threshold, or candidate-adoption rule has changed.

## 27. Strict JSON/JSONL decoding and exact raw-row schedule validation

The artifact validator audit found that ordinary `json.loads` accepts duplicate object keys by keeping the last value, and accepts non-standard `NaN` / `Infinity` constants. The complete-result validator also previously coerced the replicate count and formal flag, did not require the raw JSONL to terminate on a complete record boundary, and did not require the full row stream to follow the exact frozen cell/replicate order. These are parser-integrity risks: an artifact can be syntactically parseable while its representation is ambiguous or its row sequence differs from the frozen schedule.

Both complete and failure artifact validators now share equivalent strict decoding rules:
- duplicate JSON object keys are rejected at every nesting level;
- non-standard JSON numeric constants (`NaN`, `Infinity`, and `-Infinity`) are rejected;
- JSONL must end with a newline-terminated complete record, blank records are rejected, and every record must be a JSON object;
- summary metadata uses explicit integer and boolean types; Python booleans are not accepted as integers;
- complete raw rows require all preregistered numeric and coverage-flag fields, finite numeric values, integer replicate IDs and data seeds, and boolean coverage flags;
- the complete raw-row key stream must equal the exact ordered sequence of six frozen cells crossed with replicate IDs, not merely have the right count and unique keys;
- the summary must contain exactly the six preregistered cell result entries, and nested recomputed statistics are checked against exact key schemas and type-aware numeric/boolean comparisons;
- failed-run validation checks formal-mode agreement between summary and manifest, integer failure/partial-row counts, and the same strict JSONL boundary rules.

The failure-validator CLI output was also corrected to write a real newline terminator rather than a literal backslash-n sequence.

Adversarial tests now cover a valid complete smoke artifact plus a missing final newline, duplicate JSON object keys, a boolean masquerading as a numeric seed, reordered replicate records, non-standard NaN, and equivalent truncation/duplicate-key cases for failure JSONL. Existing tests continue to cover summary recomputation, interval/coverage-flag consistency, failure-prefix integrity, and no-coverage-decision semantics.

CI evidence: Run #94 (`50621428628`) completed SUCCESS on commit `f39a69cb62efc95bfa13624b0e25c6a0472e7a4e`; compile, focused tests, 5×6 engineering smoke, independent complete-artifact validation, and artifact upload all passed. Artifact `17364610448`, digest `sha256:b6f4751809e7bc3b29483c59a0597994d789889ea5042a259d4ef8269ff46f9e`. The formal 30,000-replicate job remained SKIPPED. During staged hardening, intermediate CI runs #86–#92 exposed test-fixture schema omissions and the Python bool/int subtype issue; those were corrected before Run #94. This is engineering evidence only, not a coverage result or a statistical adoption decision.

## 28. Failure-phase coordinates and physical-range checks

A follow-up pass over the hardened validators found two remaining schema details worth freezing. First, the failure manifest's `runner_summary` phase is only valid after all scheduled rows have been checkpointed and must not carry a cell/replicate/seed coordinate; only the `replicate` phase may carry the next expected replicate position. Exception type and message are now required to be non-empty strings, and replicate failure coordinates must have exact integer/string types. This removes ambiguity between a failure location and the state of the completed run.

Second, complete artifacts now reject negative population/empirical MMD values, negative MMD upper bounds, negative source/candidate confidence radii, and reversed source ATE interval endpoints before recomputing coverage and width statistics. All these checks operate on already type-checked finite numeric fields.

New regression cases exercise a `runner_summary` failure carrying an invalid replicate position and a negative population-MMD value. Run #97 (`50621709290`) completed SUCCESS on commit `19c7738e33a90ba25bc0df3c90a9a6222ede6f96`; compile, focused tests, engineering smoke, independent artifact validation, and Artifact upload passed. Artifact `17364805543`, digest `sha256:74d14ea1a0f1b3863e6e9a0ad3a95490ebcaf9398344697563e337f94051d712`. Formal study remained SKIPPED.


## 29. Independent audit of the two preregistered coverage families

The multiple-comparison rule was checked against the actual preregistration rather than inferred from the final conjunctive gate. Section 3 defines two separate coverage families: candidate MMD coverage across the six frozen cells, and candidate target-ATE coverage across those same six cells. Each family independently uses one-sided exact Clopper–Pearson lower limits with per-cell \(\alpha=0.05/6\). The implementation's \(0.05/6\) allocation therefore matches the frozen protocol; changing it to \(0.05/12\) would silently amend the preregistration. The all-cell candidate decision is conjunctive across the two separately controlled families, but the protocol does not claim one joint 95% family-wise guarantee across all twelve cell-by-metric endpoints.

For \(n=5,000\), independent numerical boundary checks give the following minimum success counts at the frozen \(\alpha=0.05/6\):

| Coverage family | Nominal coverage | Monte Carlo acceptance floor | Minimum successes | Observed rate at boundary |
|---|---:|---:|---:|---:|
| Candidate MMD | 0.975 | 0.965 | 4,856 | 0.9712 |
| Candidate target ATE | 0.950 | 0.940 | 4,740 | 0.9480 |

At each boundary, the exact one-sided lower limit is at or above its floor; one fewer success falls below it. A regression test now checks these boundaries and requires the runner and independent artifact validator to return identical per-family coverage summaries. This protects the preregistered acceptance rule against accidental alpha pooling or threshold drift. It does not create empirical coverage evidence, and no formal simulation was run.


## 30. End-to-end target-interval probability budget audit

The frozen target interval combines two distinct high-probability events by a union bound; it does not assume independence between the source ATE interval and the MMD confidence event.

1. The source ATE interval uses \(\alpha_{source}=0.025\). For the randomized difference in means, the treated-arm sub-Gaussian proxy is \((1+\beta^2/4)/n_1\), and the control-arm proxy is \(1/n_0\). Thus \(v=(1+\beta^2/4)/n_1+1/n_0\), and the two-sided radius is \(\sqrt{2v\log(2/\alpha_{source})}\). The implementation's even 1:1 allocation in each frozen source sample satisfies the stated arm-size assumptions.
2. The candidate MMD event uses total \(\alpha_{MMD}=0.025\), split equally across source and target RKHS mean embeddings. Each empirical-Bernstein confidence ball therefore uses \(0.0125\); the two-domain union bound gives MMD failure probability at most \(0.025\).
3. Under the separate causal bridge assumptions (source identification, common conditional-effect function, and certified RKHS norm \(\beta=0.20\), with the DGP's planted zero drift), the target interval expands the source interval by \(\beta\,d_{upper}\) on each side. If either event fails, coverage may fail; otherwise the target truth is enclosed.

Consequently, \(P(\text{target interval covers})\ge 1-\alpha_{source}-\alpha_{MMD}=0.95\) under all stated statistical and causal assumptions. This is a union-bound guarantee and requires no independence between the two events. It does not validate causal invariance in real data; the zero-drift premise is planted by the synthetic DGP. If invariance is absent and no finite drift bound is justified, the target interval remains unbounded.

A new regression test now locks the two top-level alpha constants, the equal two-domain MMD split, the source ATE sub-Gaussian radius, and the final \(\beta d_{upper}\) endpoint expansion in one end-to-end probability-budget check. This is a formula/contract test, not empirical coverage evidence.


## 31. Fail-closed validation of causal interval inputs

The theorem/protocol audit found that the frozen DGP's ordinary inputs were valid, but the reusable interval helpers did not fully enforce their mathematical domains. In particular, converting treatment labels directly to integer dtype could silently coerce non-binary values (for example 0.2 and 1.8) into valid-looking arm labels. The interval helpers also checked negative bounds but did not consistently reject NaN or infinity.

The implementation now validates, without changing any statistical formula:

- Source outcomes and treatment labels must be aligned one-dimensional arrays; outcomes must be finite and treatment labels must be exactly binary 0/1 before conversion. Both arms must be represented.
- Source ATE alpha must be a finite scalar strictly between zero and one.
- Source interval endpoints must be finite and ordered; MMD upper bound and RKHS effect-norm bound must be finite and nonnegative; an explicitly supplied drift bound must also be finite and nonnegative.
- The certification gate requires actual boolean premise flags and rejects non-finite or negative drift bounds. It still requires source identification and certified RKHS norm, plus either accepted conditional-effect invariance or a supplied finite drift bound.
- No drift bound still produces the full real line from target_interval; a finite sensitivity bound does not itself prove invariance.

Adversarial tests cover fractional treatment labels, non-binary labels, shape mismatch, non-finite outcomes, invalid alpha, negative/NaN/infinite MMD and norm bounds, invalid drift bounds, reversed source endpoints, and non-boolean premise flags. The frozen runner's valid binary randomized allocation, source radius formula, MMD calculation, and target interval formula are unchanged. These checks make malformed inputs fail closed; they do not prove the causal premises from observed data and do not constitute coverage evidence.


## 32. DGP causal bridge and theorem sampling assumptions

This section separates assumptions guaranteed by the synthetic generator from assumptions supplied by the statistical theorem.

### 32.1 Causal bridge is exactly planted in this DGP

The generator defines \(\tau_\ell(x)=\beta\exp(-\|x\|^2/(2\ell^2))\). The MMD implementation uses the normalized Gaussian RBF kernel \(k_\ell(x,z)=\exp(-\|x-z\|^2/(2\ell^2))\), so \(\tau_\ell(x)=\beta k_\ell(x,0)\). By the reproducing-kernel identity, \(\|k_\ell(\cdot,0)\|_{\mathcal H}^2=k_\ell(0,0)=1\), hence \(\|\tau_\ell\|_{\mathcal H}=\beta\) exactly. The same function is applied to source and target covariates; only their Gaussian covariate distributions differ. Therefore conditional-effect invariance and the RKHS norm bound are true by construction in this synthetic DGP, and the zero drift bound is justified for this experiment. This is not a data-driven test of those assumptions in a real deployment.

A regression test now checks the pointwise identity between the DGP's \(\tau\) and \(\beta k_\ell(x,0)\) at both frozen bandwidths. Since the kernel diagonal is one, the corresponding feature-section norm is exactly one and the effect norm is exactly \(\beta\).

### 32.2 Sampling and filtration conditions

- Source and target covariates are generated as independent Gaussian draws from their declared environment distributions. The fixed-size 1:1 treatment vector is randomly permuted over source units; assignment is independent of covariate values under the generator's independent-random-draw model.
- Conditional on the fixed allocation, the treated source covariates form a simple random subset. Unconditionally under the iid source-covariate generator, the ordered treated observations have the iid source marginal used by the source-arm sub-Gaussian calculation. The Gaussian outcome-noise draws are independent of covariates and treatment assignment in the generator.
- MMD subsample indices are drawn without replacement and in randomized order from each iid environment sample. For an iid parent sample and value-independent random index selection, the selected ordered observations are iid marginally (though dependent conditional on the realized finite parent sample). The confidence statement is therefore interpreted over the full DGP randomness, not as a conditional-on-the-parent-sample without-replacement guarantee.
- The subsample-index RNG uses a separate seed offset from the data-generation RNG. As with all deterministic pseudorandom simulation, this is a reproducible computational approximation to independent random streams, not a proof of cryptographic or mathematical independence of PRNG outputs.
- At step \(t\), the predictable tuning value uses only the accumulated residual sum from steps strictly before \(t\); the current feature enters only after \(\lambda_t\) is fixed. The residual is the squared RKHS distance from the current feature to the previous weighted mean. The supplied observation order is not sorted by feature or residual values.

### 32.3 Scope and remaining qualification

The above validates the intended theorem assumptions for the synthetic simulation under its iid/independent-random-stream model. It does not validate arbitrary caller-supplied row order, dependent real-world samples, cluster sampling, temporal dependence, or conditional-on-the-realized-parent-sample inference. Such data require a theorem and sampling design that explicitly handle dependence or without-replacement conditioning. No theorem claim is made for those settings. The formal coverage study remains the separate empirical check of finite-sample behavior; engineering smoke and this assumption audit are not coverage evidence.


## 33. Finite theorem-parameter contract and confidence-ball output invariants

A final reusable-interface pass found that the Hilbert empirical-Bernstein core checked interval domains for alpha and the tuning constants, but did not explicitly require the declared feature-norm bound and RKHS smoothness multiplier to be finite. A non-finite smoothness multiplier could propagate into a non-finite radius instead of failing at the parameter boundary. The core now converts the five scalar theorem parameters (alpha, bound, smoothness, c1, c2) to numeric scalars and rejects non-finite values before any recurrence. Positivity/range restrictions remain unchanged.

After the recurrence, the implementation now also fails closed unless the confidence radius and all weighted coefficients are finite, coefficients are nonnegative, and their sum is one within numerical tolerance. This is a structural invariant of the weighted RKHS mean, not a new statistical assumption. Added tests reject NaN and both infinities for bound, smoothness, c1 and c2, and independently assert a finite positive radius and a normalized nonnegative weight vector on a valid RBF Gram matrix.

No theorem constants, lambda recurrence, residual definition, kernel, sampling order, alpha budget, or coverage protocol were changed. These checks protect the implementation's numeric domain; they do not prove finite-sample coverage, nor do they turn the marginal iid interpretation into a conditional-on-parent-sample guarantee.


## 34. Conditional finite-parent sampling is a different filtration

The iid interpretation in §32.2 is strictly marginal over both the iid parent observations and the value-independent random index draw. Conditioning on a realized finite parent population changes the stochastic process. If the parent feature vectors are \(z_1,\ldots,z_N\), with \(\|z_i\|\le B\) and parent mean \(\mu_N=N^{-1}\sum_i z_i\), an ordered sample without replacement has, after \(k\) draws, conditional mean for the next draw equal to the mean of the \(N-k\) remaining vectors:

\[
 m_k=\frac{N\mu_N-\sum_{j=1}^k X_j}{N-k}.
\]

In general \(m_k\ne\mu_N\). The deviation has the deterministic pathwise bound

\[
\|m_k-\mu_N\|
 =\frac{k}{N}\|m_k-\bar X_{1:k}\|
 \le \frac{2Bk}{N},
\]

where \(\bar X_{1:k}\) is the mean of the first \(k\) selected vectors. Thus the finite-parent permutation sequence does not satisfy the theorem's constant conditional-mean premise \(\mathbb E[X_{t+1}\mid\mathcal F_t]=\mu\) with \(\mu=\mu_N\), except in special populations/prefixes. The marginal iid statement remains valid because, before conditioning on the parent values, any fixed set of distinct indices selects independent identically distributed parent observations.

For predictable nonnegative weights, the parent-mean target admits the pathwise decomposition

\[
\left\|\frac{\sum_{t=1}^m\lambda_tX_t}{\sum_{t=1}^m\lambda_t}-\mu_N\right\|
\le
\left\|\frac{\sum_{t=1}^m\lambda_t(X_t-m_{t-1})}{\sum_{t=1}^m\lambda_t}\right\|
+\frac{\sum_{t=1}^m\lambda_t\,2B(t-1)/N}{\sum_{t=1}^m\lambda_t},
\]

with \(m_0\) interpreted as the parent mean before any draw. This identifies a possible finite-population drift correction, but it does **not** validate the current confidence radius: applying a martingale empirical-Bernstein theorem to \(X_t-m_{t-1}\) would require a matching predictable variance/residual process for these centered increments. The current implementation's residuals are \(\|X_t-\bar\mu_{t-1}\|^2\), not residuals of the centered martingale differences, so simply adding the displayed drift term or replacing \(B\) by \(2B\) is not a justified patch.

A deterministic regression test now enumerates all permutations of a four-point unit-norm population, verifies the conditional-mean drift bound \(2Bk/N\), and confirms that at least one conditional mean differs from the fixed parent mean. This test validates the finite-population identity and the boundary of the current theorem claim; it is not a coverage test. A conditional-on-parent-sample confidence ball requires a dedicated finite-population or martingale theorem and a correspondingly derived variance process. Until then, CT-EXP-018 claims only the unconditional iid-parent-sampling interpretation.


## 35. An unavoidable finite-sample floor in the candidate radius

The Corollary-1 radius has a useful deterministic efficiency diagnostic. Since \(\psi_E(\lambda)=-\log(1-\lambda)-\lambda\ge0\), every residual square is nonnegative, and each predictable weight satisfies \(\lambda_t\le c_1\),

\[
R_n
=D\,\frac{\frac{1}{4B}\sum_{t=1}^n\psi_E(\lambda_t)r_t^2+4B\log(2/\alpha)}{\sum_{t=1}^n\lambda_t}
\ge D\,\frac{4B\log(2/\alpha)}{n c_1}.
\]

This is a lower floor on the algorithm's reported confidence radius, not a lower bound on the true estimation error and not a coverage result. It quantifies the best possible radius under the frozen tuning cap even if the residual contribution vanished and every weight reached its cap.

For CT-EXP-018's formal settings, each domain receives \(\alpha=0.0125\) (the total MMD budget 0.025 split equally), \(n=512\), \(B=D=1\), and \(c_1=0.5\). Therefore each domain's confidence radius is at least 0.07929959, and the sum of the two domain radii contributes at least 0.15859918 to the MMD upper bound, before adding the distance between the two weighted centers. With effect norm bound \(\beta=0.20\), this unavoidable floor contributes at least 0.03171984 to the one-sided target-ATE transport expansion (and twice that amount to interval width), before source-ATE uncertainty and center distance.

This calculation exposes a concrete precision/efficiency tradeoff: increasing subsample size reduces the floor at order \(1/n\), while a more aggressive \(c_1\) can lower it only within the theorem's \(c_1\le0.8\) domain and would alter the frozen tuning choice. The preregistered candidate settings are not changed here. A regression test now verifies the general radius-floor inequality for a valid finite RBF Gram input. The formal study must still measure actual coverage and width; the deterministic floor alone neither adopts nor rejects the candidate.


## 36. Radius-floor sensitivity: sample size versus tuning cap

The §35 floor can be used to compare *mathematical lower floors* without changing the preregistered candidate. With the formal per-domain \(\alpha=0.0125\), \(B=D=1\), and effect norm bound \(\beta=0.20\),

\[
R_{\min}(n,c_1)=\frac{4\log(160)}{n c_1},\qquad
\Delta_{\mathrm{ATE,min}}=2\beta R_{\min}.
\]

The second expression is the unavoidable one-sided target-ATE expansion contributed by the two domain radii alone; it excludes weighted-center distance and source-ATE uncertainty. The resulting sensitivity grid is:

| Per-domain n | \(c_1\) | Per-domain radius floor | Two-radius MMD floor | Target-ATE expansion floor |
|---:|---:|---:|---:|---:|
| 256 | 0.5 | 0.15859918 | 0.31719836 | 0.06343967 |
| 256 | 0.8 | 0.09912449 | 0.19824898 | 0.03964980 |
| 512 | 0.5 | 0.07929959 | 0.15859918 | 0.03171984 |
| 512 | 0.8 | 0.04956224 | 0.09912449 | 0.01982490 |
| 1024 | 0.5 | 0.03964980 | 0.07929959 | 0.01585992 |
| 1024 | 0.8 | 0.02478112 | 0.04956224 | 0.00991245 |
| 2048 | 0.5 | 0.01982490 | 0.03964980 | 0.00792996 |
| 2048 | 0.8 | 0.01239056 | 0.02478112 | 0.00495622 |

Interpretation:

1. Doubling \(n\) halves this deterministic floor exactly, because the denominator bound is \(n c_1\).
2. Moving \(c_1\) from 0.5 to 0.8 multiplies the floor by 0.625 (a 37.5% reduction), but this is only a floor comparison. The actual predictable \(\lambda_t\) may be below the cap, and changing \(c_1\) also changes the weight/residual path. Hence actual radius need not scale by this factor.
3. Increasing \(n\) changes compute and sample requirements and must not be silently substituted into the frozen formal design. Raising \(c_1\) likewise changes the candidate configuration and requires a separately preregistered comparison before interpreting coverage results.
4. None of these rows are observed pilot results or coverage evidence. They are deterministic algebraic sensitivity values. The formal settings remain \(n=512,c_1=0.5\); no parameter has been changed.

This separates three questions that must not be conflated: the unavoidable theorem-induced radius floor, the realized candidate interval width, and the empirical coverage probability. Only the latter two can be assessed by the appropriately authorized and preregistered simulation, with exact binomial uncertainty and multiplicity handling.


## 37. Paired pilot artifact: observed radius and interval-width signal (descriptive only)

The EXP-010 Run #66 exploratory artifact was inspected directly (artifact id 17365629482; SHA-256 `22c989b41ec7d67616703bc21fbed733c0ab3f087d25608c5177c62c0383bbae`). It is explicitly labeled `EXPLORATORY_NOT_FORMAL_COVERAGE_VALIDATION`, with 30 paired replicates in each of six cells and 512 observations subsampled per domain. The artifact reports the following cell-level summaries:

| Cell | Old MMD upper mean | Candidate MMD upper mean | Old target width mean | Candidate target width mean | Paired width change | Relative width change |
|---|---:|---:|---:|---:|---:|---:|
| moderate, ell=1 | 0.42341 | 0.40180 | 0.41168 | 0.40304 | -0.00864 | -2.10% |
| moderate, ell=2 | 0.40721 | 0.32007 | 0.40521 | 0.37035 | -0.03486 | -8.60% |
| severe, ell=1 | 0.45458 | 0.43564 | 0.42415 | 0.41658 | -0.00758 | -1.79% |
| severe, ell=2 | 0.44607 | 0.36442 | 0.42075 | 0.38809 | -0.03266 | -7.76% |
| severe, small source, ell=1 | 0.45504 | 0.43628 | 0.63071 | 0.62320 | -0.00750 | -1.19% |
| severe, small source, ell=2 | 0.44829 | 0.36679 | 0.62800 | 0.59541 | -0.03260 | -5.19% |

Across these six pilot cells, candidate mean target-interval width is descriptively smaller in every cell, by about 1.19%–8.60%; the apparent gain is materially larger at bandwidth ell=2 than ell=1. The candidate's mean MMD upper is also smaller in all six cells. This is a useful paired engineering signal, not a general efficiency theorem: it is conditional on this DGP, these fixed bandwidths, this pilot seed/design, and only 30 replicates per cell.

All six cells report 30/30 MMD and target-interval covers for both old and candidate methods. This must not be presented as certified 100% coverage. For 30 successes in 30 Bernoulli trials, the exact one-sided 95% Clopper-Pearson lower bound is only about 0.905 per cell. A conservative Bonferroni familywise lower bound across six cells is about 0.8525. These bounds illustrate the uncertainty at this pilot size; they do not replace the preregistered formal coverage analysis, which remains unrun.

The artifact also reports mean candidate source/target radii around 0.132–0.166 across cells, above the formal-configuration floor of 0.07930 per domain. The pilot does not export the per-replicate lambda sequence or the decomposition of radius into residual and log terms. Therefore it cannot answer what fraction of weights hit c1 or how much of the observed radius is residual-driven. That is the next diagnostic gap: extend the *exploratory* telemetry to record lambda-cap hit rate, mean/min lambda, residual contribution, and log-term contribution per domain, without changing the frozen formal candidate or interpreting pilot outputs as coverage evidence.

No tuning or preregistration setting is changed by this retrospective artifact analysis. Candidate remains NOT ADOPTED; McDiarmid remains fallback. Formal 30,000-replicate coverage remains unrun and requires explicit authorization.


## 38. Telemetry readout: the predictable weights saturate at the cap in the pilot

The telemetry-enabled EXP-010 Run #68 artifact was downloaded and inspected directly: artifact id 17365829479, SHA-256 `7d5c866a5626d3a825985f182f94b00b22740e6cbaaa94684694d9efc6b974ab`. The artifact is explicitly labeled `EXPLORATORY_NOT_FORMAL_COVERAGE_VALIDATION`; it contains six prespecified cells, 30 paired replicates per cell, and 512 subsampled observations per domain. The corresponding CT-EXP-018 Run #109 engineering-smoke artifact was also uploaded successfully.

The new telemetry closes the §37 diagnostic gap. In every one of the 180 replicate-cell records, and for both source and target domains, the observed predictable weights satisfy

\[
\lambda_{\min}=\lambda_{\mathrm{mean}}=\lambda_{\max}=c_1=0.5,
\qquad \text{cap-hit fraction}=1.
\]

Thus, for this pilot design and these inputs, the implemented predictable-weight rule is fully saturated at the cap. This is an empirical property of this pilot, not a theorem that the rule always saturates. It also means the current pilot does not demonstrate adaptive variation in the realized weights: all observations receive equal normalized weights. The code still computes the prescribed predictable rule; the telemetry merely reveals that its cap is active throughout this particular run.

The radius decomposition is informative. The log-term component is exactly 0.07929959 per domain in all cells, matching the §35 floor at \(n=512,\alpha=0.0125,B=D=1,c_1=0.5\). The mean residual component varies with the cell:

| Cell | Mean residual component (source/target average) | Log component | Residual share of two-term radius | Mean paired target-width change |
|---|---:|---:|---:|---:|
| moderate, ell=1 | 0.084922 | 0.079300 | 51.7% | -0.008644 |
| moderate, ell=2 | 0.052156 | 0.079300 | 39.7% | -0.034857 |
| severe, ell=1 | 0.086256 | 0.079300 | 52.1% | -0.007577 |
| severe, ell=2 | 0.054903 | 0.079300 | 40.9% | -0.032660 |
| severe, small source, ell=1 | 0.086351 | 0.079300 | 52.1% | -0.007502 |
| severe, small source, ell=2 | 0.054981 | 0.079300 | 40.9% | -0.032597 |

The larger descriptive interval-width reduction at \(\ell=2\) coincides with a smaller residual contribution, while the log-term floor remains fixed. This is consistent with the residual term being the main source of cell-to-cell radius variation in this pilot. It is not a causal attribution of the bandwidth effect and does not establish that \(\ell=2\) is preferable outside these prespecified cells.

### Consequence for the next research step

Because all observed \(\lambda_t\) equal \(c_1\), merely reporting cap-hit fractions is no longer sufficient. The next non-formal diagnostic should expose the *uncapped* λ proposal (the `raw_lambda` immediately before `min(raw_lambda, c1)`) and its ratio to \(c_1\), while leaving the actual capped sequence, recurrence, residuals, confidence radius, alpha allocation, kernel, sample size, and preregistration unchanged. This will distinguish mild cap contact from extreme overshoot and show whether the saturation is driven by the initial prior variance term, the residual accumulation, or both. Any alternative predictable schedule would require a separate theorem-to-code proof and a separately preregistered comparison; no tuning change is justified by this pilot alone.

All six cells again report 30/30 covers, with the same small-pilot exact-binomial uncertainty described in §37. These observations remain engineering/efficiency diagnostics only. They are not coverage evidence, do not adopt the candidate, and do not replace McDiarmid as the fallback. Formal 30,000-replicate coverage remains unrun and requires explicit authorization.

## 39. Uncapped predictable-weight telemetry: every proposal overshoots, with bandwidth-dependent severity

The EXP-010 Run #71 pilot artifact was downloaded and inspected directly (artifact id 17365539881; ZIP SHA-256 `d66f87b8e54cbd6ed8345ceb933ba5a5ceb866bcd8cd021a87be7de5e1882165`). It is explicitly labeled `EXPLORATORY_NOT_FORMAL_COVERAGE_VALIDATION`, with 30 paired replicates in each of six prespecified cells and 512 observations per domain. The artifact includes the uncapped `raw_lambda` sequence while preserving the original applied value `lambda=min(raw_lambda,c1)`.

Across all 180 replicate-cell records and both domains:

- The uncapped proposal exceeded (c_1=0.5) at **every** step: overshoot fraction = 1.0.
- The minimum observed raw proposal was still above the cap (cell/domain averages of per-replicate minima range from approximately 0.527 to 0.631).
- The largest raw proposal was 1.126407 in every cell/domain summary, i.e. 2.252815 times the cap.
- Consequently, the applied sequence remains exactly (lambda_t=0.5), so the realized normalized weights are uniform in this pilot.

Cell-level mean raw-proposal-to-cap ratios are:

| Cell | Source mean raw/cap | Target mean raw/cap | Source residual component | Target residual component |
|---|---:|---:|---:|---:|
| moderate, ell=1 | 1.1873 | 1.1944 | 0.085524 | 0.084320 |
| moderate, ell=2 | 1.5079 | 1.5226 | 0.052612 | 0.051701 |
| severe, ell=1 | 1.1873 | 1.1774 | 0.085414 | 0.087098 |
| severe, ell=2 | 1.5008 | 1.4505 | 0.053003 | 0.056802 |
| severe, small source, ell=1 | 1.1868 | 1.1750 | 0.085442 | 0.087259 |
| severe, small source, ell=2 | 1.5005 | 1.4499 | 0.052999 | 0.056963 |

The common maximum proposal is not an artifact of later observations: at (t=0), the implementation has (\widehat v_0=c_2B^2=0.25), and therefore

\[
\lambda^{\mathrm{raw}}_0
=\sqrt{\frac{2(4B)^2\log(2/\alpha)}{n c_2B^2}}
=1.126407\ldots
\]

for the frozen (n=512,\alpha=0.0125,B=1,c_2=0.25). Subsequent proposals use the accumulated prior residuals through (t-1). Their remaining above-cap values show that the initial overshoot is not removed by the observed residual accumulation in these pilot sequences.

The (ell=2) cells have higher mean raw/cap ratios but materially smaller residual-radius components than the (ell=1) cells. This is internally consistent with the raw proposal formula: lower accumulated residuals reduce the estimated variance denominator and raise the next proposal. It is not evidence that larger raw proposals improve coverage or that the cap should be raised. Since all applied weights are capped, the proposal variation does not create adaptive weights in this pilot.

### Research consequence

The present cap (c_1=0.5) is active for every observation in this pilot, and the uncapped proposal never falls below it. Therefore, a new predictable schedule could only change realized weights by changing the cap or the underlying variance/residual process; simply observing `raw_lambda` does not provide a valid reason to do so. The next theoretical task is to determine whether a less conservative predictable cap can be justified under the exact theorem assumptions, including the required range constraint and all probability-budget conditions. Any such schedule must be analyzed as a distinct candidate and preregistered separately before comparative coverage claims.

No algorithm, tuning parameter, sample size, kernel, seed mapping, confidence-radius formula, or formal protocol was changed. The new pilot remains exploratory only; 30 replicates per cell are not coverage certification. Candidate remains NOT ADOPTED, McDiarmid remains fallback, and the formal 30,000-replicate study remains unrun and unauthorized.


## 40. Theorem-admissible cap sensitivity: analytic floor only, no candidate change

The theorem and Section 4.1 schedule distinguish the admissible range from the currently frozen tuning choice. The empirical-Bernstein result permits predictable \(\lambda_t\in(0,0.8]\); the fixed-horizon schedule likewise permits \(c_1\in(0,0.8]\). The paper's suggested values include \(1/2\) and \(3/4\). Thus \(c_1=0.75\) is inside the stated theorem/schedule range. This is an admissibility statement under the theorem's assumptions, not an adoption decision and not evidence that the larger cap improves coverage or interval width.

For the one-domain radius, the universal log-term floor is

\[
R_{\min}(n,c_1)=\frac{4B D\log(2/\alpha)}{n c_1}.
\]

With the frozen reference values \(n=512\), \(\alpha=0.0125\), \(B=D=1\), and target-ATE bridge coefficient \(\beta=0.20\), the analytic sensitivity grid is:

| \(c_1\) | One-domain radius floor | Two-domain MMD radius-floor contribution | \(\beta\)-scaled one-sided ATE expansion floor | Corresponding interval-width contribution |
|---:|---:|---:|---:|---:|
| 0.50 | 0.07929959 | 0.15859918 | 0.03171984 | 0.06343967 |
| 0.75 | 0.05286639 | 0.10573279 | 0.02114656 | 0.04229312 |
| 0.80 | 0.04956224 | 0.09912449 | 0.01982490 | 0.03964980 |

The ratios are exact consequences of the \(1/c_1\) term: moving from 0.50 to 0.75 multiplies this floor by \(2/3\), and moving from 0.50 to 0.80 multiplies it by \(0.625\). These figures are only lower bounds on the candidate's analytic radius contribution. They are not lower bounds on estimation error and do not establish coverage.

### Reproducible implementation and validation

The deterministic calculation is now implemented in:

- `experiments/causal_transportability/analyze_hilbert_radius_floor.py`
- `tests/test_hilbert_radius_floor_sensitivity.py`

Run from the repository root:

```bash
python experiments/causal_transportability/analyze_hilbert_radius_floor.py
python -m unittest tests.test_hilbert_radius_floor_sensitivity
```

The script validates \(0<c_1\le0.8\), the probability and sample-size inputs, and reports one-domain, two-domain, beta-scaled expansion, and interval-width contributions. Its tests check the frozen baseline, reciprocal cap scaling, bridge arithmetic, and invalid inputs. It performs algebra only; it does not launch simulations or access pilot artifacts.

### Interpretation and frozen-decision boundary

The actual radius also contains the residual component and depends on the full predictable \(\lambda_t\) path. Raising \(c_1\) changes the applied weights, weighted centers, residual sequence, and therefore later raw proposals. Consequently, the \(c_1=0.5\) pilot's recorded raw proposals cannot be treated as the counterfactual \(c_1=0.75\) trajectory. The table quantifies only the explicit log-term floor, not the net radius or coverage effect of a changed schedule.

No frozen configuration was changed: \(c_1=0.5\) remains the current candidate setting; candidate remains NOT ADOPTED; McDiarmid remains fallback. No new pilot or formal coverage run was launched. The formal 30,000-replicate study remains unrun and unauthorized. A comparative \(c_1=0.75\) experiment would require a separately specified and preregistered candidate, with its own theorem-to-code audit and independent validation. No merge, release, or deployment was performed.


## 41. Conditional finite-parent martingale route: a valid correction requires a new residual process

Section 34 showed that the raw without-replacement observations \(X_t\) do not have a constant conditional mean after conditioning on a fixed finite parent population. There is, however, a direct martingale-difference construction that permits a theorem-level route without pretending the raw sequence is iid.

Let the fixed parent feature vectors be \(z_1,\ldots,z_N\in\mathcal H\), with \(\|z_i\|\le B\) and finite-parent mean \(\mu_N=N^{-1}\sum_{i=1}^N z_i\). Draw a uniformly random ordered sample without replacement. Immediately before draw \(t\), let \(m_{t-1}\) be the mean of the remaining parent vectors, and define

\[
Y_t=X_t-m_{t-1},\qquad d_t=m_{t-1}-\mu_N.
\]

Conditionally on the fixed parent population and the previous draws,

\[
\mathbb E[Y_t\mid\mathcal F_{t-1},z_{1:N}]=0,
\qquad \|Y_t\|\le 2B.
\]

Thus \(Y_t\), not \(X_t\), is a bounded Hilbert-space martingale-difference sequence. The empirical-Bernstein theorem can be applied to \(Y_t\) with feature bound \(B'=2B\), smoothness \(D\), and predictable weights computed from the *martingale residuals*

\[
q_t=\left\|Y_t-\bar Y_{t-1}\right\|^2,
\qquad
\bar Y_{t-1}=\frac{\sum_{i<t}\lambda_iY_i}{\sum_{i<t}\lambda_i}.
\]

In particular, the matching fixed-horizon variance proxy must be

\[
\widehat v_{t-1}
=\frac{c_2(2B)^2+\sum_{i<t}q_i}{t},
\qquad
\lambda_t=\min\left\{
\sqrt{\frac{2(8B)^2\log(2/\alpha)}
{n\widehat v_{t-1}}},c_1
\right\}.
\]

The resulting martingale confidence radius is

\[
R_Y
=
D\,\frac{
\frac{1}{8B}\sum_{t=1}^n\psi_E(\lambda_t)q_t
+8B\log(2/\alpha)}
{\sum_{t=1}^n\lambda_t}.
\]

The target finite-parent mean is connected by the exact decomposition

\[
\bar X_\lambda-\mu_N
=
\frac{\sum_t\lambda_tY_t}{\sum_t\lambda_t}
+
\frac{\sum_t\lambda_td_t}{\sum_t\lambda_t}.
\]

As established in §34, \(\|d_t\|\le 2B(t-1)/N\). Therefore, conditionally on the fixed parent population, a valid confidence radius for the weighted sample mean around \(\mu_N\) is

\[
R_{\mathrm{finite}}
=
R_Y+
\frac{2B}{N}
\frac{\sum_{t=1}^n\lambda_t(t-1)}
{\sum_{t=1}^n\lambda_t}.
\]

This is a genuine theorem-to-design derivation: the empirical-Bernstein term is applied to a zero-conditional-mean sequence with the correct \(2B\) bound and its own residual process; the second term is a deterministic predictable-drift envelope. It is not the invalid shortcut of replacing \(B\) by \(2B\) while retaining the old residuals.

### Gram implementation and deterministic audit prototype

For a fixed parent Gram matrix \(K\), define coefficient rows \(a_t=e_{i_t}-r_{t-1}\), where \(r_{t-1}\) is uniform over the remaining indices, and \(d_t^{(c)}=r_{t-1}-\mathbf 1/N\). Then

\[
K_Y=A K A^\top,
\qquad
K_d=D_c K D_c^\top.
\]

The first matrix is the Gram matrix of the martingale differences and is the correct input to the existing Hilbert empirical-Bernstein core with \(B'=2B\). The second gives exact drift diagnostics; its diagonal can be checked against \((2B(t-1)/N)^2\). The weighted drift norm can also be computed exactly from \((w^\top D_c)K(w^\top D_c)^\top\). Since the full finite-parent Gram matrix is available, this realized norm is known exactly after the sample order and weights are observed. The implementation therefore adds the exact realized weighted drift norm to the martingale radius; it also returns the deterministic envelope above as a separate audit upper bound. This is a pathwise decomposition and requires no additional confidence event.

A research-only prototype is now added:

- `experiments/causal_transportability/finite_population_martingale_audit.py`
- `tests/test_finite_population_martingale_audit.py`

The tests enumerate all 24 permutations of a four-vector unit-norm parent population, check the centered increment bound, check every prefix's drift envelope, and verify that the weighted drift diagnostic is bounded by the deterministic correction. Additional tests reject duplicate/out-of-range indices and a false feature-norm bound.



### Exact realized drift correction versus worst-case envelope

The full-parent Gram matrix makes the realized weighted drift norm observable, not latent. Therefore the code uses \(\|\sum_t w_t d_t\|\), computed exactly from the parent Gram and the realized predictable weights, as the additive drift correction. The deterministic envelope \(\sum_t w_t 2B(t-1)/N\) remains available and is checked to dominate the exact norm, but is no longer charged in the primary radius. The confidence event is still solely the Hilbert empirical-Bernstein event for the martingale component; adding the exact pathwise drift norm is valid by the triangle inequality and spends no additional alpha budget. This tighter correction is available only when the full finite parent data/Gram is actually observed.

### Scope boundary

This prototype bounds the weighted sample mean around the **finite parent mean**. It does not by itself bound the finite parent mean around an underlying population expectation; that is a separate outer-sampling uncertainty problem. For an MMD comparison, the construction must be applied independently to source and target parent populations, with the two martingale confidence budgets split by a union bound, and both finite-parent drift corrections added to the center-distance bound.

The prototype is deliberately not wired into CT-EXP-018, does not alter the existing iid-parent candidate, and does not change any preregistration. Its parent Gram matrix must be a genuine Gram matrix and its selected indices must be a uniformly random order independent of the fixed parent values. This is a new conditional finite-population research route, not a coverage claim and not an adopted replacement.


## 42. Two-domain finite-parent MMD composition: conditional bound, not population transport bound

Section 41 supplies a conditional confidence radius for each weighted without-replacement subsample around its own fixed finite-parent mean. The source and target constructions can be combined without assuming independence between the two confidence events.

Let the fixed source and target parent populations have RKHS means \(\mu_{S,N_S}\) and \(\mu_{T,N_T}\). Let their weighted sampled centers be \(\widehat\mu_S\) and \(\widehat\mu_T\), with the Section 41 radii \(R_S\) and \(R_T\). Conditional on both fixed parent populations, allocate

\[
\alpha_S=\alpha_T=\alpha_{\mathrm{MMD}}/2.
\]

The two one-domain martingale confidence statements and the union bound give

\[
\Pr\left(
\|\widehat\mu_S-\mu_{S,N_S}\|\le R_S
\;\text{and}\;
\|\widehat\mu_T-\mu_{T,N_T}\|\le R_T
\mid \mathcal P_S,\mathcal P_T
\right)
\ge 1-\alpha_{\mathrm{MMD}}.
\]

On that simultaneous event, the triangle inequality yields the finite-parent MMD bound

\[
\boxed{
\operatorname{MMD}(\mathcal P_S,\mathcal P_T)
=\|\mu_{S,N_S}-\mu_{T,N_T}\|
\le
\|\widehat\mu_S-\widehat\mu_T\|+R_S+R_T.
}
\]

The center distance is computed from the selected source Gram block, selected target Gram block, and their cross-Gram block:

\[
\|\widehat\mu_S-\widehat\mu_T\|^2
=w_S^\top K_{SS}w_S+w_T^\top K_{TT}w_T
-2w_S^\top K_{ST}w_T.
\]

The new finite_population_martingale_mmd research helper implements precisely this composition. It computes the source and target martingale confidence balls with half of the MMD error budget each, extracts the selected Gram sub-blocks, computes the weighted center distance, and adds both finite-parent radii. Its output explicitly records conditional_scope=FIXED_FINITE_PARENT_POPULATIONS and outer_parent_sampling_uncertainty_included=false.

### Kernel and sampling contracts

The three parent Gram blocks must be restrictions of one common Hilbert feature map: the source block, target block, and source-target cross block must form a genuine joint Gram matrix. The helper checks dimensions and finiteness of the cross block and delegates within-domain symmetry, diagonal, and norm-bound checks to the one-domain routine. It does not perform an expensive positive-semidefinite certification of the full joint block; authenticity of the common-kernel blocks remains a caller precondition.

Within each domain, selected indices must be distinct and appear in a uniformly random order independent of the fixed parent feature values. The code can check distinctness and range, but cannot infer whether the caller's ordering mechanism was randomized correctly. A deterministic or feature-dependent ordering does not inherit the stated conditional coverage guarantee.

### What this result does not establish

This is a confidence bound for the MMD between the two finite parent populations, conditional on those parent populations. It does not bound either finite-parent mean around an underlying source or target population expectation. If the parent populations are themselves sampled from larger populations, outer sampling uncertainty must be bounded separately and its probability budget added explicitly before claiming a population-level MMD bound.

Accordingly, this result is not yet a population transportability guarantee and cannot yet be inserted into the target-ATE bridge as if it bounded the population MMD. The causal bridge's assumptions (including conditional-effect invariance or a separately justified finite drift bound) remain independent requirements. No CT-EXP-018 preregistration, candidate setting, or production fallback is changed.

### Implementation and test status

The research prototype now includes:
- explicit rejection of negative parent-Gram diagonal entries;
- parent-matrix shape validation before cross-block indexing;
- finite_population_martingale_mmd with an equal two-domain alpha split;
- tests of the exact finite-parent MMD inequality over all 24 source orders crossed with all 24 target orders for a constructed pair of four-vector populations;
- rejection tests for negative Gram diagonals, malformed cross-block dimensions, and non-finite alpha.

The code and tests have been written to the research branch. They have not yet been executed by a repository test runner or GitHub Actions at this exact HEAD. The combinatorial test cases are test definitions, not reported runtime results. Until exact-head tests pass, this extension remains an unverified research prototype. Formal 30,000-replicate coverage remains unrun and unauthorized; candidate remains NOT ADOPTED and McDiarmid remains fallback.


## 43. Outer iid-parent uncertainty: a conservative population-MMD extension

Section 42 deliberately stopped at the two fixed finite-parent means. If each parent population is itself an iid sample from a larger domain population, a separate outer concentration term can be added. This closes the mathematical gap for a population-level MMD bound under the additional iid-parent assumption; it does not apply to arbitrary dependent, stratified, time-series, or adaptively selected parent datasets.

For one domain, let \(Z_1,\ldots,Z_N\) be iid Hilbert feature vectors with \(\|Z_i\|\le B\), population mean \(\mu=\mathbb E Z_i\), and parent mean \(\mu_N=N^{-1}\sum_i Z_i\). Independence within this domain gives

\[
\mathbb E\|\mu_N-\mu\|^2
=\frac{1}{N}\left(\mathbb E\|Z_1\|^2-\|\mu\|^2\right)
\le \frac{B^2}{N},
\qquad
\mathbb E\|\mu_N-\mu\|\le\frac{B}{\sqrt N}.
\]

Changing one parent observation changes \(\|\mu_N-\mu\|\) by at most \(2B/N\). McDiarmid's bounded-differences inequality therefore gives, for any \(\delta\in(0,1)\),

\[
\Pr\left[
\|\mu_N-\mu\|>
\frac{B}{\sqrt N}
+B\sqrt{\frac{2\log(1/\delta)}{N}}
\right]
\le\delta.
\]

Define this outer radius as \(R_{\mathrm{outer}}(N,B,\delta)\). For source and target, use the Section 42 conditional finite-parent construction with inner budgets \(\alpha_{MMD}/4\) per domain, and use the outer bound with another \(\alpha_{MMD}/4\) per domain. The four failure events sum to at most \(\alpha_{MMD}\); no cross-domain independence is needed for this union bound.

The resulting population-level statement is

\[
\boxed{
\operatorname{MMD}(P_S,P_T)
\le
\|\widehat\mu_S-\widehat\mu_T\|
+R_{S,\mathrm{inner}}+R_{T,\mathrm{inner}}
+R_{S,\mathrm{outer}}+R_{T,\mathrm{outer}}
}
\]

with probability at least \(1-\alpha_{MMD}\), provided that:
1. source parent observations are iid within source and target parent observations are iid within target;
2. all parent feature vectors have norm at most \(B\) in the same RKHS;
3. each within-parent subsample is a uniform random ordered sample without replacement, independent of the parent feature values;
4. source, target, and cross-domain Gram blocks are restrictions of the same kernel feature map.

The source and target parent samples may be dependent on one another; the proof uses a union bound, not independence between domains. Dependence within either parent sample, however, invalidates the stated outer McDiarmid derivation unless a separate concentration argument is supplied.

### Prototype extension and probability ledger

The research helper finite_population_martingale_population_mmd adds the two outer radii to the Section 42 finite-parent bound. Its four equal error allocations are:
- inner source: \(\alpha_{MMD}/4\);
- inner target: \(\alpha_{MMD}/4\);
- outer source: \(\alpha_{MMD}/4\);
- outer target: \(\alpha_{MMD}/4\).

The outer radius is evaluated separately using each parent size \(N_S\) and \(N_T\). The result returns the finite-parent upper bound, each outer radius, the four alpha allocations, and the explicit iid-within-domain assumption. A corresponding arithmetic test checks the radius formula and the four-way budget sum.

### Interpretation boundary

This is a valid but potentially conservative hybrid: empirical-Bernstein martingale confidence balls handle the inner without-replacement subsampling, while an expectation bound plus McDiarmid handles outer iid-parent sampling. It is not a pure empirical-Bernstein bound for the underlying population MMD. The outer terms may dominate at modest parent sizes, so no efficiency claim follows from the derivation.

This population-MMD result still does not establish causal transportability by itself. The target-ATE bridge assumptions, including conditional-effect invariance or a separately justified finite drift allowance, must also hold and be accounted for in the total probability budget. It is not wired into CT-EXP-018, does not alter its preregistration or fallback, and has no formal coverage evidence. The new implementation and tests have been written but have not been executed at the exact current branch HEAD.


## 44. Compatibility audit against the current synthetic CT-EXP-018 data generator

The iid-parent assumption in Section 43 is not merely hypothetical for the current synthetic benchmark. The current generator in `run_mmd_exp010.py` draws each source parent as a multivariate-normal sample of size \(N_S\) and each target parent as a multivariate-normal sample of size \(N_T\). The Hilbert pilot then selects indices with `numpy.random.Generator.choice(..., replace=False)` independently of the feature values, and constructs the RBF Gram blocks from the selected rows.

The frozen scenario sizes are:
- moderate: \(N_S=N_T=2400\);
- severe: \(N_S=N_T=2400\);
- severe-small-source: \(N_S=700, N_T=2400\).

The selected sample size is 512 per domain. For the normalized RBF kernel, \(k(x,x)=1\), so the canonical feature map has \(\|\phi(x)\|_{\mathcal H}=1\) for every finite input \(x\). Thus the outer feature-norm condition holds with \(B=1\), even though the Gaussian input vectors themselves are not bounded in Euclidean norm.

This means the two-level construction is structurally compatible with the *current synthetic data-generation design*: iid parent observations within each domain, followed by uniform without-replacement subsampling. It does not imply compatibility with future observational datasets, time-series samples, clustered data, or adaptive sample selection.

### Outer-radius cost at the frozen MMD error budget

The current MMD budget is \(\alpha_{MMD}=0.025\). Section 43 assigns \(\delta=\alpha_{MMD}/4=0.00625\) to each outer domain event. With \(B=1\),

\[
R_{outer}(N,1,0.00625)
=\frac{1+\sqrt{2\log(160)}}{\sqrt N}.
\]

The resulting deterministic outer terms are:

| Scenario | Source outer radius | Target outer radius | Sum added to MMD upper |
|---|---:|---:|---:|
| moderate / severe (2400, 2400) | 0.085446 | 0.085446 | 0.170891 |
| severe-small-source (700, 2400) | 0.158214 | 0.085446 | 0.243660 |

At \(\beta=0.20\), these outer MMD terms alone add approximately 0.034178 and 0.048732 to the target-ATE one-sided expansion, respectively (before any inner martingale radius or other causal drift term). The corresponding interval-width contributions are twice those amounts: 0.068356 and 0.097464.

This is a material conservatism warning. In the small-source scenario the outer term is larger because \(N_S=700\). The hybrid construction is mathematically available under the synthetic generator, but its practical interval width may be substantially worse than the inner-only pilot signal suggests. No efficiency claim or candidate adoption follows.

### Implementation gap before an end-to-end comparison

The current pilot runner constructs `rbf_gram(x_s)`, `rbf_gram(x_t)`, and `rbf_gram(x_s,x_t)` only for the selected 512 rows. The finite-parent helper instead requires the **full parent** source and target Gram matrices and the full source-target cross-Gram block, together with the original selected parent indices. The current runner therefore does not yet supply the inputs needed by Sections 41–43.

For \(N_S=N_T=2400\), a dense full cross-Gram block has 5.76 million entries (about 46 MB in float64), before the two within-domain blocks; this is feasible in isolation but increases per-replicate memory and kernel work. A first feature-to-Gram adapter is now implemented as finite_population_martingale_population_mmd_from_features. It accepts the raw source/target parent rows, selected parent indices, RBF bandwidth, and an explicit dense-Gram storage ceiling; it builds all three full-parent RBF blocks and calls the population-MMD helper. It reports the exact persistent Gram storage requirement and fails closed before allocation when the configured ceiling is exceeded. For 2400/2400 parents, the three persistent float64 blocks require 138,240,000 bytes (about 131.84 MiB); this excludes temporary arrays inside the RBF builder, so the guard is not a peak-RSS guarantee.

The adapter validates the alpha budget, feature bound, bandwidth, selected-index type/range/distinctness, and dense-Gram storage ceiling before allocating the parent Gram blocks. Its tests compare the feature adapter with the explicit three-Gram call path and reject over-budget storage, mismatched feature dimensions, duplicate indices, and non-finite alpha. It is a dense adapter, not yet a blockwise low-memory builder.

### Exact-drift full-parent engineering smoke

The first full-parent smoke exposed why the deterministic drift envelope should not be charged when the complete parent Gram is observed: the envelope was 0.212917 per 2400-unit domain and 0.730000 for the 700-unit source, while the realized weighted drift norms were only 0.0046–0.0055 and 0.0223, respectively. The implementation was changed to add the exact realized Gram norm to the martingale radius, retaining the deterministic envelope as an independently checked upper bound.

The exact-drift version passed GitHub Actions Run #50635145703 at code/test commit d47703b1adcf2529014adcfd5f909e22275ff559:
- 63 tests passed;
- full-parent RBF adapter smoke completed for 2400/2400 and 700/2400 parent sizes;
- the existing 5-replicate-per-cell CT-EXP-018 engineering smoke produced 30 rows and passed independent artifact validation;
- formal-coverage-study remained SKIPPED.
Artifact ID: 17369817041.

The full-parent smoke artifact reported:

| Scenario | Exact source drift | Exact target drift | Finite-parent MMD upper | Population MMD upper | Analytic population MMD truth | beta-scaled one-sided expansion |
|---|---:|---:|---:|---:|---:|---:|
| moderate (2400, 2400) | 0.005475 | 0.004614 | 0.539116 | 0.710007 | 0.045215 | 0.142001 |
| severe-small-source (700, 2400) | 0.022268 | 0.005307 | 0.591272 | 0.834932 | 0.086272 | 0.166986 |

The outer radii remain 0.170891 and 0.243660, respectively. Even after exact drift correction, the population MMD upper is much wider than the analytic truth in these two single-seed engineering cases; this is a conservatism/efficiency warning, not a coverage failure or success. No adoption decision follows.

Resource measurements on the GitHub runner:
- 2400/2400 parents: 138,240,000 bytes (131.84 MiB) persistent Gram storage, 1.276 seconds for the adapter, process peak RSS 355.46 MiB;
- 700/2400 parents: 63,440,000 bytes (60.50 MiB) persistent Gram storage, 0.702 seconds; reported process peak RSS is cumulative across both cases.

This shows the dense adapter is practical at the current synthetic parent sizes on the tested CI runner; a blockwise builder is not presently required for this scale. The full-parent calculation remains a research-only engineering smoke, not a coverage experiment. The existing pilot, preregistration, and McDiarmid fallback remain unchanged.


## 45. Full-parent alternative: remove the nested without-replacement layer when full Gram blocks are available

The resource smoke in §44 established that full-parent RBF Gram blocks for the current synthetic parent sizes are practical on the tested CI runner. Once those blocks are already materialized, there is a second route that avoids the 512-row inner subsampling layer entirely: compute the ordinary unweighted empirical MMD from all parent rows, and bound only the two iid parent-mean errors.

For each domain, apply the Hilbert empirical-Bernstein theorem directly to the iid parent sequence \(Z_1,\ldots,Z_N\), obtaining its predictable weighted center \(\widetilde\mu_N\) and radius \(R_{EB,N}(\alpha/2)\) such that

\[
\Pr\left(\|\widetilde\mu_N-\mu\|\le R_{EB,N}\right)
\ge 1-\alpha/2.
\]

The ordinary parent mean \(\widehat\mu_N=N^{-1}\sum_i Z_i\) is also fully observed. Its distance from the EB-weighted center is therefore an exact Gram-computable pathwise term:

\[
\Delta_N
=\|\widehat\mu_N-\widetilde\mu_N\|
=\sqrt{(w-\mathbf 1/N)^\top K(w-\mathbf 1/N)}.
\]

By the triangle inequality,

\[
\|\widehat\mu_N-\mu\|
\le \Delta_N+R_{EB,N}.
\]

Applying this to source and target, with \(\alpha_S=\alpha_T=\alpha_{MMD}/2\), gives

\[
\boxed{
\operatorname{MMD}(P_S,P_T)
\le
\operatorname{MMD}(\widehat P_S^{\mathrm{unif}},
                    \widehat P_T^{\mathrm{unif}})
+\Delta_S+R_{EB,S}
+\Delta_T+R_{EB,T}
}
\]

with probability at least \(1-\alpha_{MMD}\). The center is the ordinary unweighted empirical MMD over all parent observations. There are only two confidence events, so the outer domain budgets are \(\alpha_{MMD}/2\), rather than the four-way \(\alpha_{MMD}/4\) allocation required by the nested subsampling route.

This alternative still requires iid parent observations within each domain, bounded RKHS feature norms, a fixed kernel, and a valid common-kernel source/target/cross-Gram construction. No cross-domain independence is needed for the union bound. It does not use or require random subsample indices. It is not a correction to the nested estimator; it is a separate full-parent estimator made possible by the observed full-parent Gram blocks.

A research helper, full_parent_hilbert_eb_population_mmd_from_grams, now implements this route. The feature adapter also returns this full-parent alternative alongside the nested finite-population result so the two can be compared on the same parent data and kernel matrices. Its exact-center-shift term is computed from the parent Gram and EB weights; it is not an estimated or bounded drift parameter.

The helper and tests passed GitHub Actions Run #50635711596 at commit 11bc4b2a42dd1c505ee873980bd41d13a6522be8:
- 65 tests passed;
- full-parent adapter smoke completed for both parent-size scenarios;
- 5 replicates/cell CT-EXP-018 engineering smoke produced 30 rows and passed independent artifact validation;
- formal-coverage-study remained SKIPPED;
- artifact ID 17369079611.

The same single-seed engineering artifact compared the full-parent and nested routes:

| Scenario | Full-parent empirical MMD | Full-parent population MMD upper | Analytic truth | beta-scaled one-sided expansion | Nested population MMD upper |
|---|---:|---:|---:|---:|---:|
| moderate (2400,2400) | 0.047205 | 0.183568 | 0.045215 | 0.036714 | 0.680314 |
| severe-small-source (700,2400) | 0.100596 | 0.312284 | 0.086272 | 0.062457 | 0.815697 |

The full-parent outer radii were 0.068394 and 0.067969 in the moderate scenario, and 0.142783 and 0.068905 in the severe-small-source scenario. The exact weighted-center shifts were all below 0.00056. Relative to the nested route, the full-parent upper was substantially tighter in these two cases, primarily because it removes the inner without-replacement martingale radius and uses only two confidence events rather than four.

This is a strong engineering-efficiency signal, not coverage evidence: it is one seed and two scenario cases, and the full-parent MMD upper remains above the analytic truth. The result supports a preregistered comparison study, not immediate adoption.

### Theorem-admissible c1 sensitivity

The engineering smoke was extended to compare \(c_1\in\{0.50,0.75,0.80\}\), all within the theorem's admissible range, on the same parent data and selected indices. GitHub Actions Run #50635923552 passed 65 tests and completed six full-parent/nested records; artifact ID 17369782968.

| Scenario | c1 | Full-parent population upper | Nested population upper |
|---|---:|---:|---:|
| moderate | 0.50 | 0.183568 | 0.680314 |
| moderate | 0.75 | 0.183623 | 0.662309 |
| moderate | 0.80 | 0.183623 | 0.683368 |
| severe-small-source | 0.50 | 0.312284 | 0.815697 |
| severe-small-source | 0.75 | 0.314848 | 0.806362 |
| severe-small-source | 0.80 | 0.315032 | 0.827776 |

For the full-parent route, \(c_1=0.50\) was marginally best in both cases; raising the cap increased the exact weighted-center shift and did not improve the outer bound. For the nested route, \(c_1=0.75\) modestly reduced the upper bound in these two cases, while \(c_1=0.80\) worsened it. These are single-seed engineering sensitivity results, not a basis for changing the frozen candidate or adopting a new cap.

The six-record run's cumulative process peak RSS was about 401.57 MiB. Each individual full-parent Gram footprint remains 131.84 MiB (2400/2400) or 60.50 MiB (700/2400); the cumulative RSS includes repeated adapter allocations across the c1 grid.

Neither route is wired into CT-EXP-018's preregistered candidate, and neither changes the McDiarmid production fallback.


## 46. Isolated c2 variance-floor sensitivity at fixed c1

The c2 parameter initializes the predictable variance proxy,
\[
\widehat v_0=c_2B^2,
\qquad
\lambda_0^{raw}
=\sqrt{\frac{32\log(2/\alpha)}{n c_2}}.
\]
Thus halving c2 multiplies the initial raw proposal by \(\sqrt 2\), before the theorem-admissible cap \(c_1\) is applied. This algebraic effect does not imply a smaller final confidence radius: later residuals, weights, weighted-center shifts, and the residual/log decomposition all respond to the changed schedule.

A dedicated smoke held \(c_1=0.50\), the parent observations, kernel bandwidth, and selected indices fixed, and compared \(c_2\in\{0.125,0.25,0.50\}\). The same comparison was run through the nested finite-parent route and the full-parent iid route. GitHub Actions Run #50636500707 passed the full-parent resource smoke, 5-replicate-per-cell engineering smoke, and independent artifact validation. The separate focused-test run #50636282294 passed 47 tests, including the new exact \(\sqrt 2\) initial-proposal ratio test. Engineering artifact ID: 17370082656. Formal coverage remained SKIPPED.

| Scenario | c2 | Full-parent MMD upper | Nested MMD upper | Source outer EB radius | Target outer EB radius |
|---|---:|---:|---:|---:|---:|
| moderate | 0.125 | 0.183584 | 0.680332 | 0.068129 | 0.067616 |
| moderate | 0.25 | 0.183568 | 0.680314 | 0.068121 | 0.067609 |
| moderate | 0.50 | 0.183307 | 0.680120 | 0.068083 | 0.067571 |
| severe-small-source | 0.125 | 0.312274 | 0.815685 | 0.142251 | 0.068545 |
| severe-small-source | 0.25 | 0.312284 | 0.815697 | 0.142227 | 0.068537 |
| severe-small-source | 0.50 | 0.312167 | 0.815626 | 0.142178 | 0.068500 |

The observed initial raw proposals are exactly consistent with the \(c_2^{-1/2}\) law:
- Full-parent, n=2400: 0.735766, 0.520265, 0.367883 for c2=0.125, 0.25, 0.50.
- Nested martingale, n=512 with theorem bound \(2B\): 1.698282, 1.200866, 0.849141.

The cap telemetry explains why the nested radius barely changes: source and target inner martingale sequences are capped at \(c_1=0.50\) for 100% of their draws at all three c2 values. The observed inner radii are therefore unchanged to the reported precision across c2. In the full-parent route, the moderate-domain cap-hit fraction is only one draw out of 2400 for c2=0.125 and 0.25, and zero for c2=0.50. In the severe-small-source case, source cap-hit fractions are 0.9100, 0.9071, and 0.9014; target fractions are one draw out of 2400 for c2=0.125 and 0.25, and zero for c2=0.50.

The full-parent radius decomposition moves only slightly. For example, the severe-small-source source-domain residual component changes from 0.084085 to 0.083966 as c2 rises from 0.125 to 0.50, while its log component rises from 0.058166 to 0.058213. The net EB radius changes from 0.142251 to 0.142178; the exact center shift changes in the opposite direction, from 0.000515 to 0.000641. The final full-parent MMD upper consequently changes by only about 0.000107 between the two endpoints.

Conclusion: c2 is not a meaningful leverage point for the nested inner bound in these scenarios because the predictable lambda sequence remains fully capped. For the full-parent outer bound, c2 changes the radius components and center shift, but the final MMD bound changes by only about 0.06–0.15% across the tested range. The smoke does not establish a universally best c2. Keep c2=0.25 as the current frozen research baseline; do not change preregistered settings based on these two single-seed engineering cases. A future useful study should focus on scenarios where the raw proposal repeatedly crosses the cap, and separately on parent sizes large enough that c2 changes a material fraction of the full-parent lambda sequence.

This remains an engineering sensitivity result, not coverage evidence or a candidate adoption decision. The full-parent and nested routes remain research-only; CT-EXP-018's preregistered candidate and McDiarmid fallback are unchanged.


## 47. Parent-size sweep for c2 cap-hit behavior, with corrected threshold arithmetic

Section 46 showed that c2 has little effect in the two fixed-parent-size smoke cases. This section varies parent size while holding the maximum generated source/target samples fixed and using nested prefixes, so each smaller parent is the prefix of the same maximum parent. The full-parent route uses the exact RBF Gram sub-blocks for each prefix, with c1=0.50 and c2 in {0.125, 0.25, 0.50}. This is a one-seed engineering sensitivity, not a coverage experiment.

**Correction to the previous section's follow-up arithmetic.** With per-domain alpha=0.0125, B=1 and c1=0.50, the initial raw proposal is
\[
\lambda_0^{raw}=\sqrt{\frac{32\log(2/0.0125)}{n c_2}},
\]
so the exact initial-cap crossing size is
\[
n_{crit}=\frac{32\log(160)}{0.25c_2}.
\]
The corrected values are 5196.98 (c2=0.125), 2598.49 (c2=0.25), and 1299.24 (c2=0.50), not the smaller values stated in Section 46. The crossing only describes the first raw proposal; it does not imply that a large fraction of the full predictable sequence is capped.

GitHub Actions Run #50637066145 passed on code commit ff0e12043b9cb16cdf19e378eb09647371704c5d:
- Python compile and focused unit tests passed;
- full-parent resource smoke passed;
- 5-replicate-per-cell engineering smoke passed;
- independent CT-EXP-018 artifact validation passed (30 raw rows, 6 cells, 5 replicates/cell; all flags and summaries recomputed);
- formal-coverage-study remained SKIPPED.
The engineering artifact is ID 17370218968. The sample-size sweep produced 12 additional records (4 parent sizes × 3 c2 values).

| Parent size per domain | c2 | Initial raw lambda | Source/target cap-hit fraction | Source EB radius | Target EB radius | Full-parent MMD upper |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 0.125 | 1.126407 | 2/1024 | 0.112904 | 0.112112 | 0.282300 |
| 1024 | 0.25 | 0.796490 | 2/1024 | 0.112874 | 0.112093 | 0.282267 |
| 1024 | 0.50 | 0.563204 | 1/1024 | 0.112815 | 0.112030 | 0.282147 |
| 1536 | 0.125 | 0.919708 | 1/1536 | 0.088057 | 0.087717 | 0.230243 |
| 1536 | 0.25 | 0.650332 | 1/1536 | 0.088042 | 0.087699 | 0.230188 |
| 1536 | 0.50 | 0.459854 | 0/1536 | 0.088006 | 0.087660 | 0.230025 |
| 2048 | 0.125 | 0.796490 | 1/2048 | 0.074435 | 0.074142 | 0.202453 |
| 2048 | 0.25 | 0.563204 | 1/2048 | 0.074427 | 0.074131 | 0.202421 |
| 2048 | 0.50 | 0.398245 | 0/2048 | 0.074391 | 0.074094 | 0.202137 |
| 2816 | 0.125 | 0.679249 | 1/2816 | 0.062026 | 0.061946 | 0.174024 |
| 2816 | 0.25 | 0.480302 | 0/2816 | 0.062016 | 0.061935 | 0.173952 |
| 2816 | 0.50 | 0.339625 | 0/2816 | 0.061986 | 0.061905 | 0.173637 |

Interpretation:
1. The raw first-step proposal crosses the c1 cap at the expected c2-dependent sample sizes, but observed cap hits are only one or two initial steps in these moderate-domain sequences. The empirical cap-hit fractions are at most 2/1024 and quickly fall to zero.
2. The full-parent EB radii are almost insensitive to c2 over this range. At n=1024, changing c2 from 0.125 to 0.50 changes the source radius by about 0.000088; at n=2816 the change is about 0.000039.
3. The final MMD upper changes by 0.000153 at n=1024 and 0.000387 at n=2816 between c2 endpoints. These small shifts do not justify changing c2 or selecting a universally best value.
4. Parent-size growth itself reduces the observed EB radii and MMD upper in this one fixed nested-prefix sample, but this is not evidence of coverage or a population-level monotonicity guarantee. It is an engineering path observation.

The previous hypothesis that c2 might materially alter many steps near the initial crossing is not supported in this moderate-domain sweep: only the earliest one or two proposals hit the cap. A more informative next study would inspect smaller source domains (where Section 46 observed high cap-hit fractions) and jointly vary source/target parent sizes, rather than spending more compute on large balanced domains. Keep c2=0.25 as the frozen research baseline; no candidate adoption or preregistration change is warranted.


## 48. Severe source-small / target-large parent-size sweep

The balanced moderate-domain sweep in Section 47 showed almost no sustained cap activity. This section tests the more relevant asymmetric setting: severe target covariance, a fixed target parent of 2816 rows, and nested source prefixes of 512, 700, 1024, and 1536 rows. The same maximum source/target draw is reused across all source prefixes. We compare c2 in {0.125, 0.25, 0.50}, with c1=0.50, bandwidth=1, and the same per-domain alpha allocation.

GitHub Actions Run #50637412691 passed on code commit e9b1452fca1b41450073e93bc9c4290089f6541f:
- runner compilation and focused tests passed;
- full-parent resource smoke passed;
- 5-replicate-per-cell engineering smoke passed;
- independent artifact validation passed (30 raw rows, 6 cells, 5 replicates/cell; summaries, coverage flags, and seed mapping recomputed);
- formal-coverage-study remained SKIPPED.
Artifact ID 17370970381; ZIP SHA256 dfeeedd4822f3f305cc53db7d62f74617027f8df3a4cd55b5bdd3ef52cb66332. The asymmetric extension contains 12 additional records.

| Source n | Target n | c2 | Source cap-hit | Target cap-hit | Source EB radius | Target EB radius | Population MMD upper |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 2816 | .125 | 100.00% | 0.0355% | .163941 | .062760 | .337400 |
| 512 | 2816 | .25 | 100.00% | 0% | .163941 | .062750 | .337362 |
| 512 | 2816 | .50 | 100.00% | 0% | .163941 | .062718 | .337198 |
| 700 | 2816 | .125 | 94.86% | 0.0355% | .142629 | .062760 | .306710 |
| 700 | 2816 | .25 | 94.71% | 0% | .142611 | .062750 | .306688 |
| 700 | 2816 | .50 | 93.43% | 0% | .142579 | .062718 | .306561 |
| 1024 | 2816 | .125 | 0.1953% | 0.0355% | .112666 | .062760 | .278281 |
| 1024 | 2816 | .25 | 0.1953% | 0% | .112649 | .062750 | .278243 |
| 1024 | 2816 | .50 | 0.0977% | 0% | .112583 | .062718 | .278025 |
| 1536 | 2816 | .125 | 0.0651% | 0.0355% | .087956 | .062760 | .250151 |
| 1536 | 2816 | .25 | 0.0651% | 0% | .087937 | .062750 | .250095 |
| 1536 | 2816 | .50 | 0% | 0% | .087897 | .062718 | .249857 |

Key observations:
1. This one realized source path exhibits a striking transition: the first 512 source rows are capped for all 512 steps; the first 700 rows remain capped for roughly 93–95% of steps; by 1024 rows, only one or two steps are capped. This is not implied by the initial raw-lambda threshold alone. The predictable variance proxy's realized residual path is decisive.
2. The target's 2816-row sequence is essentially never capped. Its initial raw lambda is 0.679249 for c2=.125, 0.480302 for c2=.25, and 0.339625 for c2=.50.
3. When the source sequence is heavily capped (n=512 or 700), changing c2 barely moves its EB radius because the lambda sequence remains pinned to c1. Even at n=1536, the source radius changes by only about 0.000059 across the c2 endpoints.
4. The final population MMD upper changes by only 0.000202 (n=512), 0.000149 (n=700), 0.000256 (n=1024), and 0.000294 (n=1536) across c2 endpoints. c2 is still a weak final-bound lever in this single-seed sweep.
5. The upper bound decreases as the source prefix grows in this fixed nested sample, but this is an observed path result, not a population-level monotonicity theorem or coverage evidence.

The abrupt cap-hit transition across source prefixes warns against interpreting cap-hit fraction as a deterministic function of n. It depends on the realized residual trajectory and prefix ordering. The next discriminating experiment should repeat this asymmetric grid over multiple independent parent seeds and record the full raw-lambda/residual trajectories or at least their quantiles and cap-run lengths. Do not select c2 from this one seed. Keep c2=0.25 frozen; the full-parent route remains research-only and no candidate adoption is warranted.


## 49. Multi-seed asymmetric cap-path diagnostics (engineering protocol; execution pending)

Section 48's single-seed cap-hit transition is not sufficient to characterize the distribution of cap behavior. The smoke runner already contains a five-seed asymmetric design: each seed independently generates a severe source/target parent pair; within each seed, source prefixes are nested at 512, 700, 1024, and 1536 while target size remains 2816; each source-size/seed pair is evaluated at c2 in {0.125, 0.25, 0.50}, with c1=0.50 and the existing per-domain alpha allocation. This yields 5 × 4 × 3 = 60 asymmetric sensitivity records when the runner completes. It is an engineering diagnostic only, not a coverage experiment.

The current runner telemetry was extended to report, separately for source and target:
- raw-lambda empirical quantiles (10th, 50th, 90th, 99th percentiles) and maximum;
- squared-residual empirical quantiles (10th, 50th, 90th, 99th percentiles) and maximum;
- cap-hit fraction, number of contiguous cap-hit runs, and longest cap-hit run;
- existing radius components, exact center shifts, final MMD upper, runtime, and peak RSS.

These additions distinguish three questions that a single cap-hit fraction conflates: whether raw proposals are generally above the cap, whether large residuals persist over the sequence, and whether capped draws occur in one long contiguous block or many short episodes. Quantiles and run lengths are descriptive summaries of the realized predictable path; they do not alter the theorem, lambda schedule, alpha ledger, c1/c2 values, or preregistration.

A deterministic unit test checks quantile-field presence, cap-hit fraction, run count, and longest-run arithmetic on a hand-constructed six-step sequence. The workflow's engineering-smoke command executes the runner; its resulting JSON should contain 60 asymmetric records if the full runner finishes. Until an Actions artifact is available and independently inspected, this section reports **implementation and test intent only**: no multi-seed numerical result, runtime claim, or cap-transition generalization is asserted.

The five generated parent seeds are sensitivity replicates, not the preregistered 30,000 coverage replicates. The formal coverage job remains gated behind explicit workflow dispatch with `run_formal=true`; no such dispatch is made here. Candidate remains NOT ADOPTED, McDiarmid remains the fallback, and no merge, release, or deployment is authorized.


## 50. Five-seed asymmetric cap-path results and interpretation

The five-seed asymmetric engineering sweep completed in two GitHub Actions runs:
- Run #50638217692, runner commit `16ff318c6f4016023ac489012dc0c7be74f21670`, artifact `17370992568`.
- Run #50638228338, test commit `7dc3e20ac5d4daadbe04abf37d86ac4e6c6f4ae5`, artifact `17371575057`.

Both engineering-smoke jobs completed successfully, including compilation, focused tests, full-parent resource smoke, five-replicate-per-cell CT-EXP-018 smoke, and independent validation of the 30-row CT-EXP-018 smoke artifact. Both formal-coverage jobs were SKIPPED. Each finite-parent artifact contains 60 asymmetric records (five independent parent seeds × four source sizes × three c2 values). The 60-row asymmetric sensitivity payload was separately parsed and checked for the complete unique seed/size/c2 grid; the workflow's `VALIDATED_COMPLETE_AND_RECOMPUTED` status applies to the separate 30-row CT-EXP-018 smoke artifact, not to the 60-row sensitivity payload.

At c1=0.50 and c2=0.25, the source cap-hit pattern was highly consistent across all five seeds:
- Source n=512: 100% cap-hit for all five seeds; one contiguous run of length 512.
- Source n=700: 88.57%–99.43% cap-hit (mean 93.60%); longest contiguous runs ranged from 618 to 687 draws. Each seed had 2 or 3 cap-hit runs.
- Source n=1024: exactly 2 cap-hit draws per seed (0.1953%); longest run 2.
- Source n=1536: exactly 1 cap-hit draw per seed (0.0651%); longest run 1.

Across the c2 grid, mean source cap-hit fractions were:
| Source n | c2=0.125 | c2=0.25 | c2=0.50 |
|---:|---:|---:|---:|
| 512 | 100.000% | 100.000% | 100.000% |
| 700 | 93.800% | 93.600% | 92.686% |
| 1024 | 0.195% | 0.195% | 0.098% |
| 1536 | 0.065% | 0.065% | 0.000% |

Target n=2816 had at most one cap-hit draw in any record (maximum fraction 1/2816); in most records it had none. This confirms that the behavior is domain-size asymmetric in this synthetic setup.

The source raw-lambda distribution helps explain the abrupt transition. At c2=0.25, averaging the five seeds' empirical quantiles:
| Source n | raw lambda p10 | p50 | p90 | p99 | residual-square median |
|---:|---:|---:|---:|---:|---:|
| 512 | 0.5846 | 0.5968 | 0.5994 | 0.6024 | 0.8871 |
| 700 | 0.5036 | 0.5115 | 0.5129 | 0.5133 | 0.8874 |
| 1024 | 0.4188 | 0.4237 | 0.4243 | 0.4247 | 0.8860 |
| 1536 | 0.3434 | 0.3462 | 0.3468 | 0.3470 | 0.8839 |

The residual-square median remains close to 0.88 across these sizes, while the raw-lambda distribution moves from mostly above the 0.50 cap at n=512/700 to below it at n=1024/1536. Thus the transition is consistent with the adaptive proposal scale crossing the cap, rather than a large change in the residual distribution. It is not accurate to attribute the transition to residual variance collapsing.

Changing c2 has only a modest effect on the five-seed mean source radius and final population MMD upper. For example, at n=700, mean source EB radius changes from 0.143166 (c2=0.125) to 0.143116 (c2=0.50); mean population MMD upper changes from 0.300830 to 0.300691. The main effect remains source parent size, not c2.

### Reproducibility caveat and evidence boundary

The two CI artifacts agree on the 60-row grid and the cap-path summaries to the displayed precision, but some empirical-MMD and final-upper values differ slightly between the two runs despite matching recorded parent-seed labels. Do not pool those final-upper values or claim bitwise-identical reproduction until the source of this discrepancy is isolated. The cap-hit fractions, longest-run pattern, and raw-lambda/residual quantile summaries used above agree between the artifacts. The artifacts' standard independent validator recomputes the separate 30-row paired CT-EXP-018 smoke summary; it does not certify the 60-row asymmetric sensitivity table.

This is strong repeated engineering evidence for a sharp cap-path transition in the current synthetic DGP, but five seeds are still a small descriptive sensitivity study, not a population-level theorem or coverage guarantee. The result does not justify changing c1/c2 or adopting the candidate. Candidate remains NOT ADOPTED; McDiarmid remains fallback. The formal 30,000-replicate study remains unrun and unauthorized; no merge, release, or deployment is performed.


## 51. Repeated-artifact discrepancy: current diagnosis and fingerprint remediation

A direct field-by-field comparison of artifacts `17370992568` and `17371575057` shows that the previously reported empirical-MMD discrepancy is not a small floating-point summation difference. For the first sensitivity record, empirical MMD changes from 0.1091540850 to 0.1103495068, while source/target EB radii, raw-lambda paths, and almost all residual-path summaries agree to numerical precision. The discrepancy repeats identically across all three c2 values for a given parent seed/source prefix, as expected because empirical MMD is independent of c2. Other source-size/seed records show similarly structured changes.

This pattern localizes the discrepancy to the generated parent arrays or their Gram blocks, rather than the c2-dependent EB recursion. The recorded `parent_seed` alone is not sufficient provenance: the artifact did not include hashes of the actual source/target feature arrays or source/target/cross Gram matrices. It is therefore not yet possible to identify whether the changed input arose in data generation, covariance construction, feature ordering, or Gram construction. Do not attribute this to BLAS nondeterminism without evidence; an empirical-MMD shift around 1e-3 is too large to casually dismiss as ordinary floating-point reduction noise.

The runner now adds canonical SHA-256 fingerprints for:
- source and target parent feature arrays;
- source and target within-domain Gram matrices;
- source-target cross-Gram matrix.

The hash input is a contiguous little-endian float64 representation prefixed by the array shape, so dtype/layout differences that preserve numerical values do not create false mismatches, while shape or value changes do. A unit test verifies dtype invariance and sensitivity to value/shape changes. These fingerprints will allow the next repeated Actions run to identify exactly which generated object diverges. They do not retroactively resolve the two existing artifacts.

The five-seed cap-path result remains descriptive engineering evidence. The two artifacts' lambda and residual diagnostics agree closely enough to support the limited cap-path observation, but their MMD centers differ and must not be pooled. Formal coverage remains unrun; candidate remains NOT ADOPTED and McDiarmid remains fallback. No preregistration, alpha allocation, c1/c2 baseline, merge, release, or deployment is changed.


## 52. Numerical runtime and covariance-factor provenance

The first fingerprint-enabled Actions run completed successfully (Run #50638964796; engineering-smoke SUCCESS; formal-coverage-study SKIPPED). Its artifact is `17370912622`, ZIP digest `sha256:4ae90d85fdfce67358fbf8d964ed545ed9b0c66447c240bdf94912b69e08d22d`. The finite-parent JSON contains all 60 asymmetric records and all five feature/Gram fingerprints per record. The separate 30-row CT-EXP-018 engineering smoke artifact passed its independent validator; that validator does not independently validate the 60-row asymmetric sensitivity payload.

A further source audit found a concrete numerical risk in the data generator: `draw_replicate` calls `Generator.multivariate_normal` without specifying `method`, so NumPy's default SVD factorization is used. The source covariance has eigenvalues `[0.65, 0.65, 0.65, 2.05]`; its three-dimensional repeated eigenspace admits non-unique singular/eigenvector bases. Different LAPACK implementations or numerical environments may therefore produce different coordinate realizations from the same standard-normal stream, while preserving the same covariance distribution. Since source-target cross-Gram distances depend on their relative realized coordinates, this is a plausible explanation for the old artifact discrepancy. It is not yet proven: old artifacts lack feature hashes and environment metadata, and the two old runs' numerical-library builds were not captured.

The workflow also installs unpinned `numpy` and `scipy` with `--upgrade`. The runner now records Python, NumPy, SciPy, platform, RNG bit-generator, the explicitly documented default multivariate-normal method, NumPy build configuration, and for each covariance: matrix hash, Cholesky-factor hash, and eigenvalues. The existing per-record feature/Gram hashes remain in place. A unit test checks the metadata schema and provenance fields.

Do not silently change the formal data generator to Cholesky sampling: that would change the experiment's sample realization mechanism and needs a separate preregistration impact review. The next controlled comparison should run the same code and seed twice, compare all five hashes and environment metadata, then—only as a diagnostic—not as a replacement for the frozen generator, compare explicit SVD and Cholesky sampling. Dependency pinning should follow after the actual passing environment is identified, not by guessing version numbers.

The successful fingerprint-enabled run verifies code compilation, focused tests, full-parent resource smoke, five-replicate-per-cell engineering smoke, and independent validation of the 30-row CT-EXP-018 artifact. It is not coverage evidence. Candidate remains NOT ADOPTED; McDiarmid remains fallback; formal 30,000-replicate coverage remains unrun and unauthorized.


## 53. Controlled repeat exposes CPU-dispatch-linked SVD realization drift

The second controlled Actions run completed successfully, but the paired artifact comparison rejects bitwise reproducibility under the current workflow. Run #50639360071 (runner commit `f07ccf3509c1c805fdba49c30984c78141724ac3`, artifact `17371930206`) and Run #50639371938 (test commit `4fe7fe7c03e3611eb9f3366fc6ef8b1cf74670e8`, artifact `17371387987`) both completed the engineering-smoke job successfully; the formal-coverage job was SKIPPED in both.

The test commit is exactly one commit ahead of the runner commit and changes only `tests/test_finite_population_martingale_audit.py` (21 additions, no production runner change). Thus the production runner source is unchanged between these two executions.

Both artifacts contain the same 60-row asymmetric grid and matching record keys (parent seed, source size, target size, c2). However:
- source feature, target feature, source Gram, target Gram, and cross-Gram fingerprints each match in 0/60 records;
- empirical MMD and final population MMD upper match in 0/60 records;
- source and target outer EB radii match in 60/60 records at serialized precision, while some raw-lambda/residual telemetry differs by last-bit rounding;
- Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, platform string, PCG64, and the default SVD sampling-method label match;
- all three covariance-matrix hashes and all three Cholesky-factor hashes match exactly;
- reported eigenvalues differ at last-bit scale;
- NumPy build configuration differs in CPU SIMD dispatch: one run reports `found: X86_V3`, while the other reports `found: X86_V3, X86_V4`.

The first-record empirical MMD again changes from 0.10915408502128256 to 0.1103495067964126, reproducing the magnitude and direction of the earlier discrepancy. This comparison therefore provides direct evidence that equal seeds, equal covariance and Cholesky hashes, and equal package versions do not guarantee identical generated feature arrays in the present SVD path. The CPU-dispatch difference is a concrete leading hypothesis, not a proven causal attribution: the artifacts do not contain the standard-normal draw arrays, actual SVD factors, or a controlled same-host/cross-host factorization experiment. The source covariance's repeated eigenspace remains a plausible sensitivity amplifier, but target feature arrays also differ, so the explanation must cover the full source-and-target generation path rather than source degeneracy alone.

### Additional runtime provenance

The runner now records `numpy.show_runtime()` output as `numpy_runtime_config`, in addition to `numpy.show_config()`. This captures runtime library/CPU-dispatch details in a directly comparable field. A focused test requires both build-time and runtime configuration fields to be present. This is metadata-only: it does not change RNG use, covariance matrices, sampling method, generated data, confidence calculations, or candidate status.

Runner commit: `e1d09a6cbec9125230c59d5cd2bb641a00d08acf`.
Test commit: `3cb9b4ddfc86240b72063189b5af1f34638dd504`.
Runner blob: `23e34b7bdcc92c0584afb7cdc8c2c7a24856cd77`.
Test blob: `125f336a5f6457cb815719b858e182ff09bb1023`.

### Next isolated experiment

Do not change the frozen CT-EXP-018 sampler. In a separate non-formal diagnostic, hold the standard-normal variates and covariance matrices fixed, then compare:
1. the default NumPy SVD factorization path;
2. explicit Cholesky factorization;
3. if the runner permits it, the same SVD path under a controlled CPU-dispatch setting.

Record factor hashes, generated feature hashes, empirical MMD, and runtime CPU features. The diagnostic should determine whether factorization/dispatch explains the divergence before any dependency pinning or preregistration-impact proposal. A Cholesky result is diagnostic only and must not silently replace the preregistered SVD generator.

Candidate remains NOT ADOPTED; McDiarmid remains fallback. The formal 30,000-replicate coverage study remains unrun and unauthorized. No merge, release, or deployment is performed.


### Correction: NumPy runtime probe initially lacked BLAS introspection

Inspection of the first artifact produced after adding `numpy.show_runtime()` revealed an important limitation: the workflow environment did not have `threadpoolctl` installed. NumPy therefore emitted a warning and returned CPU SIMD feature detection, but did not report the loaded BLAS threadpool library/version. The earlier phrase “runtime library/CPU-dispatch details” was too broad for that artifact; only CPU feature detection was actually captured there.

The workflow now explicitly installs `threadpoolctl`, and the runner records `threadpoolctl.threadpool_info()` as `threadpool_runtime` alongside `numpy_runtime_config`. This should expose the loaded BLAS/OpenMP library identity, version, architecture and thread limits when available. The field may remain empty if no supported threadpool library is detected, so an empty list must be treated as missing runtime evidence, not as evidence of no BLAS. A focused test checks the field's type.

Workflow commit: `c9af0802610c5a458958f6b12644356b17bcce8c`.
Runner commit: `efd78527887d9171f4f34bcc91b65aae7e23ddeb`.
Test commit: `3cb9b4ddfc86240b72063189b5af1f34638dd504` (the subsequent test-only metadata assertion is recorded in its own commit).


## 54. Fixed-standard-normal factorization diagnostic (non-formal)

A standalone diagnostic now separates the random-number stream from the covariance factorization path without modifying the frozen `draw_replicate` implementation. For each of the source, moderate-target, and severe-target covariance matrices it:
1. generates one fixed standard-normal matrix (Z) from a recorded seed and fingerprints it;
2. computes an explicit SVD factor (U\operatorname{diag}(\sqrt{s})) and a Cholesky factor;
3. applies both factors to the same (Z), recording factor and sample fingerprints;
4. independently calls NumPy's default `Generator.multivariate_normal` with the same seed and checks whether its result matches the manual SVD construction;
5. records covariance reconstruction and SVD orthogonality residuals;
6. computes source-versus-target empirical RBF MMD under each factorization path, to expose relative-coordinate effects;
7. records NumPy build/runtime metadata and `threadpoolctl.threadpool_info()`.

The diagnostic is explicitly marked `NON_FORMAL_FIXED_DRAW_FACTOR_DIAGNOSTIC`. Cholesky is a comparison path only. The diagnostic does not alter the official generator, preregistration, confidence method, candidate status, or fallback.

New file: `experiments/causal_transportability/run_multivariate_normal_repro_diagnostic.py`.
The engineering workflow compiles and runs it with n=512, saving `multivariate_normal_repro_diagnostic.json` in the engineering artifact. A focused test checks that NumPy's default sampler agrees with the manual SVD construction for the current environment, that fingerprints are emitted, and that source SVD and Cholesky factors are distinguished.

The test and runner commits are recorded separately in the branch history; the workflow now installs `threadpoolctl` and executes this diagnostic before the existing engineering smoke. Results must be compared across fresh Actions artifacts before attributing the previous discrepancy to CPU dispatch, BLAS, or LAPACK. A one-host comparison is not sufficient to prove cross-host determinism.

Formal 30,000-replicate coverage remains unrun and unauthorized. Candidate remains NOT ADOPTED; McDiarmid remains fallback. No merge, release, or deployment is performed.


## 55. RNG-state and SVD-component provenance (non-formal)

The first fixed-draw diagnostic run (#50640591666; artifact `17372415073`) completed successfully. Its fixed-draw check reported that NumPy's default `Generator.multivariate_normal` output matched the manual SVD construction for source, moderate, and severe covariance matrices. The artifact records:
- NumPy 2.5.5 / Python 3.12.16;
- loaded OpenBLAS `0.3.34.237.2`, Haswell architecture, four threads;
- runtime SIMD detection `X86_V3` (with X86_V4 and AVX512 variants not detected in this process);
- finite-parent engineering smoke, five-replicate-per-cell smoke, and independent 30-row artifact validation all successful; formal coverage job skipped.

The fixed-draw diagnostic was then strengthened to fingerprint the PCG64 generator state before and after the standard-normal draw, and to fingerprint SVD U, singular values, and Vh separately in addition to the combined SVD factor, Z, and transformed samples. A focused unit test now checks the RNG identifier and all state/factor fingerprints. This does not alter the frozen sampler or any inferential configuration.

The initial artifact is one-host evidence only. In particular, its `numpy_default_matches_manual_svd=true` result validates the implemented NumPy-default/SVD relationship in that process; it does not explain the earlier cross-run feature/Gram hash divergence. The earlier CPU SIMD dispatch difference remains a plausible hypothesis, not a demonstrated root cause. The next controlled comparison must use the same seed, covariance, n, and code, and compare the newly separated Z/state/SVD-component/sample fingerprints across fresh Actions runs. If Z and RNG-state hashes match while U/Vh or SVD-factor hashes differ, the discrepancy is localized to factorization; if factor/sample hashes match but downstream Gram hashes differ, the investigation moves to kernel construction or numerical reduction. Do not attribute cause from the runtime metadata alone.

Current fixed-draw artifact digest: `sha256:24ae3264a23a36a3ea77790641cb7953b555843ac2803ae2908f3c881aff4d6e`. Artifact status: `ENGINEERING_SMOKE_NOT_COVERAGE_EVIDENCE`; fixed-draw diagnostic status: `NON_FORMAL_FIXED_DRAW_FACTOR_DIAGNOSTIC`.

Formal 30,000-replicate coverage remains unrun and unauthorized. Candidate remains NOT ADOPTED; McDiarmid remains fallback. No merge, release, or deployment is performed.


## 56. Cross-runtime SVD divergence isolated; same-runtime repeat confirmed

Two fresh Actions runs now execute the strengthened fixed-draw diagnostic and its same-process repeatability test:
- Run #50651717701, commit `e721f875a4a84a813cf9485cde11d7fd2ede6aef`, artifact `17377005296`, ZIP SHA256 `29dc62537bf1dd545dfdc974abf55f2250fdbc4396229232f68385c1ccad9be3`.
- Run #50652470521, commit `67380eeb8df660115d8222aa9155f1304f755027`, artifact `17376149198`, ZIP SHA256 `e8d6ea787e48d498ac38ced79edcc12183ad59155b1a99623c91d60eeb9f2de5`.

Both runs completed `engineering-smoke=SUCCESS`; compile/tests, fixed-draw diagnostic, full-parent resource smoke, five-replicate-per-cell smoke, independent 30-row validation and artifact upload all passed. `formal-coverage-study=SKIPPED`. The added test calls `diagnose(seed=20261220,n=64,bandwidth=1.0)` twice and requires exact equality of all covariance diagnostics and pairwise MMD outputs. Across the two fresh Actions runs, all hashes and MMD outputs for source/moderate/severe matched exactly: covariance, PCG64 pre/post state, Z, SVD U/s/Vh, combined SVD factor, Cholesky factor, SVD/default samples, and Cholesky samples. The runtime was Python 3.12.16 / NumPy 2.5.5 / OpenBLAS 0.3.34.237.2, architecture SkylakeX, four threads, SIMD X86_V3/X86_V4/AVX512_ICL. This is repeatability evidence for this runtime configuration, not a universal determinism guarantee.

A controlled comparison against the earlier run #50640591666 (artifact `17372415073`) is materially different:
- Covariance hashes and standard-normal Z hashes match exactly for all three distributions.
- Cholesky factor and Cholesky sample hashes match exactly for all three.
- SVD factor and SVD sample hashes differ for all three; NumPy default samples equal the manual SVD samples within each run.
- Runtime metadata changed from OpenBLAS architecture Haswell / SIMD X86_V3 only to OpenBLAS architecture SkylakeX / SIMD X86_V3, X86_V4, AVX512_ICL.

The source-vs-moderate SVD/default empirical MMD changed from 0.06388141660726669 to 0.0655595457106326 (+0.0016781291; +2.63%); source-vs-severe changed from 0.10061484005032449 to 0.10356076654921681 (+0.0029459265; +2.93%). Cholesky comparator MMDs remained exactly 0.07555941774821293 and 0.10773602720312421. Singular values and covariance reconstruction/orthogonality errors remain numerically close and within the diagnostic's expected floating-point scale, while the actual SVD factor basis and generated finite samples change.

**Conclusion (scoped):** the earlier cross-run discrepancy is localized to the NumPy/LAPACK SVD factorization/runtime path, not to the PCG64 random stream, covariance inputs, or Cholesky path. The evidence is consistent with the changed OpenBLAS architecture/CPU dispatch affecting SVD basis selection; it does not yet isolate the exact LAPACK routine, instruction path, or explain every historical 60-row feature/Gram discrepancy. The repeated source eigenvalue 0.65 makes its SVD basis non-unique; sign/basis choices can change the finite sample produced from the same Z even though the covariance is reconstructed correctly. Do not treat this as evidence that the underlying Gaussian distribution or inferential coverage changed.

The workflow is push-triggered on the dedicated EXP-010 branch and path-filtered to the CT-EXP-018 runner/test inputs; a PR is not required for this engineering smoke. Earlier draft PRs #276/#277 were closed without merge because their comparison bases produced broad diffs. The new successful run #50651717701 demonstrates that direct push CI already works; the prior statement that no CI run existed was an incomplete query/result and is corrected here.

No production sampler was changed. Do not silently switch to Cholesky, canonicalize SVD, pin a different BLAS, or alter the frozen data-generation path: any such change would require a separately preregistered method/version decision and fresh validation. Formal 30,000-replicate coverage remains unrun and unauthorized; candidate NOT ADOPTED; McDiarmid remains fallback. No merge, release, or deployment is performed.


## 57. Controlled OpenBLAS core-dispatch experiment (pending CI)

The cross-runtime comparison in Section 56 localizes the sample-path difference to SVD factorization, with OpenBLAS architecture/SIMD metadata changing between Haswell and SkylakeX runs. The next single experiment tests whether OpenBLAS core dispatch itself is sufficient to reproduce that change on the same hosted runner.

The non-formal engineering workflow now runs the same fixed seed, covariance matrices, sample size (512), NumPy/SciPy installation, and diagnostic code in separate Python processes with:
- default OpenBLAS dispatch (existing diagnostic);
- `OPENBLAS_CORETYPE=Haswell`;
- `OPENBLAS_CORETYPE=SkylakeX`.

The diagnostic JSON now retains the small 4x4 SVD U, Vh, combined SVD factor, and Cholesky factor matrices alongside their hashes. This permits basis/sign and matrix comparison rather than hash-only localization. Unit tests check the retained matrix shapes and SVD orthogonality. Separate processes are required because OpenBLAS dispatch is selected at library initialization; setting the variable after NumPy/OpenBLAS has loaded would not be a valid intervention.

Decision rule:
1. First inspect `threadpool_runtime.architecture` in each output. If the requested core type is not reflected, the intervention did not take effect and the run is inconclusive.
2. If Haswell and SkylakeX outputs reproduce the respective historical factor/sample hashes (or their numerical equivalents), while Z/covariance/Cholesky remain fixed, this supports core dispatch as a sufficient cause for the observed SVD path difference on this binary.
3. If dispatch changes but SVD outputs do not, or requested dispatch is ignored, the difference remains attributable to a broader LAPACK/runtime/host environment, not proven to be core dispatch alone.
4. No sampler selection, data generator, formal coverage, alpha allocation, or inferential conclusion changes under this diagnostic.

The workflow commit is `1926c4c79c844e6121d8f1aa6bca52cd7ca654c5`; runner commit `8bef1903d75985a5511dadec36266815d6f07755`; test commit `5dbe2d21bc7ddb30f8cddb5b79b13b38da69b210`. Run #50652809989 was observed pending at documentation time. Results must be read from its uploaded artifact before drawing any conclusion. Formal 30,000-replicate coverage remains unrun and unauthorized; candidate NOT ADOPTED; McDiarmid remains fallback.


## 58. SkylakeX forced-dispatch failure and host-ISA guard

Run #50652809989 (workflow commit `1926c4c79c844e6121d8f1aa6bca52cd7ca654c5`) completed with `engineering-smoke=FAILURE`. The default diagnostic and forced Haswell diagnostic succeeded. The forced `OPENBLAS_CORETYPE=SkylakeX` process terminated with `Illegal instruction` (exit 132); the independent artifact validator then failed because the downstream smoke summary was never produced. Formal coverage remained SKIPPED. The artifact is `17377260453`, ZIP SHA256 `76b33853c8cfb1b248e36456b8ac9e403e849de28bdcb86e0825e9508422cf45`.

The forced Haswell output reports actual OpenBLAS architecture Haswell, matching the default run on this host. It reproduces the earlier Haswell baseline: source/moderate MMD 0.06388141660726669 and source/severe MMD 0.10061484005032449; covariance, Z, SVD and Cholesky fingerprints are consistent with that baseline. This is a useful same-host control, but it does not recreate a SkylakeX comparison.

The SkylakeX crash demonstrates that the hosted runner does not safely support the forced SkylakeX instruction path. It is not evidence about the numerical behavior of a valid SkylakeX host. The workflow now checks `/proc/cpuinfo` for `avx512f`, `avx512cd`, `avx512bw`, `avx512dq`, and `avx512vl` before attempting the forced SkylakeX run. If any flag is absent, it writes an explicit `SKIPPED_UNSUPPORTED_HOST_ISA` diagnostic JSON and continues the engineering smoke. This guard prevents the known illegal-instruction failure; it is not a substitute for running on a genuinely AVX-512-capable host.

Current causal conclusion remains: cross-runtime differences are localized to the SVD factorization/runtime path; same-runtime repeats are exact; OpenBLAS core dispatch as the unique cause is not yet demonstrated. A valid SkylakeX comparison requires a host exposing the full required ISA, and its actual `threadpool_runtime.architecture` must be checked before interpreting results. No formal coverage or sampler change is authorized.


## 59. Same-host forced Haswell versus SkylakeX: dispatch is sufficient to change the SVD sample path

The guarded workflow completed successfully on Run #50653325556 (workflow commit `5a0b2986195f2279b2b1675884b75b9acdf6a463`). Unlike the preceding hosted runner that crashed under forced SkylakeX, this runner exposed all required AVX-512 flags. The guard therefore allowed the SkylakeX process to execute. The three diagnostics report:
- default dispatch: actual OpenBLAS architecture `SkylakeX`;
- forced Haswell: actual architecture `Haswell`;
- forced SkylakeX: actual architecture `SkylakeX`.

All use the same Python 3.12.16, NumPy 2.5.5, OpenBLAS 0.3.34.237.2 binary, same host, same seed, covariance inputs, PCG64 state, and standard-normal matrices. This is the intended controlled same-host intervention.

Comparing forced Haswell with forced SkylakeX:
- For source, moderate, and severe, covariance hashes, PCG64 initial/post-draw state hashes, Z hashes, Cholesky factor hashes, and Cholesky sample hashes are identical.
- The SVD factor/sample fingerprints differ in all three domains. The maximum absolute SVD-factor element difference is about 0.899228 for source, but only (7.22\times10^{-16}) for moderate and (2.22\times10^{-16}) for severe. The source covariance has a three-dimensional repeated-eigenvalue subspace at 0.65, so the large source basis change is a valid alternate orthonormal basis for the same covariance; reconstruction and orthogonality diagnostics remain at floating-point scale.
- The default dispatch is bitwise identical to forced SkylakeX for all SVD factor, sample, and singular-value hashes in all three domains. This confirms that the unforced host dispatch selected SkylakeX on this run.

Empirical RBF MMD changes under the same underlying covariance and Z:
- source–moderate: forced Haswell 0.06388141660726669; SkylakeX 0.0655595457106326 (+0.0016781291, +2.63%);
- source–severe: forced Haswell 0.10061484005032449; SkylakeX 0.10356076654921681 (+0.0029459265, +2.93%).
The Cholesky comparator MMDs remain exactly 0.07555941774821293 and 0.10773602720312421.

**Causal conclusion strengthened:** on this same host and same OpenBLAS binary, changing only the effective OpenBLAS core dispatch from Haswell to SkylakeX is sufficient to change the SVD factor/sample path and the finite-sample empirical MMD, while leaving the random stream, covariance, and Cholesky path unchanged. This establishes dispatch as a sufficient cause for the observed numerical discrepancy in this controlled environment. It does not claim that all historical cross-environment differences have no other contributors, nor that the population distribution or statistical coverage changes. The large source factor change is expected from the non-unique basis in its repeated-eigenvalue subspace.

Run #50653325556: engineering-smoke SUCCESS; compile and 70 unit tests passed; default, forced Haswell and guarded forced SkylakeX diagnostics passed; full-parent resource smoke passed; 5-replicate-per-cell engineering smoke passed; independent artifact validation returned `VALIDATED_COMPLETE_AND_RECOMPUTED` for 30 rows / 6 cells; formal-coverage-study SKIPPED. Artifact `17377082112`, ZIP SHA256 `f6e761a51c21323cdce6bf9f59363d9994fcffd0dffbe99f909169944478da77`.

No production sampler was changed. Do not silently change the frozen sampler to Cholesky or a canonicalized SVD basis: either would be a distinct data-generation method and require explicit versioning and a fresh preregistered study. Formal 30,000-replicate coverage remains unrun and unauthorized; candidate NOT ADOPTED; McDiarmid remains fallback.


## 60. Source SVD basis change is an exact permutation inside the repeated-eigenvalue subspace

Using the retained source factor matrices from the same-host Haswell and SkylakeX outputs, let (F_H) and (F_S) denote the two (4\times4) factors and define (Q=F_H^{-1}F_S), so (F_S=F_HQ). The computed matrix is, to floating-point precision,

[
Q\approx
\begin{bmatrix}
1&0&0&0\\
0&0&1&0\\
0&1&0&0\\
0&0&0&1
\end{bmatrix}.
]

Numerical checks:
- (|Q^TQ-I|_F=7.16\times10^{-16});
- (det(Q)=-1);
- mixing between the unique leading eigendirection and the three-dimensional repeated-eigenvalue subspace is at most (2.51\times10^{-16});
- the repeated (3\times3) block is an orthogonal swap of two basis vectors, with orthogonality error (5.63\times10^{-16});
- covariance reconstruction errors are (7.28\times10^{-16}) (Haswell) and (5.21\times10^{-16}) (SkylakeX).

For moderate and severe covariance matrices, the corresponding (Q) matrices are identity to numerical precision (orthogonality errors (1.13\times10^{-15}) and (6.92\times10^{-16})); their maximum factor-entry differences are only (7.22\times10^{-16}) and (2.22\times10^{-16}).

This sharpens the mechanism: for the source covariance, the two valid SVD implementations select different coordinate orderings inside the exactly repeated 0.65 eigenspace, not different covariance matrices or different principal subspaces. Applying the same fixed Z matrix to these differently oriented factors yields a different finite sample realization and therefore different empirical MMD. Since a standard-normal matrix is rotationally invariant in distribution, this does not change the Gaussian population law; it changes the coupling of a fixed random draw to a non-unique factor basis. The observed 2.63% / 2.93% MMD shift is consequently a finite-sample path effect, not evidence of changed population covariance or coverage.

This does not justify replacing the sampler. A deterministic basis convention could make this one factorization path more reproducible, but it would alter the frozen finite-sample random-number-to-observation mapping. Any such canonicalization remains a separate method/version requiring preregistration and a new coverage study.


## 61. Projector-based canonical basis for repeated-eigenvalue subspaces (non-formal diagnostic)

The exact coordinate swap in Section 60 motivates one narrowly scoped candidate: canonicalize a repeated-eigenvalue subspace from its orthogonal projector, rather than trying to sign-fix or sort the backend's individual singular vectors. For an orthonormal basis block (U_C), form (P_C=U_C U_C^T). This projector is invariant to any orthogonal change of coordinates inside the same subspace. The diagnostic then visits coordinate axes in fixed ascending order, projects each axis through (P_C), applies two-pass modified Gram-Schmidt, and uses the first significant coordinate to fix sign. Singular values are clustered only under an explicit relative tolerance; each cluster's representative is its mean singular value. The resulting factor is (F_can=V_can diag(sqrt(s_bar))).

New diagnostic-only implementation:
- `experiments/causal_transportability/canonical_svd_factor.py`
- `tests/test_canonical_svd_factor.py`
- `run_multivariate_normal_repro_diagnostic.py` now records canonical factor/basis/sample matrices, hashes, cluster spreads, reconstruction error, and canonical-path empirical MMD alongside the existing SVD/Cholesky paths.
- The engineering workflow compiles and tests this helper and triggers on changes to the helper, test, or fixed-draw diagnostic. The formal job condition and default remain unchanged; no workflow_dispatch was invoked.

Initial deterministic algebra check on the source covariance: 100 independently generated orthogonal rotations of the three-dimensional repeated-eigenvalue basis all produced the same canonical basis to a maximum elementwise difference of approximately (3.3\times10^{-16}) and reconstructed the covariance with Frobenius error approximately (4.7\times10^{-16}). This is a local numerical check of the algorithmic idea, not a cross-runner result. The focused test repeats the rotation-invariance check, checks source's (1,3) singular-value cluster structure, verifies moderate/severe covariance reconstruction, and rejects malformed projectors.

Important limitation: the projector itself is computed from floating-point SVD vectors. Different BLAS/LAPACK paths may therefore leave last-bit differences in P and in the canonical factor. This method has so far removed the large arbitrary basis permutation in the algebraic rotation test; it has **not** established bitwise-identical factors or samples across OpenBLAS dispatches. The new CI artifact must compare Haswell and SkylakeX canonical basis/factor/sample matrices numerically and by hash. If only roundoff-scale residuals remain, the result is numerical stabilization, not bitwise reproducibility. Do not quantize/round projectors to force hashes: that would add a discontinuous precision policy and can perturb covariance reconstruction. Also do not adopt this factor in the frozen sampler.

The canonicalization is a candidate diagnostic, not a selected data-generation method. It changes the finite random-number-to-observation mapping and requires independent method versioning, preregistration, and coverage evaluation before any production use. Formal 30,000-replicate coverage remains unrun and unauthorized; candidate remains NOT ADOPTED; McDiarmid remains fallback. No merge, release, or deployment is performed.


The first integrated CI run (#50696887269, workflow commit `93ffab15a917892d6d960d95e8167442646d97e7`) completed SUCCESS: 74 tests passed, including the four canonical-basis tests; default and forced-Haswell fixed-draw diagnostics completed; the runner's host lacked the required AVX-512 flags, so SkylakeX was safely marked `SKIPPED_UNSUPPORTED_HOST_ISA`; full-parent resource smoke passed; 5 replicates per cell passed; independent validation returned `VALIDATED_COMPLETE_AND_RECOMPUTED` for 30 rows / 6 cells; formal coverage remained SKIPPED. Artifact `17394727067`, ZIP digest `cd3e83b10f542c3b9c2b922d8661ad1966175250351c6a8f2e8d48848fa258ea`.

In that run, canonical-path empirical MMD was 0.07677777460686522 for source–moderate and 0.10747066771405762 for source–severe, compared with default-SVD path values 0.06388141660726669 and 0.10061484005032449. This demonstrates that canonicalization is a different finite-sample mapping; it is not evidence for improved coverage or a better estimator. Because SkylakeX was skipped on this host, this run did not yet test canonical-factor agreement across Haswell and SkylakeX.

A dedicated comparator has now been added (`compare_canonical_dispatch_diagnostics.py`) with tests. The engineering workflow will compare canonical factor matrices, exact hashes, max-absolute/Frobenius deltas, covariance and Z fingerprints, and canonical empirical MMD across default/Haswell/SkylakeX when available. It explicitly reports unsupported SkylakeX as skipped rather than treating absence as agreement. This comparator is a diagnostic only; its next CI result is pending. The explicit helper compile and comparator test are included in the workflow. No formal run was triggered.


## 62. Cross-dispatch canonicalization result and near-degenerate guard

Run #50697145590 (engineering workflow run 165) completed SUCCESS. Artifact `17395100961`, ZIP SHA256 `88bd3d4d724a710937c9f2b284c70946be71031a9484621293ee90de4a419c5e`. Both effective OpenBLAS paths were exercised on the same host and binary: default/forced SkylakeX reported `SkylakeX`; forced Haswell reported `Haswell`. Formal coverage job remained SKIPPED. Engineering smoke contained 30 rows / 6 cells and independent validation was `VALIDATED_COMPLETE_AND_RECOMPUTED`; this is not coverage evidence.

The canonical factor comparison is now informative:
- All three covariance hashes and all three fixed-standard-normal hashes match across dispatches.
- Source/moderate/severe canonical factor max-absolute deltas are respectively `2.220446049250313e-16`, `5.551115123125783e-16`, and `2.7755575615628914e-16`.
- Corresponding Frobenius deltas are `4.3203894784360144e-16`, `1.1011655157087893e-15`, and `4.921756272113062e-16`.
- Factors are **not bitwise equal** and hashes differ for all three domains between Haswell and SkylakeX.
- Yet canonical-path empirical MMD is identical at serialized precision across the two dispatches: source–moderate `0.07677777460686522`; source–severe `0.10747066771405762`.
- Default and forced SkylakeX are bitwise identical for canonical factors in all three domains.

Interpretation: projector canonicalization removes the order-one basis permutation seen in the raw source SVD and reduces cross-dispatch factor discrepancies to ordinary floating-point roundoff. For this fixed 4×4 / n=512 diagnostic, that roundoff did not change the serialized empirical MMD. It does **not** provide bitwise reproducibility, and a single MMD scalar matching does not imply sample matrices match or that all downstream computations are invariant.

A follow-up precision audit therefore adds the full canonical sample matrix to the diagnostic artifact and compares sample max-absolute/Frobenius/relative errors, not merely sample hashes or aggregate MMD. Tests also now assert that a near-degenerate but resolvably distinct diagonal spectrum is not merged under the declared (10^{-12}) relative cluster tolerance, and that exact repeated clusters reconstruct their covariance. These changes are diagnostic/test-only; no sampler adoption or formal coverage run is authorized.


## 63. Canonicalization input-contract hardening

A code audit identified that the diagnostic helper's public projector routine checked symmetry but did not explicitly check idempotence or trace/rank consistency, and the factor routine did not reject symmetric indefinite inputs. Although the current caller supplies covariance eigenspace projectors and positive-definite covariance matrices, accepting malformed inputs would make the helper's contract weaker than its mathematical description.

The helper now additionally:
- checks approximate idempotence (P^2\approx P) under the declared numerical tolerance;
- checks (operatorname{tr}(P)\approx r) against the requested rank;
- rejects symmetric matrices that are not positive definite before constructing a covariance factor.

New tests reject a symmetric non-projector, a projector/rank mismatch, and an indefinite symmetric matrix. The existing exact-degeneracy reconstruction and near-degenerate non-merging tests remain. This is diagnostic API hardening only. Run #51026124877 (run 172) is pending for the updated sample-matrix comparison, expanded tests, and engineering smoke; previous run 165 remains the only complete cross-dispatch result. No formal coverage job has been run.


## 64. Coordinate-pivot stability audit and diagnostic instrumentation

Run #51026124877 (run 172) completed SUCCESS on commit `31856cf260cc801884fa15143a472efa42787a1d`. The artifact (`17533086982`, ZIP digest `8d55376008c899d0b1b963333d649263745ac8113f3ff34633cfbf6335fda014`) contains the full canonical factor/sample comparison, the three dispatch diagnostics, and the 30-row engineering smoke. The independent validator returned `VALIDATED_COMPLETE_AND_RECOMPUTED` for 30 unique rows / 6 cells / 5 replicates per cell. The formal coverage job was SKIPPED.

### Observed pivot margins in the run-172 fixed matrices

Recomputing the existing ascending-coordinate, two-pass modified-Gram-Schmidt pivot sequence from each saved SVD basis gives the following minimum accepted residual norms (pivot tolerance (10^{-12})):

| Domain | Minimum accepted residual norm | Margin over pivot tolerance |
|---|---:|---:|
| source | 0.5 | (5.0\times10^{11}) |
| moderate | 0.09057175076349393 | (9.0572\times10^{10}) |
| severe | 0.015577347174048144 | (1.5577\times10^{10}) |

For the source repeated rank-3 cluster, the selected residual norms are approximately (0.8660254, 0.8164966, 0.7071068). The minimum across all clusters/domains is the severe domain's final rank-1 cluster at approximately (1.56\times10^{-2}), still over ten billion times the absolute pivot threshold. The same values agree across default, forced Haswell, and forced SkylakeX up to last-bit roundoff. Thus the current six-cell covariance diagnostic does not expose a near-threshold coordinate pivot.

### Code hardening

The helper now optionally returns a pivot trace without changing its default return type. For every coordinate considered before the requested rank is reached, it records:
- coordinate axis;
- projected-column norm before reorthogonalization;
- residual norm after two-pass reorthogonalization;
- residual retention ratio;
- threshold margin and selected/rejected status.

Each SVD cluster metadata record now includes its selected axes and minimum accepted pivot diagnostics. The orientation convention is also tied directly to the selected pivot coordinate, rather than scanning earlier coordinates whose components may be close to the tolerance. Default factor construction and the frozen sampler are otherwise unchanged.

New tests cover the source repeated subspace's large pivot margin, a deliberately near-threshold accepted pivot (margin 2), and a sub-threshold first coordinate that is rejected before a later stable pivot is selected. These are deterministic algebraic tests, not coverage tests.

### Interpretation and next boundary

The current observed matrices are comfortably away from the pivot threshold, so there is no evidence that the present cross-dispatch residuals are caused by weak coordinate pivots. This does not establish a universal lower bound for arbitrary projectors or high-dimensional subspaces. The diagnostic remains heuristic: a large pivot margin is evidence against threshold-triggered instability for that observed input, not a condition-number theorem. Near-degenerate singular-value cluster boundaries remain a separate source of subspace sensitivity and are not certified by this pivot audit.

Candidate remains NOT ADOPTED; the frozen sampler is unchanged; formal 30,000-replicate coverage remains unauthorized and SKIPPED; McDiarmid remains the fallback. No merge, release, or deployment is performed.


## 65. Near-degenerate singular-value cluster-boundary sensitivity

A dedicated deterministic numerical sweep was added without modifying the frozen sampler or the canonicalization adoption status. The sweep constructs positive-definite 4×4 matrices with a near-degenerate eigenvalue pair centered at 2.0. It varies the pair gap across 0.5, 0.9, 1.1, 2, and 10 times the helper's declared cluster threshold at that scale, and varies symmetric perturbation spectral norm from 0 to 1 times the nominal pair gap. This produces 20 deterministic cases.

The diagnostic records:
- observed pair gap relative to the cluster threshold and whether the helper merges the pair;
- cluster ranks and spread;
- canonical factor reconstruction residual after replacing a merged cluster by its mean singular value;
- predicted Frobenius residual from the two-value mean replacement;
- movement of the two-dimensional near-pair projector;
- movement of one individual eigenvector projector.

Four tests cover below/above-threshold decisions, the exact reconstruction cost of cluster-mean replacement, the distinction between internal eigenvector instability and stability of the containing two-dimensional subspace, and deterministic sweep output. The workflow runs this sweep only as a non-formal engineering diagnostic and stores its JSON in the artifact. Formal coverage remains gated and is not invoked.

### Mathematical interpretation to retain

There are two different gaps. The *internal gap* between the two nearly equal eigenvalues controls the stability of individual eigenvectors: when this gap is small, a perturbation can rotate the two eigenvectors substantially. The *external gap* between their two-dimensional invariant subspace and the rest of the spectrum controls stability of the pair projector. Consequently, a large movement of an individual eigenvector does not imply that the two-dimensional subspace itself moved; merging the pair can remove an arbitrary internal coordinate choice, but it does not make the pair projector immune to perturbations that close the external gap.

The cluster-mean replacement is also an approximation, not an exact factorization unless the singular values in the cluster are equal. For a two-value cluster (s_1,s_2), replacing both by their mean gives the exact Frobenius reconstruction residual
[
\sqrt{(s_1-\bar s)^2+(s_2-\bar s)^2}
=\frac{|s_1-s_2|}{\sqrt{2}}.
]
Thus a merge rule trades internal basis non-identifiability for a bounded, explicitly measurable covariance reconstruction error. A threshold crossing alone is not evidence that the underlying population model changed.

The sweep is deterministic and finite-dimensional. It is not a Davis–Kahan theorem proof, does not certify arbitrary dimensions or arbitrary spectra, and is not statistical coverage evidence. The declared (10^{-12}) relative tolerance remains a diagnostic setting, not a validated universal constant. The frozen NumPy default-SVD sampler remains unchanged; canonicalization remains NOT ADOPTED pending independent review and a separately authorized/pre-registered evaluation. Formal 30,000-replicate coverage remains SKIPPED. No merge, release, or deployment is performed.


### Run 176 test-driven correction

The first validly parsed workflow run (#51056321771, run 176) reached the test suite but correctly failed before running any diagnostics: one test used a stale field name (`perturbation_gap_fraction` instead of the emitted `perturbation_fraction_of_gap`), and the reconstruction-error assertion demanded five decimal places of relative agreement at a residual near (10^{-12}), where the observed floating-point ratio differed by (6.43\times10^{-5}). The analytic identity itself was not contradicted; the absolute residual difference was approximately (4.1\times10^{-17}). The test now uses the actual schema field and an explicit (10^{-4}) relative-ratio tolerance, still tight enough to detect a wrong formula by a wide margin. Run 176 is recorded as a test failure, not as experiment evidence. A new CI run is required before interpreting the sweep.


Run #51056528470 (run 177) reran the corrected test suite: 86 tests executed, 85 passed, and one remaining stale reference to `perturbation_gap_fraction` in the high-gap branch caused a KeyError. This was confined to the assertion's field name; the below-threshold, reconstruction-error, and internal-vs-subspace stability tests passed. The final stale reference has now been corrected to the emitted `perturbation_fraction_of_gap` key. No sweep artifact was generated in run 177 because the test gate stopped the workflow before diagnostic execution. A fresh CI run is required.


## 66. Run 178: internal eigenvector instability versus pair-subspace stability

Run #51056725234 (run 178) completed SUCCESS on commit `efa74b78571b0851ea19c9137dac0ca657daea7b`. Artifact `17546870212`, ZIP SHA256 `b725e3c0281bd2c95e3b7dea5f2f649f27623e863008230daa14ebc860c01a0c`.
- 86 tests passed in 8.869 s;
- default / forced Haswell / guarded forced SkylakeX diagnostics and canonical dispatch comparison passed;
- 20-case near-degenerate sweep passed;
- full-parent resource smoke passed;
- 5 replicates × 6 cells engineering smoke passed;
- independent validator returned `VALIDATED_COMPLETE_AND_RECOMPUTED` for 30 unique rows / 6 cells;
- formal coverage remained SKIPPED.

The 20-case sweep produced six merged and fourteen split near-pairs. The nominal gap ratio 0.5 remained merged in all four perturbation cases. At ratio 0.9, zero and 0.1-gap perturbations merged, while 0.5 and 1.0-gap perturbations crossed to split. Ratios 1.1, 2, and 10 stayed split in all four cases. This demonstrates that classification close to the threshold is perturbation-direction sensitive; a nominal ratio alone does not determine the perturbed decision.

Across the sweep:
- maximum canonical factor reconstruction residual was (1.4043356859275858\times10^{-12});
- maximum two-dimensional near-pair projector distance was (1.313338802660867\times10^{-11});
- maximum individual eigenvector projector distance was (0.7783691209081375).

The controlled example therefore separates internal and external gap effects: an individual eigenvector can rotate substantially (projector distance about 0.778) while its containing two-dimensional subspace moves only about (1.3\times10^{-11}). This is consistent with the distinction between stability of a chosen eigenvector inside a near-degenerate cluster and stability of the cluster's invariant subspace. The 20-case result is a finite-dimensional empirical diagnostic, not a universal Davis–Kahan guarantee.

The mean-replacement approximation cost is visible rather than hidden: when a pair is merged, the factor reconstruction residual follows the two-value identity (|s_1-s_2|/\sqrt{2}), up to floating-point rounding. Thus cluster merging trades internal basis ambiguity for a measurable covariance reconstruction error.

## 67. Relative cluster tolerance must be scale invariant

A follow-up code audit found that the cluster condition used
[
|s_j-s_i|>\tau\max(1,|s_i|),
]
despite the public argument being named `cluster_relative_tolerance`. This introduces an absolute (\tau) floor whenever the singular value is below 1. As a result, multiplying an otherwise identical covariance by a small positive scalar can change the cluster partition, even though all relative spectral gaps are unchanged. This violates the intended meaning of a relative tolerance.

The comparison now uses
[
|s_j-s_i|>\tau\max(|s_i|,\mathrm{tiny}_{64}),
]
which is invariant to common positive rescaling for positive-definite inputs while avoiding a zero denominator. The sensitivity artifact now includes three global scale factors ((10^{-8},1,10^8)) at a fixed relative gap of (10^{-5}), and reports both corrected partitions and the former unit-floor comparator. A regression test requires identical corrected partitions and explicitly confirms that the former rule was scale-dependent.

This is a diagnostic helper contract correction, not an adoption decision. It does not alter the frozen sampler, does not establish a universally optimal tolerance, and does not authorize formal coverage. The updated helper and scale sweep require a fresh CI run before the correction is considered validated.


### Run 179 validation of scale-invariant clustering

Run #51057274821 (run 179) completed SUCCESS on commit `42651df26a81b98a1dd24a1b656d870d963aed4d`. Artifact `17544749700`, ZIP SHA256 `dfd8cc29fdf0eb053ac5cee99b7ef4a17d4afe549fc84b07c8ad4e19146bd519`.
- 86 tests passed in 6.293 s;
- fixed-draw diagnostics and canonical dispatch comparison passed;
- near-degenerate boundary and scale-invariance sweep passed;
- full-parent resource smoke and 5×6 engineering smoke passed;
- independent validator returned `VALIDATED_COMPLETE_AND_RECOMPUTED` for 30 unique rows / 6 cells;
- formal coverage remained SKIPPED.

At fixed near-pair relative gap (10^{-5}), the corrected cluster ranks were `[1,1,1,1]` at all three global scale factors (10^{-8},1,10^8). The previous unit-floor rule gave `[1,2,1]` at scale (10^{-8}), but `[1,1,1,1]` at scales 1 and (10^8). This directly reproduces the scale-dependence bug and verifies the corrected helper's scale-invariant partition on this controlled family. The sweep remains finite-dimensional and diagnostic; it does not certify every possible scale, dimension, or near-zero singular spectrum.

The run-178 cluster-boundary results are unchanged by this relative-threshold correction at the tested scale around eigenvalue 2.0: 20 records, six merged cases, maximum factor reconstruction residual (1.4043356859275858\times10^{-12}), maximum pair-projector movement (1.313338802660867\times10^{-11}), and maximum individual-eigenvector projector movement (0.7783691209081375). No sampler change or candidate adoption follows from these engineering results.


## 68. Near-zero singular values and high-condition-number boundary extension

The next diagnostic layer extends the same near-degenerate cluster study to nominal condition numbers (10^4,10^8,10^{12},10^{14},10^{16}), global scales (10^{-8},1,10^8), and both diagonal and orthogonally rotated positive-definite geometries. Each spectrum contains a close pair at the small end with a relative gap set to 0.9 times the declared cluster tolerance. The artifact records computed minimum eigenvalue, condition estimate, SPD acceptance/rejection, cluster ranks, whether the near-zero pair merged, and relative reconstruction residual.

The diagonal cases provide a controlled arithmetic baseline: their eigenvalues are represented directly and should preserve the near-zero pair's relative cluster decision across common positive scales. The rotated cases probe the numerical difficulty of representing a highly ill-conditioned SPD matrix after dense orthogonal mixing. A rejection by the SPD check is recorded as a boundary of representable input, not silently treated as a successful factorization. This sweep does not force acceptance of numerically indefinite matrices.

A dedicated regression test checks that a near-zero pair at nominal condition (10^{16}) remains in the same cluster at scales (10^{-8},1,10^8). The workflow adds these cases to the existing non-formal artifact; it does not alter the frozen sampler or formal-coverage gate. Run status and numerical results are pending a fresh GitHub Actions execution.


## 69. Run 180: rotated near-zero spectra expose a resolvability failure

Run #51058090780 (run 180) completed SUCCESS on commit `5d9c8bb92c647401734d9b713facda61e0c8b172`. Artifact `17547830477`, ZIP SHA256 `81452b5520573598218883bb30de2e330a68b055f47afb5fee682d9ed3e9699b`.
- 87 tests passed in 6.443 s;
- fixed-draw diagnostics, dispatch comparison, near-degenerate sweep, full-parent resource smoke, and five-replicate-per-cell engineering smoke passed;
- independent validator returned `VALIDATED_COMPLETE_AND_RECOMPUTED` for 30 unique rows / 6 cells;
- formal coverage remained SKIPPED.

The high-condition sweep has 30 cases (five condition numbers × three scales × two geometries). All 30 matrices were accepted as SPD by the current computed-eigenvalue check. Yet the low-end near-pair partition differed systematically by geometry:
- all 15 diagonal cases merged the intended near-zero pair;
- all 15 rotated cases split it into two singleton clusters.

This occurred even at nominal condition (10^4), where the pair gap is only (0.9\tau\lambda_{min}), but its absolute scale is already below the rounding perturbation induced by representing the dense rotated matrix. At higher condition numbers the relative gap becomes still less resolvable. The diagonal construction preserves the pair by exact coordinate structure; the rotated construction exposes finite-precision perturbation from matrix formation and eigensolver/SVD evaluation.

The key diagnosis is not that the rotated matrices were rejected as non-SPD: they were accepted. Rather, the helper's local relative-gap threshold is blind to absolute spectral uncertainty inherited from the matrix norm. Therefore a pure `tau × local singular value` rule is not sufficient for a reliable near-zero cluster decision on dense, ill-conditioned inputs.

### 69.1 Next diagnostic: residual-aware spectral resolution

A non-adopting comparator is added. For symmetric matrices it uses `eigh` eigenpairs and records per-eigenpair residual norms
\[
r_i=\|A v_i-\hat\lambda_i v_i\|_2,
\]
alongside a dimension-scaled roundoff guard
\[
\gamma_n=\frac{n\epsilon}{1-n\epsilon},\qquad
g=c\,\gamma_n\|A\|_2.
\]
The candidate unresolved-gap threshold is
\[
\tau\max(|\hat\lambda_i|,\mathrm{tiny})+r_i+r_j+g.
\]
The multiplier (c\) is swept over 0, 0.5, 1, 2, 4, and 8. This is explicitly a numerical sensitivity heuristic, not a proven universal eigensolver error bound. The next run will compare its merge decisions across scale and geometry before any production helper change is considered.


## 70. Run 181: residual-aware guard comparison

Run #51059033839 (run 181) completed SUCCESS on commit `69ef9c4bbf16afbb720b252746fee5755c43b0fd`. Artifact `17546617964`, ZIP SHA256 `10ab828f73a257b555dfd18a46328afcdda50249f6e144bd224467c0d3979726`.
- 87 tests passed; all engineering steps and independent validation passed;
- formal coverage remained SKIPPED.
- The 180-row spectral-resolution comparator showed: raw local-relative rule merged 1/15 rotated cases; adding the two eigenpair residuals but no norm guard still merged 1/15; adding (c\gamma_n\|A\|_2) with any tested (c\ge0.5) merged all 15/15 rotated near-zero pairs. Diagonal cases were 15/15 merged under every setting.
- This is a useful scale/geometry sensitivity signal, but not a threshold selection result: all cases were constructed as unresolved-pair targets. A guard that merges every target could also over-merge genuinely resolved pairs.

### 70.1 Positive resolution controls

A second control grid is added before considering any adoption. It places positive near-zero eigenvalue pairs at 0.5, 1, 2, 4, 8, and 16 multiples of the nominal \\(\gamma_n\|A\|_2\\) scale, across condition numbers (10^4,10^8,10^{12}), three global scales, and diagonal/rotated geometry (216 cases). The candidate rule is fixed at (c=0.5), with the local relative term and both computed eigenpair residuals retained.

The critical test is not simply whether sub-floor gaps merge. It is whether clearly supra-floor gaps (especially 4× and above) remain separated while all matrices remain SPD. The threshold remains a diagnostic heuristic; no helper change or sampler adoption is made pending the control results.


Run #182 initially failed one assertion because the test expected 216 controls, while the declared Cartesian grid is correctly (3\text{ conditions}\times3\text{ scales}\times2\text{ geometries}\times6\text{ gaps}=108) cases. The experiment code generated 108; the failure was a test-count arithmetic error, not a numerical result. The test expectation and this section's count are corrected to 108; all 87 tests must pass in a fresh run before any control result is reported.


Run #183 exposed a second positive-control construction bug: the nominal roundoff floor was multiplied by the global scale when computing the gap, and then the whole spectrum was multiplied by the same scale again. At the largest scale this made some nominally positive matrices indefinite, correctly tripping the SPD assertion. The control grid is corrected to define the gap in normalized spectral units ((m\gamma_n)) and apply the common scale once to the entire spectrum. The observed target gap is recorded in scaled units. The SPD assertion remains strict; no invalid matrix is silently accepted.


### 70.2 Run 184 positive-control result

Run #51060120785 (run 184) completed SUCCESS on commit `dfac8cb30befd785f471647b581af5da3638664b`. Artifact `17547892429`, ZIP SHA256 `03819633dcc0c6f4192a021632575d2cf2678eb7ea46d3a87569152bee02e7f0`.
- 87 tests passed;
- fixed-draw Gaussian diagnostics, forced dispatch diagnostics, canonical dispatch comparison, near-degenerate sweep, full-parent resource smoke, and five-replicate-per-cell engineering smoke passed;
- independent artifact validator returned `VALIDATED_COMPLETE_AND_RECOMPUTED` for 30 unique rows / 6 cells;
- formal coverage job remained SKIPPED.

The corrected positive-control grid contains 108 cases (3 conditions × 3 global scales × 2 geometries × 6 gap multipliers). All 108 matrices passed the SPD check. For the residual-aware candidate with (c=0.5):
- gap multiplier 0.5: 9/9 diagonal and 9/9 rotated cases merged (18/18);
- gap multiplier 1, 2, 4, 8, and 16: 0/9 cases merged in either geometry at each multiplier (0/90 overall).
The raw local-relative rule merged 0/108 positive-control pairs. Thus the candidate guard separates the designed sub-floor cases (0.5×) from the first tested supra-floor group (1×), with no observed over-merging at 1×–16× in this finite grid. This is a controlled synthetic diagnostic, not a universal false-merge bound.

Observed gap-to-candidate-threshold ratios further show the boundary:
- 0.5× controls: diagonal 0.8473–1.0000; rotated 0.2905–0.8731;
- 1× controls: diagonal 1.6947–2.0000; rotated 1.1329–1.6930.
All 108 controls remained SPD. The gap multiplier is a design label relative to nominal (gamma_n|A|_2); the decision itself uses observed eigenvalue gap, computed residuals, local relative term, and computed matrix norm.

### 70.3 Interpretation and decision

This is the first positive/negative resolution pair of controls supporting a practical distinction:
- candidate unresolved/merge decision for the constructed 0.5× roundoff-scale pair;
- resolved/separate decision from the 1× group upward.

However, this does not establish a theorem-backed error bound for arbitrary eigensolvers, matrix families, dimensions, or conditioning. The (gamma_n|A|_2) term remains a sensitivity guard. In particular, the narrowest diagonal 0.5× cases sit close to the decision boundary (gap/threshold minimum 0.847? Wait: the aggregate minimum is 0.8473; maximum is 0.999999998), so exact-boundary robustness under alternative LAPACK/BLAS builds remains untested.

Decision: retain this as a diagnostic candidate only. Do not modify the production canonical SVD helper, do not claim exact eigenvalue multiplicity, and do not adopt it in the CT sampler. Next research step is to define an explicit tri-state interface (resolved-separated / unresolved-cluster / resolved-cluster) and test it against backward-error or eigensolver residual bounds across dimensions and numerical backends.


## 71. Tri-state spectral semantics and dimension sweep

The Run 184 controls suggest a (c=0.5) residual/roundoff sensitivity guard can separate the constructed sub-floor and supra-floor examples, but it does not justify calling an unresolved pair an exact repeated eigenvalue. The diagnostic interface is therefore separated into two levels:

1. Adjacent-gap state:
   - `RESOLVED_SEPARATED`: observed gap exceeds local relative tolerance + both eigenpair residuals + the roundoff sensitivity guard.
   - `UNRESOLVED_GAP`: the numerical intervals are not separated by that heuristic.
2. Block/subspace state:
   - `RESOLVED_SINGLETON`: an individual eigenvalue separated from its neighbors.
   - `ISOLATED_SUBSPACE_CLUSTER`: a multi-eigenvalue block with unresolved internal gaps but at least one resolved external boundary; this identifies an invariant subspace separated from its complement, not exact internal multiplicity.
   - `UNRESOLVED_SPECTRUM`: no resolved boundary separates the full spectrum into a smaller block.

This is intentionally a research-only diagnostic module; it does not change `canonical_svd_factor.py` or the CT sampler. The roundoff term remains heuristic, not a universal backward-error theorem.

A 60-case dimension/scale/geometry sweep is added: dimensions 4, 8, 16, 32, 64; scales (10^{-8},1,10^8); diagonal and orthogonally rotated representations; and two controls per combination (an equal pair and a deliberately separated pair). The expected behavior is an isolated rank-2 subspace for the equal-pair control, while the separated-pair control must remain individually resolved. This checks whether the semantic distinction survives increasing dimension and common scaling without treating a numerically unresolved pair as exact equality.


### 71.1 Run 185 result: dimension/scale/geometry controls

Run #51061054311 (run 185) completed SUCCESS on commit `2cf3d04772c09e53fe2a420a37cbc0926d87e354`. Artifact `17548636394`, SHA256 `bd9e6809d07ce14858d01453434d8740465b66321402098a66169dda8f0d8332`.
- dedicated compile and all unit tests passed;
- default/forced Haswell/guarded SkylakeX diagnostics and canonical dispatch comparison passed;
- tri-state dimension sweep and near-degenerate sweep passed;
- full-parent MMD resource smoke and five-replicate-per-cell engineering smoke passed;
- independent validator: `VALIDATED_COMPLETE_AND_RECOMPUTED`, 30 unique rows / 6 cells;
- formal coverage job remained SKIPPED.

The 60-case spectral sweep produced the intended classification in every case:
- equal-pair controls: 30/30 `ISOLATED_SUBSPACE_CLUSTER`, rank 2, with the tested internal pair `UNRESOLVED_GAP`;
- separated-pair controls: 30/30 `RESOLVED_SEPARATED`;
- no observed classification mismatch across dimensions 4/8/16/32/64, scales (10^{-8},1,10^8), and diagonal/rotated geometries.

This is evidence that the present diagnostic is internally consistent on the designed finite grid. It is not a general numerical backward-error guarantee, and the separated control used a deliberately clear relative gap (1e-8), not a dense sweep around the decision boundary.

### 71.2 Semantic audit and next boundary test

The implementation's block construction splits the ordered spectrum at every resolved adjacent gap. Therefore an edge block has one resolved external boundary, while an interior block has resolved boundaries on both sides. A multi-eigenvalue block is called `ISOLATED_SUBSPACE_CLUSTER` only when it is not the entire spectrum. This is a separated spectral block, not a claim of exact internal multiplicity.

The next test should not simply add more random matrices. It should sweep the observed gap/threshold ratio densely around one (for example 0.8–1.2) over dimensions and geometries, record decision margins and eigenpair residuals, and explicitly test transition stability under small symmetric perturbations. Until that is done, the heuristic threshold remains diagnostic-only.


### 71.3 Gap/threshold boundary and perturbation protocol

Added `run_gap_boundary_sweep` as a non-formal experiment. It targets observed gap/threshold ratios around the decision boundary (0.80, 0.85, 0.90, 0.95, 0.975, 1.0, 1.025, 1.05, 1.10, 1.15, 1.20) over dimensions 4/8/16/32/64, scales (10^{-8},1,10^8), and diagonal/rotated geometry. For each base matrix it applies symmetric perturbations with spectral norms 0, 0.25, 0.5, 1, and 2 times the computed baseline candidate threshold.

Each record stores the actual observed gap/threshold ratio, decision margin, pair state, eigenpair residual sum, SPD check, perturbation norm, and operator-norm distance between the perturbed and unperturbed rank-2 spectral projectors. The projector distance measures stability of the subspace rather than the arbitrary basis vectors within it.

The perturbation scale is a sensitivity design parameter, not a certified backward error. The sweep is intended to expose abrupt classification changes and distinguish internal basis rotation from external subspace instability. It does not establish a universal threshold or justify production adoption.


### 71.4 Run 186 result: boundary flips versus subspace stability

Run #51064353836 (run 186) completed SUCCESS on commit `3f75ff2005e823a6e4e3df24775d05f486f0de6e`.
- engineering-smoke job: SUCCESS;
- formal-coverage-study: SKIPPED;
- artifact `17548114036`, SHA256 `9eaad99e0f8022639ff61f367e8931aeeb17206a820a08701be727ec40ffb980`;
- independent CT smoke validator: `VALIDATED_COMPLETE_AND_RECOMPUTED`, 30 rows / 6 cells / 5 replicates per cell. This validator covers the CT smoke rows, not the 1,650 spectral-sweep records.

The spectral boundary artifact contains 1,650 records: 330 baseline cases and four perturbation magnitudes (0.25, 0.5, 1, 2 times the computed baseline candidate threshold) for each case. All 1,650 matrices remained SPD.

At baseline, among 330 cases, 174 were `UNRESOLVED_GAP` and 156 `RESOLVED_SEPARATED`. Relative to each case's unperturbed classification:
- perturbation 0.25× threshold: 52/330 classifications flipped;
- 0.5×: 93/330 flipped;
- 1×: 136/330 flipped;
- 2×: 151/330 flipped.

Yet the rank-2 spectral-projector operator-norm distance from the unperturbed projector remained very small:
- 0.25×: maximum (7.09\times10^{-13});
- 0.5×: maximum (1.42\times10^{-12});
- 1×: maximum (2.83\times10^{-12});
- 2×: maximum (5.65\times10^{-12}).

The maximum occurred at dimension 64; the maximum distance increased smoothly with perturbation magnitude and dimension. This is a useful separation of semantics: the *internal adjacent-gap label* is sensitive near its threshold, while the selected two-dimensional spectral subspace remains numerically stable in these constructed cases. It does not show that all near-degenerate subspaces are stable.

The target gap/threshold ratio was only a design target. Actual baseline ratios ranged approximately 0.797–1.200 after eigensolver residuals and recomputed thresholds. This confirms that the experiment must be interpreted using recorded actual ratios and decision margins, not target labels.

Important limitations:
1. Perturbation direction is deterministic per dimension; there are no repeated random directions, so flip fractions are grid counts, not probabilities.
2. Perturbation magnitudes are calibrated to the same candidate threshold being evaluated. This is a sensitivity experiment, not an independent calibration or validation of the threshold.
3. The projector is for the selected rank-2 pair. The experiment does not yet test arbitrary cluster ranks, external spectral-gap collapse, or principal-angle distributions across independent perturbation directions.
4. The CT artifact validator's success must not be misrepresented as independent validation of the 1,650 spectral records.

Decision: keep the pair-level threshold explicitly diagnostic and boundary-sensitive. Do not infer subspace instability from pair-label flips. Keep production SVD helper and CT sampler unchanged; canonicalization remains NOT ADOPTED.


### 71.5 Random-direction and adversarial subspace-coupling experiment

Run 186 exposed that pair labels can flip while the selected rank-2 projector remains stable, but its perturbation direction was deterministic and its external spectral gaps were large. The next experiment isolates the missing mechanism: coupling between the target subspace and its nearest external eigenvectors.

Added `run_subspace_coupling_sweep`:
- dimensions 4/8/16/32;
- global scales (10^{-8},1,10^8);
- diagonal and orthogonally rotated geometry;
- external-gap / perturbation-norm ratios 100, 10, 2, 1;
- eight independently seeded random symmetric directions per configuration;
- two explicit adversarial directions coupling the target rank-2 subspace to its nearest left or right external eigenvector.

The target two-dimensional eigenspace starts with an exactly repeated eigenvalue, while its external gap is controlled. Perturbation magnitude is set from the external gap, not from the pair-resolution threshold; this avoids reusing the decision threshold as both the test scale and the claimed calibration. Each record includes both principal angles, minimum singular-value overlap, operator/Frobenius projector distances, SPD status, and the actual external gaps.

The adversarial directions are designed to expose the Davis–Kahan mechanism: a perturbation that couples the target invariant subspace to a nearby external eigendirection can rotate the subspace, unlike a perturbation acting only inside the target subspace. This remains a finite synthetic diagnostic, not a proof of a universal bound. The next CI run must verify the direction construction and confirm that adversarial coupling increases subspace movement as the external gap shrinks.


### 71.6 Run 188: external-gap scaling and internal negative-control correction

Run #51065455318 (run 188) completed SUCCESS on commit `fc34bf2bd4808534cc6d2e3c491810ba5595114a`. Artifact `17548678873`, SHA256 `26af477359e9ee776b8bb0dbc9d047ea038643e8066b1c56c318b1012fca562e`.
- engineering-smoke SUCCESS; formal-coverage-study SKIPPED;
- all 960 subspace-coupling records were SPD;
- 768 random-direction records and 192 adversarial-coupling records were produced;
- independent CT smoke validator returned `VALIDATED_COMPLETE_AND_RECOMPUTED` for 30 rows / 6 cells / 5 reps per cell. It does not validate the spectral sweep records.

For external-gap / perturbation ratios 100, 10, 2, and 1, the maximum principal angle across records was respectively 0.009999, 0.098698, 0.417961, and 0.947675 radians. The maximum projector operator distances were 0.009999, 0.098538, 0.405898, and 0.812061. These are finite-grid sensitivity observations, not probabilities or universal bounds.

The artifact review identified a design correction before interpreting the adversarial comparison: the left and right external gaps are not equal in every dimension (notably dimension 4), but the first version used a single nominal 0.1-scale gap for both sides. Therefore its left-side perturbation strength was not consistently normalized to the actual left gap. The next revision records both actual gaps, scales each left/right adversarial coupling to its own side-specific gap, and scales random directions to the minimum actual external gap.

A within-subspace negative control is added. Two symmetric perturbation types act only inside the target rank-2 block (diagonal splitting and off-diagonal rotation), with norm fractions 0.01/0.1/0.25 of the minimum external gap. They may change the internal eigenbasis and split the repeated pair, but should leave the rank-2 projector unchanged while the block remains separated. This directly tests whether the implementation distinguishes internal basis changes from movement of the invariant subspace.

The corrected experiment remains research-only. The previous 960-row results are retained as a historical run, not pooled with the corrected run.


Run 189 exposed a test expectation arithmetic error, not a numerical failure. The implementation retained the default three internal fractions (0.01/0.1/0.25), while the test count comment mistakenly counted only two fractions. For the reduced test grid the correct count is 2 dimensions × 2 scales × 2 geometries × [2 ratios × (2 random + 4 adversarial) + 3 fractions × 2 internal] = 144 records, including 64 adversarial and 48 internal controls. The test expectation is corrected; no experiment result is inferred from the failed run because compilation/unit-test failure prevented the runner and artifact validation from executing.



### 71.7 Run 190: side-specific adversarial coupling and within-subspace negative controls

Run #51066679310 (run 190) completed SUCCESS on exact branch HEAD `86d8cdf344c97455fd6f5fe9b6b650ed9365fafe`. The preceding Run 188 artifact is retained as historical evidence; Run 189 failed before experiment execution because a test expected 128 records although the default grid correctly generated 144. The expectation was corrected without changing the experiment generator, and Run 190 is the exact-head rerun.

Artifact: `17549213837`, GitHub ZIP digest `sha256:76f3a695aaedc324fa648f5d3217d92ccaa131af2dd432d4a5e8ebaffcbdb2ee`.
- engineering-smoke SUCCESS; formal-coverage-study SKIPPED;
- the coupling sweep contains 1,296 rows: 768 random external-coupling directions, 384 side-/target-specific adversarial external-coupling directions, and 144 within-subspace negative controls;
- all 1,296 matrices passed the SPD check;
- the independent CT smoke validator recomputed the separate 30-row / 6-cell / 5-replicate engineering artifact as `VALIDATED_COMPLETE_AND_RECOMPUTED`. This validator does not validate the 1,296 spectral records; their grid and assertions are covered by the dedicated sweep and focused test.

The within-subspace negative control behaved as intended across all 144 rows:
- diagonal splitting and off-diagonal rotation at 0.01/0.1/0.25 of the minimum external gap;
- maximum principal angle: (4.95\times10^{-8}) radians;
- maximum projector operator distance: (1.28\times10^{-14});
- maximum projector Frobenius distance: (1.91\times10^{-14});
- minimum singular-value overlap: 1.0.

Thus the internal eigenbasis can change while the rank-2 invariant subspace remains unchanged to floating-point precision in this finite construction.

External coupling shows the contrasting behavior. Across random directions, the maximum principal angle at external-gap / perturbation ratios 100, 10, 2, and 1 was 0.00855, 0.07821, 0.41796, and 0.94768 radians, respectively. Across the side-specific adversarial directions, the corresponding maxima were 0.01000, 0.09870, 1.57080, and 1.57080 radians. At ratios 1 and 2, 12/96 adversarial rows at each ratio reached principal angle at least 1 radian and projector operator distance at least 0.9; the minimum overlap reached zero. These are explicit finite-grid subspace-exchange cases, not probabilistic rates. They show that when the perturbation is comparable to the external gap, the selected rank-2 subspace can rotate substantially or exchange with an external eigendirection. At ratios 10 and 100, the observed adversarial maximum angles were much smaller.

Interpretation:
1. Pair-level internal gap classification, internal basis orientation, and external invariant-subspace stability are distinct questions.
2. Within-subspace controls support the distinction: internal splitting/rotation does not by itself move the rank-2 projector.
3. External coupling is the mechanism that moves the invariant subspace; its effect grows as the perturbation approaches the external gap.
4. The adversarial constructions are diagnostic examples, not a universal Davis–Kahan certificate. No probability guarantee, global tolerance, or production-ready threshold follows from this finite sweep.
5. The previous 960-row Run 188 results and the corrected 1,296-row Run 190 results are not pooled.

Decision: preserve the tri-state pair/block diagnostic as research-only. Do not alter production `canonical_svd_factor.py` or the CT sampler; canonicalization remains NOT ADOPTED. Formal 30,000-replicate coverage remains unrun.


### 71.8 Corrective audit: fixed sorted-rank slice can report eigenvalue exchange as subspace rotation

A deeper audit of Run 190's \\(\pi/2\\) adversarial cases found a measurement-semantic issue in the original record function. It always compared the baseline target subspace with the two eigenvectors occupying the same sorted rank indices after perturbation. Once a perturbed target eigenvalue crosses the *opposite* external boundary, that fixed rank slice can include an external eigenvector and exclude the eigenvector continuously connected to the original target block. Its \\(\pi/2\\) principal angle then describes a rank-index exchange, not necessarily the rotation of the tracked target eigenspace.

This is observable in the dimension-4 diagonal control: the baseline spectrum is proportional to [0.5, 1.0, 1.0, 1.1]. A left-side coupling scaled to half the left gap has norm 0.25, which exceeds the smaller right-side gap 0.1. The fixed sorted-rank slice therefore crosses the opposite boundary. In this case the fixed-rank angle reaches \\(\pi/2\\), while the rank-2 eigenspace selected by maximum total squared overlap with the baseline has maximum principal angle \\(\pi/8\\). This is not a numerical eigensolver failure; it is a mismatch between fixed-rank selection and tracking a subspace through eigenvalue reordering.

Corrective implementation:
- Preserve existing fields as explicitly documented fixed sorted-rank-slice diagnostics for backward compatibility.
- Add an overlap-matched rank-2 eigenspace, selected by maximizing the total squared singular-value overlap with the baseline subspace over all two-eigenvector combinations.
- Record matched indices, both principal angles, minimum singular overlap, operator/Frobenius projector distances, and the minimum spectral separation between the matched pair and its complement.
- Record the post-perturbation left/right boundary gaps of the fixed sorted-rank slice.
- Add a deterministic regression fixture for the dimension-4 crossing case, requiring fixed-rank angle \\(\pi/2\\) but overlap-matched angle \\(\pi/8\\).

The overlap-matched selection is a diagnostic continuation heuristic, not a theorem and not guaranteed to identify a unique continuation after a true gap closure. If its matched external separation approaches zero or multiple pairs tie in overlap, the tracked-subspace interpretation is itself ambiguous. Run 190's old \\(\pi/2\\) counts must therefore be read as fixed-rank-slice exchanges; they must not be reported as counts of genuine target-subspace rotations. The new dual-metric sweep is pending exact-head GitHub Actions validation.

No production helper or CT sampler is changed. The previous Run 190 artifact remains immutable historical evidence; corrected tracking metrics will be produced by a new run and will not overwrite or be pooled into that artifact.


### 71.9 Ambiguous overlap matching and projector-geometry consistency

The overlap-matched diagnostic now retains the best and second-best rank-2 overlap scores. It reports `UNIQUE_OVERLAP_MATCH` only when their score margin exceeds (10^{-10}); otherwise it reports `AMBIGUOUS_OVERLAP_MATCH`. The selected pair and metrics remain present for auditability, but an ambiguous result must not be interpreted as a unique continuation of the baseline subspace. This fixed numerical score-margin is a conservative diagnostic convention for this experiment, not a scale-free theorem or a universal identifiability threshold.

Focused tests now verify the equal-rank projector identities for both fixed-rank and overlap-matched metrics:
[
\|P-Q\|_2=\sin(\theta_{\max}),\qquad
\|P-Q\|_F=\sqrt{2(\sin^2\theta_1+\sin^2\theta_2)}.
]
These checks guard against inconsistent principal-angle and projector-distance reporting. They do not prove that the overlap-matched pair is the mathematically correct continuation when the external gap closes.

Commits:
- overlap ambiguity status: `13eee3783f757c8ec70f8eb9ada5fafb036de419`;
- geometric consistency test: `6331aae2661b4eff8e2ce1127190fcaa3882c35d`.

Both changes are pending exact-head GitHub Actions validation. The Run 192 result (if successful) only validates its earlier code commit `3d48050bf8118b33f817d345484a21b31c965a1e`; it cannot validate these later changes. No production code or sampler changes.


### 71.10 External-gap closure now forces an ambiguous tracking status

The previous ambiguity status considered only the difference between the best and second-best overlap scores. That is insufficient: a rank-2 eigenspace can have a uniquely largest overlap score while its external spectral separation is exactly zero. In that case the selected pair is not an isolated spectral subspace, and a unique-continuation claim is not justified by the overlap score alone.

The diagnostic now also computes:
- residual norm for each computed eigenpair, (r_i=\|Av_i-\hat\lambda_i v_i\|_2);
- maximum matched-to-complement residual sum;
- a scale-aware numerical resolution floor (\eta=\max_{i\in I,j\notin I}(r_i+r_j)+\gamma_n\|A\|_2), with (\gamma_n=n\epsilon/(1-n\epsilon));
- matched external separation (g_I=\min_{i\in I,j\notin I}|\hat\lambda_i-\hat\lambda_j|).

If (g_I\le\eta), the record is now `AMBIGUOUS_OVERLAP_MATCH` even if the overlap score margin is large. The record includes separate reason codes for overlap-score tie and external separation below numerical floor. This is a conservative floating-point diagnostic, not a certified backward-error bound or universal eigenspace-identifiability theorem.

A deterministic regression fixture closes an external gap exactly while retaining a uniquely largest overlap score; it must return ambiguous and report zero external separation. This directly guards the failure mode not covered by the previous top-two score-margin test.

Commits:
- external-gap ambiguity implementation: `110178a9e2f7e842f33611b39c49419e6ae10771`;
- exact-gap-closure regression: `9ef6ab0890e31edb20d6b5c3dffcb3016b8ee9f3`.

These changes are pending exact-head GitHub Actions validation. They do not modify production SVD canonicalization or the CT sampler.


### 71.11 Adaptive spectral-cluster dimension diagnostic

A rank-2 overlap match is not a sufficient representation when one or more external eigenvalues are repeated or numerically unresolved with the matched pair. The diagnostic now grows the smallest contiguous sorted-eigenvalue interval containing the overlap-matched indices. It expands left/right while the corresponding boundary gap is at or below the residual-aware spectral-resolution floor from §71.10.

The record now includes:
- `spectral_cluster_indices` and `spectral_cluster_rank`;
- left/right external boundary gaps (null where the cluster touches a spectrum endpoint);
- `spectral_cluster_status`: `ISOLATED_SPECTRAL_CLUSTER`, `UNRESOLVED_SPECTRAL_BOUNDARY`, or `UNRESOLVED_FULL_SPECTRUM`;
- `ADAPTIVE_CLUSTER_EXPANSION_REQUIRED` when the selected rank-2 match must be enlarged, and `NO_RESOLVED_SPECTRAL_BOUNDARY` if the expansion consumes the full spectrum.

A deterministic dimension-4 fixture starts with a baseline rank-2 target block and makes an adjacent external eigenvalue exactly degenerate with it. The diagnostic expands the cluster to rank 3, retains the separated left boundary, and reports an isolated rank-3 spectral cluster while keeping the original rank-2 overlap match marked ambiguous. This is the intended distinction: the rank-2 *tracking* is ambiguous, while a larger rank-3 *spectral cluster* can still be isolated.

This is a numerical cluster-selection diagnostic, not a claim that the resulting rank is a latent physical dimension or that the threshold is a universal theorem. In particular, when the cluster consumes the full spectrum, the routine reports `UNRESOLVED_FULL_SPECTRUM` rather than inventing an external boundary.

Implementation commit: `1f70a02d36128f7f63617c30b5445ab8f84f8645`.
Regression test commit: `e476854f67fc36a719db1260f302bb150003f7b0`.
Both are pending exact-head GitHub Actions validation. Production canonicalization and the CT sampler remain unchanged.


### 71.12 Side-specific residual floors for adaptive cluster boundaries

The first adaptive-cluster implementation used one maximum residual floor across every matched/complement eigenpair for both left and right expansion. That is safe as a conservative envelope but can over-expand the side whose local eigensolver residuals are much smaller.

The boundary scan now uses a side-local floor at each candidate boundary:
\[
\eta_L=r_{L-1}+r_L+\gamma_n\|A\|_2,\qquad
\eta_R=r_R+r_{R+1}+\gamma_n\|A\|_2.
\]
The left and right scans update these values independently as the candidate boundary moves outward. The global matched/complement floor remains recorded for the rank-2 match's conservative ambiguity status; it is no longer reused as the sole threshold for both cluster boundaries.

A deterministic regression fixture checks that the left boundary remains resolved while the right boundary closes and expands the cluster to rank 3; it also checks that the absent right external boundary is represented as null rather than fabricated.

This reduces unnecessary coupling between opposite sides, but it does not yet solve the distinct issue of a non-contiguous overlap-matched index set. The current single-interval envelope can merge separate spectral components; §71.13 will address that representation rather than interpreting the envelope as a single connected cluster.

Implementation commit: `da05391287a18c28ed0e14be2f426b240325d936`.
Regression test commit: `881e1404badef9a4f5711be26b606a817db08872`.


### 71.13 Non-contiguous overlap matches are represented as multiple spectral components

The previous adaptive-cluster representation used the minimum-to-maximum interval of the overlap-matched indices. That is not valid as a connected-cluster description when the matched indices are non-contiguous: a resolved eigenvalue between two matched indices could be incorrectly absorbed into one reported cluster.

The diagnostic now partitions the sorted spectrum at each adjacent gap that is resolved by its own local residual floor,
\[
g_i > r_i+r_{i+1}+\gamma_n\|A\|_2.
\]
It then retains every resulting connected component that contains at least one overlap-matched index. Each component reports its own indices, rank, left/right boundary gaps, corresponding local resolution floors, and status.

New fields:
- `spectral_cluster_components`: component records for the selected matched spectrum;
- `spectral_cluster_component_count`: number of distinct selected components;
- `spectral_cluster_indices`: flattened selected component indices (not the enclosing interval);
- `spectral_cluster_rank`: sum of selected component ranks;
- `spectral_cluster_envelope_indices`: explicitly labelled min-to-max envelope, retained only as a geometric summary;
- `spectral_cluster_status`: `MULTIPLE_ISOLATED_SPECTRAL_CLUSTERS` when multiple resolved components contain matched indices, `ISOLATED_SPECTRAL_CLUSTER` for one proper component, or `UNRESOLVED_FULL_SPECTRUM` when the selected component is the entire spectrum.

This also fixes a consistency bug from §71.12: the final boundary-resolution decision now uses the same side-specific local floor used to partition/expand the spectrum, rather than reverting to the old global matched/complement floor.

Two deterministic regressions were added. First, an exact overlap match at non-contiguous indices [0, 2] in a four-dimensional spectrum remains two rank-1 components; the middle eigenvalue is not silently included, while the envelope is separately reported as [0, 1, 2]. Second, a fully degenerate four-dimensional spectrum is reported as `UNRESOLVED_FULL_SPECTRUM`, not as an isolated cluster. Existing adjacent-degeneracy tests continue to expect one rank-3 component.

Implementation commit: `9f8e42171da9e3c2a514280cc1ce413685c915c1`.
Regression test commit: `82b2c352913ded9767269c0b7cc006ed8e917088`.

These are finite-matrix numerical diagnostics, not a theorem about latent model dimension, neural-network capacity, or the physical multiplicity of a learned representation. No production SVD canonicalization or CT sampler is changed.


### 71.14 Explicit terminology for multiple selected spectral components

Run 202 completed successfully on the §71.13 implementation/test commit:
- GitHub Actions run `51070555695`, conclusion `success`;
- 102 unit tests passed in 8.637 s;
- fixed-draw dispatch diagnostics, subspace coupling, tri-state gap/dimension sweeps, near-degenerate sweep, and full-parent resource smoke all passed;
- engineering smoke produced 30 raw rows (5 replicates × 6 cells), and the independent validator returned `VALIDATED_COMPLETE_AND_RECOMPUTED`, with 30 unique keys, six cells, recomputed seed mapping and summary;
- artifact ID `17552441437`, ZIP SHA256 `02820d652703c2f210d405c8f64e99ffc42d15aacb63d94288b0145717735100`;
- formal coverage job remained `SKIPPED`. This is engineering validation, not coverage evidence.

Terminology audit: when two or more disconnected components contain overlap-matched indices, summing their ranks does not give the dimension of one connected spectral subspace. The legacy `spectral_cluster_rank` field is retained for compatibility, but a clearer alias `selected_spectral_rank_sum` is now emitted, together with `selected_spectral_component_count`. The component list remains the primary structural representation.

Likewise, `ISOLATED_SPECTRAL_CLUSTER` means separated from neighboring computed eigenvalues under this residual-aware finite-matrix heuristic; it is not a certified spectral-gap theorem or a statement about a latent semantic/model subspace. A component touching a spectrum endpoint has only the available one-sided external boundary; the finite matrix has no eigenvalues beyond that endpoint to test.

A regression assertion checks that the non-contiguous [0,2] fixture reports two components and a selected rank sum of 2. This sum must not be interpreted as a single rank-2 connected cluster.

Implementation commit: `851aee00940abd15ca5d5438488a3def03943838`.
Test commit: `af09ff101732fb131df28d610b7b0bb4b00a854b`.


### 71.15 Controlled perturbation-to-gap stability sweep

The next diagnostic quantifies how a tracked rank-2 eigenspace responds as symmetric perturbation strength grows relative to its external spectral gap. It uses a deterministic four-dimensional baseline spectrum `[1, 2, 2, 3]`, target eigenspace spanned by coordinates 1 and 2, and unit gaps on both sides. Three perturbation geometries are evaluated: coupling to the lower external coordinate, coupling to the upper external coordinate, and simultaneous two-sided coupling.

For each perturbation fraction `epsilon / gap`, the sweep records:
- actual spectral-norm perturbation;
- overlap-matched principal angles and projector distances;
- fixed-rank versus overlap-matched diagnostics;
- selected spectral components and their rank sum;
- whether the matched external separation is numerically resolved;
- a Davis-Kahan-style sine-angle envelope `min(1, epsilon / (gap - epsilon))` when `epsilon < gap`, and whether the observed sine of the maximum principal angle lies within that envelope.

The envelope is deliberately marked nontrivial only when its clipped value is below one. It is not a new coverage interval and does not turn the residual-based component classifier into a certified eigensolver error bound. This deterministic construction checks qualitative perturbation scaling and the implementation's measurement consistency; it does not estimate a universal random-noise threshold.

Two tests check monotonic angle response over the chosen fractions, verify the recorded envelope for the controlled cases, and reject invalid fractions. The GitHub Actions engineering workflow now runs and uploads `spectral_perturbation_stability_sweep.json` alongside the existing spectral diagnostics.

No production canonicalization, CT sampler, model architecture, or layer-count logic is changed. The result is a numerical stability diagnostic only, not evidence that a neural network should grow a layer at any particular threshold.


### 71.17 Side-specific gap envelopes for independent asymmetric couplings

Run 210 completed successfully on the rank-two continuation/split-component regression commit:
- GitHub Actions run `51083187519`, conclusion `success`;
- engineering-smoke job SUCCESS; formal-coverage-study SKIPPED;
- artifact ID `17558231890`, SHA256 `eed23fff070d4394ffe689bc2443faecc590b540f27dd2d2e980dfbade23bed9`.
This validates the preceding test/workflow state, not the new side-specific sweep added below.

A separate deterministic comparison is added in `experiments/causal_transportability/side_specific_gap_envelope.py`. For independent two-level couplings with gaps (g_L=1), (g_R=0.5), and common coupling magnitude (epsilon), the exact principal angle on each side is
[
\theta_g(\epsilon)=\tfrac12\arctan(2\epsilon/g).
]
The diagnostic reports side-specific clipped comparison envelopes
[
b_s=\min\{1,\epsilon/(g_s-\epsilon)\},\qquad \epsilon<g_s,
]
alongside the common-minimum-gap envelope. At (epsilon=0.4), the left-side envelope is (2/3), while the common-minimum-gap envelope is trivial (1); the right-side envelope is also trivial (1). The exact sine-angle values are checked against each available envelope over the full deterministic grid.

**Scope restriction:** side-specific envelopes are only evaluated here for independent lower/upper two-level couplings and their block-diagonal union. They must not be used as certified bounds for arbitrary perturbations containing cross-coupling terms. The quantity is a Davis–Kahan-style comparison envelope, not a new eigensolver residual certificate, a coverage interval, or a learned-model capacity criterion.

The new module, five focused regression tests, and CI artifact step are added. Run 210 does not validate these new files because they were committed after that run; a new engineering workflow run is required. Formal 30,000-replicate coverage remains skipped and unauthorized.


### 71.18 Cross-axis coupling falsification test for side-specific envelopes

Run 211 (`51084543904`) remained QUEUED without starting its engineering-smoke job after repeated status checks. Its commit was superseded by this complete follow-up batch; the new workflow run includes the side-specific artifact again, together with the cross-axis stress test.

Added `experiments/causal_transportability/cross_axis_coupling_sweep.py` and four regression tests. The baseline is
[
A_0=\operatorname{diag}(2-g_L,2,2,2+g_R),\quad g_L=1,\;g_R=0.5.
]
The perturbation retains small direct couplings ((0,1)) and ((2,3)), but adds cross-axis couplings ((0,2)) and ((1,3)). These terms destroy the independent two-level block structure assumed by the preceding side-specific comparison. For each cross-coupling level, the runner selects the rank-two eigenspace with maximum total squared overlap with the baseline, records both principal angles, compares them to the *naively transferred* direct-side envelopes, and also records the full perturbation operator norm and a conservative common-minimum-gap comparison when its denominator is positive.

The deterministic fixture is designed as a falsification test, not as a proof of a universal failure theorem. A detected violation means only that the independent-block side envelope cannot be transferred unchanged to this cross-axis construction. Conversely, no violation on the finite grid would not establish general validity. The common norm/minimum-gap comparator is retained because it accounts for the complete perturbation rather than only the direct entries.

The CI workflow now emits `spectral_cross_axis_coupling_sweep.json` alongside `spectral_side_specific_gap_envelope.json`. Formal coverage remains skipped; neither this finite-matrix diagnostic nor the engineering smoke is population coverage evidence. No production model structure or layer-growth rule is changed.


### 71.19 Direction-labelled projector leakage correction and exact-head CI validation

Run 213 completed successfully on workflow HEAD `5df3e3f0b029984797f6ce17560a457927b53ce0`:
- GitHub Actions run `51086871336`, conclusion `success`;
- engineering-smoke job SUCCESS; formal-coverage-study SKIPPED;
- 112 unittest cases passed in 6.298 seconds, including all four tests in `tests.test_cross_axis_coupling_sweep`;
- cross-axis coupling stress sweep step SUCCESS;
- full-parent finite-population MMD resource smoke SUCCESS;
- 30-row, six-cell, five-replicate-per-cell engineering smoke independently validated as `VALIDATED_COMPLETE_AND_RECOMPUTED`;
- artifact ID `17558228172`.

The first cross-axis implementation incorrectly assigned the smaller/larger sorted principal-angle sine to the lower/upper external sides. Principal angles are invariant subspace quantities without side labels; sorting them cannot identify which external coordinate is responsible for leakage. The previous fields `left_naive_bound_violated` and `right_naive_bound_violated` therefore had unsupported directional semantics.

The implementation now forms the projector (Q=UU^T) of the overlap-matched rank-two subspace and reports coordinate-labelled leakage:
[
\ell_L=\|Qe_0\|_2=\sqrt{Q_{00}},\qquad
\ell_R=\|Qe_3\|_2=\sqrt{Q_{33}}.
]
The output retains the two sorted principal angles as unordered subspace geometry, emits the projector diagonal, and compares `left_coordinate_leakage` and `right_coordinate_leakage` separately with the corresponding direct-side envelopes. Violation fields are now explicitly named `left_coordinate_leakage_exceeds_naive_side_bound` and `right_coordinate_leakage_exceeds_naive_side_bound`.

This is a directionally well-defined *diagnostic comparison*, not a theorem that the independent-block side envelopes remain valid under cross-axis coupling. A violation is a finite-matrix counterexample to transferring that envelope unchanged; non-violation on this finite grid is not a general guarantee. The global operator-norm/minimum-gap comparator remains separate and is not relabelled as a side-specific bound.

New regression coverage checks that each coordinate leakage squared equals its own matched-projector diagonal entry, that direction labels are not inferred from sorted principal angles, and that the existing cross-axis falsification/control cases remain covered. This correction is being committed after Run 213; it requires a new exact-HEAD Actions run before the revised directional fields can be treated as CI-validated.

No production model, Transformer layer-count logic, or ADGI integration is changed. Formal 30,000-replicate coverage remains skipped and unauthorized.


### 71.20 Corrected coordinate-leakage implementation passes exact code/test HEAD

The first implementation commit for the coordinate-labelled diagnostic was followed by an intermediate workflow run that failed because the module's result-field names had changed before the test file was updated. Run 214 (`51087779299`, module-only intermediate HEAD `06092005f6743abd740f728b79bf510e8827165c`) failed two old tests with `KeyError` on the removed `left_naive_bound_violated` field. The engineering smoke then correctly stopped because unittest exited nonzero and no valid summary artifact was produced. This was a staged-commit consistency failure, not a syntax error or evidence against the projector identity.

The test file was then updated to consume the new coordinate-labelled fields and to verify
[
\ell_L^2=Q_{00},\qquad \ell_R^2=Q_{33}.
]
It also asserts that the old direction-mislabelled fields are absent while the two sorted principal-angle sines remain an unordered subspace diagnostic.

Run 215 completed successfully on the combined code/test commit `ff4e9ad7d855f3eb7aaa091b8a640a6ab8738a27`:
- GitHub Actions run `51087832720`, conclusion `success`;
- engineering-smoke SUCCESS; formal-coverage-study SKIPPED;
- 113 unittest cases passed in 8.348 seconds;
- all five cross-axis tests passed, including `test_direction_labels_come_from_projector_coordinates_not_sorted_angles`;
- cross-axis sweep, full-parent finite-population MMD resource smoke, five-replicate-per-cell CT smoke and independent artifact validator all succeeded;
- validator status `VALIDATED_COMPLETE_AND_RECOMPUTED`, 30 raw rows, six cells, five replicates per cell;
- artifact ID `17559508309`.

The new directional leakage values are now covered by the exact code/test HEAD. The following documentation-only commit records these results; it does not change the tested implementation or test files. The finite cross-axis construction remains a falsification diagnostic, not a general side-specific perturbation theorem. Formal 30,000-replicate coverage remains skipped and unauthorized.
