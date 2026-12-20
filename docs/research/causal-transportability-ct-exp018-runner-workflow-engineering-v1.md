# CT-EXP-018 Coverage Runner and Workflow Engineering Note

**Status:** engineering smoke passed; formal 30,000-replicate study NOT RUN.
**Candidate:** NOT ADOPTED. McDiarmid remains the fallback.
**Preregistration:** `causal-transportability-ct-exp018-preregistered-coverage-study-v1.md`.

## 1. Dedicated runner

The formal entry point is `experiments/causal_transportability/run_ct_exp018_coverage.py`.

- Formal mode is fail-closed unless the command specifies exactly 5,000 replicates per cell, root seed 20261220, and per-domain subsample 512.
- It reuses the already-frozen pilot data-generation and seed-mapping path so the two methods receive the same generated replicate and subsample.
- It computes per-cell exact one-sided Clopper-Pearson lower confidence limits with six-cell Bonferroni adjustment for MMD and target ATE coverage.
- Paired target-width differences use a Student-t interval with the preregistered six-cell Bonferroni adjustment.
- It writes one summary JSON and one raw JSONL file, including runner SHA-256 and runtime provenance.

SciPy is installed only in the dedicated study workflow. The existing EXP-010 workflow and dependency footprint are not changed by this addition.

## 2. Artifact validator

`experiments/causal_transportability/validate_ct_exp018_coverage_artifacts.py` independently checks:
- expected six-cell identity and ordering;
- exact total row count and unique (cell, replicate) keys;
- full replicate ID range in each cell;
- finite numerical outputs and nonnegative candidate radii;
- paired-width arithmetic and the shared-source-interval/MMD-expansion identity.

The validator is intentionally separate from the runner. A successful validation establishes artifact integrity for the checks above; it does not certify statistical coverage or causal assumptions.

## 3. Dedicated workflow gate

`.github/workflows/ct-exp018-preregistered-coverage.yml` is separate from the legacy EXP-010 workflow.

- Push events run only a five-replicate-per-cell engineering smoke and artifact validation.
- The `workflow_dispatch` input `run_formal` defaults to false.
- The 30,000-replicate job runs only when the dedicated dispatch input is explicitly true.
- The formal job does not depend on the smoke-only job, so a dispatch with `run_formal=true` is not blocked by the smoke job's intentional skip.
- No formal dispatch has been made.

## 4. Engineering smoke result

GitHub Actions Run #8, ID `50605014466`, commit `c16edd62dd5f9cf92ea765f060c3d2cf629a8a7c`:

- compile and four runner/validator contract tests: SUCCESS;
- five replicates in each of six cells: SUCCESS;
- raw rows: 30;
- validator: `VALIDATED_COMPLETE`, six cells, five replicates/cell, 30 unique keys;
- artifact upload: SUCCESS;
- formal coverage job: SKIPPED.

Artifact ID: `17356639024`.
Artifact SHA-256: `df99467d251b0882707927cea9e661f01c38b620f10c894a18b129accdf479a7`.

Two initial smoke attempts exposed workflow/test JSONL newline-command defects. Those defects were corrected, and the final Run #8 passed. The failures were engineering defects, not evidence about the statistical candidate.

## 5. Remaining freeze gates

The smoke is only a plumbing check. Before formal authorization and execution, continue reviewing:
1. independent recomputation of coverage summaries from raw rows (not merely structural validation);
2. raw failure-record preservation and deterministic stop semantics if a replicate raises;
3. provenance completeness and exact frozen-source blob verification for all inputs used by the runner;
4. post-download artifact validation and review of all six per-cell results.

The formal study must not be launched until the implementation is reviewed and the user explicitly authorizes the dedicated dispatch. The candidate remains NOT ADOPTED. A smoke run does not upgrade implementation readiness.


## 6. Independent statistical-summary recomputation and source provenance

The artifact validator now independently recomputes, from raw JSONL coverage flags and paired-width observations:

- candidate and McDiarmid coverage counts/rates for MMD and target ATE;
- exact one-sided Clopper-Pearson lower limits with the six-cell Bonferroni alpha;
- per-cell acceptance floors and pass/fail flags;
- paired-width mean, sample standard deviation, Bonferroni Student-t interval, median, and 10th/90th percentiles.

It compares every recomputed statistic with the runner's summary and rejects mismatches. It also enforces formal-mode frozen settings (5,000/cell, seed 20261220, subsample 512), exact replicate IDs, finite numeric values, and no blank JSONL records. This is independent recomputation of the statistics from the recorded raw flags; the coverage booleans themselves still originate in the simulation runner and are not independently reconstructed from interval endpoints in this version.

The runner now records GITHUB_SHA when available and SHA-256 hashes for all six frozen inputs: the runner, pilot, Hilbert empirical-Bernstein implementation, EXP-010 DGP/bound source, validator, and preregistration. Before a formal run, the workflow checks each listed source blob against the checked-out commit tree. The validator and test files are also version-pinned by the workflow commit itself.

This closes the summary-recomputation and source-manifest gaps at the engineering level. It does not yet close failure-row preservation or post-download independent artifact review. Formal execution remains disabled and unauthorized.


## 7. Row-level coverage audit: interval endpoints, analytic truths, and seed mapping

The pilot records now retain the source ATE interval endpoints/radius, both target interval endpoint pairs, source and target analytic ATE truths, population MMD truth, and the deterministic data seed. The dedicated runner carries these fields into every raw JSONL row.

The independent validator now reconstructs each of the four coverage booleans from interval endpoints and the recorded analytic truth, rather than trusting the booleans supplied by the runner. It also recomputes the target-interval expansion endpoints from the source interval, MMD upper bound, and frozen beta=0.20; verifies both interval widths from endpoints; and checks the exact per-cell/per-replicate seed mapping against the frozen root seed and cell order. A mismatch in any flag, endpoint, width, or seed rejects the artifact before summary recomputation.

This closes the earlier gap where coverage counts could be internally consistent yet based on a corrupted coverage boolean. Analytic truths are still emitted by the existing DGP/truth implementation; source hashes and frozen-source checks bind that implementation to the run revision. A separate independent numerical re-derivation of Gaussian population truths remains a further audit option.

Failure-row persistence is still not implemented: an exception in the pilot currently aborts runner execution before the final raw JSONL/summary are written. The formal protocol forbids treating such a run as valid; before formal authorization, the runner must be changed to preserve a machine-readable failure record and stop without publishing a coverage decision. Artifact download/re-hash and post-download validation also remain outstanding. Formal execution remains disabled.


## 8. Downloaded-artifact independent review (engineering smoke)

GitHub Actions Run #23 (`50611685318`, commit `af6067edf20deff468ec047239bbe0ad8d4e5327`) completed SUCCESS: compile, five-replicate-per-cell smoke, in-workflow validator, and artifact upload all passed; the formal job was SKIPPED.

Artifact `17360531082` was downloaded after the run. The downloaded ZIP SHA-256 was `1d4496ea29cd847004e592749b5091d11b313fbd56cd7ef7df719e1e5447d167`, matching GitHub's artifact digest. The archive contained exactly `rows.jsonl`, `summary.json`, and `validation.json`. An independent post-download script checked all 30 rows, six cells, deterministic data seeds, all four coverage booleans reconstructed from interval endpoints and analytic truths, and candidate target interval endpoint formulas; it found zero discrepancies. The in-artifact validator reported `VALIDATED_COMPLETE_AND_RECOMPUTED`, with 30 unique keys and no formal coverage decision.

This completes post-download review for the engineering smoke artifact only. It does not test the formal 30,000-row run, does not independently rederive the Gaussian analytic truths from the DGP parameters, and does not resolve failure-row persistence. Earlier runs #17 and #19 failed because the validator test fixtures had not yet been extended with the newly required endpoint/seed fields; those failures were inspected and the fixtures corrected. Run #23 is the first passing CI run after those corrections.


## 9. Failure-safe replicate checkpointing (implemented; Run #38 passed)

The pilot now exposes a per-replicate callback and a mutable progress marker. The dedicated runner appends each completed replicate record to `partial_rows.jsonl` before proceeding. The progress marker identifies the active cell, replicate index, deterministic data seed, and whether an exception occurred during replicate execution or later runner summarization.

If any exception escapes the pilot or runner:
- execution stops immediately; no retry, resume, replacement seed, or later replicate is attempted;
- the runner writes `failures.json` with the exact active cell/replicate/seed, exception class and message, requested settings, and partial-row count;
- it writes a summary with status `FAILED_INCOMPLETE_NO_COVERAGE_DECISION`, empty results, and a null coverage gate;
- the normal `rows.jsonl` final-result file is not written, and the process exits nonzero;
- a separate failure-artifact validator checks consistency between the failure manifest, partial JSONL, and failed summary, and rejects any published coverage decision;
- both smoke and formal workflow jobs upload their artifact directory under `if: always()`. A formal failed-run validator still exits nonzero after producing its diagnostic validation JSON.

The checkpoint contains only fully completed replicate records; the failing replicate is identified separately and is never represented as a successful row. Partial records are diagnostic evidence only and cannot be passed as a complete coverage artifact. The smoke workflow remains the only automatically triggered execution; the formal job still requires an explicit `workflow_dispatch` with `run_formal=true`.

A deterministic injected-failure contract test checks preservation of a completed replicate, exact failure position/seed, nonzero runner exit, and absence of a coverage decision. GitHub Actions Run #38 (`50612989690`, code/test commit `e3f13b0cb2c229a416dae9b6c7637b4bfed52b9a`) passed: all nine contract tests, five-replicate-per-cell smoke, normal complete-artifact validation, and artifact upload succeeded; the formal job was SKIPPED. Artifact `17360736676` has SHA-256 `4369570261124d40f25cb2cbf1ad9b7b49f69dd868fc1d626bbd6c2210dc1ea4`. The CI test exercised an injected exception through the runner's failure-artifact path; the regular smoke itself completed normally. This verifies the failure persistence contract in unit/contract tests and the normal workflow path, but it is not a real 30,000-replicate failure injection or formal study.


## 10. Independent Gaussian analytic-truth derivation (Run #45 passed; downloaded artifact rechecked)

A separate module, `experiments/causal_transportability/analytic_truth_audit.py`, now derives the frozen source ATE, target ATE, and population RBF-MMD without calling the original `gaussian_ate` or `gaussian_rbf_mmd` helpers to produce the independent values.

For a zero-mean Gaussian vector \(X\sim N(0,\Sigma)\), diagonalizing \(\Sigma\) gives the quadratic Gaussian integral

\[
Q(\Sigma,s)=\mathbb E\left[\exp\left(-\frac{\|X\|^2}{2s}\right)\right]
=\prod_{j=1}^{4}\left(1+\frac{\lambda_j(\Sigma)}{s}\right)^{-1/2}.
\]

Since the planted conditional effect is \(\tau(x)=0.20\exp(-\|x\|^2/(2\ell^2))\), the population ATE is

\[
\operatorname{ATE}(\Sigma,\ell)=0.20\,Q(\Sigma,\ell^2).
\]

For the frozen RBF kernel \(k(x,y)=\exp(-\|x-y\|^2/(2\ell^2))\), independent Gaussian differences have covariances \(2\Sigma_s\), \(2\Sigma_t\), and \(\Sigma_s+\Sigma_t\). Thus

\[
\operatorname{MMD}^2(P_s,P_t)=
Q(2\Sigma_s,\ell^2)+Q(2\Sigma_t,\ell^2)
-2Q(\Sigma_s+\Sigma_t,\ell^2).
\]

The independent module hard-codes the frozen covariance parameters separately, checks that these matrices exactly match the current DGP matrices, then compares all six independently derived truth cells against the original helper outputs with absolute tolerance \(2\times10^{-12}\). The artifact validator also recomputes all three truth fields on every raw row using this independent module; a row whose truth differs is rejected.

Independent numerical values (rounded here for display):

| Scenario | \(\ell\) | Source ATE | Target ATE | Population MMD |
|---|---:|---:|---:|---:|
| moderate | 1 | 0.05403238772024 | 0.05706022332215 | 0.04521452269678 |
| moderate | 2 | 0.12974566659384 | 0.13097742806993 | 0.03681963783004 |
| severe | 1 | 0.05403238772024 | 0.04767665116317 | 0.08627194464922 |
| severe | 2 | 0.12974566659384 | 0.12236235708926 | 0.08520721232899 |
| severe_small_source | 1 | 0.05403238772024 | 0.04767665116317 | 0.08627194464922 |
| severe_small_source | 2 | 0.12974566659384 | 0.12236235708926 | 0.08520721232899 |

A useful structural check is now explicit: `severe_small_source` changes the source sample size, not the source/target population distributions, so its three analytic truths must equal the corresponding `severe` cell exactly (up to floating-point tolerance). The source ATE truth is also scenario-invariant because the source distribution is frozen across all cells.

The first expanded CI attempt exposed a stale synthetic validator fixture that still hard-coded all three analytic truths to zero. The failure was inspected in Run #41 and the fixtures were corrected to call the independent truth function; the earlier failure is retained in the run history rather than hidden. GitHub Actions Run #45 (`50613379022`, tested code commit `d9fbe1b3db130b3d9ff4a198e8983a8d5d4d2210`) then passed: all 12 tests, independent truth audit, 5×6 engineering smoke, row-level artifact validation, and upload; formal job was SKIPPED.

Artifact `17360554575` was downloaded. Its ZIP SHA-256 `77020623e97191c738dfde41eeee50ac5b5c2eb783402aa3470f5b0f1359f37c` matches the GitHub artifact digest. It contains exactly `rows.jsonl`, `summary.json`, and `validation.json`; the summary reports 30 raw rows, six cells, five replicates/cell, and `formal=false`. A separate post-download script independently recomputed source ATE, target ATE, and population MMD for every row (90 truth comparisons): zero mismatches at absolute tolerance `2e-12`. It also confirmed that severe and severe_small_source population truths match exactly, as expected because only sample size changes between those scenarios. The artifact validator reports `VALIDATED_COMPLETE_AND_RECOMPUTED`, and no coverage decision was produced.
