# CT-EXP-017: Prespecified MMD Subsample-Size and Compute/Precision Scaling Audit

**Status:** deterministic analytical scaling audit; no estimator or EXP-010 primary result changed.  
**Scope:** assess whether the existing McDiarmid certificate becomes practically sharper by increasing the independently sampled covariate subset used for empirical MMD. The fixed-kernel theorem and its confidence accounting remain unchanged.

## 1. Decision question

EXP-010 used at most 512 covariates per domain for the empirical MMD V-statistic. The valid McDiarmid correction is therefore determined by 512, not by the full source or target sample sizes. The observed mean MMD upper limits (about 0.407–0.454) were much larger than the analytic population MMD values (about 0.037–0.086).

Rather than adopt the CT-EXP-016 empirical-Bernstein candidate—which did not improve uniformly—this audit keeps the already audited McDiarmid inequality and changes only the prespecified MMD sample size.

For one domain with normalized RBF kernel (k(x,x)=1), the current correction is
[
c(n)=rac{1}{sqrt n}+sqrt{rac{2log(2/alpha_M)}{n}}.
]
For equal source and target subset sizes (n), the total correction to (widehat D) is (2c(n)), and the additional target ATE half-width is (B_	au 2c(n)). With (B_	au=0.20) and (alpha_M=0.025), the values are:

| Per-domain MMD n | One-domain correction | Total MMD correction | Added target ATE half-width |
|---:|---:|---:|---:|
| 512 | 0.175027 | 0.350054 | 0.070011 |
| 1,024 | 0.123763 | 0.247526 | 0.049505 |
| 2,048 | 0.087514 | 0.175027 | 0.035005 |
| 2,400 | 0.080842 | 0.161683 | 0.032337 |
| 4,096 | 0.061881 | 0.123763 | 0.024753 |
| 10,000 | 0.039604 | 0.079208 | 0.015842 |

These are deterministic formula evaluations, not empirical coverage results. The table excludes the random empirical MMD value and source ATE interval width.

## 2. Complexity and memory

The exact biased empirical MMD V-statistic requires within-source, within-target and cross-domain kernel sums. For balanced subset size (n), pairwise kernel evaluations scale as (O(n^2)); blockwise evaluation can keep memory bounded while retaining the same arithmetic order.

Relative to n=512, pairwise work scales approximately as:

| n | Relative pairwise work |
|---:|---:|
| 512 | 1× |
| 1,024 | 4× |
| 2,048 | 16× |
| 2,400 | 21.97× |
| 4,096 | 64× |
| 10,000 | 381.47× |

The concentration correction improves only as (n^{-1/2}), while exact kernel work grows as (n^2). Thus doubling n halves neither the total interval nor the full target interval width; it roughly halves only the MMD correction component while quadrupling kernel work.

For a fixed compute budget, a future implementation may use unbiased incomplete U-statistics or randomized pair sampling, but their estimator range, dependence structure and concentration theorem must be derived separately. They must not inherit the complete V-statistic bound by assumption.

## 3. Interpretation for the current designs

- Moderate/severe: the available source and target covariate counts are 2,400 each. Using all 2,400 instead of 512 reduces the deterministic MMD correction contribution to target half-width from 0.0700 to 0.0323. This is meaningful but does not remove the source ATE radius (about 0.1212 under the current 2,400-unit source design).
- Severe-small-source: source n=700 and target n=2,400. Using all available observations yields source and target corrections (c(700)) and (c(2400)), respectively; the combined added target half-width is approximately 0.0461. The source ATE interval remains the dominant limitation.
- Increasing the MMD subset cannot narrow the source ATE interval. Any future report must decompose width into source-ATE uncertainty and transport-discrepancy uncertainty rather than attributing all width to MMD.

## 4. Recommended next experiment

Do not overwrite the frozen EXP-010 512-subset primary result. Add a separately labelled scaling extension with prespecified per-domain caps 512, 1,024, 2,048 and full available sample (2,400 where available; 700 source in severe-small-source). Use the same synthetic replicate data and fixed kernel/bandwidth, but record each cap as a distinct analysis cell. Keep the McDiarmid formula using the actual selected sample count.

Before a long cloud run:
1. Implement blockwise exact MMD and compare it against the existing implementation on identical arrays.
2. Add deterministic tests for subset sizes, unequal source/target sizes and the exact per-domain correction.
3. Benchmark pairwise kernel counts and wall-clock time at each cap.
4. Verify that sampling indices are selected independently of observed values and fixed by a documented seed schedule.
5. Run a small pilot, then the preregistered 1,000-replicate extension with raw rows and provenance.
6. Independently recompute selected rows, interval endpoints, analytic truth and Monte Carlo uncertainty for coverage.

## 5. Boundaries

This is not evidence that larger subsets will achieve a particular empirical width or coverage. It is an exact scaling calculation for the existing finite-sample correction and a complexity analysis of the current complete-kernel statistic. The target interval still depends on source ATE validity, conditional-effect invariance, a justified RKHS norm cap, fixed kernel selection, and a valid target covariate sampling frame.

CT-EXP-016 remains rejected for adoption. The operative EXP-010 McDiarmid bound is unchanged. EXP-009 remains frozen. Overall implementation readiness remains **NOT READY FOR IMPLEMENTATION FREEZE**.


## 6. CT-EXP-017 implementation status

An isolated utility module now exists at `experiments/causal_transportability/run_mmd_exp010_scaling.py`. It provides deterministic nested, value-independent subsample indices; exact unequal-source/target McDiarmid correction accounting; the added target half-width; complete-kernel pair-count proxy; and prespecified cap generation. Five deterministic tests cover nesting/reproducibility, unequal sizes, monotonic correction/work behavior, reference constants and invalid inputs. A separate focused GitHub Actions workflow runs only these tests; it does not rerun or overwrite the frozen EXP-010 primary simulation. At the time of this document update, the new workflow result is pending. No 1,000-replicate scaling experiment has yet run.


## 7. Focused cloud validation

Dedicated GitHub Actions run 50587260990 completed SUCCESS on the utility/test/workflow commit. Python 3.12.16 compiled the scaling module and ran all five deterministic tests; all passed. This validates only the scaling utility and its arithmetic/indexing tests. It does not validate an MMD simulation, interval coverage or runtime at full sample sizes. The frozen EXP-010 primary runner/artifact was not rerun or modified.


## 8. Blockwise runtime benchmark implementation

The expanded deterministic cloud suite passed on run 50587388827: 7/7 tests, including blockwise empirical MMD equivalence to a naive full-matrix RBF V-statistic (absolute comparison tolerance 1e-12) and the severe-small-source cap path. A separate benchmark runner now measures repeated wall-clock timings for nested sample caps through full available sample sizes (equal 2,400/2,400 and unequal 700/2,400), records median/min/max runtime, empirical MMD, exact pair-count proxy and the McDiarmid-added target half-width, and emits a JSON artifact. Its dedicated Actions run 50587505198 is queued at the time of this update. No timing result is claimed until that run completes. This benchmark is synthetic and runner-specific; it does not measure peak RSS or establish portable performance guarantees.


## 9. CT-EXP-017 runtime benchmark result (cloud)

Actions run 50587505198 completed SUCCESS: focused tests and runtime-benchmark jobs both passed; artifact `ct-exp017-runtime-benchmark` (ID 17349678767) was downloaded and independently inspected. ZIP SHA-256 recomputed locally equals GitHub artifact digest `0f0864fc40629d6a36abc9716dc89732e6935c1b1e11228905c99fde629a76c4`.

| Design / MMD nS,nT | Median seconds (3 repeats) | Added target half-width |
|---|---:|---:|
| Equal 512,512 | 0.00939 | 0.07001 |
| Equal 1,024,1,024 | 0.02892 | 0.04951 |
| Equal 2,048,2,048 | 0.18133 | 0.03501 |
| Equal 2,400,2,400 | 0.20965 | 0.03234 |
| Small-source 512,512 | 0.01018 | 0.07001 |
| Small-source 700,1,024 | 0.02744 | 0.05469 |
| Small-source 700,2,048 | 0.07557 | 0.04744 |
| Small-source 700,2,400 | 0.09881 | 0.04611 |

The full equal-size run is about 22.3x the 512/512 median time on this runner, for an added transport half-width reduction from 0.07001 to 0.03234. In the 700/2,400 case it is about 9.7x the 512/512 timing, reducing the added half-width to 0.04611. The observed 2,048 timing is noisy relative to adjacent sizes, illustrating why three repeats and a single hosted runner do not establish stable performance curves.

This is a runtime feasibility signal, not a coverage experiment or a portable speed guarantee. Peak RSS was not directly measured. It suggests that full available MMD is computationally feasible in a single replicate on this runner, but a 1,000-replicate run would multiply this component substantially; batching/parallelism and full-run budget must be assessed before launch. The frozen EXP-010 primary result remains unchanged.


The exact benchmark JSON is archived in-repository at `experiments/causal_transportability/results/ct-exp017-runtime-benchmark-50587505198.json` (Actions artifact ID 17349678767; ZIP SHA-256 `0f0864fc40629d6a36abc9716dc89732e6935c1b1e11228905c99fde629a76c4`). This makes the measured values reproducible from the repository without relying only on the expiring Actions artifact.


## CT-EXP-017 resumable formal extension implementation

A paired batch runner and integrity-checking aggregator are now in the repository. The formal extension is frozen at 1,000 replicate IDs per scenario/bandwidth, 10 non-overlapping batches of 100, four nested MMD caps per replicate, 24,000 raw rows total. The same generated source trial and target covariates are reused across caps; source/target subsample prefixes are nested and selected independently of observed values using deterministic seed offsets. Each batch emits raw JSONL, a per-batch summary and provenance with SHA-256 digests. The aggregator refuses missing/duplicate batches, digest mismatches, duplicate keys, incomplete replicate sequences or wrong row/group counts; it then reports coverage and Wilson 95% Monte Carlo intervals. Formal batches are gated behind explicit workflow_dispatch input run_formal=true. Ordinary pushes run tests, a five-replicate end-to-end pilot and the timing benchmark, not the formal 1,000-replicate simulation. This preserves the EXP-010 primary artifact and prevents accidental costly execution.


## 10. Batch-runner integration pilot verified

Latest focused workflow run 50587840840 completed SUCCESS: 10/10 deterministic tests passed, the five-replicate end-to-end batch pilot passed, and the runtime benchmark job passed. The pilot artifact (ID 17350845769) was downloaded and independently audited: 120 raw rows, 120 unique scenario/ell/replicate/cap keys, 24 groups with five replicates each, correct batch range [0,5), and matching SHA-256 digests for rows.jsonl and summary.json. ZIP digest independently recomputed as `92d7eb8ce09d998f4c35c524131783a1fbcf8c8d6faf4950e6cc42b00eaa76c3`, matching GitHub artifact metadata. This validates the end-to-end batch writer/provenance path only; five replicates are not inferential evidence and do not substitute for the preregistered 1,000 replicates. The formal 10-batch run remains opt-in and has not been started.


## 11. Aggregator integrity suite passed

Latest CT-EXP-017 Actions run 50588015792 completed SUCCESS at commit 8571a862bb68617693253fba2c294eef00cf1c55. Focused suite: 12/12 tests passed, including a synthetic complete 10-batch fixture (24,000 rows, 24 groups, 1,000 replicates/group) and a deliberate SHA-256 tamper rejection. The five-replicate pilot and runtime benchmark jobs also passed; formal scaling jobs were correctly skipped because this was a normal push, not workflow_dispatch run_formal=true. Pilot artifact ID 17349974835 independently rechecked: 120 rows/120 unique keys, 24 groups×5 reps, row and summary digests valid, ZIP digest `a3b96a097c2e0b32596d05efa3515aa27c1970bfdf5e54fe6fe6dcd2a1b808b5` matching GitHub metadata. This validates the aggregation gate against a synthetic full fixture and validates the real batch writer on a small pilot. It is not the 1,000-replicate statistical result.

## 12. Row-level semantic validation hardening (pending cloud execution)

A follow-up static audit found that the prior aggregator validated the set of observed MMD sample-size pairs and file digests, but did not independently verify each row's `cap_index` against its declared `(mmd_n_source, mmd_n_target)` pair, nor verify that `n_source/n_target` matched the scenario's frozen DGP sizes. This left a semantic-label gap: a batch could carry a self-consistent digest while a row was mislabeled with a different cap index or scenario sample size.

The aggregator has now been hardened to validate, for every raw row: known scenario; preregistered bandwidth; valid cap index; exact scenario source/target sizes; exact cap-index-to-MMD-size mapping; finite interval/MMD numeric fields; ordered source/target intervals; target interval width recomputation; MMD empirical/upper-bound ordering; and consistency of the three coverage flags with the stored interval endpoints and analytic truth. The uniqueness key now explicitly includes `cap_index`. Provenance experiment identity and raw-row count are also checked.

Two regression tests deliberately alter `cap_index` or scenario sample size and then recompute the rows digest, proving that rejection is semantic rather than merely a checksum side effect. These changes are committed and fetched back from the target branch. The current Actions run lookup returned no run for the latest commit, so these new checks are **not yet cloud-validated**; do not extend the earlier 12/12 result to this revision. Formal 1,000-replicate simulation remains unrun and opt-in. Readiness remains NOT READY FOR IMPLEMENTATION FREEZE.

## 13. Analytic-oracle and formula validation; first regression run exposed fixture serialization defect

The aggregator has been extended beyond semantic cell checks. For each row it now independently recomputes source and target Gaussian ATE truths and population RBF MMD from the frozen scenario covariance and bandwidth; verifies source interval endpoints equal estimate ± stored radius; recomputes the McDiarmid MMD upper bound from empirical MMD and actual MMD sample sizes; and recomputes target interval endpoints from the source interval, MMD upper bound and frozen RKHS norm bound. This prevents a digest-consistent artifact from substituting an altered oracle truth or a numerically inflated/deflated confidence bound.

The first Actions run on this extension (50595182623) compiled successfully and ran 16 tests: 14 passed, while the two new tamper tests failed before reaching the aggregator because their JSONL fixture serializer emitted literal backslash-n text instead of newline delimiters. This is a test-fixture defect, not an observed aggregator assertion failure. The serializer was corrected and pushed in commit `de6e4a1b50c6289681e579adc445719e885c620e`; rerun 50595242781 was queued. Until that rerun completes, the analytic-oracle/formula regression suite remains pending cloud validation. The earlier 12/12 result still applies only to its older revision.

## 14. Cloud validation passed for row-semantic and analytic-oracle hardening

Rerun Actions `50595242781` completed SUCCESS. Focused deterministic suite: **16/16 passed** (Python 3.12.16); the four digest-recomputed semantic/formula tamper tests passed, including analytic truth substitution, cap-index mismatch, scenario sample-size mismatch, and MMD upper-bound formula substitution. Runtime benchmark job SUCCESS. Five-replicate end-to-end pilot job SUCCESS; artifact `17352579380`, ZIP SHA-256 `da7e92c74b56afd786258424729ce534cec693218185a20f0ea6c521db8e0e86`. Formal scaling batches and formal aggregation were correctly SKIPPED because this was not a `workflow_dispatch run_formal=true` invocation. Thus the new aggregator checks are cloud-validated, but the pilot remains pipeline evidence only—not coverage or inferential evidence. The 1,000-replicate formal experiment remains unrun; readiness remains NOT READY FOR IMPLEMENTATION FREEZE.

## 15. Batch artifact-to-runner provenance binding (pending cloud validation)

A further pre-formal static audit found that the aggregator previously checked only that all ten batches reported the same `runner_sha256`; a consistently wrong or stale runner digest could therefore pass. The batch writer now records the workflow `GITHUB_SHA` in provenance. The aggregator recomputes the SHA-256 of the batch runner present in its own checkout and requires every batch's `runner_sha256` to match it; when running in GitHub Actions it also requires each provenance `git_commit_sha` to match the aggregator job's `GITHUB_SHA`. A digest-forgery regression test was added. The fixture was aligned to the Actions environment's commit SHA after noticing that GitHub injects `GITHUB_SHA` into test jobs as well. This latest provenance-binding revision is awaiting Actions validation; do not treat it as passed yet.

## 16. Runner/commit provenance binding passed cloud validation

Actions run `50595505677` completed SUCCESS on code commit `df085b9f73a45a98c11da8474585872ff2fd5c66`. Focused suite **17/17 passed**, including `test_uniform_forged_runner_digest_is_rejected`; runtime benchmark SUCCESS; five-replicate pilot SUCCESS. Formal scaling and formal aggregation were correctly SKIPPED because this was a normal push, not an explicit `run_formal=true` dispatch.

Pilot artifact `17353278473`, GitHub ZIP digest and independently recomputed SHA-256 both `31d7a78fdfb55fcc8d40ded902ca6684b598197cc3cfbca6ba4c94cf0986f767`. Independent ZIP inspection: exactly 3 files; 120 raw rows, 120 unique scenario/ell/replicate/cap keys; 24 cells ×5 replicates; batch range [0,5); rows and summary SHA-256 match provenance. Provenance `git_commit_sha` equals the tested code commit. This is pipeline/provenance evidence only, not formal coverage evidence. The 1,000-replicate formal experiment remains unrun; readiness remains NOT READY FOR IMPLEMENTATION FREEZE.

## 17. Source ATE interval formula and randomized-arm audit (cloud validation pending)

A further audit found that the aggregator previously checked only `source_low = estimate - radius` and `source_high = estimate + radius`, with `radius > 0`. A digest-consistent row could therefore alter the radius and endpoints together, changing source and target interval coverage while remaining algebraically self-consistent. The batch writer now records source treated/control counts. The aggregator verifies these counts against the frozen fixed 1:1 allocation and independently recomputes the prescribed sub-Gaussian radius from `BETA`, `ALPHA_SOURCE`, and the scenario's arm counts. A digest-recomputed radius-tampering regression test was added. Actions run `50595856803` is in progress; this revision is not yet cloud-validated. The empirical source point estimate remains a generated statistic, while its declared finite-sample interval radius is now independently checked.

## 18. Deterministic source point-estimate replay (cloud validation pending)

The aggregator now replays the frozen replicate DGP from each row's deterministic seed (`base seed + scenario index + bandwidth offset + replicate`) and recomputes the source randomized ATE estimate and interval endpoints. Replay results are cached by scenario/bandwidth/replicate/seed so the 24 cap rows for a replicate trigger only one source regeneration. The aggregator rejects a source estimate or endpoint that does not reproduce from the frozen seed. A digest-recomputed regression test shifts the source estimate and both endpoints together and must be rejected. This is a deterministic replay integrity check, not an independent implementation of the DGP: it deliberately reuses the frozen `draw_replicate` and `source_ate_interval` functions whose runner code is SHA-256-bound by provenance. The source ATE radius remains independently checked against the analytic concentration formula. Code/test commits `dd8c29c12a02d48936d72430aeff858dc86d75cc` and `d05c4568c2dcfc403af30f422e9da7ec910d5ab8`; cloud validation has not yet been confirmed.

## 19. Source replay CI correction and batch-summary integrity gate (pending)

The first source-replay Actions run `50596029897` failed for two fixture/validation-order reasons, not because the point-estimate tamper test failed: the new digest-recomputed source-estimate tamper test passed; the synthetic fixture had hard-coded source coverage flags, and the radius-tamper assertion was intercepted earlier by replay endpoint validation. The fixture now derives coverage flags from replayed intervals, and the aggregator checks the analytic source radius before replay endpoint equality. A further audit found that batch `summary.json` was digest-checked but its statistics were not compared with raw rows. The aggregator now validates summary cell identity, seed, replicate counts, coverage rates/Wilson intervals and width/MMD means against the raw rows; a digest-recomputed summary-coverage tamper test was added. CI run `50596238465` is pending for the combined revision. Earlier intermediate runs failed due to a missing NumPy import in the test fixture; that import has since been added. No formal 1,000-replicate run has occurred.

## 20. Summary-validation ordering and deterministic replay performance (cloud validation pending)

Run `50596238465` completed with two remaining assertion failures: (i) summary reconciliation ran before raw-row semantic validation, so a deliberately modified MMD upper row was first rejected as a summary mean mismatch rather than by the intended MMD formula gate; (ii) the same ordering masked the source-radius tamper assertion. The underlying row checks were not shown to accept the tampered values; the failure was validation-order/test-observability. The summary check is now deferred until after all row-level invariants for that batch, preserving both checks while making tamper tests exercise their intended gate. Deterministic source replay and fixture generation now use process-level LRU caches so repeated tests do not regenerate identical source trials. Latest code commit `42e06f5850026e659121cc86e79a3f7742a98337`; Actions run `50596491289` pending. Formal scaling remains unexecuted.

## 21. Synthetic fixture coverage assertion correction (CI pending)

The follow-up run `50596491289` reached 20 tests: 19 passed and the complete ten-batch fixture test failed only because the test still asserted target coverage must equal 1.0 in every synthetic cell. The fixture uses a fixed empirical-MMD value and does not guarantee universal target interval coverage; a perfect-coverage assertion was therefore an invalid fixture expectation, not a justified statistical invariant. The assertion is replaced with checks that each reported coverage lies in [0,1] and its Wilson interval contains the observed rate. Row-level tamper tests and batch-summary tamper tests all passed in that run. Formal simulation remains unrun.


## 22. Synthetic fixture correction and workflow gate audit (cloud validation passed)

Actions run `50596620390` completed SUCCESS on commit `c43151755e03c08f9a97917248721f930477e616`. The focused deterministic suite ran **20/20 tests successfully** (Python 3.12.16; 36.418 s); runtime benchmark SUCCESS; five-replicate pilot SUCCESS. The pilot emitted 120 raw rows across 24 cells and uploaded artifact `17354176076` (ZIP SHA-256 `9c81556a932622390e747b80223dd827611f43ec214a4f0729bfa7248e2f8506`). Formal scaling-batches and aggregate-formal-results were SKIPPED, as expected for a push event.

The fixture's invalid universal-100%-target-coverage assertion was replaced with statistical consistency checks: each coverage rate is in [0,1] and the corresponding Wilson interval contains the observed rate. This changes only the synthetic test expectation; it does not change the preregistered DGP, estimator, interval formula, thresholds, or formal acceptance criteria. The row-level tamper gates and summary semantic-tamper gate all passed in this run.

A static review of `.github/workflows/causal-transportability-exp010-scaling.yml` confirms that the 1,000-replicate extension is explicitly opt-in: `workflow_dispatch.inputs.run_formal` is boolean, required, and defaults to false; both the ten-batch matrix and formal aggregator require `event_name == workflow_dispatch && inputs.run_formal`. The matrix contains ten 100-replicate batches with at most five concurrent jobs; aggregation waits for all batch jobs and revalidates their artifacts. This run was a push and therefore provides no formal coverage result. Formal 1,000-replicate execution remains outstanding; readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


## 23. Preregistered seed enforcement (CI pending)

Formal-run audit found that the aggregator previously checked only that all ten batches shared one seed. It did not require that seed to equal the preregistered seed `20261220`; a uniformly changed seed across all batches could pass the cross-batch equality gate if the batch data and provenance were regenerated consistently. The batch runner now exposes `FROZEN_SEED = 20261220` as the default seed constant, and the aggregator rejects any batch whose provenance seed differs from that preregistered value. A regression test changes all ten fixture provenance/summary seeds consistently and expects rejection. This closes a protocol-compliance gap; it does not change the DGP or the seed schedule. Actions runs `50596966064` and `50596969782` are pending. Formal 1,000-replicate execution remains unrun.


## 24. Batch-summary protocol metadata binding (CI pending)

Run `50596972264` completed SUCCESS: focused suite **21/21 passed**, runtime benchmark SUCCESS, and five-replicate pilot SUCCESS (120 rows / 24 cells; pilot artifact `17353804254`). The added uniform alternate-seed tamper test passed, demonstrating that changing every batch seed together is rejected against preregistered seed `20261220`.

A further audit found that batch summary's protocol metadata (`batch_size`, replicate start/stop, `total_replicates`, `alpha_source`, `alpha_mmd`) was not reconciled against the aggregator's frozen design. The aggregator now checks all six fields, and regression tests tamper alpha and replicate-stop while recomputing the summary digest. The seed-tamper test's summary serialization was also corrected to use a real newline. Actions run `50597172075` is queued; these latest changes are not yet CI-validated. Formal 1,000-replicate execution remains unrun.


## 25. CI #40/#41 failure diagnosis and artifact layout hardening (new CI pending)

Actions #40 (50597172075) and #41 (50597175394) failed in the focused suite. Log diagnosis: the new aggregator metadata gate correctly rejected the test fixture because make_fixture() emitted a legacy summary containing only experiment, batch index, seed and groups; it omitted the six fields now required by the frozen protocol. This caused one fixture error and eight downstream assertion-path failures because tests stopped at batch_size before reaching their intended tamper invariant. The failure is a fixture/contract synchronization defect, not evidence that the gate accepts invalid artifacts.

The fixture now emits the same batch size, replicate bounds, total replicate count and alpha values as the frozen design. The aggregator was additionally hardened to require exactly one summary per batch and a flat three-file artifact directory (provenance.json, rows.jsonl, summary.json), rejecting orphan summaries, nested directories and untracked files. Two tests cover orphan summary and nested stray-file rejection. Commits: fixture a92dc81897562e0545300508f9c7f6606d299809; aggregator f79716c6a401408cd78eb9c35715685a2efdd13a; artifact tests 65dd1376e8b2bf75e588974177f5770e0ab2f9d8. Runs #42 and #43 cover earlier commits and remain in progress at documentation time; latest artifact-test commit has not yet been validated. Do not treat #40/#41 as successful. Formal simulation remains unrun.


## 26. Artifact layout CI pass and rerun overwrite policy (latest rerun tests pending)

Actions run #44 (50597386589), head 65dd1376, completed SUCCESS. The focused deterministic suite passed **25/25**; runtime benchmark and five-replicate pilot also succeeded. The pilot/formal distinction remains: this is a five-replicate smoke test, not the preregistered 1,000-replicate result. The formal matrix and aggregator jobs were correctly SKIPPED on push.

A separate rerun audit found that the batch runner silently overwrote any existing rows/summary/provenance files in its output directory. This could hide a previous successful artifact or mix state during an interrupted rerun. The runner now fails closed if any expected artifact already exists unless the caller explicitly opts into overwrite; overwrite is restricted to the known three-file triplet and refuses untracked entries. Added tests cover refusal without opt-in, explicit replacement of a complete triplet, and rejection of untracked entries. Commits: runner b31281cf31cd22301f394914352cd7ffac193234; tests 2aa4fbe236e44925ad786410e8a2b2960e7fe6bc. Runs #45 (50597566582) and #46 (50597578074) are in progress/queued; #46 is the authoritative run for the latest test commit. Formal simulation remains unrun.


## 27. Atomic rerun replacement and immutable workflow-artifact attempt isolation

The batch runner's explicit overwrite path now generates the complete replacement in a sibling staging directory and swaps directories only after successful generation. If simulation fails before the swap, the prior complete artifact directory remains intact. A regression test injects a failure during replicate generation and verifies that all prior artifact bytes remain unchanged. The output directory also rejects non-file entries masquerading as one of the three expected artifact filenames.

The formal workflow now suffixes every artifact name with `github.run_attempt`, including each batch, and downloads only the matching attempt with `merge-multiple: false`. The aggregator requires the exact ten expected top-level batch directories, binds each directory name to its provenance batch index, and binds the namespace to `GITHUB_RUN_ATTEMPT`. This prevents artifacts from separate workflow attempts from being mixed and avoids immutable-name collisions on reruns. GitHub's upload-artifact v4 migration notes state that artifacts are immutable and same-name uploads fail unless the old artifact is deleted/replaced; see https://github.com/actions/upload-artifact/blob/main/docs/MIGRATION.md.

Validation: runner atomic staging commit `1637d4003a48c1b2d34594b490ea866fb9699a1b`; failure-preservation test `82e260a89fd9d51d90f0b811643698d8204c6520`; batch directory entry guard `55421eb7094015e34c2cfd5c32726500e1e0ec8f`; artifact directory identity/root-set checks `2680c957a012df4616d18fdaa94011cbbab8acb0`, `f573ad973c3e1725b80c5e04563221ee85b6b57a`; run-attempt namespace `1a1fbdc649c9930806713c1b1992a8f06566e265`, aggregator `12b1788d2d36110ad11a468495e6fb5d5c97cbed`. Fixture path/glob corrections are in `52649f3e11eefaa2ebc7143c1abde924b75ca4bd`, `82a0ac6449ef00d6b3118eab6e8c78711bbc03c9`, and `c6b873d60c41c6f90c82ec95d152aea6b34cffe8`. Run #47 passed on the atomic runner commit; runs #55 and earlier exposed stale test fixture paths/assertion expectations, now corrected in the latest test commit. Run #59 is the authoritative current validation and remains in progress at this update. No formal 1,000-replicate run has been executed.


## 28. Aggregator raw-row reconciliation audit and latest CI correction

A direct source audit confirms that the final aggregate is recomputed from validated raw rows rather than trusting batch summaries. For every batch, `_validate_batch_summary` independently reconstructs all per-cell counts, coverage rates, Wilson intervals, mean/median target widths, and MMD means from `rows.jsonl`, then compares each recorded summary field. The global aggregator then rebuilds all groups from concatenated raw rows, enforces exact replicate sequences `0..total_replicates-1`, rejects duplicate scenario/ell/replicate/cap keys, and computes final statistics anew. Per-row analytic DGP truth, source ATE interval replay from frozen seeds, MMD upper-bound formula, target interval construction, and coverage flags are also independently checked. Thus summary-vs-raw disagreement is not silently accepted.

Run #60 failed on one test-only defect: the new cross-attempt isolation test used `unittest.mock.patch` without importing `patch`; the log shows 32 tests passed and exactly one `NameError`. No aggregator invariant failed. Added the missing import in commit `8c4dc6f620bacda0de1188fe21dfbb4277bd06be`. Run #61 (`50598331022`) is the authoritative CI for this fix and is pending. Do not mark the gate passed until that run completes.


### Run #61 verification closure

Run #61 (`50598331022`, head `8c4dc6f620bacda0de1188fe21dfbb4277bd06be`) completed SUCCESS. Focused deterministic suite: **33/33 passed**. Runtime benchmark: SUCCESS. Five-replicate pilot: SUCCESS. Formal ten-batch job and formal aggregation remained SKIPPED because this was a push-triggered workflow and `run_formal=true` was not explicitly dispatched. The prior Run #60 failure was the missing `unittest.mock.patch` import; this is now closed by cloud CI. This validates the current code path and pilot, not the formal 1,000-replicate experiment.


### Real GitHub Actions artifact-layout smoke test (verification pending)

Added a push-only workflow smoke path that creates ten minimal batch artifacts independently using the exact production artifact names (`ct-exp017-scaling-batch-{i}-attempt-{github.run_attempt}`), uploads each with `actions/upload-artifact@v4`, downloads them with the production wildcard pattern and `merge-multiple: false`, then asserts the downloaded root contains exactly ten artifact-name directories and each contains exactly the three expected flat files. The smoke jobs are explicitly push-only so a `workflow_dispatch` with `run_formal=true` cannot collide with production batch artifact names in the same run. Runs #62 (`50599279286`, pre-guard smoke revision) and #63 (`50599297509`, guarded current revision) are pending. This tests the real GitHub artifact transport/layout, not scientific rows or the full aggregator.


### Run #63 closes real artifact transport gate

Run #63 (`50599297509`, workflow commit `01fb923d5c853c6323134fe02e754b71892b09a5`) completed SUCCESS. Focused deterministic suite: **33/33 passed** (80.531s); runtime benchmark SUCCESS; five-replicate pilot SUCCESS; all ten artifact upload matrix jobs SUCCESS; download-contract job SUCCESS. The download log confirms `Total of 10 artifact(s) downloaded` and the final assertion printed `verified 10 isolated batch artifact directories`. Each directory had exactly the three flat files and the expected current-attempt name. Formal ten-batch simulation and formal aggregation were SKIPPED by design on push. The real GitHub artifact transport/layout contract is now verified; scientific formal run remains outstanding.


### Run #66: real Actions artifact download passed production Aggregator semantic validation

Run #66 (`50599847838`, commit `4c63292222506260d34eb343ee37baccd988c6f4`) completed SUCCESS. Ten matrix upload jobs each produced a semantically valid miniature batch fixture from the existing `make_fixture(total_replicates=10)` factory and uploaded the matching batch directory. The dependent job downloaded all ten current-attempt artifacts (`Total of 10 artifact(s) downloaded`), verified the exact ten isolated artifact directories and flat three-file contract, then ran the production Aggregator CLI against that downloaded directory. The CLI result was `{"status":"VALIDATED_COMPLETE","raw_row_count":240,"group_count":24,"replicates_per_group":10}`. Thus the real GitHub Actions artifact path now passes both layout and Aggregator semantic validation: provenance, raw rows, batch summaries, exact batch coverage, and final grouping are exercised by the production validator. The deterministic suite also passed **34/34** (80.935s); runtime benchmark and five-replicate pilot passed. Formal `scaling-batches` and `aggregate-formal-results` were skipped on this push event because `run_formal=true` was not dispatched. This is a 10-replicate-per-group semantic smoke test, not the preregistered 1,000-replicate experiment; no scientific conclusion or implementation freeze is authorized by this smoke result.



## 29. Paired replicate-level scaling contrasts (new; CI pending)

A scientific-reporting gap remained after the batch/aggregator integrity gates were closed: the design reuses the same generated replicate and nested covariate-index prefixes across MMD caps, but the aggregate report only emitted separate per-cap coverage and width summaries. Separate marginal summaries do not directly quantify the paired change attributable to increasing the MMD cap.

The production aggregator now additionally emits `paired_scaling_contrasts` for each scenario and bandwidth. Each larger cap is paired to the 512/512 baseline by the exact global replicate ID and reports:
- paired mean reduction in target interval width, with standard error and a pointwise normal Monte Carlo 95% interval;
- paired target-coverage difference, with improved / worsened / unchanged replicate counts;
- paired empirical-MMD reduction and MMD-upper-bound reduction, each with standard error and pointwise normal Monte Carlo interval.

The contrasts are descriptive Monte Carlo summaries, not causal-identification tests or post-hoc claims of statistical significance. Intervals are pointwise and not multiplicity-adjusted; the report explicitly labels this limitation. The existing per-cap Wilson intervals remain the coverage summaries. The change does not alter the DGP, seed schedule, estimators, confidence levels, or acceptance thresholds. A deterministic fixture test checks all six scenario-bandwidth contrast sets, all three non-baseline caps, replicate pairing and interval structure. Commits: aggregator `4192cab92ef6ed68f1fe1080ac8ffc258c4fd468`; test `2c426b4598c73cf41f8a0c0e69a14b39b4b9dc4d`. The latest CI is triggered by these changes; no formal 1,000-replicate scientific result is claimed.


## 30. Interpretation limits of the paired scaling contrast

The new paired contrasts answer the operational question “what changed when this prespecified source/target cap pair was increased on the same replicate?” They do not separately identify the marginal contribution of increasing source MMD sample size versus target MMD sample size: in the equal-size scenarios both grow together, and in the severe-small-source scenario the available cap pairs also change both dimensions between the baseline and later cells. The analytic McDiarmid correction is decomposed by domain in each raw row, but the empirical MMD sampling contribution is not factorially isolated.

Therefore the formal CT-EXP-017 report must not claim that a width or coverage change is caused by source-side growth alone or target-side growth alone. A follow-on factorial experiment would hold one domain's MMD sample size fixed while varying the other, and separately vary both, if domain-specific attribution becomes a research objective. This is a scope limitation, not a reason to alter the frozen CT-EXP-017 cells after seeing results.


## 31. Per-cap coverage versus post-hoc cap selection

Each cap-specific target interval uses the prespecified marginal confidence budget (`alpha_source=0.025`, `alpha_mmd=0.025`) and therefore has its own nominal union-bound coverage claim under the theorem assumptions. The four cap-specific intervals are not automatically a simultaneous 95% confidence family. If a downstream system chooses a cap after inspecting empirical MMD, interval width, coverage, or benchmark results and then presents that selected interval as though it retained unconditional marginal coverage, the selection step is unaccounted for. Any adaptive cap-selection policy must use a separate holdout/selection design or a simultaneous confidence correction. The production aggregate now surfaces this restriction in its limitations and paired-contrast interpretation. The current CT-EXP-017 experiment remains a fixed, prespecified comparison of all caps, not an adaptive selector.


## 32. Explicit effect-drift premise in executable interval construction

A code-level audit found a fail-open default in the generic target interval helper: omitting `drift_bound` silently meant zero drift. That made it possible for a future caller to obtain a finite target interval without explicitly supplying either conditional-effect invariance or a finite drift sensitivity bound. The helper now returns `(-inf, +inf)` when drift is omitted. The frozen exact-invariance synthetic DGP and aggregator replay pass `drift_bound=0.0` explicitly. This preserves current experiment semantics while making the causal premise visible at every finite-interval call site. Tests verify omitted drift is unbounded, explicit zero drift reproduces the previous bound, and positive Gamma expands both endpoints. This change does not add a drift scenario to CT-EXP-017 or alter its frozen DGP; it hardens the theorem/API boundary. Latest CI run #73 pending.


## Verification update: paired-reporting and explicit-drift gates

CT-EXP-017 Run #73 (`50601054562`, commit `3925a8ec6844ceefa7c8f39d9556069c14f43227`) completed SUCCESS after making the aggregator's exact-invariance replay explicitly pass `drift_bound=0.0`. Focused deterministic suite, runtime benchmark, five-replicate pilot, ten artifact-layout upload jobs and artifact-layout-download-contract all succeeded. Formal scaling batches and formal aggregation were skipped as expected on push. The preceding Run #72 failure was caused by the aggregator still omitting Gamma after the helper changed its default to unrestricted drift; the call-site correction resolved it. This validates the paired-reporting tests and explicit drift call path, but it does not run the CT-EXP-017 1,000-replicate formal experiment.
