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
