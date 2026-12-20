# CT-EXP-018 Preregistered Paired Coverage Study Protocol

**Status:** preregistered design only; NOT RUN; execution requires a dedicated workflow gate and explicit authorization.
**Candidate status:** NOT ADOPTED. The existing McDiarmid bound remains the fallback.
**Scope:** the six frozen synthetic EXP-010 scenario/bandwidth cells; no changes to their DGPs.

## 1. Research question and estimands

Primary question: under the frozen synthetic DGPs and exact conditional-effect-invariance premise, does the Hilbert empirical-Bernstein candidate attain its prespecified finite-sample coverage targets in every cell, while producing narrower intervals than the existing McDiarmid method?

Per cell, estimate separately:
- candidate MMD upper-bound coverage of the analytic population MMD, nominal 1 - alpha_MMD = 0.975;
- candidate target ATE interval coverage of the analytic target ATE, nominal at least 0.95 under the existing source-ATE plus MMD union-budget construction;
- the corresponding two coverage rates for McDiarmid;
- paired mean target-interval width difference, candidate minus McDiarmid.

Do not collapse the six cells into a pooled estimate. Report every cell separately. Pooled summaries are descriptive only.

## 2. Frozen design

- Cells: the existing three SCENARIOS crossed with RBF bandwidth ell in {1, 2}; preserve their exact definitions and analytic truth calculations from run_hilbert_eb_pilot.py / run_mmd_exp010.py.
- Replicates: 5,000 per cell; 30,000 paired replicate records in total.
- Subsample: 512 observations per domain, sampled without replacement from each generated replicate exactly as in the existing pilot.
- Methods: current McDiarmid and CT-EXP-018 Hilbert empirical-Bernstein candidate, both evaluated on the same generated data and same subsample in each replicate.
- Confidence allocation: alpha_MMD = 0.025; split equally between source and target embeddings for CT-EXP-018. Preserve the existing source ATE alpha allocation and target-interval construction. No post-hoc alpha reallocation.
- Kernel: RBF with the cell's fixed, prespecified bandwidth. No bandwidth selection using evaluation outcomes.
- Replicate seeds: preserve the pilot seed mapping exactly, extending replicate IDs to 0..4,999. Freeze the root seed at 20261220. Each method receives the same paired replicate and subsample.
- Data order: retain RNG-generated order; never sort observations by feature values or residuals.
- Analysis: one run, one frozen code revision, no interim looks, no early stopping, no optional stopping, and no replacement of failed replicates.

## 3. Primary coverage acceptance rules

Use exact one-sided Clopper-Pearson lower confidence limits for each binomial coverage rate. Control family-wise error across the six cells separately for each coverage family by Bonferroni: per-cell one-sided confidence level = 1 - 0.05/6 = 99.1667%. Report raw counts, point estimates, and exact lower limits.

Candidate MMD coverage passes only if the exact lower limit is at least 0.965 in every cell (nominal 0.975 minus a prespecified 1.0 percentage-point Monte Carlo tolerance).

Candidate target ATE coverage passes only if the exact lower limit is at least 0.940 in every cell (nominal 0.950 minus the same 1.0 percentage-point tolerance).

These are finite Monte Carlo acceptance thresholds, not a relaxation of the theorem's nominal confidence level and not proof of future coverage. Failure in any one cell means the candidate fails this study's primary coverage gate. Do not average away a failing cell.

Apply the same reporting and lower-limit calculation to McDiarmid as the paired comparator. McDiarmid results do not waive candidate acceptance requirements.

## 4. Width comparison (secondary, paired)

For each cell, calculate replicate-wise candidate-minus-McDiarmid target interval width. Report mean paired difference, standard deviation, and a two-sided Student-t confidence interval with per-cell alpha = 0.05/6 (Bonferroni; family-wise 95% across the six cells). Negative values favor the candidate. Also report median and 10th/90th percentiles descriptively.

Width is secondary and cannot compensate for a failed coverage gate. Do not choose the smaller of the two bounds per replicate or after inspecting results: post-hoc minimum selection is not covered by the current alpha accounting. The methods remain separate estimators for the comparison.

Any claim of width improvement must be cell-specific and accompanied by its paired interval. If making a single all-cells superiority claim, require the upper endpoint to be below zero in all six cells; otherwise describe the result as mixed or inconclusive. No unplanned subgroup or bandwidth selection.

## 5. Data integrity and failure handling

Each cell must contain exactly replicate IDs 0..4,999 and exactly 5,000 unique records. Validate uniqueness of (cell, replicate), expected cell count, finite candidate outputs, normalized source/target weights, and exact width identity for both methods.

Do not silently drop a numerical failure, non-finite result, exception, or missing replicate. Any such event is a protocol failure: preserve the raw error record, report the failed replicate and stop the acceptance decision. A corrected implementation requires a new frozen code revision and a newly seeded full run; do not selectively rerun only failed seeds.

Upload raw replicate rows, per-cell summary, run provenance (commit SHA, runner blob SHA, root seed, command line, Python and NumPy versions), and an independent artifact-validation report. Verify artifact row counts, seed mapping, analytic truths, and width arithmetic after download.

## 6. Negative controls and causal interpretation

The six primary cells encode exact conditional-effect invariance by construction. Their coverage results are conditional on that planted premise and do not test whether invariance can be inferred from covariate MMD.

Retain the existing zero-MMD / nonzero-effect-drift negative control. It must continue to reject certification when conditional-effect invariance is unaccepted and no finite drift bound Gamma is supplied; the target interval must remain unbounded. If a finite Gamma is supplied, report a sensitivity interval, not a proof of invariance.

Do not count the negative control as one of the six coverage cells. Do not interpret MMD coverage as evidence for source identification, target overlap, effect invariance, or causal identification.

## 7. Pre-run freeze checklist

Before execution, a dedicated CT-EXP-018 workflow must be added and reviewed. The current workflow's run_formal=true gate runs the legacy CT-EXP-010 runner and is not authorized or suitable for this study.

Freeze and record:
1. exact commit SHA and blob SHA for the candidate, DGP, and analysis runner;
2. exact six-cell definitions and analytic truth values;
3. replicate count 5,000/cell, root seed, and deterministic seed mapping;
4. both methods' alpha allocation and interval formulas;
5. Clopper-Pearson implementation and Bonferroni family-wise rule;
6. paired width analysis implementation;
7. raw output schema, artifact validation, and failure policy;
8. workflow dispatch input dedicated to CT-EXP-018, default false.

No formal run is permitted until the dedicated workflow is present, reviewed, and explicitly authorized. Do not repurpose the existing EXP-010 dispatch input.

## 8. Decision table

| Outcome | Decision |
|---|---|
| Both candidate coverage gates pass in all six cells and width comparison favors candidate in all six | Candidate may advance to a separate theorem/assumption and implementation-readiness review; still not automatic adoption. |
| Coverage passes but width is mixed or not improved | Keep McDiarmid as default; candidate remains experimental. |
| Either coverage gate fails in any cell | Reject current candidate configuration; investigate theorem applicability, implementation, and cell-specific behavior before a new preregistration. |
| Numerical/data-integrity failure or missing cell | Study invalid; no coverage or width conclusion. |

## 9. Explicit non-claims

This protocol is a design document, not a result. It does not assert that 5,000 replicates have been run, that coverage has passed, that the candidate is valid outside the frozen DGP, or that CT-EXP-018 is ready for implementation freeze. The candidate remains NOT ADOPTED until all required gates and a separate review are complete.

## 10. Provenance

Prepared after CT-EXP-018 Run #23 (24/24 deterministic tests; paired pilot and 512/1,024/2,048 engineering smoke succeeded). The protocol uses the existing six-cell synthetic design and the currently implemented candidate; it does not modify the runner or launch a simulation.