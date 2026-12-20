# ADGI CT-EXP-010 Formal Simulation Results (1,000 Replicates per Cell)

**Status:** completed cloud simulation; descriptive synthetic evidence only  
**Workflow run:** #11 / 50601058072  
**Commit:** `e71ac3cda619213a530d7e62de46f70218910010`  
**Artifact ID:** `17355527218`  
**Seed:** `20261231`  
**Replicates:** 1,000 per scenario-bandwidth cell; 6,000 raw rows total  
**MMD subsample:** 512 per domain  
**Nominal combined interval coverage lower bound:** 95% (`alpha_source=0.025`, `alpha_mmd=0.025`)

## 1. Execution provenance and independent artifact inspection

The EXP-010 workflow completed both focused tests and its 1,000-replicate simulation, and uploaded three files: `ct_exp_010_summary.json`, `ct_exp_010_rows.json`, and `ct_exp_010_cloud_provenance.json`. The provenance identifies the exact commit and runner Git blob. The downloaded ZIP contained exactly those three files; the raw file contained 6,000 records.

Independent artifact checks confirmed:
- exactly 6,000 rows and 6,000 unique (scenario, bandwidth, replicate) keys;
- six expected cells, each with replicate IDs exactly 0..999;
- target interval coverage was 1,000/1,000 in every cell;
- source interval coverage matched the summary values;
- recomputed target interval width identity, source width + 2 * 0.20 * MMD upper bound, agreed with every raw row to floating-point tolerance (maximum absolute error below 1.2e-16).

This validates the uploaded result structure and arithmetic consistency. It does not validate the causal assumptions outside this synthetic DGP.

## 2. Results

| Scenario | RBF bandwidth ell | Source ATE coverage | Target ATE coverage | Mean target interval width | Mean source interval width | Mean empirical MMD | Mean MMD upper bound | Population MMD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| moderate | 1 | 99.9% | 100.0% | 0.4115 | 0.2423 | 0.0729 | 0.4230 | 0.0452 |
| moderate | 2 | 99.8% | 100.0% | 0.4052 | 0.2423 | 0.0572 | 0.4073 | 0.0368 |
| severe | 1 | 99.9% | 100.0% | 0.4238 | 0.2423 | 0.1036 | 0.4537 | 0.0863 |
| severe | 2 | 99.6% | 100.0% | 0.4209 | 0.2423 | 0.0964 | 0.4464 | 0.0852 |
| severe, small source | 1 | 99.8% | 100.0% | 0.6303 | 0.4487 | 0.1039 | 0.4540 | 0.0863 |
| severe, small source | 2 | 99.7% | 100.0% | 0.6275 | 0.4487 | 0.0969 | 0.4470 | 0.0852 |

The empirical MMD upper confidence bound exceeded the analytic population MMD in all 6,000 rows. The target intervals covered the known target ATE in all 6,000 rows. Wilson 95% Monte Carlo intervals for 1,000/1,000 target coverage are approximately [99.62%, 100%]; this is an empirical Monte Carlo interval, not a proof of future coverage.

## 3. Main scientific interpretation

### 3.1 Safety behavior is encouraging under the exact-invariance DGP

The theorem-based interval did not undercover in these six synthetic cells. It remained conservative even when the density-ratio second moment was marked infinite in the severe scenarios. The smaller-source cells show the expected cost of weaker source evidence: source interval width rises from about 0.2423 to 0.4487, and target interval width rises to about 0.63.

### 3.2 Statistical utility is currently weak

The mean MMD upper bound (about 0.407–0.454) is much larger than the corresponding population MMD (about 0.037–0.086). Descriptively, the ratio ranges from about 5.2x to 11.1x across these cells. The MMD correction adds approximately 0.163–0.182 to total interval width; in the equal-source cells, the resulting target interval is about 1.67–1.75 times as wide as the source interval.

Thus the result supports a conservative validity story under the synthetic premises, but it does **not** yet show a practically sharp or decision-useful transport interval. The next research task should study tighter finite-sample MMD upper bounds or alternative valid concentration/calibration approaches without weakening the coverage guarantee. The CT-EXP-017 nested-cap study is relevant to this, but its results must be separately evaluated.

### 3.3 What this experiment does not establish

- The DGP has exact conditional-effect invariance and a known RKHS norm bound. These are planted truths, not properties inferred from observed MMD.
- MMD does not establish source causal identification, target support overlap, effect invariance, or absence of unmeasured effect modifiers.
- All target coverage observed here is conditional on the frozen synthetic model and implementation.
- No real-world, cross-industry, or LLM-integration validation has been performed.

## 4. Workflow gating correction

This run was triggered by a push because the previous EXP-010 workflow ran the formal simulation after every qualifying push. That was an unsafe and unnecessarily expensive trigger policy. The workflow has now been changed so push events run focused tests only; the 1,000-replicate formal-simulation job runs only on an explicit `workflow_dispatch` with `run_formal=true`. The new gate was checked in Actions run #12: focused tests SUCCESS and formal-simulation SKIPPED on push. This gating change does not erase or invalidate run #11; it prevents future accidental formal runs.

## 5. Relation to CT-EXP-017

This is the original CT-EXP-010 1,000-replicate, fixed-512-subsample simulation. It is **not** the CT-EXP-017 MMD subsample-scaling formal experiment. CT-EXP-017's ten-batch 1,000-replicate workflow remains separately gated and has not been run.

## 6. Next research gates

1. Tighten or compare valid MMD concentration bounds while retaining explicit theorem assumptions.
2. Run a prespecified sensitivity grid over finite effect-drift bounds Gamma; when Gamma is absent, the interval must remain unbounded.
3. Add adversarial negative controls where covariate MMD is small but conditional effects drift, to prove the certification gate refuses unsupported transfer.
4. Keep formal runs explicitly gated and distinguish engineering smoke tests, synthetic pilots, and formal Monte Carlo evidence.
