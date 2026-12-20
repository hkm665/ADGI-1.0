# Signed evidence resolution experiment — 2026-12-20

- Workflow: [Run](https://github.com/hkm665/ADGI-1.0/actions/runs/50640254658)
- Tested revision: `e1a0ae0c83abd352b039d012fe88881c9d09b2dd`
- Artifact: [knowledge-composition-experiment-reports](https://github.com/hkm665/ADGI-1.0/actions/runs/50640254658/artifacts/17370769334)
- Artifact SHA-256: `a469ee46333f549bd335c6f5b5ad290618211c45ea456cb14d9022e2302f1936`
- Workflow conclusion: SUCCESS.

## Results

| Check group | Passed |
|---|---:|
| Evidence resolver: absent, positive, negative, contradiction, corroboration, malformed | 6/6 |
| Existing connective learner + holdout suite after evidence adaptation | 8/8 |
| Missing/conflicting evidence in each of left, right, result slots | 6/6 |
| **Total** | **20/20** |

The resolver has four meaningful outcomes: resolved true, resolved false, unknown (no usable evidence), and conflict (opposing evidence). Unknown and conflict rows are excluded from connective induction; they are never coerced to false. With one of the four truth-pair observations removed or contradicted, the inducer abstains because the truth table is no longer uniquely determined.

## Critical limitation — not yet independent grounding

This is an adapter and evidence-state control experiment, **not** a demonstration that ADGI can discover event truth from raw observations. For this fixture, signed evidence records were generated from the same known Boolean labels used to construct the synthetic truth table. The learner receives evidence records rather than Boolean fields, but the upstream evidence generator still has access to the labels.

Therefore this run validates:
- evidence-state resolution;
- conversion of resolved evidence into the existing learner's input contract;
- abstention on missing/conflicting observations;
- preservation of the prior held-out composition behavior.

It does not validate:
- perception or extraction of facts from raw text/images/sensor streams;
- whether an evidence source is reliable or independent;
- causal/world truth verification;
- probabilistic confidence calibration or belief revision.

## Next experiment

Replace the label-derived evidence generator with a small explicit observation world. Store atomic event observations with provenance and observation conditions; derive each clause's truth by querying those observations, including closed-world versus open-world handling. Then construct connective examples from the derived states. Keep an oracle-only evaluator for scoring, never pass its expected labels into the learner path. This removes the current circular shortcut and is the next real grounding test.
