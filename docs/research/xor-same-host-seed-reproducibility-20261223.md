# XOR same-host seed reproducibility: completed four-replica audit

Date: 2026-12-23  
Repository: `hkm665/ADGI-1.0`  
Workflow: **ADGI XOR Same-Seed Reproducibility Audit**  
Run: `51239292049`  
Seed batch: 20261329–20261344 (16 seeds per replica)

## Result

All four replica jobs completed successfully, and each reported:

```json
{"seed_count": 16, "within_runner_exact_all": true}
```

| Replica | Job | Result | First-update trace artifact |
|---|---:|---|---:|
| A | 158271518920 | exact for all 16 repeated seeds | 17625771237 |
| B | 158271519379 | exact for all 16 repeated seeds | 17625592288 |
| C | 158271519237 | exact for all 16 repeated seeds | 17623184964 |
| D | 158271519562 | exact for all 16 repeated seeds | 17625901484 |

The run also uploaded per-replica seed-reproducibility artifacts:

- A: `17624352180`
- B: `17624143735`
- C: `17624207958`
- D: `17624752990`

Thus, 64 replica-seed cases (4 hosts × 16 seeds) passed the same-host repeated-run exactness check. This result is consistent with the earlier first-update forensic finding: repeatability within a given runner can be exact even when pairwise results across different CPU families differ at the first Transformer layer.

## Scope boundary

This establishes exact repeatability for the tested XOR configuration, software image, and host allocations. It does not establish cross-host bitwise reproducibility, generalize to other models or training workloads, or prove that hardware vendor alone causes the observed pairwise differences. It is not evidence that model quality is affected.

## Follow-up

A fresh rerun was triggered by documentation commit `ee560820773f64b9b163008396dcc8370c8e777d`:

- Same-Seed: `51244073241`
- Paired MKL A/B/A: `51244073204`
- MKL conditional: `51244073348`
- First-update forensics: `51244073413`

At the time this note was prepared, these four fresh workflows were still running and had not uploaded artifacts. Their results must be evaluated independently; do not infer their outcomes from run `51239292049`.
