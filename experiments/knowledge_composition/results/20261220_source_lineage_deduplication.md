# Source-lineage deduplication — 2026-12-20

- Workflow: [Run #50652270246](https://github.com/hkm665/ADGI-1.0/actions/runs/50652270246)
- Tested revision: `337cb281381dfb205891791e7368d2286e7a51b8`
- Artifact: [knowledge-composition-experiment-reports.zip](https://github.com/hkm665/ADGI-1.0/actions/runs/50652270246/artifacts/17376039218)
- Artifact SHA-256: `174349b444d4f361440e02ae6c2d73414ef3311faf3c9a6b223be5b113829cc2`
- Workflow conclusion: SUCCESS.
- Source-lineage checks: **7/7**.

## Results

| Check | Result |
|---|---:|
| Two mirrored reports count as one lineage | PASS |
| Independent contrary source remains separately represented | PASS |
| Repeated same-origin reports do not inflate support | PASS |
| Simultaneous disagreement within one lineage abstains | PASS |
| Later same-lineage correction replaces its current vote | PASS |
| Unregistered/forged lineage alias rejected | PASS |
| Future lineage record excluded by as-of query | PASS |
| **Total** | **7/7** |

The test registry supplies upstream lineage IDs. Multiple copies of a report from one known upstream source contribute at most one vote. A same-lineage tie at the latest timestamp is treated as conflict, not resolved by counting copies. A later correction from that lineage supersedes its earlier current vote while preserving both records.

## Limits

This is a synthetic registry test. The experiment does not discover upstream provenance, verify cryptographic origin, establish source independence, or learn source reliability. The deduplication behavior depends on trustworthy lineage metadata supplied to the system.

## Next step

Test concurrent and out-of-order events, deterministic conflict resolution, source reliability calibration boundaries, and retraction propagation through multi-hop derived knowledge. Keep this isolated from production memory until the event-ordering and provenance contract is stable.
