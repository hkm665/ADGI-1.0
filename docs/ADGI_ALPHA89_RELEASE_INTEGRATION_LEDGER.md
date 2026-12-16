# ADGI 1.0-alpha.89 Release Candidate Integration Ledger

Status: integration branch initialized; no release or deployment.
Created: 2026-12-17
Integration branch: `chatgpt/release-candidate-alpha89-integration-20261217`
Exact parent SHA: `17d7db3598a6b19df8f131a676fe8ac77c87ba28`
Parent branch at creation: `chatgpt/lcsi-canonical-clean-integration-20261215`

## Non-negotiable release contract

- This is one unified source tree, not a package made from an isolated PR snapshot.
- Canonical Transformer base: 48 layers. 80-layer configurations remain research-only.
- Raw context capacity target: 614,400 UTF-8 bytes. Every valid token must participate in all 48 Transformer layers; no shortened-input or skipped-layer acceptance.
- Version target: 1.0-alpha.89 from one canonical version source, but do not stamp or publish until the integrated exact HEAD passes all release gates.
- Software wheel and sdist must install in clean environments. A trained-model package is separate and is not qualified without a real checkpoint and held-out evaluation.
- Checkpoint round-trip must use fresh objects/process semantics and verify identity mismatch rejection before state mutation.
- No PR merge, release, or deployment is implied by this ledger.

## Parent ancestry warning

The chosen parent is the shared base used by PR #71 and PR #90. It is not current `main`.
At the time this ledger was created, comparing `main` (`252a505bab45d05062c34db192658126f63a10c3`) to this parent reported a diverged history (merge base `f92c4c2007ba7f74080f8917818b50a8e76a9a7c`; main 20 commits ahead, parent 1,196 commits ahead).
This branch therefore requires a separately documented mainline reconciliation before any production merge.

## Source inventory and integration disposition

| PR | Exact source HEAD | Scope | Current disposition |
|---|---|---|---|
| #71 | `916ad62bbc6524df9d2970e314858cd3ff0eeb6c` | 48-layer full-context ingress / 600KiB | Candidate foundation; exact-head CI evidence must be rechecked. |
| #87 | `f6c153f034c19c72dfda2b8f8c92f7e9cd8113c8` | Padding-layout invariant chunking | Depends on #71; preserve after conflict review. |
| #89 | `1716c39d5b36d8d0169614cc2da7d11d3876c3e2` | Release-suite contract gaps | Depends on #87; preserve after contract review. |
| #90 | `0604f805a2d2b95ea94e84b042b387d193952c71` | Context/position correctness candidate | CI full-suite and Native passed on exact SHA; compare with #71 before combining. |
| #96 | `8629743a7b309b99508c792e2f33471b545f33a7` | Causal temporal memory runtime | Stacked on #90; full-suite and Native passed on exact SHA. |
| #113 | `a00af118ccc106d9b741a4b009b5f0bfb431ed0a` | Immutable version package manifests | Separate forgetting-monitor ancestry; Native passed; integration conflict review required. |
| #121 | `36b003d4e7cc5bf85ca28ac5febf5184f6b18fac` | Atomic version registry / rollback | Extends #113; Native passed; integrate only after #113 semantics are reconciled. |
| #125 | `ef954d4b3323f5a5a61f27acfed9ec2c02cc2f45` | Causal importance-aware memory retrieval | Depends on #71; mergeability false at inventory time; do not overlay. |
| #126 | `e7bf05ae927f88eaaebb77b52e4a001b0af0248e` | Streaming TBPTT | Depends on #125; Native exact-head run passed; checkpoint round-trip extension from Doubao is separate. |
| #127 | `11ee75dff3c674237787072dd6127036d35ae44d` | alpha.89 package metadata | Based on main; wheel install validation exists only on a different source snapshot; exact-head CI absent. |
| #128 | `87bf55cf2299a4e4a8d3522ca47449322d74c554` | Canonical 48-layer profile | PR closed unmerged; Native exact-head workflow passed. Port only the verified profile/test/doc delta if still needed. |
| #130 | `0ca85f1080fdd47b7413cf9253c6872aee87f7c0` | Tokenizer metadata identity + UTF-8 boundary + benchmark round-trip | Native exact-head CI in progress at ledger creation. |

## Integration actions completed on this branch

- PR #90 exact HEAD `0604f805a2d2b95ea94e84b042b387d193952c71` merged with merge commit `572e2b741848702defe5ab9a32f2864feec5e40b`.
- PR #96 exact HEAD `8629743a7b309b99508c792e2f33471b545f33a7` merged with merge commit `1c0752ae27df54633aea6d1945f97d0d41644e1b`.
- PR #71 was temporarily checked against this branch and reported merge conflicts; its base was restored. It is not integrated.
- PR #130 is not integrated. Its benchmark round-trip + UTF-8 test steps are now passing on its own branch; the overall Native workflow remains in progress.
- PR #128 was closed unmerged; its exact-head Native workflow passed. Its canonical 48-layer profile delta still needs porting/revalidation on this integration tree.
- The release branch has not yet been run through its own complete full-suite + Native matrix after the two merges.

## Known branch conflicts and prohibited shortcuts

- #71 and #90 diverge from the same parent and both touch context/Transformer/workflow code. Do not combine by copying whole files or assuming one subsumes the other.
- #126 and #71 are not a simple ancestor chain at the recorded SHAs; compare reports 41 commits ahead / 6 behind with overlapping native training and causal-memory files.
- #113/#121 have a separate ancestry from the context/TBPTT chain and overlap `native_data.py`, `native_pretrain.py`, `native_training.py`, and the Native workflow.
- #127 is based on main, whose ancestry diverges from the selected integration parent. Port packaging changes after verifying metadata against the integrated tree.
- The 4GB CPU OOM on 2,048-byte and 614,400-byte benchmark configurations is a failed resource-capacity test, not a successful scale test.
- The 1,024-byte checkpoint round-trip is a smoke proof only, not a 600KiB capability claim.

## Acceptance gates (all required on one exact integration HEAD)

1. Resolve and record each source PR as included, ported, superseded, or rejected with commit/file-level rationale.
2. One canonical version source; all exposed version strings and CLI metadata agree on 1.0-alpha.89.
3. Build wheel and sdist; install each in clean isolated environments; import and CLI smoke.
4. Full repository suite and Native Transformer matrix pass on the same exact HEAD.
5. Fresh-object/fresh-process checkpoint round-trip; model, optimizer, scheduler/scaler and trainer state exact; identity mismatch rejected before mutation.
6. 614,400-byte input, 48 layers, activation checkpointing and TBPTT=8 run with peak memory, throughput, loss/gradient and target-coverage telemetry.
7. Held-out capability evaluation and a release manifest with exact SHA, CI run IDs and artifact digests.
8. Only after all gates pass may a release be proposed. No release is authorized by branch creation alone.
