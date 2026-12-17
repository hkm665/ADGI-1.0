# ADGI artifact persistence and release ledger

This ledger is the durable source-of-truth index for engineering outputs. Chat messages
are not considered storage. A change is considered persisted only when its exact
commit and repository path can be fetched from GitHub.

## Current alpha.89 candidate evidence (2026-12-17)

The active integration branch for the next unified validation pass is `chatgpt/alpha89-unified-runtime-registry-mrke-20261217`. Its latest source changes are uploaded; the exact current head and workflow IDs must be refreshed from GitHub before any merge decision.

| Work item | Durable location | State | Notes |
|---|---|---|---|
| Boundary-safe length-aware packing | PR #140, merged into `chatgpt/release-candidate-alpha89-integration-20261217` | Integrated in candidate | Segment isolation, position reset, exact-once target coverage, cross-document leakage regression. |
| Deterministic epoch sampler and checkpoint resume | PR #142, branch `chatgpt/deterministic-epoch-sampler-rebased-20261217`, head `d8f10fd800045b0a5a850a9041205e03c6e5d7a7` | Uploaded; CI pending | Sampler, checkpoint sampler state, pre-mutation mismatch guard, tests and docs. |
| Bounded long-context runtime and causal-memory integration | Unified branch `chatgpt/alpha89-unified-runtime-registry-mrke-20261217` | Ported into unified candidate; exact-head CI pending | UTF-8 byte limit, per-physical-layer execution hooks, exact source spans, optional LCSI causal-memory injection, atomic failure behavior and source lineage. The real 48-layer benchmark is present; 614,400-byte production-checkpoint measurement remains NOT_MEASURED. Semantic quality and persistent session storage remain unqualified. |
| 48-layer model smoke training | Earlier local smoke artifacts only | Experimental; not release artifact | Small synthetic corpus and short sequence; does not establish language capability. |
| alpha.89 installable package | No release asset yet | Not delivered | Packaging integration exists in candidate history, but final unified candidate must pass release gates first. |
| Trained model weights | No qualified release artifact yet | Not delivered | No production-quality trained model checkpoint is claimed. |
| Immutable version package and atomic registry | Unified branch `chatgpt/alpha89-unified-runtime-registry-mrke-20261217` | Ported into unified candidate; exact-head CI pending | Package verification recomputes base fingerprint digests and binds model checkpoint config/parameter schema/tokenizer metadata to the immutable tokenizer artifact. Registry uses CAS promotion, hash-chained events and crash reconciliation. Hashes provide integrity, not signatures or external authorization. |
| Multi-round knowledge extraction (MRKE) | Unified branch `chatgpt/alpha89-unified-runtime-registry-mrke-20261217` | Ported into unified candidate; exact-head CI pending | Round identity pins source corpus/evidence, prior ledger digest and exact parent checkpoint SHA; later-round transition is checked before model/optimizer state mutation. Semantic extraction quality still requires held-out evaluation. |
| 600 KiB runtime capacity | Unified branch benchmark script | Not yet capacity-verified | Exact 614,400-byte run with real 48-layer model, production checkpoint/tokenizer identity, peak memory and latency still required. The test-double ingress test is not a capacity measurement. |

## Mandatory persistence procedure

1. Before leaving a work stage, commit all source, tests, configuration and documentation
   to a named Git branch in the repository.
2. Record repository, branch, PR, exact head SHA, changed-file list and CI run IDs.
3. Re-fetch every changed file from the exact head SHA. A PR title or local working tree
   alone is not proof of persistence.
4. Merge only after required exact-head workflows pass. Then record merge SHA and verify
   the files again from the candidate branch.
5. For generated wheels, source archives, installers, datasets and model checkpoints,
   upload the actual binary to a durable GitHub Release or Actions artifact. Record
   filename, byte size, SHA-256, producing commit, build command and validation results.
6. Never describe a source commit as a packaged installer, a smoke checkpoint as a trained
   release model, or a passing focused suite as a passing full regression suite.
7. Do not delete temporary build outputs until the durable artifact upload and checksum
   verification have succeeded.

## Release gate

Alpha.89 is not releasable until the unified candidate has: coherent version identity,
reproducible wheel/source build and clean-environment install, complete regression and
Native Transformer workflows, verified 48-layer runtime tests, 614,400-byte capacity
measurement on a declared hardware profile, and separately qualified model artifacts
if model weights are included in the release.
