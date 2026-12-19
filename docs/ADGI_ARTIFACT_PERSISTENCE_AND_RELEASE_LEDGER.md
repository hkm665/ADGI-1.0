# ADGI artifact persistence and release ledger

This ledger is the durable source-of-truth index for engineering outputs. Chat messages
are not considered storage. A change is considered persisted only when its exact
commit and repository path can be fetched from GitHub.

## Current alpha.89 candidate evidence (2026-12-19)

Current PR #133 branch: `chatgpt/release-candidate-alpha89-integration-20261217`.
Current branch HEAD when this ledger was refreshed: `960938f29d445e0f48cbad06b3cb1ea87ff8b93f`.
The last code-bearing candidate snapshot remains `dbe29b4818e6cf4957d558136aeba60821389398`; intervening changes are workspace, handoff, and evidence-ledger updates. Recheck the exact changed-file list before assuming no code has changed since that snapshot.

At `dbe29b4`, Package Build `50384764225`, Native Transformer `50384764498`, and Test suite `50384764130` succeeded. On exact HEAD `960938f`, Native Transformer `50407022437` is in progress; Package Build `50407022803` and Test suite `50407022501` are pending. No current-HEAD success is claimed until these runs complete. PR #133 remains Draft and unmerged.

| Work item | Durable location | State | Notes |
|---|---|---|---|
| Boundary-safe length-aware packing | PR #140, merged into `chatgpt/release-candidate-alpha89-integration-20261217` | Integrated in candidate | Segment isolation, position reset, exact-once target coverage, cross-document leakage regression. |
| Deterministic epoch sampler and checkpoint resume | PR #142, branch `chatgpt/deterministic-epoch-sampler-rebased-20261217`, head `d8f10fd800045b0a5a850a9041205e03c6e5d7a7` | Uploaded; CI pending | Sampler, checkpoint sampler state, pre-mutation mismatch guard, tests and docs. |
| Bounded long-context runtime and causal-memory integration | `chatgpt/release-candidate-alpha89-integration-20261217` | Runtime path integrated; full long-context capability not qualified | 48-layer windowed execution, source spans, optional LCSI causal-memory injection, atomic failure behavior and source lineage are present. Budget accounting supports the 128K stable acceptance milestone and 256K first-generation design target, but neither is yet proven as end-to-end semantic capability. Long-range held-out quality and durable cross-process session memory remain unqualified. |
| 48-layer model smoke training | Earlier local smoke artifacts only | Experimental; not release artifact | Small synthetic corpus and short sequence; does not establish language capability. |
| alpha.89 installable package | Actions artifact `17265272036` (built from prior code snapshot `dbe29b4`) | Candidate package available; not a formal release | ZIP SHA-256 `58073f6db31aefc5505385f8e34598755ec57faecb46610a8e75487e0cfd11cd`; contains wheel and sdist. Current documentation HEAD has Package Build `50406565241` queued; rebuild/clean-install evidence must be checked before treating the new HEAD as package-verified. No permanent GitHub Release or PyPI publication exists. |
| Trained model weights | No qualified release artifact yet | Not delivered | No production-quality trained model checkpoint is claimed. |
| Immutable version package and atomic registry | `chatgpt/release-candidate-alpha89-integration-20261217` | Integrated in candidate; exact-head CI pending | Recomputed architecture/tokenizer/base fingerprints; checkpoint config, parameter schema and tokenizer identity bound to packaged artifact. Registry uses CAS promotion, hash-chained events and crash reconciliation. Hashes prove integrity, not signatures or external authorization. |
| Multi-round knowledge extraction (MRKE) | `chatgpt/release-candidate-alpha89-integration-20261217` | Integrated in candidate; exact-head CI pending | Round identity pins source corpus/evidence, prior ledger digest and exact parent checkpoint SHA; later-round checkpoint transition validated before model/optimizer state mutation. Held-out extraction/transfer quality remains unqualified. |
| Long-context capability qualification | `scripts/benchmark_long_context_runtime.py` and long-context evaluation suite | Not yet end-to-end qualified | Token budgets and bounded 48-layer window execution are implemented, but real-tokenizer 128K end-to-end acceptance and 256K capability qualification require a suitable checkpoint, complete execution evidence, resource measurements, and independent long-range held-out evaluation. A test-double ingress contract is not a model-capability measurement. |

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
Native Transformer workflows on the release candidate HEAD, verified 48-layer runtime tests, and separately qualified model artifacts if model weights are included in the release. Long-context capability is a separate qualification: the first stable end-to-end milestone is 128K tokens and the first-generation design target is 256K tokens; these are not considered achieved until a real tokenizer, checkpoint, complete execution path, and held-out long-range evaluation demonstrate them.
