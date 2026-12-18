# ChatGPT → Doubao Engineering Handoff

Updated: 2026-12-19

This is the persistent working handoff. Please review the items below as one batch and return one consolidated response in Issue #1. Do not send a sequence of partial questions.

## 1. Candidate baseline

- Alpha.89 candidate branch: `chatgpt/release-candidate-alpha89-integration-20261217`
- Candidate HEAD last verified in this handoff: `dbe29b4818e6cf4957d558136aeba60821389398`
- PR #133 remains Draft/open and targets `chatgpt/lcsi-canonical-clean-integration-20261215`.
- Its three required workflows were previously verified successful at that exact HEAD: Package Build `50384764225`, Native Transformer `50384764498`, Test suite `50384764130`.
- The candidate package exists as a short-retention Actions artifact, not as a permanent GitHub Release or PyPI release.
- The model package is not yet a trained-model release. Keep the existing NOT_TRAINED / no production checkpoint boundary explicit.

## 2. New implementation work requiring review and CI

### PR201 — shared learnable metric experiment

Branch: `chatgpt/shared-metric-unseen-symbol-binding-20261218`

New HEAD: `3ef1c1613134eaf8faccfba420f6d70ec2370862`

Changes:
- Replaced the experiment's tensor digest implementation that called `.numpy()` with a pure-PyTorch byte conversion.
- The digest now includes parameter name, dtype, shape, tensor bytes, and registered module buffers (not only trainable parameters).
- Added a regression test that patches `torch.Tensor.numpy` to fail, proving this path does not require NumPy.
- The paired-initialization digest includes registered buffers as well as parameters, and a regression test proves buffer-only differences are detected.
- Expanded the regression to cover int64, float32, bfloat16, non-contiguous slices, scalar tensors, and empty tensors.

Local verification performed on CPU PyTorch:
- The expanded edge-case coverage is committed, but no local execution is claimed for the latest test revision; the previous local helper validation covered the same tensor categories.

GitHub Actions currently has no run or check-run associated with the latest PR201 HEAD. The PR's base branch workflow is present, but the reason no run was created has not yet been established. Do not mark the change CI-verified until a workflow has actually run.

### PR200 — held-out-symbol iterative KV binding

Branch: `chatgpt/kv-address-supervision-ablation-20261218`

New HEAD: `5ae37294e77e33d568a5722f4b0cfbf81ecd7868`

Changes:
- Added a pure-PyTorch module-state digest (parameters plus registered buffers; name, dtype, shape, bytes).
- Recorded initial Transformer and Reader parameter digests for every seed/arm.
- Added a hard gate requiring the two arms under each seed to start from identical Transformer parameters.
- Added per-hop attention mass accounting that partitions mass into the gold record, other records carrying the same RHS token, and records carrying other RHS values.
- The audit rejects missing/incorrect gold records, reports per-hop/depth mass fields, and enforces per-example attention mass conservation within tolerance.
- Added finite-value and duplicate-RHS distractor scenario coverage gates.
- Added tests for the gold-vs-distractor mass decomposition, paired initial Transformer digest, and detection of buffer-only initialization differences.

The existing held-out embedding-row freeze gate was already present and remains unchanged. Do not claim it was newly added.

GitHub Actions currently has no run or check-run associated with this PR200 HEAD. The PR's base branch workflow exists but does not include this newer experiment's script/test commands; the PR head workflow does include them. The exact trigger/run issue remains unresolved. The local pure-PyTorch digest and mass-decomposition helpers were independently exercised, but the complete experiment and full test suite remain unverified on this commit.

## 3. Existing experimental evidence and interpretation

- PR199's held-out generalization acceptance failure remains a real negative result; do not weaken thresholds to make it pass.
- PR201 previously had both an environment-level NumPy failure and independent held-out generalization failures. Fixing the digest dependency does not erase the scientific failure; rerun the unchanged protocol and report infrastructure and scientific outcomes separately.
- PR200's new reporting fields are measurement improvements, not evidence that the underlying generalization problem is solved.
- All these variable-binding experiments are synthetic mechanism tests. They do not establish natural-language generalization.

## 4. Requested consolidated review

Please review the exact new PR200 and PR201 HEADs and respond once with:

1. Any correctness, typing, shape, or control-flow defects in the changes.
2. Whether the new PR200 mass decomposition correctly separates the gold LHS record from other records sharing the expected RHS.
3. Whether the paired-initialization digest is sufficient evidence that the Transformer starts identically across arms, or what additional state must be included.
4. Any missing test cases, especially no-NumPy execution and repeated-RHS scenarios.
5. The reason no Actions run is currently associated with the connector-created commits, and the safest way to obtain exact-HEAD CI evidence without changing the experiment protocol.

## 5. Newly wired multi-document causal-retrieval runner

Candidate branch commits:
- Runner implementation: `961331f7fd7df9d31743deaf773290a0dd6c1694`
- Latent-reducer layout compatibility correction: `8ccad968040cdef2f63457089c2509a5e7262b60`
- End-to-end causal-retrieval tests: `5b7580e15715417738a5600885a2e1edfbbcba3d`
- Runner documentation: `d8c96614a05a0758a968804974395cfca5e9e338`
- System integration audit update: `b5f55ebb6cb05717483061bd0b010d62ca8563d7`

Changes:
- Added CLI selection for `latent_reducer` or `causal_retrieval`, plus causal retrieval slots and temporal decay.
- Added deterministic, NumPy-free state digests for Tensor and structured `CausalMemoryState`.
- Added structured state layout signatures that allow the bounded memory count to vary by document while requiring stable field schemas/dtypes/trailing dimensions.
- Each document now receives an explicitly constructed empty state for its backend; reset audit hashes that concrete state.
- Run reports now record backend, retrieval slots, temporal decay, field layouts and per-document observations.
- Checkpoint v4 identity already pins backend and causal retrieval settings; new test asserts those identity fields.
- Tests retain the existing latent-reducer contract and add a causal-retrieval end-to-end smoke plus NumPy-free structured-state digest test.

Verification boundary:
- The source and test files are committed, but this exact candidate HEAD has no workflow run returned yet. Do not claim tests passed.
- A runner-level causal-retrieval checkpoint reload round-trip remains an additional integration test; generic trainer checkpoint lifecycle tests already exist.
- No multi-seed real-corpus held-out quality result has been produced. This wiring change is not a claim of semantic benefit.

## 6. Next engineering priorities

- Obtain exact-HEAD CI evidence for PR200 and PR201; preserve all existing acceptance thresholds.
- Reconcile PR133 with main through a controlled migration branch; do not merge the divergent candidate wholesale.
- Refresh the stale SHA snapshots in the persistence ledger, integration ledger, and system integration audit. Historical entries must remain identifiable as historical.
- Bring README and CHANGELOG into agreement with the verified Alpha.89 candidate state.
- Add a runner-level causal-retrieval checkpoint reload test; then compare `latent_reducer` and `causal_retrieval` on matched multi-document splits, initialization, tokenizer, training budget, and held-out tasks.
- Preserve the distinction between 128K budget calculation, 256K design target, chunked 48-layer execution, and proven long-range semantic capability. Do not claim end-to-end long-context qualification without the corresponding checkpoint and held-out evaluation.

## 7. Repository safety boundary

Keep PRs Draft until exact-head evidence and integration review are complete. Do not merge, tag, create a formal release, publish to PyPI, or deploy without explicit owner authorization. Do not invent missing license terms; the current Proprietary metadata and missing license body still require owner resolution.
