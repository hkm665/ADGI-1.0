# ADGI tokenizer growth-readiness audit (2026-12-31)

## Scope

Static audit of the current research branch `research/oasst1-pair-aware-history-20261231` at HEAD `0cac4ae1bd7939969f2558103f6e2b7747b97dae`.

This is an implementation-readiness audit only. It does not train a model, modify the sampler, change model weights, or claim language-quality improvements.

## Current implementation facts

### 1. Vocabulary sizing is still capped by fixed defaults

- `adgi/native_pretrain.py::build_parser()` exposes `--tokenizer-vocab-size` with a default of **512**.
- The CLI passes that value directly to `ByteBPETokenizer.train(..., vocab_size=...)`.
- `adgi/native_tokenizer.py::ByteBPETokenizer.train()` itself defaults to **2048** and stops when `BASE_VOCAB_SIZE + len(merges) == vocab_size`.
- These are configurable ceilings, not a vocabulary-growth mechanism. Changing 512 to 4096 would only move the ceiling and would not satisfy the open-growth requirement.

### 2. Existing tokenizer is byte-level BPE, not the proposed hierarchical phrase/word/character scheme

- The base vocabulary is four reserved IDs plus all 256 UTF-8 byte values (260 IDs total).
- Training repeatedly merges the most frequent adjacent token pair in the sampled byte sequences.
- Merges can cross whitespace and other textual boundaries because the implementation has no explicit phrase/word boundary policy.
- It provides byte fallback and can round-trip valid Unicode text when the complete encoded sequence is decoded.
- The algorithm is deterministic for a fixed corpus/order/configuration, but it does not explicitly prioritize reusable phrases, then words, then character/byte fallback.

### 3. Token ID stability is only snapshot-local today

- Merge IDs are assigned sequentially from 260 according to the merge list.
- A serialized metadata snapshot can reconstruct the same tokenizer and preserve its IDs.
- There is no public append-only extension operation, vocabulary lineage/fingerprint contract, or compatibility check that proves a later vocabulary preserves every prior ID and byte-piece meaning.
- Retraining merges from scratch can reorder merges and therefore change IDs. It must not be treated as a safe vocabulary upgrade.

### 4. Model embedding expansion is not implemented in the audited model path

- `NativeTransformerConfig.vocab_size` determines both `nn.Embedding(vocab_size, d_model)` and `lm_head(vocab_size, d_model)`.
- Tied embeddings share the same weight at initialization, but the current model constructor has no vocabulary-resize operation.
- A safe extension must expand the shared embedding/output matrix without changing old rows, preserve optimizer/checkpoint compatibility deliberately, and define initialization for new rows. Updating only tokenizer metadata would make newly allocated IDs invalid for the old model.

### 5. Existing tests cover snapshot round-trip, not safe growth

`tests/test_native_tokenizer.py` currently covers:
- Chinese/JSON text round-trip and compression on a tiny repeated corpus;
- deterministic training and metadata reconstruction;
- malformed inputs and merge validation;
- checkpoint loading with a matching BPE tokenizer.

It does not test append-only vocabulary growth, stable old IDs across versions, model/optimizer expansion, cross-boundary merge behavior, held-out compression, or multilingual/Unicode stress distributions.

## Required design boundary

The next implementation must not impose a semantic partition of Token IDs (for example, fixed Chinese/English/verb/noun ranges). Any classifications should remain optional, extensible, overlapping metadata. The shared embedding should learn relationships from data rather than rely on hard-coded language-to-ID mappings.

The tokenizer must support:
1. Phrase/multiword-unit candidates where evidence supports them, then word-level units, with character and UTF-8 byte fallback for all unseen or unsupported material.
2. Exact reconstruction of source text, including whitespace, punctuation, combining marks, emoji, mixed scripts, numbers, code and malformed/unknown lexical units.
3. Append-only growth: all existing IDs and their byte/text meanings remain unchanged; newly learned units receive new IDs.
4. A versioned manifest containing algorithm/version, reserved IDs, parent fingerprint, ordered additions/merges, corpus/sampling fingerprint and integrity hash.
5. Explicit compatibility behavior for checkpoints, inference and optimizer state when vocabulary grows. Old checkpoints must remain loadable with their original tokenizer snapshot.
6. No hard-coded 512/4096 vocabulary ceiling. Resource limits may be explicit and observable (bytes, time, memory, minimum frequency, or a user-selected stop criterion), but must not silently define a permanent representational boundary.

## Joint validation protocol (no model training)

Use the same frozen train/validation document split and compare:
- byte baseline;
- current byte-BPE snapshot as a diagnostic baseline;
- candidate growable tokenizer at multiple *measured* growth checkpoints, not arbitrary claims that one fixed vocabulary size is final.

Stratify examples by:
- English, Chinese, and mixed Chinese/English;
- short, medium, long, and very long text;
- whitespace, punctuation, digits, dates, identifiers, emoji, combining marks and non-Latin scripts;
- code/JSON and natural dialogue;
- frequent phrases, unseen words, novel compounds and deliberately held-out strings.

Report, by stratum:
- tokens per Unicode code point, tokens per UTF-8 byte and tokens per word/whitespace segment;
- median, P90, P95, P99 and maximum encoded length;
- byte fallback rate and unknown rate (unknown must remain zero for supported UTF-8 input);
- exact round-trip rate and first mismatch location;
- train-vs-held-out compression gap;
- growth cost (new IDs, bytes, wall time, peak memory);
- old-ID preservation and old-token decode equivalence after every extension;
- window-budget outcomes using the actual candidate tokenizer, including answer-target density, user/history retention, truncation and target/EOS exactly-once invariants.

Keep the train/validation split fixed across tokenizers. Do not train the Transformer or update weights in this phase. Byte-level results remain a stress baseline and must not be presented as the candidate tokenizer's performance.

## Acceptance gates before integration

- Exact round-trip on all supported Unicode fixtures and held-out strings.
- No old ID changes across any append-only extension.
- Existing checkpoints load with their original tokenizer; incompatible tokenizer/model pairs fail closed.
- Model expansion preserves all old embedding rows exactly and keeps input/output tying correct.
- No fixed vocabulary ceiling; stopping criteria are explicit and reported.
- Candidate improves held-out encoding efficiency without sacrificing rare-word, mixed-language, code, punctuation or Unicode fidelity.
- Pair-aware window tests pass at multiple sequence lengths with no lost, duplicated or multiply-supervised answer targets/EOS.

## Implementation follow-up (2026-12-31)

After the static audit, an initial append-only growth slice was implemented:

- `ByteBPETokenizer.extend()` returns a new tokenizer snapshot with the prior merge table unchanged and additions appended after all existing IDs.
- Tokenizer snapshots now expose a SHA-256 fingerprint covering merge contents and the immediate parent fingerprint. Metadata loading verifies the fingerprint when present.
- `ByteBPETokenizer.train()` now accepts `vocab_size=None`; in that mode it stops when no adjacent pair reaches `min_frequency`. The native pretraining CLI no longer defaults `--tokenizer-vocab-size` to 512; a vocabulary cap is optional and user-selected.
- `ADGINativeTransformer.resize_token_embeddings()` expands input/output vocabulary rows without changing old rows. It keeps tied embeddings tied and can migrate optimizer parameter references plus row-shaped optimizer state when an optimizer is supplied. Without an optimizer argument, callers must rebuild any existing optimizer.
- Regression tests cover append-only ID/byte-meaning stability, deterministic extension, metadata tamper detection, uncapped-by-size training, tied-weight expansion, Adam moment migration and checkpoint save/load after tokenizer/model growth.

The implementation is still a **byte-level BPE growth prototype**, not the proposed phrase-first / word-next / character-or-byte-fallback encoder. It also does not yet provide a complete multi-generation lineage chain, explicit checkpoint migration policy for every optimizer type, or OASST1 multilingual held-out efficiency measurements.

Current cloud test evidence:
- Pair-aware workflow Run 52955546901 on exact HEAD `c5285b5a1df393da593d958b6b3edd94cad4fdbb`: success, 83 tests passed.
- Checkpoint lifecycle and lineage-integrity follow-up tests are included through exact HEAD `cfbabfaa82b98bf1e9381ff791a2e9c5901d24d5`; Pair-aware workflow Run 52955829952: success, 84 tests passed.

No formal model pretraining was started and no sampler or trained weights were changed.

## Research-direction correction and provider compatibility gate (2026-12-31)

A review of the earlier tokenizer research (PR #180 and the V1.0 language-compression roadmap) found that the proposed phrase/word/literal n-gram direction has already been tested as HALC L2-L4. On the alpha66 diagnostic split at matched actual vocabulary 2,048:
- HALC literal n-gram dictionary: 7,927 held-out tokens (0.82137 tokens/CJK character).
- Hugging Face ByteLevel BPE: 5,861 (0.60729).
- SentencePiece BPE: 5,943 (0.61579).
- HALC used 35.25% more tokens than Hugging Face ByteLevel BPE; its JSON dictionary metadata was 133,533 bytes versus 118,044 bytes of training text.

That result rejects the measured HALC L2-L4 implementation as a BPE replacement on that diagnostic corpus. The roadmap explicitly pauses further optimization of the same literal n-gram candidate-mining / dynamic-programming path. Therefore this branch will **not** create another nominally phrase-first tokenizer or relabel the old HALC method as a new candidate. Any future L2-L4 proposal must specify a materially different mechanism and pass a fresh matched held-out test; no such proposal is being claimed here.

The append-only `ByteBPETokenizer.extend()` work should be interpreted as offline creation of a successor snapshot, not permission to mutate a live model's vocabulary during inference. A running checkpoint remains bound to its exact tokenizer snapshot. The model resize helper is an explicit migration/build-time primitive and does not alter this rule.

### Deterministic tokenizer-sample identity

The native pretraining CLI now records `sample_sha256` in `tokenizer_sampling`. The digest is computed over the exact ordered UTF-8 sample sequence using length-prefixed entries, so reordered samples and ambiguous concatenations produce different identities. This complements the existing corpus/split manifest: the checkpoint can now identify both the underlying training split and the exact tokenizer-fitting sample selected from it.

A CLI regression test checks deterministic ordering, order sensitivity, unambiguous framing, and the saved checkpoint metadata field.

### Direct provider fail-closed validation

A gap remained in `NativeTransformerLanguageProvider.__init__`: `from_checkpoint()` checked model/tokenizer vocabulary equality, but callers constructing a provider directly could pass an incompatible tokenizer or one with no declared vocabulary size.

The direct constructor now requires:
- callable `encode()` and `decode()`;
- a declared integer `tokenizer.vocab_size`;
- a declared integer `model.config.vocab_size`;
- exact equality between those vocabulary sizes.

A focused test module covers matching vocabularies, mismatched vocabularies, and tokenizers without a vocabulary-size contract. The pair-aware workflow now compiles the provider and runs this isolated contract suite.

Cloud evidence:
- Provider compatibility gate exact HEAD `12d85932b7dbc816638744c9e697da8f50eb0be6`; Pair-aware workflow Run 52956693197: success; 87 tests passed.
- Tokenizer-sample fingerprint exact HEAD `7f850fdd026a40a48731aa5610ecbd1ffe644ad9`; Pair-aware workflow Run 52957104584: success; 88 tests passed.

Scope note: an intermediate attempt to add the entire `tests/test_native_language_provider.py` suite exposed three failures in existing LCSI/provider fixtures (record-count expectation, LCSI channel budget, and a fake-generation response budget). The two new tokenizer-contract cases passed in that run. Since those failures are outside this tokenizer compatibility change and LCSI is not the current research track, the final workflow runs a dedicated tokenizer-contract test module rather than silently changing LCSI behavior. The broader provider-suite failures remain visible and are not being represented as passed.

No model pretraining, sampler change, or trained-weight update was performed. OASST1 production eligibility remains `NOT_APPROVED`.

## Immutable tokenizer snapshot and generation lineage (2026-12-31)

The tokenizer snapshot surface has been hardened:
- Merge tables and byte-piece tables are stored as tuples; public `merges`, `vocab_size`, `parent_fingerprint`, and `lineage_fingerprints` are read-only properties. Slots prevent accidental addition of mutable public attributes.
- A newly extended snapshot records the full ordered ancestor fingerprint chain, oldest first. Its own fingerprint includes that chain, not just the immediate parent.
- `verify_lineage(ancestors)` checks ancestor count, contiguous generation order, and every exact ancestor fingerprint. This requires the caller to provide the actual earlier snapshots; hashes alone do not prove availability of ancestor contents.
- Metadata loading verifies the chain's structure and the snapshot fingerprint. It still permits pre-lineage legacy snapshots that contain only an immediate parent fingerprint, preserving backward loading. Such a legacy snapshot is explicitly rejected by `verify_lineage()` as not containing a verifiable full chain. Its first newly extended successor starts a verifiable chain from that legacy snapshot, but cannot reconstruct unknown older ancestors.
- Existing base-tokenizer fingerprints remain unchanged when there is no lineage, avoiding unnecessary invalidation of existing base snapshots.

Regression coverage includes public-boundary immutability, three-generation chain verification, tampered lineage rejection, wrong/missing ancestor rejection, legacy parent-only load compatibility, and extension from a legacy snapshot.

Cloud validation:
- An initial run on HEAD `456b3c335513e7a897a2bbe71e92ace300a64e08` found one test assertion expecting the wrong error message for a deliberately non-contiguous ancestor chain. The implementation rejected the chain as intended; the assertion was corrected to match the explicit contiguity error.
- Final exact HEAD `938c09d55aaa9f36beda576d27a753bbebb16f3b`; Pair-aware workflow [Run 52957777886](https://github.com/hkm665/ADGI-1.0/actions/runs/52957777886): success; 92 tests passed.

### Inference checkpoint/tokenizer identity manifest

`NativeTransformerLanguageProvider.checkpoint_manifest` now exposes a compact inference identity:
- manifest schema;
- SHA-256 of the exact checkpoint file;
- model version;
- tokenizer identifier and tokenizer snapshot fingerprint;
- tokenizer/model vocabulary size;
- semantic prompt contract version.

For byte-BPE checkpoints, the tokenizer fingerprint is the verified content-and-lineage digest loaded from checkpoint metadata. The checkpoint digest binds that metadata and the model weights together, so replacing the tokenizer metadata requires a different checkpoint file identity. This is an exposed identity record, not an external signature or remote attestation mechanism.

The checkpoint lifecycle regression test now asserts that the manifest's tokenizer fingerprint and vocabulary size match the exact extended snapshot loaded by the provider, and that its checkpoint SHA-256 matches the provider's checkpoint digest.

Cloud validation:
- Exact HEAD `57e314684f52cd3cab4e819eaab25c7a31a2a5bd`.
- Pair-aware workflow [Run 52958007838](https://github.com/hkm665/ADGI-1.0/actions/runs/52958007838): success; 92 tests passed.

### Checkpoint-level tokenizer snapshot binding

A second checkpoint-level manifest now redundantly binds the exact BPE tokenizer metadata:
- `save_native_checkpoint()` writes `tokenizer_snapshot_manifest` with schema, tokenizer ID, vocabulary size, tokenizer fingerprint, and SHA-256 of the canonical complete tokenizer metadata.
- `load_native_checkpoint()` recomputes this manifest and rejects a checkpoint when its tokenizer metadata no longer matches the saved snapshot manifest.
- Legacy checkpoints without this additional manifest remain loadable; the strict redundant check applies to checkpoints created with the new manifest.
- This detects accidental or partial replacement of tokenizer metadata, including substitution of another valid tokenizer with the same vocabulary size. It is an integrity consistency check, not a cryptographic signature: an actor able to rewrite the entire checkpoint and all duplicated fields can also recompute them. The durable checkpoint store's own immutable object digest/manifest remains the stronger storage identity boundary. The store restore path was inspected: `restore_native_checkpoint_candidate()` restores through `load_native_checkpoint()`, so the new tokenizer snapshot-manifest consistency check also runs on durable-store candidate restores before the candidate is activated.

Regression tests cover both changed merge metadata and substitution by a different valid tokenizer with the same vocabulary size; both are rejected during provider checkpoint loading.

Cloud validation:
- Exact code/workflow HEAD `df11c73586109b8d673577eeeef116464f25128b`.
- Pair-aware workflow [Run 52958359618](https://github.com/hkm665/ADGI-1.0/actions/runs/52958359618): success; 94 tests passed.
- The workflow compile step now explicitly includes `adgi/native_training.py`.

### Inference and audit-record propagation

The inference response now includes the provider's checkpoint_manifest under raw_response. The generic invoke_language_provider() audit serializer retains that nested field in audit.response_body.raw_response, so downstream evaluation consumers can associate a generated draft with the exact checkpoint and tokenizer identity rather than relying only on a model label.

Legacy ByteTokenizer instances have no serialized tokenizer metadata. The provider now derives a stable SHA-256 tokenizer identity from a versioned canonical contract containing the tokenizer ID and vocabulary size. This fills the tokenizer fingerprint field without changing the byte encoding or token IDs. Byte-BPE fingerprints continue to use the verified snapshot content/lineage digest.

Regression coverage verifies:
- deterministic ByteTokenizer identity across provider instances;
- a non-empty 64-character SHA-256 fingerprint;
- manifest equality between provider property and inference response;
- preservation of the exact manifest through the generic inference audit response serialization.

Cloud validation:
- Exact code HEAD 46ed9a22e2aad9768deed7a6aa4eea310813bd46.
- Pair-aware workflow [Run 52960022237](https://github.com/hkm665/ADGI-1.0/actions/runs/52960022237): success; 95 tests passed.

The test exercises audit serialization with semantic-draft validation isolated, because semantic intent validation is an independent contract and is not the subject of this identity-propagation test. This does not claim the minimal synthetic fixture is a valid production intent model.
### Saved multi-turn evaluation report identity

The held-out multi-turn evaluator now writes the complete provider checkpoint_manifest into its top-level provider record, alongside the existing checkpoint digest and prompt contract version. This captures tokenizer ID, tokenizer fingerprint, vocabulary size, model version, checkpoint digest, and prompt contract in the persisted JSON evaluation artifact. Providers that do not expose a manifest retain backward-compatible null metadata.

A regression test checks that the exact manifest is copied into the saved evaluation report. The pair-aware cloud workflow now explicitly compiles scripts/evaluate_native_multiturn_dialogue.py and runs tests/test_native_multiturn_evaluation.py, rather than relying on an unexecuted test file.

Cloud validation:
- Exact code/workflow HEAD 6dc6c4e330aacd4cae7efa317af745b96af49a9e.
- Pair-aware workflow [Run 52960293604](https://github.com/hkm665/ADGI-1.0/actions/runs/52960293604): success; 102 tests passed.

Next: inspect the native pretraining generation evaluator and any other persisted evaluation artifact schemas for the same manifest gap. This is provenance work only; it does not change generation, training, sampling, or model weights.
### Native pretraining generation evaluation identity

The native pretraining generation evaluator now persists a full checkpoint_manifest in its evaluation summary. It binds the checkpoint file bytes with SHA-256 and records model version, tokenizer ID, tokenizer fingerprint, vocabulary size, and prompt contract version. For legacy ByteTokenizer checkpoints without serialized tokenizer metadata, it derives the same stable versioned tokenizer identity used by the inference provider. If model_version is absent, it uses the checkpoint SHA-256 prefix, matching provider behavior.

Compatibility detail: the evaluator now defaults a missing prompt_contract_version to adgi-semantic-frame-v1, matching NativeTransformerLanguageProvider.from_checkpoint(). Explicit checkpoint prompt-contract versions are preserved.

Regression coverage verifies stable identity, checkpoint-byte sensitivity, model-version fallback, prompt-contract default, and explicit prompt-contract preservation.

### Native semantic holdout report identity

The persisted native semantic holdout report now includes the provider's complete checkpoint_manifest alongside the existing checkpoint and dataset digests. This makes the tokenizer identity and prompt contract available when reviewing exact-match results, not merely the checkpoint file hash. Providers without a manifest remain backward-compatible and record null.

The cloud workflow explicitly compiles both native generation and semantic-holdout evaluator scripts and runs their identity regression tests.

Cloud validation:
- Exact code/workflow HEAD e876ea19479bc15fa21e2987d3c110d0688217ee.
- Pair-aware workflow [Run 52961176269](https://github.com/hkm665/ADGI-1.0/actions/runs/52961176269): success; 112 tests passed.
- An intermediate run exposed a stale test expectation (it expected a missing prompt version to remain null); the test was corrected to assert the provider-compatible default. The final run above includes that corrected regression and passed.

Next: inspect the generic live NLP evaluator's persisted per-case provenance. It can use different provider types, so manifest propagation must be optional and must not invent identity fields for providers that do not expose them. This remains provenance-only.

### Generic live NLP evaluation provenance

The generic live evaluator now extracts an optional checkpoint_manifest from the provider audit record, supporting both a direct audit field and the nested response_body.raw_response.checkpoint_manifest form emitted by native inference audit serialization. It writes the manifest into each turn_trace entry and the persisted per-case result. Other provider types without a manifest retain null; no checkpoint/tokenizer identity is synthesized.

Regression tests cover nested audit extraction, absent-manifest compatibility, and propagation into both turn-level and case-level persisted records. The cloud workflow now compiles scripts/evaluate_nlp_model.py and executes tests/test_nlp_model_benchmark.py.

Cloud validation:
- Exact code/workflow HEAD 99152fd509440c9c6e96fa69d2fb9dc48e8bc460.
- Pair-aware workflow [Run 52961539466](https://github.com/hkm665/ADGI-1.0/actions/runs/52961539466): success; 144 tests passed.

Checkpoint identity propagation is now covered in the native inference response/audit record, saved native multi-turn evaluation, native pretraining generation evaluation, native semantic holdout evaluation, and generic live NLP per-case/turn traces. This closes the currently identified persisted-evaluator manifest gaps; it is not a cryptographic attestation mechanism.

A frozen pilot comparison protocol is now drafted at [reports/adgi-tokenizer-heldout-comparison-protocol-20261231.md](adgi-tokenizer-heldout-comparison-protocol-20261231.md). It separates the current reversible byte/BPE baselines from the not-yet-implemented phrase-first/word-next candidate, fixes the OASST1 tree-level train/validation boundary, and specifies fidelity, compression, latency, memory, storage, and append-only lineage gates. It is a protocol only; no tokenizer experiment was run.

The candidate mechanism is now specified separately in [reports/adgi-open-growth-phrase-tokenizer-design-20261231.md](adgi-open-growth-phrase-tokenizer-design-20261231.md). The proposed Boundary-Aware Phrase Lexicon (BAPL) mines variable-length reversible lexical spans using a net description-length gain criterion, then uses longest-match phrase encoding with byte fallback. It is explicitly separate from Byte-BPE and is still a design proposal. The next safe step is algorithmic unit tests and a synthetic micro-corpus only; full OASST1 fitting remains gated on complexity/memory review and separate authorization.
### BAPL synthetic prototype implementation

Implemented a separate experimental module at `adgi/open_growth_tokenizer.py` with tests in `tests/test_open_growth_tokenizer.py`. It discovers variable-length repeated reversible lexical-span sequences using deterministic non-overlap selection and a net-gain score, then encodes by longest-match trie with UTF-8 byte fallback. Phrase IDs append after reserved/control and byte IDs; snapshots include tokenizer/schema/segmentation identity, phrase bytes, parent fingerprint, and lineage. Existing Byte-BPE code and tokenizer metadata are untouched.

The miner has now been upgraded to a generalized suffix automaton. It has linear state/descriptor storage in the number of lexical spans, resets at each document boundary, and uses KMP scans for exact non-overlapping candidate counts. Candidate phrases are represented compactly during discovery; only the best candidate's occurrence positions are retained. A cumulative `max_mining_work` guard (default 250,000) accounts for automaton construction, clone copying, suffix-link ordering/propagation, candidate materialization, and candidate scans. The complete process is not claimed to be linear-time: suffix-link ordering is currently O(N log N), and scoring many candidates may require repeated corpus scans. The work guard is not a measured wall-clock or peak-memory guarantee. OASST1 fitting remains prohibited pending further review.

Cloud validation:
- Exact code/workflow HEAD `abb3105294e6f029240d808e6174b27eed55f75d`.
- Pair-aware workflow [Run 52964481770](https://github.com/hkm665/ADGI-1.0/actions/runs/52964481770): success; 156 tests passed.
- New synthetic tests cover repeated phrase discovery within/across documents, strict document-boundary isolation, and N-log-N-bounded work on a high-cardinality input.
- Existing synthetic tests cover English/Chinese phrase discovery, unseen mixed-script reconstruction, longest-match, byte fallback, deterministic snapshots, append-only extension, metadata integrity, and mining-work guard.
- Candidate descriptors and best-only occurrence retention reduce peak candidate storage; actual peak RSS still requires measurement.

Remaining gates before OASST1 fitting: randomized brute-force oracle comparison for generalized multi-document occurrence semantics; adversarial peak-RSS profiling; consider linear-time length counting sort instead of current N-log-N suffix-link ordering; exact serialized dictionary-cost accounting; streaming/train-only input audit; realistic candidate-mining and encode/decode latency measurement.

This is not a tokenizer performance result and does not establish improved model learning. No OASST1 tokenizer fitting, held-out comparison, Transformer forward/backward, optimizer step, pretraining, sampler change, or weight update occurred.

## Current decision

**NOT READY for final-tokenizer integration.** The current byte-BPE is a useful reversible baseline, but not yet an open-growth encoding system. The next engineering slice is correctness hardening of the generalized suffix automaton: compare occurrence counts/candidates against a brute-force oracle on randomized tiny multi-document corpora, then measure peak RSS on adversarial synthetic corpora. Only after those pass should we finalize actual dictionary-cost accounting and consider the frozen tokenizer-only OASST1 held-out comparison. No Transformer training. Keep legacy checkpoint compatibility explicit. Do not repeat the rejected HALC L2-L4 literal n-gram approach. Only after a candidate has a materially distinct mechanism and beats standard BPE on a frozen held-out split should it enter the pair-aware window-budget comparison.

No production pretraining was started. No sampler or model weights were changed. OASST1 remains internal research pilot only; production training eligibility remains `NOT_APPROVED`.
