# ADGI append-only codebook registry and model expansion v0.1

## Problem

A growing natural-language codebook must not invalidate codes already used in
training data, serialized corpora, or model checkpoints. Rebuilding the whole
dictionary and renumbering entries would silently change the meaning of old
sequences.

## Release contract

Each release is immutable and contains:
- a unique release ID;
- a codec version and the existing canonical codebook SHA-256 digest;
- an optional parent release ID and parent digest;
- the full codebook entry set.

A child release is append-only. Every old surface, code, kind, language,
concept ID and admission status must remain identical. New entries must use
both a previously unused surface and a previously unused 32-bit dictionary
code. Existing assignments are never overwritten or reused. A child points to
the exact parent digest, not just a human-readable version string.

The registry validates append-only compatibility and checkpoint binding. A
checkpoint binding records release ID, codec version, codebook digest and
fixed-width code size. Loading with a different digest must be rejected unless
an explicit, separately validated migration is performed.

## Model row expansion

The migration helper expands the sparse dictionary embedding and dictionary
output rows by code identity:
- old rows are located by stable code value, not assumed row position;
- old embedding/output weights and biases are copied exactly;
- special-token and Unicode fallback parameters are copied exactly;
- new dictionary rows retain fresh initialization;
- deletion of an old code is rejected.

This preserves the old model's parameter values for all old code identities.
It does **not** guarantee identical outputs after retraining, and it does not
migrate optimizer moments. The caller must either reset the optimizer or
implement and test an optimizer-state migration keyed by stable code identity.
The Transformer checkpoint must save the new release binding atomically with
the expanded model state.

## Validation

Test file: `tests/test_adgi_codebook_registry.py`

Acceptance checks:
1. valid append-only extension retains all old records and verifies parent digest;
2. code reuse and surface rewrite are rejected;
3. checkpoint digest mismatch is rejected;
4. model expansion copies old embedding/output parameters and shared heads exactly;
5. removal of an old code is rejected.

These tests are added as repository tests. They must be run with the full
project test suite before the feature is treated as merged or production-ready.

## Explicit non-goals

This release registry does not infer that two language-specific surface forms
are interchangeable. It does not merge meanings, rewrite training corpora,
or change the physical 32-bit wire format. It is an append-only identity and compatibility layer.


## Staged activation and old-distribution preservation

Expanded dictionary rows are now registered but inactive by default. The output
head persists an `active_dictionary_mask`; inactive dictionary logits are
masked to negative infinity. If no dictionary codes are active, the dictionary
kind itself is masked. The migration helper activates exactly the parent's
dictionary codes after copying their parameters.

This gives a strict compatibility property during registration:
- kind logits are unchanged;
- every old dictionary logit is unchanged;
- newly added codes have exactly zero conditional probability;
- the old conditional dictionary probability distribution is mathematically
  unchanged before any training or activation (subject to normal floating-point
  kernel tolerances).

Activation is explicit through `set_active_dictionary_codes(...)`. Once new
codes are activated, the conditional softmax support grows and old-code
probabilities can change. Staged activation therefore protects the registration
period; it does not make vocabulary expansion mathematically probability-neutral
after activation. A subsequent calibration/distillation experiment must measure
old-code KL divergence and task retention while learning the new entries.

The model checkpoint must save the output head's persistent activation mask
together with the codebook release binding. Loading a checkpoint with an
incompatible codebook remains an error unless an explicit migration is used.


## Composition-based initialization (experimental)

The registry module now provides
`initialize_new_dictionary_rows_from_composition(...)`. It first verifies the
parent/child release lineage, then segments each newly admitted surface using
the **parent codec only**. This prevents a new expression from explaining
itself through its own newly assigned code.

For each new code:
1. Encode its surface with the parent release (BOS/EOS omitted).
2. Embed those constituent parent codes using the old input embedding.
3. Initialize the new input row with the mean constituent embedding.
4. Initialize the new output row and bias from the mean of constituent
   dictionary output rows. If the composition contains no dictionary codes,
   use the mean old dictionary output row as a neutral fallback (or zeros if
   the parent dictionary is empty).

The helper writes only new rows. Existing embedding/output rows are not changed.
The new code remains inactive after initialization; activation remains a
separate explicit operation.

This is a low-cost warm start, not a claim that the mean is semantically
optimal. It discards constituent order and interaction, and it does not use
corpus context. The next comparison should test mean, position-aware
composition, and context-derived initialization on held-out expression
recognition and old-task retention.


## Adam/AdamW optimizer-state migration

Added `migrate_adam_optimizer_state(...)`. The caller must first construct a
new Adam or AdamW optimizer over the expanded modules with the intended
parameter groups and hyperparameters. The helper matches module parameters by stable module/parameter names.
The embedding and output modules are always included. Every other optimized
module (for example the Transformer encoder) must be passed as an
`additional_module_pairs` triple of `(prefix, old_module, new_module)`.
The helper checks that every parameter in both optimizer parameter groups is
covered by the supplied module pairs and fails closed if any are omitted; it
never silently reports a partial migration as complete.

- Unchanged parameter-state tensors are copied.
- Dictionary embedding rows and dictionary output weight/bias rows are copied
  by stable ADGI code identity, not assumed row position.
- New dictionary rows receive zero first- and second-moment tensors.
- Scalar step counters retain their original device placement (important for
  Adam configurations where the step tensor remains on CPU).
- Unsupported optimizer classes or unknown state tensor shapes fail closed.

This migrates optimizer state, not scheduler state, gradient-scaler state,
parameter-group hyperparameters, or arbitrary custom optimizer metadata.
Those remain the caller's responsibility and must be checkpointed separately.


## Context-derived initialization from natural-language occurrences

Two utilities now define the data path:

1. `extract_expression_context_vectors(parent, child, corpus_hidden_states)`
   accepts raw corpus strings paired with hidden states from the frozen parent
   ADGI model. Hidden states must align exactly with
   `parent.codec.encode_with_offsets(text, add_bos=True, add_eos=False)`.
   For each occurrence of a newly added surface, the helper uses character
   offsets to find all parent-code units overlapping that surface and mean
   pools their contextual hidden states. Overlapping surface occurrences are
   retained. The optional `max_occurrences_per_code` limit is enforced
   across the entire corpus in input order (not reset per document).
   Misaligned sequence lengths are rejected.
2. `initialize_new_dictionary_rows_from_contexts(...)` aggregates those
   occurrence vectors per stable new code (mean or coordinate-wise median)
   and writes only the corresponding new input embedding rows. By default,
   at least two occurrences are required. Missing/rare expressions are
   reported as skipped; non-finite vectors and dimension mismatches fail.

The context vectors must be generated by the **parent model and parent
codebook**, not by a child model that already contains the new code. This
avoids circular self-initialization. The new output classifier rows are not
changed by this helper; they retain their prior initialization and remain
inactive until explicit activation.

This is an executable alignment/initialization interface, not yet a complete
corpus inference pipeline: a caller still needs to run the frozen parent model
over the selected corpus and pass the aligned hidden states. It also does not
prove that contextual initialization improves learning. The experiment must
compare random, mean-composition, position-weighted-composition, and
context-derived initialization with identical training budgets. Measure:
new-expression held-out NLL/accuracy, samples-to-target-quality, old-code KL,
old-task retention, and variance across random seeds. Corpus splits must be
document-disjoint to prevent near-duplicate leakage.

Added tests cover offset-to-hidden-state alignment, multiple occurrences,
misalignment rejection, occurrence thresholds, and preservation of old
embedding/output rows. These tests are authored but have not yet been executed
in a repository test run.


## Context-selectable prototypes for polysemous expressions

A stable ADGI code remains one codebook identity even when its surface has
multiple contextual uses. To avoid averaging incompatible occurrences into a
single vector, the model interface now includes:

- `ContextPrototypeBank`: stores up to K representative parent-model
  occurrence vectors per stable code. It selects a diverse subset with
  deterministic farthest-first selection after canonicalizing input order.
  This is representative selection, not learned clustering.
- `ContextPrototypeBank.forward(codes, context_queries)`: scores a code's
  prototypes against a contextual query using scaled dot-product attention,
  returning the weighted prototype representation and a mask indicating
  whether that code has any prototypes.
- `ContextualCodeEmbedding`: combines the ordinary stable-code embedding
  with the selected contextual representation through a learnable scalar
  gate. Codes without prototypes fall back exactly to their base embedding.

Important integration boundary: `context_queries` must come from an already
contextualized representation (for example, a first Transformer layer or a
separate context encoder). This module is not a drop-in replacement for the
first token embedding lookup, because a context query does not exist before
the sequence has been contextualized. The model integration must therefore
place this refinement at a later layer and preserve the original sequence
positions and code identities.

The prototype vectors are stored as buffers and are not independently trained
by this module. The attention selection is differentiable with respect to the
query and the scalar gate, but prototype construction itself is deterministic.
It does not prove sense disambiguation quality. Required experiments compare
K=1 against K>1 on document-disjoint polysemy examples, measure sense
classification/held-out NLL, and test whether unrelated contexts cause
regressions. A single code still maps to one stable serialized ADGI code;
multiple prototypes are internal model representations, not multiple codes.

Tests added cover distinct context selection for the same code, permutation-
invariant prototype construction, exact fallback for codes without prototypes,
and rejection of malformed vectors or unknown code IDs. Tests are authored;
no CI run is claimed.


## Context prototype representation-space correction

The first prototype-fusion draft added parent-model context vectors directly to
base code embeddings. That was not a justified operation: equal vector width
does not imply equal coordinate systems. The fusion path now includes a
trainable bias-free projection from the context-vector space into the current
code-representation space, initialized to identity as a neutral starting point.
The projection is learned during downstream training; identity initialization
is not evidence that the spaces are already aligned.

The contextual fusion wrapper also preserves exact base-representation fallback
for special codes, Unicode fallback codes, and dictionary codes without
prototypes. The prototype bank itself returns zero/no-prototype for non-dictionary
code families; unknown codes are still rejected by the base code embedding.
Context queries must be floating point and have the same shape as the embedded
code tensor. The bank casts stored prototypes to the query dtype for mixed
precision compatibility.

This remains a refinement operation: callers must supply already contextualized
queries and place the fusion after a context-producing layer. It is not a valid
first-layer embedding replacement. Added regression tests cover mixed code
families, non-positive dimensions, projection/query/gate gradients, and exact
fallback. These tests are authored but have not yet been executed.


## Prototype-bank edge-case hardening

A follow-up review found two edge cases in the prototype bank:
- Repeated identical occurrence vectors could occupy multiple prototype slots,
  creating the appearance of K distinct representatives without adding any
  representational diversity. Exact duplicate vectors are now removed before
  farthest-first selection; the selected prototype count can therefore be less
  than K.
- The standalone bank previously ignored an unknown code in the dictionary-code
  numeric range and returned a zero/no-prototype result. It now rejects such
  unknown dictionary identities. Special and Unicode fallback code families
  still receive the intended no-prototype fallback; the base code embedding
  remains responsible for validating their exact legal ranges.

Regression tests cover both cases. This is input-contract hardening, not a
claim of improved polysemy accuracy.


## Context-prototype runtime input contract

The prototype-bank forward path now fails early with explicit validation when:
- code IDs are not on the same device as the bank's codebook buffer;
- context queries are not on the same device as the prototype buffer;
- code IDs and context queries are on different devices; or
- context queries contain NaN or infinity.

These checks replace opaque downstream tensor/indexing/einsum failures with
stable input-contract errors. They do not automatically move tensors between
devices; callers must place the model buffers, code IDs, and contextual queries
on the same device. Query finiteness is checked before similarity scoring so a
single invalid query cannot silently propagate NaNs through the attention
weights.

Similarity currently remains scaled dot-product attention. It is intentionally
not silently changed to cosine similarity: normalization would remove vector
magnitude information and could change prototype selection semantics. A
separate controlled experiment should compare dot-product and cosine scoring
before any change to the model's default.


## Controlled prototype-count and similarity benchmark

Added `experiments/adgi_model_output/benchmark_context_prototypes.py`.
It compares K=1/2/4 representative slots and scaled dot-product versus
cosine retrieval on a deterministic three-sense synthetic geometry dataset.
Training occurrences and held-out queries are generated from the same
orthogonal sense directions, with deliberately different vector magnitudes.
The bank sees only unlabeled occurrence vectors; synthetic sense labels are
used only by the evaluator to score retrieval. The benchmark reports mean and
standard deviation over seeds, stored prototype-vector bytes (FP32), and
similarity multiply-accumulates per query.

Interpretation boundaries:
- This isolates prototype coverage and similarity-scale behavior; it is not
  natural-language disambiguation accuracy and cannot establish semantic
  understanding.
- Synthetic labels are assigned to selected representatives by their nearest
  training-sense centroid using cosine similarity. This evaluator-only mapping
  is not part of the production model.
- Reported storage counts prototype vectors only. It excludes codebook IDs,
  masks, allocator overhead, checkpoints, and optimizer state.
- Reported arithmetic counts K x d_model similarity products only. It excludes
  prototype selection, tensor movement, normalization, attention weighting,
  Transformer layers, and end-to-end latency.
- Dot product retains magnitude information; cosine removes it. Neither is
  declared universally superior. The benchmark intentionally makes magnitude
  vary across senses to expose this trade-off.
- The script is added but has not yet been executed in the repository runtime.
  Its output must be inspected before drawing even synthetic conclusions.


## Document-disjoint labeled-context evaluation

Added `experiments/adgi_model_output/evaluate_context_prototypes_jsonl.py`
and `tests/test_context_prototype_evaluation.py`.

The evaluator consumes one JSONL occurrence per row with:
- `document_id`: stable source-document identity, used as the indivisible split key;
- `expression` and `code`: one-to-one expression/code mapping;
- `sense_id`: human-reviewed sense label;
- `context_vector`: finite vector exported by a frozen parent/context encoder;
- optional `context_text`: source sentence for audit and annotation review.

A deterministic SHA-256 assignment splits whole documents into train/validation/test
(default 70/15/15). It fails closed if a partition is empty, requires at least
three distinct documents, and never moves individual occurrences across split
boundaries. It reports per-split document, occurrence, and sense counts. The
validation partition is reserved for later selection; initial scores use only
train and test. Expressions without both train/test examples, with unseen test
senses, or with fewer than two training senses are reported as skipped.

For each eligible expression, the evaluator builds K=1/2/4 prototypes from
training vectors only. Prototype labels are assigned by majority sense among
nearest training occurrences; ties are broken lexicographically. Test queries
are scored with dot-product and cosine similarity. Accuracy and macro-F1 are
reported alongside a training-majority baseline, prototype storage, and
similarity arithmetic. This makes it possible to detect whether a multi-prototype
setting actually beats a trivial sense-frequency baseline.

Dataset governance requirements:
- Keep every occurrence from a source document in exactly one partition.
- Deduplicate near-identical or syndicated documents before splitting; document
  IDs must identify the underlying source, not merely a file row.
- Freeze the encoder before exporting vectors. Do not fit normalization,
  dimensionality reduction, or prototype parameters using validation/test data.
- Annotate sense IDs with a written inventory and adjudicate ambiguous cases.
- Preserve source/license/provenance metadata outside the minimal runtime fields.
- Do not use the test set for K, metric, threshold, or encoder selection.
- A single hash split is a first reproducible probe, not a substitute for
  multi-seed or temporal robustness analysis. Small datasets may produce empty
  partitions or missing senses; the evaluator fails or reports skipped groups
  instead of silently leaking data.

The harness and regression tests have been committed, but have not yet been
executed in the repository runtime. No real corpus has been supplied or scored.
This is infrastructure for a valid experiment, not evidence that polysemy
accuracy has improved.


The real-context evaluator also emits an expression-macro aggregate for each
(K, similarity) setting: mean per-expression accuracy and macro-F1, plus the
corresponding majority-baseline metrics. This prevents a frequent expression
with many occurrences from dominating every summary. Individual expression
results remain available so aggregate gains cannot hide regressions on specific
expressions. Malformed non-object JSONL rows are rejected explicitly.


### Curated split manifests and exact duplicate leakage checks

The JSONL evaluator now accepts an optional `split` field on every row
(`train`, `validation`, or `test`). If any row supplies it, all rows must
supply it, and every `document_id` must map to exactly one split. This lets
corpus curators preserve pre-established source/time partitions instead of
relying on a hash assignment. If no row supplies `split`, deterministic
SHA-256 document assignment remains the fallback.

When `context_text` is available, the evaluator normalizes Unicode with NFKC,
case-folds, and collapses whitespace, then rejects exact normalized sentence
duplicates appearing across partitions. This catches direct duplicate leakage,
but it does not detect paraphrases, syndicated rewrites, or semantically near-
duplicate documents; corpus-level deduplication remains necessary. The result
records which split method was used.

Regression tests now cover explicit split preservation, document assignment
conflicts, partial split manifests, and exact normalized sentence leakage.
These tests are authored but remain unexecuted until a repository runtime/CI
run is available.


The occurrence schema may also include an optional `language` tag (default
`und`). Expression identity validation is language-aware: the same written
surface in two languages is not incorrectly collapsed into one lexical entry.
A stable ADGI code must still map to exactly one language/expression pair.


An end-to-end synthetic smoke test now exercises the complete evaluator path:
explicit document assignments, a two-sense expression, prototype construction,
dot/cosine scoring, and comparison against the majority baseline. This test is
a software-path check only; it is not a real-language benchmark and has not yet
been executed in the repository runtime.


## Native ADGI Transformer context encoder and next-code model

Added `adgi/native_code_transformer.py` with two production-package classes:

- `ADGINativeContextEncoder`: consumes 32-bit ADGI code values directly through
  `FixedWidthCodeEmbedding`, adds learned position embeddings, and runs a
  pre-norm PyTorch Transformer encoder. It exposes one hidden state per ADGI
  code position. Causal masking is the default; bidirectional contextualization
  is available for encoder-style representation experiments.
- `ADGINativeCodeLanguageModel`: composes the causal encoder with the joint
  next-code objective. Callers pass shifted ADGI input/target code tensors of
  equal shape. PAD targets are ignored, and non-PAD targets cannot be aligned
  to masked input positions.

The joint objective implementation has been promoted to
`adgi/native_code_objective.py`; the previous experiment module now re-exports
that implementation so production and experiment paths do not drift apart.
The objective models
`P(code|h)=P(kind|h)P(conditional\_code|kind,h)` and averages joint negative
log-probability per active ADGI code position.

The encoder also provides an inference-only `encode_texts` helper. It calls
`FixedWidthNaturalLanguageCodec.encode_with_offsets` on original strings,
runs the native ADGI encoder, and returns code IDs, valid masks, hidden states,
and original character offsets. `pool_character_span` mean-pools the hidden
states overlapping a requested source-character span. This creates a direct
path to export context vectors from ADGI itself without an external language
model and without converting through conventional Token IDs.

Minimal next-code training shape:

```python
input_codes = batch_codes[:, :-1]
target_codes = batch_codes[:, 1:]
result = model(input_codes, target_codes)
loss = result["loss"]
loss.backward()
```

Boundary: this is now a native ADGI Transformer encoder plus a next-code
objective, but it is not yet a complete pretraining system. There is no
corpus-scale data loader, optimizer/scheduler loop, checkpoint orchestration,
distributed training, validation-based model selection, or trained checkpoint
in this change. The span pooling is a simple mean baseline; it does not yet
learn word-order-aware span composition. The encoder architecture and tests
are authored but have not been executed in the repository runtime or CI.
No claim of language understanding, compression gain, or training convergence
is made.


### Native context-vector export bridge

Added `experiments/adgi_model_output/export_native_context_vectors.py`.
Given a validated native checkpoint, codec metadata and human-annotated
occurrence records, the exporter CLI loads the model through
`load_native_code_checkpoint`, then `export_native_context_vectors`:
1. validates the original-text expression span and its stable ADGI code;
2. runs the ADGI-native model's `encode_texts` method;
3. pools only the hidden states overlapping the annotated source span;
4. emits the evaluator's JSONL schema with native context vectors and the
   original document/sense/split annotations.

The exporter rejects an expression that does not map to exactly one registered
ADGI code unit. It does not silently collapse a multi-code span into one code.
Checkpoint loading is intentionally left to the caller until checkpoint
metadata/codebook-lineage validation is implemented; do not load a model
checkpoint against a different codebook release.

Regression tests cover native vector generation, annotation preservation,
span/code mismatch rejection, and invalid split metadata. These tests are
included in the focused GitHub Actions workflow.


### Import-blocker found during CI bootstrap

The first focused CI attempt installed PyTorch successfully but stopped before
the new model tests could import: package initialization eagerly imported
`adgi.induced_language_grounding`, which contained a nested-quote f-string
expression accepted by newer Python grammar but invalid under the workflow's
Python 3.11 runtime. The CJK feature was moved to a local `is_cjk` value
before string formatting, preserving the feature inventory and declared
feature count while restoring Python 3.11 compatibility.

This was a pre-existing package import blocker, not a failure in the new
Transformer implementation. The failing run is evidence of the blocker only;
it does not validate or invalidate the new model tests. A manual
`workflow_dispatch` run is now available from the repository Actions page,
because the integration's later file updates did not produce a new run for
the corrected head. Do not mark the test suite passed until that run completes.


## Native ADGI corpus training pipeline

Added `experiments/adgi_model_output/train_native_code_lm.py`. It accepts a
UTF-8 JSONL corpus containing unique `document_id` and original `text`
fields, plus serialized codec metadata. It encodes each original text directly
with `FixedWidthNaturalLanguageCodec`; no conventional tokenizer is involved.

The pipeline currently provides:
- deterministic SHA-256 content-group train/validation/test splitting, keeping exact NFC/whitespace-normalized duplicate documents in one partition;
- per-document chunking with explicit BOS/EOS context resets, preventing
  cross-document attention and bounding sequence length;
- padded batches and next-code training with AdamW, gradient clipping and
  cosine learning-rate scheduling;
- validation NLL per ADGI code unit, best-checkpoint selection and held-out
  test evaluation after model selection;
- exact split document IDs, a SHA-256 split-manifest digest and a SHA-256
  digest of the original corpus in the report;
- atomic `best.pt` and `last.pt` checkpoints, plus a JSON training report;
- strict resume checks for codebook digest/metadata, model configuration and
  training configuration, with optimizer, scheduler and RNG-state restoration.

Example:

```bash
python -m experiments.adgi_model_output.train_native_code_lm \
  --corpus corpus.jsonl \
  --codebook codebook.json \
  --output-dir runs/native-adgi \
  --epochs 20 --batch-size 16 --d-model 128
```

The JSONL corpus schema is one JSON object per line:
`{"document_id":"doc-0001","text":"Original natural-language text."}`.
The codebook JSON must be produced by `codec.to_metadata()`.

Important limits: the default split is deterministic but not a substitute for
curated source-level duplicate and provenance audits; chunk boundaries reset
context; held-out perplexity is per ADGI code unit and cannot be compared
directly with conventional-tokenizer perplexity. This is a runnable training
pipeline, not evidence that a large-scale corpus has been trained or that
semantic understanding or compression gains have been achieved. Focused
training tests have been added to GitHub Actions and await the next run.


## Compact one-/two-character symbol wire format prototype

Added `adgi/compact_symbol_codec.py`. It separates two concerns that must
not be conflated:

- the stable integer ADGI code remains an internal model identity;
- a separately versioned symbol table maps selected information-unit codes
  directly to literal one- or two-character printable-ASCII strings.

There is no numeric-base conversion and no semantic interpretation hidden in
the symbol assignment. The caller supplies explicit `code -> symbol` pairs.

Mixed widths are decoded by positional framing: consecutive one-character
symbols and consecutive two-character symbols occupy separate blocks. Each
block header declares its width/mode and count, so decoding never searches for
a prefix or guesses where a symbol ends. Unassigned dictionary expressions
and raw Unicode fall back to UTF-8 blocks, preserving exact text.

The stream header includes magic, format version and the full SHA-256 symbol
codebook digest. Symbol metadata is bound to both the lexical codebook digest
and its explicit version string, so identical entries under a different
declared codebook version are not silently treated as the same release. `measure()` reports the complete stream size including the
37-byte stream header and all block headers. Short strings may therefore grow
rather than shrink; only corpus-level measurements can establish a storage
benefit.

This is a wire-format prototype, not yet a replacement for the 32-bit internal
model IDs or the model's training vocabulary. Symbol allocation policy,
frequency optimization, codebook release lineage, and real-corpus compression
benchmarks remain to be established. The fixed-width framing tests are part
of the focused GitHub Actions workflow.


The codec also exposes `measure_corpus(texts)`: it charges every document's
stream header and block framing, then charges both the original lexical
codebook metadata and the compact symbol-table metadata once for the corpus.
It also compares against the existing four-byte fixed-width code stream plus
its lexical codebook metadata. It reports one-character, two-character and UTF-8 fallback
unit counts separately. This is the first measurement level suitable for
judging whether explicit short symbols actually reduce stored bytes across a
corpus; it still excludes filesystem/container metadata and any external
registry storage.


A deterministic `build_frequency_symbol_mapping(codec, frequencies)` helper
now assigns the most frequent observed information units to one-character
symbols first, then uses two-character strings. By default, entries absent
from the frequency map are not assigned symbols, avoiding metadata cost for
unused vocabulary; `include_unseen=True` explicitly opts into assigning them. It enumerates literal symbol
strings from the printable-ASCII alphabet; it does not convert integer codes
to a numeric base representation. When `existing_mapping` is supplied, all
existing assignments remain unchanged and new units consume remaining
one-character slots before two-character slots. This prioritizes append-only
identity stability over globally re-optimizing old assignments after each
extension. Units not assigned a compact symbol remain exactly reversible via
UTF-8 fallback.


### Corpus benchmark entry point

Added `experiments/adgi_model_output/benchmark_compact_symbol_codec.py`.
Given the original-text JSONL corpus and codec metadata, it counts actual
ADGI information-unit occurrences, assigns one-/two-character symbols by
frequency, and emits a report comparing:
- raw UTF-8 source bytes;
- the existing four-byte fixed-width ADGI code stream plus lexical codebook;
- the compact framed stream plus lexical and symbol codebooks.

The report includes reusable `symbol_codebook_metadata`, one-/two-character
assignment counts, calibration and evaluation dictionary-occurrence coverage,
UTF-8 fallback volume, stream/header costs and total corpus storage ratios. It does not claim a compression gain; the ratios are
the result to inspect. Run it with:

```bash
python -m experiments.adgi_model_output.benchmark_compact_symbol_codec \
  --corpus corpus.jsonl \
  --codebook codebook.json \
  --output compact-symbol-report.json
```


For an out-of-sample storage estimate, supply a separate frequency-calibration
corpus with `--frequency-corpus calibration.jsonl`. The benchmark rejects
overlapping document IDs and exact NFC/whitespace-normalized content across
calibration and evaluation corpora. The report separates calibration coverage
from held-out dictionary-symbol coverage. Without this option, frequencies
are fitted on the measured corpus and the result is explicitly in-sample.


### Strict checkpoint loader

Added `adgi/native_code_checkpoint.py`. The loader accepts the native
`best.pt` and `last.pt` schemas, verifies exact lexical codebook metadata
(including version), validates the codebook digest, loads the model state
strictly, and then checks that both the embedding and prediction-head
dictionary-code identity buffers match the supplied codec. Vocabulary size
alone is not accepted as proof of compatibility. This loader is the safe
entry point for native context-vector export and inference.


The end-to-end CLI is:

```bash
python -m experiments.adgi_model_output.export_native_context_vectors \
  --annotations annotated-occurrences.jsonl \
  --codebook codebook.json \
  --checkpoint runs/native-adgi/best.pt \
  --output native-context-vectors.jsonl
```

The loader rejects mismatched codebook versions/digests and mismatched model
dictionary identity buffers before any vectors are exported. The CLI smoke
test uses a small randomly initialized checkpoint only to validate plumbing;
it is not a trained semantic representation result.


For documents longer than the model's positional limit, the exporter now
selects a bounded window in ADGI code-unit space around the annotated
occurrence, converts the window back to its exact source substring, and
revalidates that the target expression retains the same single-code
segmentation. The output records original source offsets and context-window
offsets. If slicing changes the target's segmentation, export fails closed
instead of attaching a vector to the wrong code.


## Training checkpoint release identity binding

The optional append-only release manifest is now connected to both regular and
streaming native training. Supply a JSON file produced from
`CodebookRelease.to_manifest()` using `--codebook-release-manifest`.
The trainer validates that its schema, release ID, parent identity fields,
codec schema/version/digest, and entry count agree with the exact codec.

When supplied, the normalized release binding is recorded in:
- immutable training configuration (so resume cannot silently switch releases);
- every epoch-boundary last checkpoint;
- the best-model checkpoint;
- the training report.

Resume validates the binding before loading model/optimizer state. The strict
native checkpoint loader validates the embedded manifest digest and codec
identity, and the independent report verifier cross-checks the report,
training configuration, and both last and best checkpoints. The evaluation source identity
also includes the registry implementation used by the loader.

Example manifest creation:

```python
import json
from pathlib import Path
from adgi.codebook_registry import create_root_release
from adgi.natural_language_codec import FixedWidthNaturalLanguageCodec

codec = FixedWidthNaturalLanguageCodec.from_metadata(
    json.loads(Path("codebook.json").read_text(encoding="utf-8"))
)
release = create_root_release("adgi-lexicon-2026-12-20-v1", codec)
Path("codebook-release.json").write_text(
    json.dumps(release.to_manifest(), ensure_ascii=False, indent=2) + "\\n",
    encoding="utf-8",
)
```

Then pass `--codebook-release-manifest codebook-release.json` to either
regular or streaming training. Omitting the option preserves compatibility
with existing unregistered-codebook workflows and legacy checkpoints.

Trust boundary: the binding is an integrity/identity contract, not a digital
signature or an external trust anchor. It detects accidental or inconsistent
release changes and prevents a resume from switching the declared release.
It does not prove that a publisher is authorized, nor does a child manifest by
itself prove the full historical parent chain. Parent-chain authenticity
requires independently retained and verified parent manifests or a signed
registry record. Existing checkpoints without this optional field remain
loadable as legacy checkpoints.


## Full native Transformer expansion and explicit code activation

The registry now also has a migration path for the actual
`ADGINativeCodeLanguageModel`, rather than only the earlier standalone
embedding/output-interface modules:

- `migrate_native_code_language_model(parent, child, old_model)` verifies the
  append-only release chain and exact parent code IDs in both the encoder
  embedding and joint objective.
- Every non-dictionary model tensor is copied with exact shape checks.
  Existing dictionary input rows and conditional output rows are copied by
  stable code ID.
- Newly added input rows are initialized from their parent-code composition
  (mean or position-weighted); their conditional output rows are initialized
  from constituent dictionary rows where available.
- Newly added output rows remain inactive. The objective now has a persistent
  `active_dictionary_mask`; inactive codes are excluded from dictionary
  softmax and cannot be accepted as targets until explicitly activated with
  `model.objective.set_active_dictionary_codes(...)`.
- `migrate_native_adam_optimizer_state` migrates Adam/AdamW state by full model
  parameter name. It remaps dictionary-row moments by stable code ID, zeros
  moments for new rows, and requires unchanged optimizer parameter-group
  layout and hyperparameters.

The objective's new activation mask is backward-compatible with older model
state dictionaries: strict loading synthesizes an all-active mask when the
buffer is absent, matching the old behavior for pre-existing checkpoints.

This is still a migration primitive, not an automatic production upgrade.
The caller must decide when new dictionary entries are sufficiently reviewed
and trained to activate. Model weights can be expanded independently from
optimizer state, but exact continued optimization requires calling the
optimizer migration helper with a correspondingly expanded optimizer.
New-row composition is a deterministic warm start, not a learned semantic
equivalence guarantee.


## Transactional native model + optimizer migration

`migrate_native_code_training_state(parent, child, old_model, old_optimizer)`
now composes the model-row expansion and Adam/AdamW state migration into one
in-memory operation:

- The source model and source optimizer are not mutated.
- The destination model is created locally; the destination optimizer is
  reconstructed with the source optimizer's parameter-group ordering and
  options, then its moments are remapped by full parameter name and stable
  dictionary code ID.
- Optimizer-state migration stages all parameter states and commits them to
  the destination optimizer only after every state tensor has validated.
  A late invalid tensor therefore cannot leave a partially populated
  destination optimizer.
- The returned `adgi-native-code-training-migration-v1` manifest records the
  parent/child release IDs and codebook digests, source/destination model
  and optimizer-state SHA-256 digests, a canonical manifest-payload SHA-256,
  and both migration reports.

This transaction is deliberately an in-memory transaction, not a filesystem
transaction. The caller must atomically persist the returned model, optimizer,
and manifest together; the manifest explicitly records this persistence
obligation. It does not silently rewrite an existing checkpoint or upgrade a
production model. A failed operation returns no destination bundle and leaves
the source training state unchanged.

Regression tests cover successful model+optimizer migration, preservation of
source model tensors and optimizer state, release-bound manifest fields,
optimizer group options, and a deliberately corrupted late optimizer tensor
that must fail without committing any destination optimizer state.


## Group-aware corpus scale CI evidence (synthetic only)

The latest paired push/PR workflow runs for commit
`ae1c763c9108b80abf1c1631cc518b9d955d834c` both completed successfully:

- Push run `50626463125`: native-code-model and Windows generation-lock jobs
  succeeded. Scale artifact `17366830872`, 3,687 bytes, SHA-256
  `ee655bf530dd84aa5308156103cf494006fb5f642eb79befb3d0cca90ea79339`.
- Pull-request run `50626467910`: both jobs succeeded. Scale artifact
  `17366512463`, 3,685 bytes, SHA-256
  `2f9c23c4020e44e564671b4588ed23e4959a5eef723e72bb35c85c7715258550`.
- Both workflows passed the bounded-memory streaming trainer/resume tests,
  strict native checkpoint loading, independent training-report verification,
  joint-objective checks, all four scale/replay benchmarks, giant-component
  fail-closed verification, and artifact upload.

The push artifact was downloaded and its ZIP SHA-256 independently matched
the Actions artifact digest. Its five JSON reports record:

| Synthetic input | Preparation | Independent replay | Peak RSS (process high-water) | Peak SQLite file (sampled) | Components / largest component |
|---:|---:|---:|---:|---:|---:|
| 10,000 docs | 5.47 s | 5.30 s | 34.2 MB | 7.80 MB | 5,000 / 2 docs |
| 50,000 docs | 26.79 s | 26.04 s | 34.4 MB | 38.66 MB | 25,000 / 2 docs |
| 100,000 docs | 54.25 s | 52.82 s | 34.5 MB | 77.50 MB | 50,000 / 2 docs |
| 100,000 docs, 5% giant component | 54.50 s | 53.84 s | 34.2 MB | 77.12 MB | 47,501 / 5,000 docs |

Every one of these four reports has `status=VALIDATED`,
`independent_replay_verified=true`, and `input_kind=synthetic_only`. The
separate 1,000-document all-giant-component case has
`status=FAILED_CLOSED_EMPTY_PARTITION`, as expected when one connected
component cannot populate all required partitions. It is not a successful
split and must not be interpreted as one.

These figures are CI-host measurements, not universal capacity guarantees.
RSS is the process high-water mark and SQLite file size is sampled; neither
is a complete peak-memory profiler. Synthetic data does not establish runtime
or leakage behavior on a real private corpus. The v5 pilot runbook and
identity-coverage gate remain prerequisites for real-corpus evaluation.



## Latest transactional-migration CI and refreshed synthetic scale evidence

The transactional model+optimizer migration change is now validated by both
latest workflow runs on the PR head lineage:

- Push run `50627788825`: both `native-code-model` and
  `windows-generation-lock` jobs succeeded.
- Pull-request run `50627820127`: both jobs succeeded.
- The append-only codebook registry and optimizer migration test step passed
  in both workflows. The full native-code-model job also passed the regular
  and streaming trainer/resume, strict checkpoint, independent report,
  provenance/group-aware shard, compact codec, and all synthetic scale steps.

The latest Push scale artifact is `17367430418` (3,696 bytes), with ZIP
SHA-256 `90537f0e81285f6b0c9004e04a0515e13768c92a8e57fc9cb76e29e8255ef726`.
The latest PR scale artifact is `17367270442` (3,689 bytes), with ZIP
SHA-256 `4ce289c6f4a83fa65e93fc19dbb343f80bf3a93f1ecae027911bb6f4e31033b9`.
Both downloaded ZIP hashes were independently recomputed and match the
corresponding Actions artifact digests. Both archives contain the same five
benchmark report cases; measurements below are from the Push artifact:

| Synthetic input | Preparation | Independent replay | Peak RSS (process high-water) | Peak SQLite file (sampled) | Components / largest component |
|---:|---:|---:|---:|---:|---:|
| 10,000 docs | 7.76 s | 7.58 s | 33.9 MB | 7.80 MB | 5,000 / 2 docs |
| 50,000 docs | 39.44 s | 38.77 s | 34.5 MB | 38.61 MB | 25,000 / 2 docs |
| 100,000 docs | 79.19 s | 77.68 s | 34.5 MB | 77.50 MB | 50,000 / 2 docs |
| 100,000 docs, 5% giant component | 79.55 s | 77.76 s | 34.4 MB | 77.12 MB | 47,501 / 5,000 docs |

All four regular scale cases report `status=VALIDATED`,
`independent_replay_verified=true`, and `input_kind=synthetic_only`.
The separate 1,000-document all-giant case again reports
`FAILED_CLOSED_EMPTY_PARTITION`, correctly refusing a split when the sole
connected component cannot populate all partitions.

The two workflow artifacts agree on corpus identities, component counts,
partition counts, and SQLite sizes. Runtime measurements differ between
runners (for example, 100k preparation was 79.19 s on Push and 52.64 s on
PR), so timings are environment/run observations rather than stable
performance claims. These remain synthetic engineering checks, not real
private-corpus validation or a guarantee of production capacity.

