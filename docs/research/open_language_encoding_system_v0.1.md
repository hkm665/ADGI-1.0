# ADGI Open, High-Density Language Encoding System

Status: research specification v0.1 (design only; not an implementation or validated result)

## 1. Purpose

ADGI's tokenizer must not define the boundary of what the model can learn. The encoding system should represent the complete training corpus and unseen text safely, while reducing redundant sequence length and preserving compositional structure.

The ambition to unlock "100x value" is a research ambition, not a claim that token count can be reduced by 100x. It must be decomposed into measurable improvements in representation efficiency, learning efficiency, compute cost, extensibility, and downstream language quality.

## 2. Non-negotiable principles

1. **Open domain:** no closed list of semantic or knowledge categories may determine what can be encoded.
2. **Complete fallback:** every valid Unicode text string must have a deterministic, lossless fallback path. Invalid byte sequences must have explicit, documented error behavior.
3. **Stable identity:** a tokenizer version fixes token IDs and merge/encoding rules. A vocabulary update creates a new version; it must not silently reinterpret old IDs.
4. **Separation of concerns:** lexical segmentation, token identity, semantic learning, and optional metadata are separate layers.
5. **Composition before memorization:** a phrase may be represented as a whole when beneficial, but its subparts and novel combinations must remain representable.
6. **Evidence over intuition:** vocabulary size, token compression, and semantic usefulness are measured on held-out corpora and under equal compute budgets.
7. **No hidden semantic hard-coding:** token IDs do not encode a mandatory ontology, language, domain, or grammatical role.
8. **Reversibility:** exact text reconstruction is a core contract, not an optional quality metric.

## 3. What the current baseline actually does

At the inspected revision, `adgi/native_tokenizer.py` implements deterministic UTF-8 byte-level BPE:

- 4 special IDs plus 256 byte IDs form a 260-ID base vocabulary.
- Each learned merge adds one token whose byte piece is the concatenation of two earlier pieces.
- Merge selection is driven by the most frequent adjacent token pair, with deterministic tie-breaking.
- Encoding applies the learned merge sequence; decoding concatenates stored byte pieces and decodes UTF-8.
- The pretraining CLI currently defaults to vocabulary size 512 and a 200,000-byte tokenizer sample.

This is a valid compact baseline and has universal byte fallback, but it is not yet a broad, high-coverage lexical inventory. Its merge objective is frequency-based; it does not directly optimize information density, compositional reuse, multilingual fairness, or downstream learning quality.

## 4. Proposed architecture

The proposal is a **multi-granularity encoding system**, not a fixed semantic taxonomy and not necessarily a single flat BPE merge table.

### Layer A — lossless base representation

- Preserve UTF-8 byte fallback as the universal escape path.
- Keep explicit special-token handling separate from ordinary text.
- Test exact round-trip behavior across scripts, combining marks, emoji, control characters, mixed scripts, and long-tail symbols.
- Specify malformed input behavior rather than silently normalizing source text.

### Layer B — learned reusable units

Discover reusable byte, character, subword, word, and phrase candidates from representative corpus evidence. Candidate units may overlap and may cross language/domain boundaries. No candidate is excluded because it does not fit a predeclared semantic category.

Candidate generation may include:
- frequent adjacent sequences;
- corpus-observed word and phrase boundaries, when available as evidence;
- recurring morphological or orthographic fragments;
- repeated expressions and multiword spans;
- cross-script and multilingual recurring patterns.

Boundary hints are evidence, not mandatory segmentation rules. A phrase must not become an indivisible opaque unit if doing so harms compositional generalization.

### Layer C — candidate value estimation

Do not rank candidates by raw frequency alone. Estimate marginal value against the current vocabulary and encoder.

A candidate score should consider:
- **net sequence savings:** actual reduction in encoded length over the corpus;
- **coverage:** number and diversity of contexts in which it is useful;
- **reuse/compositionality:** whether it supports useful combinations rather than memorizing isolated strings;
- **language balance:** whether gains are distributed fairly across languages and scripts;
- **generalization:** performance on held-out and novel combinations;
- **cost:** embedding/softmax parameters, vocabulary memory, lookup latency, and training/inference overhead;
- **redundancy:** overlap with existing units and whether the candidate adds genuinely new value.

A first experimental objective can be expressed as:

`utility(candidate) = net_token_savings + a*context_reuse + b*heldout_coverage + c*language_balance - d*model_cost - e*redundancy`

The coefficients must be tuned or ablated empirically. This formula is a hypothesis for experiment design, not a proven objective. Avoid counting the same benefit twice.

### Layer D — deterministic segmentation over alternatives

Explore a lattice or dynamic-programming encoder that can compare multiple valid segmentations of the same text. The selected path should minimize a declared cost function while preserving deterministic output for a fixed tokenizer version.

Potential path costs:
- number of tokens or estimated coding length;
- learned candidate utility;
- boundary consistency;
- penalty for overfitting to rare whole phrases;
- optional language/script fairness constraints.

Do not use context-dependent token IDs in the first implementation. Context-dependent segmentation can make tokenization harder to reproduce and complicate training, caching, and checkpoint compatibility. First establish a stable context-independent encoder; evaluate contextual auxiliary representations later.

### Layer E — optional metadata, not semantic constraints

Optional metadata may describe observed language/script, provenance, frequency, boundary evidence, or candidate family. Metadata:
- may be multi-valued and incomplete;
- may evolve independently from token IDs;
- must not gate whether text can be encoded;
- must not force a token into a single semantic class;
- must not imply the model has learned the associated meaning.

Semantic relations should primarily be learned by the model from training evidence, not asserted by tokenizer labels.

## 5. Vocabulary coverage and size policy

"Comprehensive" means:
- all training text is encodable without unknown-text failure;
- common and long-tail patterns are represented efficiently;
- held-out text has acceptable token expansion;
- language/script coverage is measured rather than assumed;
- novel compositions remain possible through smaller units and byte fallback.

A 32K vocabulary is a candidate comparison point, not a predetermined answer. Compare multiple budgets (for example 8K, 16K, 32K, 48K, and 64K) under the same corpus and evaluation protocol. Include the existing 512 baseline for continuity. Do not choose the largest vocabulary automatically: larger vocabularies increase embedding and output-head costs and can worsen rare-token learning.

Tokenizer training data must be representative of the actual training distribution, with explicit accounting for language, script, document type, and byte coverage. A small 200KB sample must not be treated as sufficient evidence for a production vocabulary. Record the exact corpus snapshot, split, sample policy, random seed, byte counts, and tokenizer fingerprint.

## 6. Evaluation protocol

Use the same raw text, document boundaries, and train/validation/test split for every candidate tokenizer. Do not train tokenizer candidates on the final test set if the protocol is intended to measure unseen-corpus generalization.

Report at least:

### Encoding correctness
- exact encode/decode round-trip rate;
- invalid-input behavior;
- deterministic output across repeated runs and supported platforms;
- tokenizer metadata and fingerprint integrity.

### Representation efficiency
- tokens per UTF-8 byte and per Unicode character;
- token count by language, script, and document type;
- byte-fallback rate;
- token-length distribution and tail percentiles;
- compression ratio on train, validation, and held-out test;
- fairness gaps between languages/scripts.

### Systems cost
- vocabulary and embedding/softmax parameter cost;
- tokenizer training time and peak memory;
- encoding/decoding throughput;
- model training throughput at equal hardware and batch/sequence constraints;
- total compute to reach a fixed validation target.

### Learning value
- validation loss measured in a comparable unit (including bits per byte or bits per character, not only token-level loss);
- held-out perplexity only with careful tokenizer-aware interpretation;
- fixed-budget generation quality in Chinese and English;
- novel word/phrase composition;
- repetition, malformed output, and long-context behavior;
- human-readable dialogue quality using an independent rubric.

A lower token count alone is not proof of a better tokenizer. A tokenizer can shorten sequences but make prediction harder or increase output-layer cost. The final decision must use equal-compute model experiments and human-readable generation checks.

## 7. Controlled experiment sequence

1. Freeze the current Byte-BPE baseline and record its exact revision, vocabulary, sample, and fingerprint.
2. Build a representative tokenizer corpus report before changing algorithms.
3. Implement and test candidate generation and scoring offline, without changing model training.
4. Compare vocabulary budgets and segmentation objectives on identical held-out text.
5. Run adversarial and long-tail round-trip tests.
6. Select a small number of candidates for equal-compute model training.
7. Evaluate Chinese, English, mixed-language, and novel-composition generation independently.
8. Only then decide whether a new tokenizer becomes the ADGI baseline.

Keep tokenizer experiments separate from the current bilingual exposure/sampler work. Do not launch production pretraining or alter existing checkpoints as part of this design-only phase.

## 8. Vocabulary evolution and checkpoint compatibility

A tokenizer version is immutable once used for a training run. Every checkpoint must record:
- tokenizer ID and version;
- complete ordered token/merge table or content-addressed reference;
- vocabulary size;
- normalization and decoding policy;
- corpus and tokenizer-training manifest;
- cryptographic fingerprint.

Vocabulary growth requires an explicit migration plan:
- append-only IDs where technically possible;
- deterministic initialization for new embedding/output rows;
- explicit compatibility tests for old IDs;
- optimizer-state migration rules;
- comparison against full retraining;
- regression tests for old prompts and generated text.

Never silently change the meaning of an existing ID. Never assume that adding tokens automatically improves a trained model.

## 9. Claims and success criteria

Do not claim "100x" from vocabulary size, token count, or a synthetic benchmark. Report separate ratios for:
- representation compression;
- tokenizer throughput;
- model training throughput;
- compute needed to reach a fixed quality target;
- quality at fixed compute.

A 100x result, if ever claimed, must specify the exact metric, baseline, corpus, hardware, confidence interval, and independent reproduction. Improvements in one metric cannot be presented as 100x improvement in overall model capability.

## 10. Immediate next deliverable

Before implementing a new tokenizer, produce a **corpus coverage and baseline report** from the actual approved research corpus. It should identify language/script distribution, document-type distribution, byte counts, long-tail characteristics, current token counts, fallback behavior, and sample representativeness. This establishes whether the bottleneck is vocabulary size, sample bias, segmentation objective, or another factor.

No production corpus approval is implied by this document. OASST1 remains internal-research-pilot-only unless separately approved.
