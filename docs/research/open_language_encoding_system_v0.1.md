# ADGI Open, High-Density Language Encoding System

Status: research specification v0.3 (design plus audit tooling; no tokenizer capability result validated yet)

## 1. Purpose

ADGI's tokenizer must not define the boundary of what the model can learn. The encoding system should represent the complete training corpus and unseen text safely, while reducing redundant sequence length and preserving compositional structure.

The ambition to unlock "100x value" is a research ambition, not a claim that token count can be reduced by 100x. It must be decomposed into measurable improvements in representation efficiency, learning efficiency, compute cost, extensibility, and downstream language quality.

## 2. Non-negotiable principles

1. **Open domain:** no closed list of semantic or knowledge categories may determine what can be encoded.
2. **Complete fallback:** every valid Unicode text string must have a deterministic, lossless fallback path. Invalid byte sequences must have explicit, documented error behavior.
3. **Stable identity:** a tokenizer version fixes token IDs and merge/encoding rules. A vocabulary update creates a new version; it must not silently reinterpret old IDs.
4. **Separation of concerns:** lexical segmentation, token identity, semantic learning, and optional metadata are separate layers.
5. **Composition before memorization:** a phrase may be represented as a whole when beneficial, but its subparts and novel combinations must remain representable.
6. **Evidence over intuition:** vocabulary capacity, token compression, and semantic usefulness are measured on held-out corpora and under equal compute budgets.
7. **No hidden semantic hard-coding:** token IDs do not encode a mandatory ontology, language, domain, or grammatical role.
8. **Reversibility:** exact text reconstruction is a core contract, not an optional quality metric.
9. **No arbitrary small-vocabulary ceiling:** vocabulary capacity must be determined from corpus coverage, encoding efficiency, model cost, and learning results—not inherited from a debugging default.

## 3. What the current baseline actually does

At the inspected revision, `adgi/native_tokenizer.py` implements deterministic UTF-8 byte-level BPE:

- 4 special IDs plus 256 byte IDs form a 260-ID base vocabulary.
- Each learned merge adds one token whose byte piece is the concatenation of two earlier pieces.
- Merge selection is driven by the most frequent adjacent token pair, with deterministic tie-breaking.
- Encoding applies the learned merge sequence; decoding concatenates stored byte pieces and decodes UTF-8.
- The legacy pretraining CLI defaults were vocabulary size 512 and a 200,000-byte tokenizer sample. On this research branch, both defaults have been removed for new training runs: vocabulary size and sample-byte budget must be passed explicitly. Existing checkpoint resumes reuse the tokenizer saved in the checkpoint.
- The existing OASST1 balanced-exposure workflow explicitly requests vocabulary size 1,024 and a 200,000-byte sample; this is a separate pilot configuration, not evidence that either value is adequate.

This is a valid compact baseline and has universal byte fallback, but it is not yet a broad, high-coverage lexical inventory. Its merge objective is frequency-based; it does not directly optimize information density, compositional reuse, multilingual fairness, or downstream learning quality.

**Important interpretation of 512:** 512 is an existing engineering/debug configuration, not an ADGI vocabulary target, not a maximum, and not an acceptable ceiling for formal natural-language capability experiments. It must not be used to conclude that the model architecture or training method has reached its learning limit. At that capacity, the experiment can be dominated by fragmentation and representation bottlenecks. The 512 run is retained only as a historical diagnostic control to quantify the cost of the undersized setup; it is not the principal candidate or a fair standalone measure of model learning capacity.

On this research branch, new training commands fail closed if vocabulary capacity or tokenizer sample-byte budget is omitted. The `ByteBPETokenizer.train` library API also requires an explicit `vocab_size`; there is no implicit 2,048-token library default. There is no silent 512 or 200,000-byte CLI default. An explicit sample budget of zero means use the entire training partition; positive values request deterministic byte-proportional sampling. This code change is branch-local and does not alter the repository default branch until separately reviewed and promoted.

Likewise, a 200,000-byte tokenizer sample is not evidence that the sample is representative or sufficient for a general-purpose vocabulary.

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

## 5. Vocabulary coverage and capacity policy

There is **no predetermined maximum vocabulary size** for the ADGI research program. A vocabulary must be large enough to represent the actual training distribution efficiently, including common lexical items and recurring multiword expressions, while retaining compositional subunits and lossless fallback for the long tail. Capacity is a variable to be measured, not a fixed design constraint.

"Comprehensive" means:
- all training text is encodable without unknown-text failure;
- common and long-tail patterns are represented efficiently;
- held-out text has acceptable token expansion;
- language/script coverage is measured rather than assumed;
- novel compositions remain possible through smaller units and byte fallback.

The candidate sweep must be corpus-informed and may extend well beyond conventional small debug vocabularies. Initial comparison points can include 8K, 16K, 32K, 48K, 64K and larger budgets where corpus statistics and resource measurements justify them. These are experimental checkpoints, not an upper bound or a presumption that 64K is sufficient. The 512 configuration is retained only as a historical undersized diagnostic control, never as the primary baseline for judging language-learning capability.

Do not choose the largest vocabulary automatically: larger vocabularies increase embedding and output-head costs and can worsen rare-token learning. Conversely, do not constrain capacity merely to fit an arbitrary legacy default. Measure the trade-off, and report where added capacity stops producing meaningful gains.

Tokenizer training data must be representative of the actual training distribution, with explicit accounting for language, script, document type, and byte coverage. The old equal-quota `zh/en/other` sample policy was measured to distort OASST1 exposure (Chinese 8.0% of training bytes versus 41.2% of the old sample); it has been replaced on this research branch with deterministic byte-proportional sampling across source documents. This correction must be verified on the updated exact-HEAD report and does not itself prove full representativeness. A small 200KB sample must not be treated as sufficient evidence for a production vocabulary. Record the exact corpus snapshot, split, sample policy, random seed, byte counts, and tokenizer fingerprint.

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

A lower token count alone is not proof of a better tokenizer. A tokenizer can shorten sequences but make prediction harder or increase output-layer cost. The final decision must use equal-compute model experiments and human-readable generation checks. A 512-only experiment cannot establish the model's natural-language learning ceiling.

## 7. Controlled experiment sequence

1. Freeze the current Byte-BPE implementation as a historical diagnostic baseline and record its exact revision, vocabulary, sample, and fingerprint. New runs must pass vocabulary capacity and sample-byte budget explicitly; no implicit small default is permitted.
2. Build a representative tokenizer corpus report before changing algorithms.
3. Determine a data-driven vocabulary-capacity sweep from corpus statistics; do not cap it at 512 or any other arbitrary legacy default.
4. Implement and test candidate generation and scoring offline, without changing model training.
5. Compare vocabulary budgets and segmentation objectives on identical held-out text.
6. Run adversarial and long-tail round-trip tests.
7. Select a small number of candidates for equal-compute model training.
8. Evaluate Chinese, English, mixed-language, and novel-composition generation independently.
9. Only then decide whether a new tokenizer becomes the ADGI baseline.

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

Before implementing a new tokenizer, produce a **corpus coverage and baseline report** from the actual approved research corpus. It should identify language/script distribution, document-type distribution, byte counts, long-tail characteristics, current token counts, fallback behavior, and sample representativeness. This establishes whether the bottleneck is vocabulary capacity, sample bias, segmentation objective, or another factor.

No production corpus approval is implied by this document. OASST1 remains internal-research-pilot-only unless separately approved.


## 11. Capacity sweep findings and model-side cost calculation (2026-12-31)

The third cloud capacity sweep completed on the selected OASST1 pilot. The 128K merge table was fitted on the 2,700-document training partition only; 300 documents remained held out. Results and provenance are recorded in `oasst1-bpe-capacity-benchmark-20261231.md`.

Measured validation tokens/byte were 0.4261 (1K), 0.1936 (32K), 0.1758 (64K), and 0.1644 (128K). Thus 128K produced about 61.4% fewer tokens than 1K, but only about 15.1% fewer than 32K. This is tokenizer compression on a small, English-skewed internal pilot—not evidence of improved model quality.

### Why vocabulary capacity cannot be chosen from compression alone

For a conventional dense Transformer with model width d and vocabulary V:

- Input embedding parameters are approximately V × d.
- If the output projection is untied, it adds another V × d parameters. If tied, the embedding matrix can be shared, but the full-vocabulary logits computation still scales with V × d per predicted position.
- Optimizer state and gradient storage add further memory costs depending on optimizer and precision.

The incremental parameter cost of increasing from 32K to 128K is 98,304 × d for one vocabulary matrix:

| Model width d | Additional input embedding parameters | Additional output matrix if untied |
|---:|---:|---:|
| 512 | 50.3M | 50.3M |
| 768 | 75.5M | 75.5M |
| 1,024 | 100.7M | 100.7M |

These are arithmetic estimates, not measured ADGI model costs. Tied embeddings avoid duplicating the weight matrix but do not eliminate the larger output-logit calculation. For a small baseline model, this can materially change parameter allocation and training/inference throughput.

### Design consequence

Keep two questions separate:

1. **How should the text be segmented and represented?** This is the tokenizer/encoding research question.
2. **How should a model predict from a large, expandable set of token IDs efficiently?** This is a model architecture and output-distribution question.

The second question should be investigated before assuming that a very large static softmax is the right implementation. Candidate approaches for later controlled study include tied embeddings, factorized input/output projections, adaptive or hierarchical output distributions, and append-only vocabulary growth with explicit initialization and checkpoint migration. These are hypotheses to benchmark, not decisions already made.

The open encoding design must not equate "expandable IDs" with "allocate a full dense embedding and output row for every possible future ID at initialization." The ID namespace, active vocabulary, embedding storage, and output candidate computation can be separate design layers, provided decoding remains deterministic and old IDs never change meaning.

### Immediate decision

Do not select 32K, 64K, or 128K as the final ADGI vocabulary from this pilot. Preserve 128K as a measured upper comparison point. Next, establish a broader approved corpus and calculate the model-side cost under the intended 12–16 layer baseline width; then compare candidate output architectures under equal parameter and compute budgets. No production training is authorized by this experiment.


## 12. Cost recalculation using the actual ADGI bootstrap configuration

The previous illustrative table at widths 512/768/1024 was not the current bootstrap configuration. Repository inspection confirms the current native pretraining CLI defaults to:

- 12 Transformer layers;
- `d_model=128`, `d_ff=352`;
- 4 query heads / 2 KV heads;
- batch size 8 and active sequence window 768;
- `tie_embeddings=True` in the native Transformer configuration.

The model implementation uses one token embedding matrix and aliases `lm_head.weight` to that same parameter when tying is enabled. Therefore the vocabulary matrix is counted once in unique trainable parameters, but every output position still computes logits over the full vocabulary.

For the current dense SwiGLU/GQA baseline, analytical parameter counting gives:

| Vocabulary | Shared token matrix parameters | Total model parameters (tied) | Output MACs per predicted token |
|---:|---:|---:|---:|
| 32,768 | 4,194,304 | 6,410,112 | 4,194,304 |
| 65,536 | 8,388,608 | 10,604,416 | 8,388,608 |
| 131,072 | 16,777,216 | 18,993,024 | 16,777,216 |

These are architecture-derived counts, not a GPU throughput measurement. The non-vocabulary portion is 2,215,808 parameters. Moving 32K → 128K adds 12,582,912 unique parameters even with tied weights; untied output weights would add another 12,582,912.

### Full-sequence logits memory is a separate bottleneck

At the CLI's default batch 8 × sequence 768, the logits tensor contains:

| Vocabulary | Logit elements | FP32 storage if materialized | BF16/FP16 storage if materialized |
|---:|---:|---:|---:|
| 32,768 | 201,326,592 | 0.75 GiB | 0.375 GiB |
| 65,536 | 402,653,184 | 1.50 GiB | 0.75 GiB |
| 131,072 | 805,306,368 | 3.00 GiB | 1.50 GiB |

This is the raw tensor-size estimate before accounting for gradients, cross-entropy intermediates, allocator overhead, or activation storage. Actual peak memory depends on dtype, loss implementation, kernels, and whether logits are materialized or streamed. It demonstrates why tied embeddings alone do not solve large-vocabulary training cost.

### Immediate conclusion

The 128K option triples total parameter count relative to 32K in this small 128-wide baseline and quadruples output-logit elements. The tokenizer's additional 15.1% compression from 32K to 128K must therefore be weighed against a much larger output distribution and memory footprint. This makes 32K a useful cost/performance control, not a final choice. The next required experiment is to measure real forward/backward peak memory and tokens/sec for the three capacities on the same hardware, batch, sequence length, precision, and optimizer; then compare equal-compute learning quality.
