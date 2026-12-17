# ADGI HALC: Hierarchical Adaptive Language Coding

**Status:** isolated research prototype specification; no production tokenizer change.  
**Version:** 0.1  
**Base:** alpha.89 candidate line  
**Scope:** lossless multi-granularity lexical coding and controlled evaluation.

## 1. Objective

HALC investigates whether recurring language units can be represented as single model token IDs at multiple granularities: characters/bytes, words, n-grams, phrases, idioms, and fixed expressions. It is an experiment in tokenization and representation efficiency, not a claim that shorter numeric strings contain more information.

The existing ADGI tokenizer is a deterministic UTF-8 byte-level BPE tokenizer. HALC is an independent experimental tokenizer and must not silently replace it. The model's vocabulary, embedding/output-head dimensions, tokenizer artifact, checkpoint identity, and training data must remain version-bound.

## 2. Critical distinctions

HALC reports three separate quantities:

1. **Logical model tokens:** number of IDs presented to the Transformer.
2. **Physical serialized bytes:** bytes needed to store token IDs plus dictionary, indexes, metadata, and decoder assets.
3. **Semantic information:** meaning preserved by the representation.

A reduction in (1) does not prove a reduction in (2), and neither proves an improvement in (3). Base-12/base-16/base-100 notation changes the written representation of an integer; it does not reduce Transformer token count when the integer remains one token ID.

## 3. V0.1 design

- Reserved IDs 0..3: PAD/BOS/EOS/UNK.
- IDs 4..259: UTF-8 byte fallback, guaranteeing arbitrary Unicode round-trip.
- IDs 260 onward: immutable dictionary entries.
- Dictionary entries carry literal surface, coarse unit kind, frequency, and language tag.
- Entry IDs are deterministic within one immutable dictionary snapshot.
- Multi-granularity segmentation uses dynamic programming to minimize token count, with deterministic tie behavior.
- Source spans are retained in Unicode character offsets. Byte offsets can be derived from the original UTF-8 source.
- Unknown strings fall back to UTF-8 bytes.
- Dictionary mining counts n-grams inside each document; it never creates candidates across document boundaries.
- A dictionary digest binds the exact entry list and order to the tokenizer metadata.

V0.1 deliberately does **not** merge semantically equivalent sentences or ambiguous senses. The same literal surface is one lexical token; contextual meaning remains the model's responsibility. Duplicate surfaces are rejected. This avoids silently collapsing different meanings.

## 4. Candidate mining and selection

The initial miner enumerates repeated character n-grams within each document, excludes whitespace-containing candidates, and ranks candidates by a simple gross-saving proxy:

**frequency × (UTF8_bytes(surface) − 1)**

This is a candidate-generation heuristic, not the final dictionary objective. A production selector must account for dictionary bytes, index cost, model embedding/output-head parameters, encode/decode latency, domain distribution, ambiguity, and held-out task quality. A frequent substring is not automatically a stable word or semantic unit.

Later stages may add trusted word segmentation, phrase/idiom catalogs, parameterized sentence templates, and multilingual semantic alignment. Templates must preserve typed parameter slots (numbers, dates, names, negation, modality, conditions, and time boundaries); they must not be encoded as fixed sentences with missing arguments.

## 5. Why no learned small-model translator in V0.1

Character/phrase-to-ID mapping is deterministic and should not require a learned model. A learned model is only relevant for semantic normalization or cross-language alignment. Those operations can lose negation, scope, time, quantity, or modality, so they must remain separate, provenance-bearing, and independently evaluated. Raw text must remain available for exact reconstruction and auditing.

## 6. Correct baseline and experiment scope

The original four-way plan is replaced. Comparing only against the existing ADGI byte-level tokenizer is insufficient: that baseline is intentionally byte-oriented and is not a strong modern subword baseline.

### 6.1 Required tokenizer-only comparison

Compare these systems on identical, provenance-qualified train/validation/test splits:

- **A0 — Existing ADGI byte-BPE:** compatibility baseline only.
- **A1 — Standard SentencePiece BPE, 32K:** strong subword baseline.
- **A2 — Standard SentencePiece BPE, vocabulary matched to HALC actual size:** isolates algorithmic benefit from vocabulary-size benefit.
- **B — HALC literal multi-granular dictionary:** same actual vocabulary budget as A2; candidate mining uses training data only.

SentencePiece must use `model_type=bpe`, byte fallback, identity normalization, no dummy prefix, and no whitespace collapsing. Report requested and actual vocabulary sizes; SentencePiece may return fewer entries when the corpus cannot support the requested size. Do not call Unigram a BPE baseline.

The committed runner is `scripts/benchmark_halc_vs_standard_bpe.py`. It accepts explicit train, validation, and test files, supports UTF-8 text and JSONL records with a `text` field, mines HALC entries and trains BPE on train only, then measures validation/test token counts and exact round-trip. Install the optional benchmark dependency with `pip install 'sentencepiece>=0.2.0'`.

Example:

```bash
python scripts/benchmark_halc_vs_standard_bpe.py \
  --train train.jsonl --validation validation.jsonl --test test.jsonl \
  --halc-vocab-size 32000 --standard-bpe-vocab-size 32000 \
  --output halc-bpe-comparison.json
```

A0 remains useful for compatibility and quantifying the existing byte-level penalty, but a HALC win over A0 alone is not evidence that HALC beats standard tokenization.

### 6.2 Fairness requirements

- Split by source/document family before any tokenizer training or dictionary mining.
- Train BPE and mine HALC candidates from the exact same training split.
- Never use validation/test documents to choose dictionary entries or BPE merges.
- Compare A2 and B at matched **actual** vocabulary size, not merely requested size.
- Also report the independent 32K BPE result, even if HALC cannot reach 32K useful entries.
- Report per-language and per-domain results; do not aggregate Chinese, English, code, JSON, and tables into one headline number.
- Include vocabulary metadata/model-file bytes, tokenizer training time, encode/decode throughput, and embedding/output-head parameter implications.
- Verify exact round-trip for every held-out document.

### 6.3 Corpus sufficiency and model-training boundary

The review cites approximately 1.45M existing training tokens. That number is not yet tied here to a fetched, provenance-qualified corpus manifest and must be independently verified before use as an experimental denominator.

Even if a new tokenizer represents the same corpus with fewer tokens, it does not create new source information or independent training examples. Report the exact before/after counts from the benchmark; never treat a token-count reduction as an increase in the underlying knowledge or corpus diversity.

A 1.45M-token corpus is suitable for tokenizer statistics, mechanical round-trip, small-scale pipeline tests, and carefully scoped pilot experiments. It is not enough to substantiate general large-model pretraining claims. Chinchilla-style token/parameter ratios are rough compute-optimal heuristics, not a universal minimum, and tokenizer changes alter the token count without increasing the underlying information content.

Do not start a four-arm, 35M-parameter, hundreds-of-millions-token training comparison without an explicit compute budget and data plan. The next gate is tokenizer-only measurement. If model-learning ablations are later authorized, size them from measured available compute and report training FLOPs, wall-clock, tokens, parameters, and uncertainty.

## 7. Candidate mining objective and limitations

V0.1 candidate mining is lexical, not semantic. Candidate frequency must not be inflated by overlapping occurrences. The miner now counts deterministic non-overlapping occurrences per document for each fixed candidate surface; document boundaries reset the occurrence state.

The current gross-saving score remains a candidate-ranking proxy, not the final objective. The DP encoder minimizes the number of logical HALC IDs relative to its UTF-8 byte fallback. It does **not** minimize token count relative to BPE. The benchmark against standard BPE is the decision-making measurement.

The next selector should use measured whole-corpus token savings after global DP segmentation, with a fixed vocabulary budget. It should include:
- actual held-out token savings versus matched-vocabulary BPE;
- dictionary/model metadata size;
- embedding/output-head parameter overhead;
- tokenizer train/encode/decode time;
- per-domain utility and unknown-byte fallback rate.

Do not add an undefined “semantic risk” weight to the L1–L4 lexical tokenizer objective. Semantic equivalence, parameterized templates, and cross-language meaning alignment are outside this tokenizer experiment.

## 8. Negative-result decision rules

- If HALC does not beat matched-vocabulary standard BPE on held-out token count or operational cost, stop L2–L4 dictionary/tokenizer development. Use a standard BPE implementation instead.
- Keep L1 character/byte fallback only as a correctness and unknown-character mechanism; it is not itself a claim of tokenizer advantage.
- Move parameterized sentence templates and semantic sharing into the separate ADGI semantic-layer research track. Their value does not depend on HALC winning.
- If HALC reduces token count but increases total model cost or harms held-out language/task quality, reject the tokenizer change.
- No production tokenizer or checkpoint change is permitted based on tokenizer-only statistics.

## 9. Acceptance gates

### Gate 1 — mechanical correctness
- Exact round-trip for Chinese, English, mixed-language, code, JSON, whitespace, punctuation, emoji, and rare Unicode.
- No candidate crosses document boundaries.
- Stable dictionary digest and deterministic token IDs for the same metadata.
- Strict rejection of duplicate surfaces, malformed metadata, unknown IDs, and digest mismatch.
- Complete source-span coverage without gaps or overlaps.
- Candidate frequencies do not count overlapping instances as independently usable tokens.

### Gate 2 — strong tokenizer baseline
- Run A0, A1, A2, and B on the same manifested splits.
- A1 is standard SentencePiece BPE at 32K requested vocabulary.
- A2 is standard SentencePiece BPE matched to HALC's actual vocabulary size.
- Dictionary mining and BPE training use train only.
- Report exact actual vocabulary sizes, per-domain token counts, round-trip, model-file/dictionary bytes, and throughput.

### Gate 3 — data and compute feasibility
- Publish the exact corpus manifest, source/license evidence, split-family policy, deduplication report, and token-counting method.
- Confirm the 1.45M-token figure from the actual manifest rather than a copied estimate.
- No model-training experiment proceeds without a measured compute budget and a training/validation/test data plan.

### Gate 4 — production consideration
Only after Gates 1–3 pass may a separate proposal consider integrating HALC into Native training/inference. Production tokenizer artifacts remain immutable; checkpoints must pin tokenizer digest and vocabulary dimensions. No existing checkpoint may be loaded with a different token-ID mapping.

## 10. Known risks

- Dictionary growth increases embedding and possibly output-head parameters.
- Long literal entries may improve compression but weaken compositional reuse.
- Character n-gram frequency does not establish word boundaries or semantic stability.
- One surface can have multiple senses; V0.1 leaves contextual disambiguation to the model.
- Token savings against byte fallback can be misleading; standard BPE is the required comparator.
- Token savings may be offset by dictionary storage, model parameter growth, or slower encode/decode.
- Semantic normalization can destroy information and is excluded from the lossless lexical path.

## 11. Current implementation boundary

The prototype consists of `adgi/halc.py`, focused tests, and tokenizer benchmark scripts. It is independent of Native pretraining and the production tokenizer registry. The standard-BPE comparison runner is `scripts/benchmark_halc_vs_standard_bpe.py`. No real-corpus benchmark result or model-learning gain is claimed until the runner has been executed on the manifested corpus and its report reviewed.
