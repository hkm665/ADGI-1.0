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

## 6. Evaluation protocol

Compare at least:

- A: current ADGI byte-BPE tokenizer;
- B: HALC with mined literal n-grams;
- C (later): HALC plus curated word/phrase/idiom entries;
- D (later): HALC plus parameterized templates and validated multilingual semantic alignment.

Keep source corpus, document split, model size, training FLOPs, and evaluation tasks controlled. Record:

- UTF-8 bytes and document counts by language/domain;
- actual vocabulary size and dictionary metadata bytes;
- tokens/document and tokens/UTF-8-byte by language/domain;
- encode/decode throughput and exact round-trip;
- unknown-byte fallback rate and dictionary utilization;
- embedding/output-head parameter overhead;
- train/validation loss and held-out task quality;
- time/compute to reach matched quality, not merely matched steps.

Use provenance-qualified, deduplicated train/validation/test splits. Split by source/document family before mining the dictionary. Dictionary mining must use training data only; validation/test text must not influence candidate selection. For a fair test, compare the same actual vocabulary budget and report any vocabulary shortfall.

## 7. Acceptance gates

### Gate 1 — mechanical correctness

- Exact round-trip for Chinese, English, mixed-language, code, JSON, whitespace, punctuation, emoji, and rare Unicode.
- No candidate crosses document boundaries.
- Stable dictionary digest and deterministic token IDs for the same metadata.
- Strict rejection of duplicate surfaces, malformed metadata, unknown IDs, and digest mismatch.
- Complete source-span coverage without gaps or overlaps.

### Gate 2 — token efficiency

- Compare HALC against the current byte-BPE baseline, not only raw UTF-8 bytes.
- Report per-domain and per-language token counts.
- Include dictionary and model vocabulary overhead.
- No universal compression claim from synthetic/repetitive corpora.

### Gate 3 — model learning

- Train matched model configurations with matched compute budgets.
- Evaluate held-out language modeling, factual QA, reasoning, code, multilingual transfer, and novel composition.
- Reject any token reduction that materially degrades semantic quality or compositional generalization.

### Gate 4 — production consideration

Only after Gates 1–3 pass may a separate proposal consider integrating HALC into Native training/inference. Production tokenizer artifacts remain immutable; checkpoints must pin tokenizer digest and vocabulary dimensions. No existing checkpoint may be loaded with a different token-ID mapping.

## 8. Known risks

- Dictionary growth increases embedding and possibly output-head parameters.
- Long literal entries may improve compression but weaken compositional reuse.
- Character n-gram frequency does not establish word boundaries or semantic stability.
- One surface can have multiple senses; V0.1 leaves contextual disambiguation to the model.
- Greedy longest-match is not globally optimal; V0.1 uses dynamic programming.
- Token savings may be offset by dictionary storage, model parameter growth, or slower encode/decode.
- Semantic normalization can destroy information and is excluded from the lossless lexical path.

## 9. Current implementation boundary

The first prototype consists of adgi/halc.py, focused tests, and scripts/benchmark_halc.py. It is independent of Native pretraining and the production tokenizer registry. The benchmark compares HALC to the existing ADGI byte-BPE implementation at a matched requested vocabulary size. It does not claim model learning gains, physical storage compression, or production readiness.
