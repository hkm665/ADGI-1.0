# ADGI Language Compression and Semantic Representation Roadmap

**Version:** 1.0  
**Date:** 2026-12-17  
**Status:** Research roadmap; no production tokenizer or model change authorized  
**Owner line:** ADGI-1.0 alpha.89 research branch  
**Related evaluation:** PR #180, HALC versus standard BPE

---

## 1. Executive decision

ADGI will investigate a multi-layer language representation system that can encode Chinese characters, words, recurring multi-word expressions, fixed phrases and parameterized sentence patterns, while allowing different natural languages to converge on a shared semantic representation when their meanings are genuinely equivalent.

The original idea is retained. The implementation is divided into distinct technical layers because they solve different problems:

1. **Lexical/token layer:** map text spans to model token IDs. This is the domain of Unicode/byte fallback, character vocabularies, subword tokenizers and phrase dictionaries.
2. **Physical coding layer:** serialize token IDs compactly for storage or transport. Radix notation, bit packing and entropy coding belong here; they do not automatically reduce the number of Transformer tokens.
3. **Parameterized expression layer:** represent reusable sentence structures with typed variable slots.
4. **Semantic alignment layer:** map paraphrases or different languages to a common meaning representation, with uncertainty and provenance.
5. **Model integration layer:** train and serve the model using stable, versioned representations, with reversible input/output adapters.

**Current decision:** standard BPE is the tokenizer baseline. The current HALC literal n-gram dictionary implementation is rejected as a tokenizer replacement on the measured diagnostic corpus. Do not continue optimizing that same L2-L4 algorithm. This does not reject the broader research idea of parameterized expressions or semantic sharing.

No production tokenizer, vocabulary, checkpoint, Native training path or release candidate is changed by this roadmap.

## 2. Original hypothesis and target workflow

The proposal is to assign compact codes to increasingly large language units:

- individual Chinese characters;
- words;
- two-, three- or four-word combinations;
- common phrases, idioms, proverbs and fixed expressions;
- parameterized sentence patterns;
- semantic structures shared by equivalent Chinese, English and other-language expressions.

A small translator or normalization model may convert source text into a compact representation. The main model can then learn from that representation, and at inference time the input can be mapped into the same representation before reasoning; the result is decoded into ordinary natural language.

The target conceptual flow is:

    Human language
        -> lossless text normalization / tokenizer
        -> optional semantic interpretation
        -> compact lexical or typed representation
        -> ADGI model reasoning / retrieval / planning
        -> typed result or semantic result
        -> natural-language realization

The arrows are not all the same operation. Tokenization is deterministic and reversible; semantic interpretation may be uncertain and must not silently overwrite the original text.

## 3. Five quantities that must never be conflated

### 3.1 Character count

Number of Unicode code points or grapheme clusters in a text. These are not always the same: a visible character may consist of multiple code points.

### 3.2 Logical model-token count

Number of token IDs passed to the Transformer. This is the quantity that affects sequence length, attention workload and positional/context budget.

### 3.3 Token-ID vocabulary size

Number of distinct IDs the model can represent. Increasing the vocabulary changes embedding and often output-head parameter counts. A larger vocabulary can reduce sequence length but increase model parameters and data requirements.

### 3.4 Physical serialized size

Bytes needed to store or transmit token IDs plus tokenizer model, dictionary, indexes, metadata and framing. This can be reduced by integer packing or entropy coding without changing the model-token sequence.

### 3.5 Semantic information

The meaning, constraints, uncertainty and provenance conveyed by the original text. Shorter strings or fewer IDs do not prove that more meaning has been retained.

All experiments must report these quantities separately. “Three times fewer tokens” must not be presented as “three times more knowledge.” “A smaller file” must not be presented as “a shorter Transformer context.”

## 4. Radix and code assignment: what base-12, base-16 and base-100 can and cannot do

A character/word/phrase can be assigned a stable integer ID. The integer can be printed in decimal, hexadecimal, base-12 or another notation. Changing the notation changes the written digits, not the underlying ID and not the number of model tokens if the ID remains one vocabulary entry.

For a vocabulary of size V, a fixed-width binary representation needs at least ceil(log2(V)) bits per ID before framing and metadata. For example, 32,768 IDs require 15 bits per ID in an ideal fixed-width representation. Writing the same ID in hexadecimal uses up to four hex digits for a 16-bit range; those four visible digits are not four Transformer tokens unless the model is actually trained to consume them as four text tokens.

Base-100 is not intrinsically more compact than base-16. It may use fewer written symbols per integer, but each symbol needs a representation in the storage or model alphabet. If the “100 symbols” are each one model token, the embedding vocabulary still has to contain them; if they are serialized bytes, their byte cost must be measured.

Potential physical coding techniques include fixed-width bit packing, variable-length integer coding, Huffman coding and arithmetic/ANS-style entropy coding. These are storage/transport optimizations. They do not reduce the number of logical model tokens unless the model's actual tokenizer and learned vocabulary are changed.

**Decision:** do not select a radix based on visual digit count. First select the logical vocabulary and model interface; then benchmark physical serialization independently.

## 5. Representation layers and their status

| Layer | Unit | Intended operation | Current status / decision |
|---|---|---|---|
| L0 | UTF-8 bytes / Unicode | Universal exact fallback | Keep as correctness foundation |
| L1 | Single characters | Stable character IDs | Standard tokenizer capability; not a novelty claim |
| L2 | Words / subwords | Reuse frequent lexical units | Standard BPE already covers this class; use BPE baseline |
| L3 | Multi-word combinations | Reuse recurring n-grams | Current HALC literal dictionary lost to BPE; pause this implementation |
| L4 | Idioms / fixed phrases | Reuse frequent fixed expressions | Candidate only if it beats BPE after full costs and preserves context |
| L5 | Parameterized sentence patterns | Reuse structures with typed slots | Separate semantic-expression research; continue independently |
| L6 | Cross-language semantic alignment | Map equivalent meanings to shared representation | Separate research; requires an independent evaluation oracle |

L0-L4 are lexical/tokenization concerns only when the mapping is lossless and based on literal text spans. L5 and L6 are semantic representations and must not be counted as ordinary tokenizer wins.

## 6. Lexical tokenizer strategy

### 6.1 Standard baseline

Use a mature, reproducible standard BPE implementation as the primary comparison. Keep the existing ADGI byte-level tokenizer as a compatibility baseline. Compare at both:

- matched actual vocabulary size, to isolate algorithmic differences;
- a practical larger vocabulary target, such as 32K, when the corpus can actually support it.

The requested vocabulary size is not the actual vocabulary size. Both must be reported. If a small corpus only yields 2,351 or 16,974 entries for a 32K request, it has not produced a 32K tokenizer.

### 6.2 Character IDs

A character vocabulary can be useful for controlled experiments, fallback, morphology-sensitive tasks or languages where character composition matters. It must handle:
- Unicode normalization policy;
- combining marks and grapheme clusters;
- rare and unseen characters;
- simplified/traditional variants;
- punctuation, emoji, symbols and mixed scripts;
- exact source offsets and round-trip.

A fixed one-ID-per-character system can make Chinese text shorter than byte-level encoding, but standard BPE already merges frequent characters and subwords. The character baseline must therefore be compared with BPE, not only with UTF-8 bytes.

### 6.3 Word, n-gram and phrase IDs

Words, 2-4 word sequences, idioms and fixed expressions may be candidates for dedicated IDs. A candidate is not accepted merely because it occurs frequently. The system must measure:
- held-out token savings against matched-vocabulary BPE;
- candidate frequency without overlapping-occurrence inflation;
- dictionary and index bytes;
- embedding/output-head parameter cost;
- encode/decode speed;
- domain and language distribution;
- compositional generalization;
- context-dependent ambiguity.

A phrase ID represents a literal surface sequence, not a universal meaning. The same phrase may have different senses in different contexts. A dictionary must not collapse distinct meanings merely because their strings match.

**Current negative result:** on the alpha66 diagnostic corpus at actual vocabulary 2,048, HALC used 7,927 held-out tokens, versus 5,861 for Hugging Face ByteLevel BPE and 5,943 for SentencePiece BPE. HALC used 35.25% more tokens than Hugging Face ByteLevel BPE and 33.38% more than SentencePiece BPE. Its dictionary metadata was 133,533 bytes, exceeding the 118,044-byte training partition. All round trips passed, but compression performance did not.

This result rejects the current HALC literal n-gram candidate miner/DP implementation as a BPE replacement on that diagnostic corpus. It does not prove that every possible phrase-aware tokenizer must lose on all corpora. A future proposal must describe a materially different mechanism and a falsifiable advantage before implementation resumes.

## 7. Parameterized expression layer (L5)

L5 is not a fixed phrase dictionary. It captures reusable sentence structure with typed variable slots.

Example source expressions:

- “如果订单金额超过1000元，就需要经理审批。”
- “如果员工连续迟到三次，就通知主管。”

Possible shared skeleton:

    IF <CONDITION> THEN <ACTION>

The slots must be typed, explicit and independently validated. A representation must preserve at least:
- predicate and exact comparison boundary (greater-than is not greater-than-or-equal);
- subject, object and action;
- negation and modality (must, may, must not, already happened, hypothetical);
- time interval, timezone and temporal ordering;
- number, unit, precision and range;
- condition scope, exceptions and applicability;
- source, provenance and confidence.

The template must not turn a variable sentence into one memorized ID. The same structure can be reused only when slot types and semantics match. Unknown or ambiguous slots must remain unresolved or trigger clarification; they must not be guessed.

Initial scope should be narrow and measurable. Do not attempt to build a universal semantic ontology as a hidden prerequisite.

## 8. Cross-language semantic alignment (L6)

Chinese and English expressions may map to the same canonical representation when they are genuinely equivalent for the intended task. This is semantic alignment, not character substitution and not ordinary BPE.

### 8.1 Language-specific lexical codes linked through shared semantic codes

The owner's intended model is broader than a Chinese-to-English dictionary: **each language has its own finite, versioned lexical code inventory at a given release, and the system learns explicit relationships between those language-specific codes and shared semantic codes.** ADGI can then reason over relationships among codes rather than treating translation as word-for-word string replacement.

Keep three namespaces distinct:

1. **Language-specific lexical IDs:** Chinese character/word/phrase IDs; English letter-sequence, lemma, inflected-form and phrase IDs; and equivalent inventories for other languages. These IDs identify linguistic forms, not universal meanings.
2. **Shared semantic/concept IDs:** language-neutral senses, entities, relations, actions or typed frames. A semantic ID identifies a meaning under a defined ontology/schema version, not a spelling.
3. **Relation records:** versioned links between lexical IDs and semantic IDs, including relation type, context/domain, confidence, provenance and source spans.

The mapping is many-to-many and context-sensitive, not a one-to-one bilingual lookup. One English lexical ID can link to several semantic IDs (for example, *bank* in the financial-institution sense versus the river-edge sense). Several Chinese and English lexical IDs can link to one semantic ID when their meanings match. Near-synonyms, broader/narrower terms, partial translations, idioms and culturally specific expressions must use distinct relation types; they must not be mislabeled as exact equivalence.

The English alphabet is finite, but meaningful English lexical units are not simply the 26 letters. Letter sequences form words; words have inflections and productive compounds; names, technical terms and new expressions continue to appear. A deployed lexicon is therefore a finite, versioned snapshot with an explicit unknown/OOV and compositional fallback path, not a permanently closed list of all possible English words. The same open-vocabulary principle applies to Chinese words, names and new expressions.

A useful conceptual flow is:

    Chinese lexical ID(s) ----\\
                                > relation graph -> shared semantic ID / typed frame
    English lexical ID(s) ----/

    shared semantic ID / typed frame
        -> target-language lexical choices
        -> natural-language realization

The shared semantic representation is an intermediate meaning layer, not a replacement for the original language-specific codes. Preserve the source lexical IDs and text so that translation, explanation and audit can recover which expression produced the interpretation.

### 8.2 Total input coverage and semantic unknowns (mandatory safety invariant)

A finite lexicon cannot contain every future name, neologism, typo, dialect form, code-switched expression or domain-specific term. The architecture must therefore guarantee **representational coverage without pretending to have semantic coverage**.

This is a two-contract design:

**A. Lossless representation contract — every input must be representable.**

- Every Unicode input must have a deterministic path through known lexical IDs, subword/character fallback and ultimately UTF-8 byte fallback.
- The fallback path must cover arbitrary valid Unicode scalar sequences, including unseen scripts, combining marks, emoji, symbols, mixed-language text and malformed/unknown lexical units under a documented normalization policy.
- Unknown words must be decomposable without being discarded or silently rewritten. Preserve exact source bytes/text and source-span offsets; normalization must be reversible or the original must remain separately stored.
- The encoder must never fail merely because a word or phrase is absent from the current lexicon. Unknown lexical units receive compositional/fallback encodings and may be retained as opaque spans.

**B. Semantic interpretation contract — unknown meaning must remain explicitly unknown.**

- A lexical ID may have no semantic link, several candidate senses, or only a partial relation. Absence of a mapping is a valid state, not a data corruption condition.
- Use explicit states such as `KNOWN`, `AMBIGUOUS`, `PARTIAL`, `UNMAPPED` and `INVALID`; define their semantics and permitted downstream behavior.
- For `UNMAPPED` or unresolved `AMBIGUOUS` input, preserve the source span and lexical sequence, attach an unknown/opaque semantic node if the interface requires one, and prevent downstream components from treating it as a known concept.
- Do not map an unknown word to its nearest embedding neighbor as if that were a verified equivalence. Similarity may retrieve candidates, but a separate contextual validation step must approve any semantic relation.
- If a response depends materially on an unresolved meaning, the model must preserve the original expression, qualify uncertainty or ask for clarification. It must not silently omit the unknown concept during generation.

**C. Decoder and round-trip contract.**

- Exact reconstruction of the original input is required from the retained source representation, independent of whether semantic mapping succeeds.
- Semantic-to-language generation is not generally a reversible operation. When exact wording, names, quotations, identifiers or user-defined terms matter, the decoder must use retained source spans or explicit lexical references rather than regenerate them from a lossy semantic summary.
- Generated content must account for every input semantic unit that is relevant to the requested task. A semantic omission check must compare the output plan/meaning against source anchors, including unknown and unresolved anchors.
- If no safe target-language lexical equivalent exists, retain the original term, transliterate only under an explicit policy, or explain that no verified equivalent is available; never invent a translation.

**D. Mandatory coverage and omission tests.**

The evaluation suite must include unseen words, nonce words, new names, misspellings, dialect/slang, rare characters, combining marks, emoji, code-switching, domain terminology, ambiguous polysemes, partial translations and expressions with no target-language equivalent. Measure:
- 100% deterministic encoding coverage for the supported Unicode input domain;
- 100% exact source reconstruction in lossless mode;
- zero silent deletion of unknown source spans;
- unknown/ambiguity detection precision and recall;
- semantic-anchor preservation and omission rate in generated outputs;
- correct abstention/clarification when unresolved meaning changes the answer.

The 100% guarantees apply to deterministic representability and reconstruction under the declared input domain, not to semantic understanding or translation accuracy. Semantic coverage is measured empirically and must never be reported as 100% merely because every input received an ID.

### 8.5 Unified multilingual and symbol repertoire; compression claims must be measured

The research target is a unified numeric representation layer for natural-language text and its associated symbols, not a Chinese-English lookup table. The declared input domain should cover Unicode text across scripts, punctuation, digits, combining marks, emoji, mathematical/scientific symbols, technical notation and mixed-script content. Code, markup and domain-specific symbol systems may be supported through explicitly versioned profiles. Preserve original bytes/text and offsets; do not assume every visible grapheme is one Unicode scalar or one byte.

Every in-domain input must have a deterministic encoding path:
1. registered fixed-width code for a known atomic unit;
2. deterministic composition/segmentation into registered units;
3. fixed-width fallback units for unregistered Unicode scalars or UTF-8 bytes, with exact source preservation;
4. an explicit opaque/invalid-input representation when the input is outside the declared text domain, without silent deletion.

The inventory must be extensible and versioned. New scripts, symbols, terms and user-defined units can be registered without changing the identity of existing codes. Registration must not imply semantic understanding. Lexical/symbol identity, semantic interpretation and contextual expression relations remain separate layers as defined in §§8.1–8.4.

**Do not claim that a universal code table automatically doubles knowledge capacity.** Measure at least four distinct quantities:
- physical representation size (bits/bytes, including code tables, indexes and metadata);
- logical model sequence length (actual input positions/tokens);
- model parameter and activation/attention cost (including embeddings and output heads);
- retained information and task performance (meaning, facts, relations, exact details and generalization).

Fixed-width packing can simplify deterministic slicing and reduce serialization overhead, but by itself it does not reduce Transformer sequence length or create new information. A larger lexical unit may reduce sequence positions only if the model consumes it as one learned model token/embedding; it may also enlarge the vocabulary, embedding/output parameters and data sparsity. Compare against a strong standard BPE baseline on the same corpus, same tokenizer/model budget, same training tokens and held-out tasks.

Define “knowledge density” operationally, for example as independently verified task-relevant facts/relations or held-out task performance per fixed model-parameter, training-compute and context-window budget. Also report exact-recall and semantic-fidelity regressions. A claimed 2× capacity improvement requires a controlled experiment showing approximately twice the useful retained/learned knowledge under matched budgets, without unacceptable degradation in recall, reasoning, multilingual coverage or generation. Token/byte reduction alone is not evidence of knowledge doubling.

Required evaluation: broad script and symbol coverage; Unicode normalization and combining sequences; grapheme clusters; emoji sequences; code-switching; new and user-defined symbols; unknown-unit round-trip; code-table growth/version migration; random-access slicing; and matched-budget language-model training/evaluation against BPE.

### 8.4 Fixed-width logical codes and unambiguous boundaries (owner's design preference)

The owner prefers fixed-width codes to avoid variable-length codeword parsing and confusion between adjacent short/long code units. Adopt **fixed-width logical codewords as the default design constraint for the proposed native numeric language-code layer**. Do not serialize human-readable prefixes, separators, decimal digits or textual labels into the model input.

Requirements:

- Every codeword in a given encoded stream has exactly the same declared bit width. Boundaries are determined by position and width, not by prefix parsing, delimiter guessing or learned heuristics.
- Define the encoded atom/token before assigning an ID: a codeword may represent a character, byte fallback unit, lexical item, multiword expression, structural marker or semantic symbol. Fixed width solves codeword boundary parsing; it does **not** by itself decide where natural-language words or phrases begin. Segmentation is a separate, explicit stage and must be deterministic/versioned or represented with explicit structural markers.
- If multiple atom classes share one stream, reserve fixed bit fields or a versioned namespace/type table so a lexical ID cannot be misread as a byte, structural marker or semantic ID. The type scheme must not introduce variable-length prefixes.
- Keep lexical IDs, semantic IDs and structural/control IDs logically distinct even if they share a fixed-width physical container.
- Unknown input must use the same fixed-width fallback unit format; for byte fallback, each byte value is represented as a fixed-width code unit. Preserve original bytes and offsets for exact reconstruction.
- Choose the actual width only after measuring required inventory capacity, reserved ranges, future growth, embedding-table cost and hardware/storage trade-offs. Do not prematurely declare 8/16/24/32 bits as final. A fixed-width logical ID does not imply allocating a dense embedding row for every possible numeric value: use a versioned ID-to-dense-index mapping or another sparse-safe model interface where appropriate.
- Model input must receive integer IDs/embeddings directly, not textual spellings such as `ZH-001582`, `0x...` or a printed bit string. Report logical sequence length, physical bit count and embedding/model compute separately; bit packing alone does not reduce Transformer token count.

Required tests: exact fixed-width framing across long streams; no boundary drift after insertions/deletions; mixed atom classes and reserved-ID collisions; all-zero/all-one and maximum-ID values; version migration; unknown-byte fallback; exact round-trip; and proof that model preprocessing never converts IDs into verbose textual strings.

**Important trade-off:** fixed-width codes spend the same number of bits on frequent and rare units, so they may be less storage-efficient than entropy-coded variable-length streams. That is an explicit trade-off for deterministic framing and simpler parsing. Evaluate it against the actual objective; do not silently replace the owner's fixed-width preference with variable-length prefix coding.

### 8.3 Time-, context- and register-dependent lexical alignment (no permanent bilingual binding)

**Never encode a translation choice as an immutable one-to-one identity.** A lexical ID identifies a language-specific form (or a defined lexical sense); it does not prescribe one permanent target-language word. A semantic ID identifies a concept/sense under a versioned ontology; it does not prescribe one universal surface expression in every language, region, era or communicative situation.

Represent cross-language alignment as independently versioned relation records, not as hardwired equality between lexical IDs. Each relation record should support:

- source lexical ID and, when resolved, source sense/concept ID;
- target lexical ID or a set of candidate target expressions;
- relation type (exact equivalent, context-limited equivalent, partial equivalent, broader/narrower, paraphrase, idiomatic equivalent, transliteration, etc.);
- domain/topic, locale/region, dialect, register/formality, audience and communicative intent where relevant;
- context predicates and disambiguating evidence;
- confidence/calibration, provenance, annotator or model origin, and review status;
- valid-time interval (when the relation is considered applicable in the language/community) and recorded-time/version (when the system learned or stored it);
- usage evidence, frequency/recency signals and explicit supersedes/retracts links.

A source expression may have zero, one or many target candidates. Candidate ranking is contextual and probabilistic or policy-driven; it is not a permanent binding. If no candidate meets the required confidence or suitability threshold, preserve the source term, paraphrase with qualification, or ask for clarification rather than forcing a translation.

**Do not overwrite historical mappings.** New evidence creates a new relation version or a new scoped relation. Older records remain auditable and may be marked deprecated, superseded or invalid for a specified context/time interval. The system must be able to answer both “what is the best expression now?” and “what mapping was valid/used at that earlier time?” Avoid retroactively changing the meaning of a prior training example by silently updating its dictionary entry.

Distinguish two kinds of change:
1. **Language change:** meanings, idioms, conventions and preferred terms evolve over calendar time and across communities.
2. **Situation change:** even at the same time, a different domain, locale, register, audience or intent can select a different translation.

Training data must preserve the context needed to learn these distinctions. Evaluation must include temporal holdouts and context-shift pairs where the same source word requires different target expressions, plus cases where a once-common translation becomes dated or inappropriate. Measure contextual candidate selection, suitability, calibration, stale-mapping rate and inappropriate forced-translation rate—not just bilingual dictionary lookup accuracy.

**Core design objective:** make the model learn and use reliable code-to-code relationships (lexical ID ↔ semantic ID ↔ lexical ID), with context deciding which relationship applies. Do not force every word to have one universal code or assume that a bilingual dictionary alone solves semantic understanding.

Required workflow:

1. Preserve original text and source metadata.
2. Produce a candidate semantic interpretation.
3. Extract typed semantic anchors: entities, relations, action, polarity, modality, time, quantity, conditions, exceptions and scope.
4. Validate types and domain rules.
5. Use independently adjudicated examples or deterministic evidence where available.
6. Mark ambiguity, partial equivalence and uncertainty; do not force a merge.
7. Keep a trace from every canonical representation back to its source expressions and schema version.

A model-generated equivalence label is a hypothesis, not a ground-truth oracle. Human annotation cost, adjudication rules and model-assisted labeling error must be measured. A small pilot should establish whether the alignment is reliable before scaling the corpus.

Do not silently replace original Chinese/English text with a canonical semantic form in the training corpus. Keep original text, normalized text and semantic representation as linked but distinct views.

## 8.6 Unified addressable semantic knowledge space

The long-term target is not merely a multilingual codebook or a conventional vector database. It is a versioned, addressable knowledge representation space in which lexical forms, semantic concepts, typed structures and their relationships can be located and traversed through stable references.

Keep four distinct but connected subsystems:

1. **Numeric representation registry:** maps supported source spans and typed symbols to fixed-width logical IDs, with versioned namespaces, lossless fallback and source offsets. IDs identify units; they do not prove that the unit has been understood.
2. **Canonical semantic graph:** stores versioned concept/sense/entity/frame nodes and typed edges (for example synonymy, hypernymy, part-of, cause, condition, temporal order, argument roles and cross-language realization). Every edge has a defined direction, scope, provenance and validity/version metadata. Relations must not be inferred solely from vector proximity.
3. **Vector retrieval index:** stores one or more learned vectors for nodes, passages or context-conditioned representations. It supports approximate candidate retrieval and ranking, not authoritative identity or exact relation lookup. Similarity scores must never silently become equivalence edges.
4. **Address and resolution service:** resolves stable references to the correct node/edge/version under the caller's tenant, permissions, schema and task scope. A reference is a locator, not an authorization token; access control is checked on every read.

A minimal node record should carry: stable scoped ID; node type; ontology/schema version; canonical payload or typed attributes; vector model/version reference (if present); provenance; confidence/review state; valid-time and recorded-time; and source-span/alignment links. A relation record additionally carries source ID, relation type, target ID, directionality, qualifiers/context predicates, provenance and version status. Large vectors may live in a separate vector store, while graph records retain their immutable vector reference and model/version metadata.

**Addressing rule:** never treat a vector-store row number, ANN internal offset or transient array position as a durable knowledge address. Use stable logical IDs and resolve them through a versioned registry. Physical storage location may change during compaction, sharding or migration without changing the logical identity. If a node is superseded, preserve the old version and provide an explicit successor relation rather than silently reusing its address.

**Retrieval rule:** use a hybrid path: (a) exact ID/reference lookup where the input already identifies a node; (b) typed graph traversal for known relation questions; (c) vector/lexical retrieval to propose candidates when the intended node is unknown; (d) contextual reranking and independent validation; (e) return the selected node together with provenance, version, confidence and unresolved alternatives. Candidate retrieval must be recall-tested; graph traversal must enforce relation type and scope; ambiguous matches must remain ambiguous.

**Generation rule:** natural-language generation consumes a validated semantic frame or selected graph neighborhood, not an unqualified bag of nearest vectors. The realization layer chooses language-specific expressions according to locale, domain, register, audience and intent. Preserve source anchors and exact literals (names, numbers, units, quotations and identifiers) where required. If the graph lacks a required relation or the retrieved evidence conflicts, the system must abstain, qualify or ask rather than invent a link.

**Critical distinction:** an addressable knowledge graph/vector index can reduce repeated lookup and representation work, but it does not automatically remove information from the Transformer context, reduce logical sequence length, or increase model knowledge capacity. Retrieved nodes still consume context when materialized into model input unless the model has a separately trained and measured memory/reference interface. Report separately: retrieval bytes and latency; graph/vector storage; number of retrieved nodes/edges; materialized context tokens; model FLOPs; answer quality; provenance correctness; and stale/unauthorized reference rates.

**Minimum falsifiable pilot:** build a small multilingual concept graph with independently reviewed nodes and typed relations, stable IDs, versioned vectors and source-span links. Compare (1) ordinary text-only prompting, (2) vector-only retrieval, (3) graph-only exact traversal, and (4) hybrid graph-plus-vector retrieval. Use held-out paraphrases, polysemy, relation-direction traps, temporal updates, contradictory evidence, OOV expressions and permission-boundary cases. Measure candidate recall@k, exact node resolution, relation precision/recall, multi-hop path correctness, provenance/version correctness, context tokens materialized, latency, storage and downstream task accuracy. Include an ablation with retrieval disabled to prove whether the external knowledge space contributes real task value.

Do not claim a “universal vector space library” is complete merely because embeddings exist. The deliverable is the combined, addressable and auditable system: stable identity + explicit typed relationships + context-sensitive vectors + provenance + versioning + permission-aware resolution + natural-language realization.

## 8.7 Multi-granular fixed-code-first recognition and compositional fallback

The owner's intended encoding policy is **registered larger units first, smaller registered units second, character/byte fallback last**. Do not force every word or phrase to be reconstructed from its smallest characters when a stable, exact registered code already exists.

The inventory may contain fixed-width logical codewords for multiple lexical granularities, including (per language/profile): graphemes or characters, morphemes where useful, words, inflected forms, productive compounds, multiword expressions, idioms, collocations and other reviewed recurring expressions. English must explicitly support compounds and multiword expressions; Chinese must support words, idioms and multi-character expressions. Additional languages and symbol profiles follow the same extensible rule. All codewords remain the same fixed logical width; granularity changes the span represented, not the physical codeword width.

### Recognition and fallback policy

1. Preserve the exact source text and offsets before normalization or segmentation.
2. Find registered candidates that match the source span exactly under the declared normalization/profile rules. Do not use fuzzy similarity as an exact dictionary match.
3. Prefer a valid larger registered unit over decomposing that same span into smaller units **when the larger match is contextually and structurally valid**. A phrase match must not cross forbidden boundaries such as document boundaries, markup/code boundaries or incompatible whitespace/punctuation rules.
4. If multiple registered candidates overlap or share a surface form, resolve them using explicit segmentation constraints and context/sense evidence. Do not blindly choose the longest string when it changes meaning or violates a known boundary. Where ambiguity remains, preserve a candidate lattice or explicit ambiguity rather than silently committing to one interpretation.
5. Where no valid larger unit applies, compose the span from smaller registered units (for example compound → morphemes/words; word → subwords/graphemes). Continue deterministically until the entire source is represented.
6. Use fixed-width character/grapheme or byte-fallback codewords only for residual spans that have no registered compositional representation. Unknown input must never be dropped.
7. Emit a trace from every output codeword to its source span, inventory/version and selected granularity. Exact decoding must reconstruct the original source representation.

### Important constraints

- A phrase code identifies a registered surface expression (and optionally a scoped lexical sense); it does not mean that every occurrence has the same semantic interpretation. Context-sensitive semantic resolution remains a separate layer.
- Word boundaries, morphology, whitespace, punctuation and language-specific segmentation rules must be explicit. Fixed-width codewords remove codeword framing ambiguity; they do not themselves discover phrase boundaries.
- The inventory is open and versioned. New words, names, compounds and phrases can be added without invalidating old IDs. Unknown or newly coined compounds must remain composable through smaller units and byte fallback.
- Avoid uncontrolled phrase-vocabulary growth. Candidate admission must use held-out frequency, non-overlapping occurrence counts, contextual stability, coverage gain, dictionary/index bytes, embedding cost, encode/decode throughput and downstream task utility. A phrase should not receive a dedicated code solely because it appeared frequently in a leaky or narrow corpus.
- Keep lexical phrase codes distinct from L5 parameterized templates and L6 semantic/concept IDs. A literal phrase code represents a surface span; a typed template represents a reusable structure with variable slots; a semantic ID represents a meaning. They are not interchangeable.

### Encoder implementation model

Use a versioned multi-granular lexicon/index (a trie or equivalent span index is a candidate implementation) to enumerate exact registered matches, then apply deterministic constrained segmentation. The objective must account for both representation cost and correctness, not simply maximize matched character length. A practical encoder may use dynamic programming or a bounded candidate lattice over valid spans; the implementation must be benchmarked on worst-case overlapping entries and long repeated inputs.

For each source span, the encoder should return:
- selected fixed-width codeword sequence;
- source byte/code-point/grapheme offsets under a documented coordinate convention;
- atom granularity and namespace;
- inventory and segmentation-rule versions;
- alternative candidates or ambiguity status where relevant;
- exact fallback provenance for residual bytes.

### Required tests and acceptance gates

Test exact registered word/compound/phrase matches; phrase versus component overlap; same surface with multiple senses; nested phrases; whitespace and punctuation variants; inflection and productive compounds; code/markup boundaries; cross-language homographs; unknown names and newly coined compounds; Unicode combining sequences; emoji; mixed scripts; long adversarial overlap chains; and inventory version migration.

Acceptance requires 100% source-span coverage and exact reconstruction in lossless mode, zero silent deletion, deterministic output for a fixed inventory/rule version, no cross-boundary phrase matches, and explicit ambiguity handling. Report average and worst-case codewords per source unit, phrase hit rate, fallback rate, lexicon/index size, embedding cost, throughput, latency and held-out downstream quality. Compare against standard BPE and a smaller-unit-only encoder on the same corpus and compute budget.

**Core rule:** use the largest valid registered fixed code when it is safe and appropriate; otherwise compose from smaller registered fixed codes; use character/byte fallback only for what remains unregistered. This is multi-granular fixed-code-first encoding, not an instruction to maximize phrase length at the expense of meaning.

## 8.8 Effective knowledge capacity and parameter-efficiency hypothesis

The strategic hypothesis is that multi-granular fixed-code-first representation, shared semantic identities, explicit typed relations and addressable retrieval may let a smaller ADGI model achieve task quality that conventionally trained larger models require more parameters and compute to reach. This is a hypothesis to test, not a consequence guaranteed by shorter encodings.

Keep the following quantities separate:
- **Physical compression:** serialized bytes/bits per source document.
- **Sequence compression:** logical model input positions/tokens per source document.
- **Representation efficiency:** useful, recoverable semantic facts/relations represented per unit of vocabulary, embedding parameters, storage and compute.
- **Learning efficiency:** held-out task quality per training token, FLOP, wall-clock and energy.
- **Parameter efficiency:** held-out task quality at a fixed total parameter budget, including embeddings, output head, adapters and any trainable memory interface.
- **Effective knowledge capacity:** independently measured coverage and correct use of facts, concepts, typed relations, compositional rules and reasoning patterns under a fixed evaluation protocol.

Reducing surface-token count alone does not demonstrate increased effective knowledge capacity. A large phrase inventory can move cost into embedding/output parameters; external graph/vector storage can move cost outside the model; retrieving more knowledge can increase context tokens and latency. All such costs must be included and reported rather than hidden.

### Required scaling experiment

Compare at least:
1. conventional text + standard BPE baseline;
2. multi-granular fixed-code-first lexical representation without semantic graph;
3. semantic graph/vector retrieval without the new lexical encoding;
4. combined multi-granular encoding + semantic graph/vector retrieval + trained model interface.

Use at least two model parameter scales and matched training/evaluation budgets. Count all trainable parameters (including embedding/output tables and adapters); report external storage and retrieval separately. Match training data provenance, deduplication, train/validation/holdout splits, optimizer/search budget, context budget, hardware and compute as closely as possible. Evaluate on both seen-domain and held-out-domain tasks, multilingual paraphrases, compositional generalization, long-context retrieval, relation reasoning, exact literals and adversarial ambiguity.

Report quality curves against parameter count, training FLOPs, unique source information, logical sequence tokens, physical bytes, external-memory bytes, retrieval latency and inference cost. Include ablations and confidence intervals across multiple seeds where feasible.

A claim that a smaller model exceeds a much larger model is permitted only for a named evaluation scope and only when:
- the smaller system's aggregate held-out quality is statistically and practically higher under the matched protocol;
- gains are not explained by extra hidden trainable parameters, extra training compute, test leakage, external retrieval unavailable to the baseline or a larger context budget;
- factual accuracy, calibration, robustness, multilingual coverage and exactness are not materially regressed;
- the full cost of encoder, decoder, embedding tables, graph/vector store, retrieval and serving is disclosed.

Do not convert compression ratios into parameter-equivalence ratios (for example, do not claim that a 10x shorter sequence makes a model equivalent to a 10x larger parameter model). The valid target is a measured quality/cost Pareto improvement: more held-out capability for the same total cost, or the same capability for less total cost.

## 9. Small translator / encoder / decoder architecture

The proposal's “small model translates all text into compact code, large model trains on the compact code” requires a strict distinction between deterministic tokenization and learned semantic translation.

### 9.1 Deterministic front-end

Use a deterministic tokenizer for literal character/subword/phrase IDs. It must be versioned, reversible and independent of a learned semantic model. There is no need to train a small neural model merely to map a known dictionary entry to its ID.

### 9.2 Optional semantic encoder

A small model may propose L5/L6 semantic structures. It must output typed values and confidence/uncertainty, retain source spans and abstain when uncertain. It is not allowed to delete or overwrite the original text.

### 9.3 Main-model training

Training the main model on a new ID vocabulary changes the model's input/output distribution and embedding dimensions. A tokenizer swap is not a harmless preprocessing change. It requires:
- a frozen tokenizer artifact and digest;
- an explicit vocabulary-to-embedding mapping;
- checkpoint/tokenizer compatibility checks;
- a training plan for new or remapped embeddings and output head;
- paired original-text and compact-representation data;
- held-out evaluation against the standard-tokenizer model;
- a rollback path.

A model trained only on compact codes may become dependent on that code language and may not understand ordinary human language without a reliable front-end. Conversely, if the model must still understand ordinary text directly, its tokenizer and natural-language training path remain necessary.

### 9.4 Inference and answer path

At runtime, preserve the original user message. The front-end may provide:
- original tokenized text;
- an optional semantic candidate;
- schema/version and source-span links;
- confidence and unresolved fields.

The main model reasons over an explicitly specified input contract. Output is validated, then realized into natural language. The response must be traceable to the original request and must not depend on an unverified semantic rewrite.

## 10. Training data design

Every example should retain multiple linked views rather than storing only a compressed string:

- stable sample ID;
- source language and source text;
- normalized text, if applicable;
- tokenizer ID sequence and tokenizer digest;
- optional L5 typed template;
- optional L6 canonical semantic structure;
- source spans and alignment links;
- semantic anchors and validation results;
- provenance, license/authorization, collection time and deduplication family;
- split assignment and quality status.

Do not count alternate encodings of the same sentence as independent knowledge. Do not inflate corpus size by counting Chinese, English, normalized and compact versions as separate unique semantic facts.

Required data categories include:
- ordinary statements and paraphrases;
- Chinese/English and additional-language equivalents;
- negation, modality and temporal scope;
- quantities, units, thresholds and ranges;
- conditions, exceptions and counterfactuals;
- coreference and multi-sentence references;
- idioms, proverbs and fixed expressions in context;
- ambiguous and out-of-domain examples;
- code, JSON, tables and mixed-script content where the model is expected to handle them.

The alpha66 dataset is a programmatically generated Chinese construction/slot-grounding diagnostic set (3,943 training and 980 holdout records). It is not representative general-language pretraining data. The repository's earlier 1,448,879 figure was bytes, not measured tokenizer tokens. No provenance-qualified general-pretraining corpus is established by that count. The MTC 3M manifest is a target plan, not a collected 3M corpus.

## 11. Experimental design

Experiments are staged so that a failure in one layer does not invalidate another.

### Experiment A — tokenizer-only baseline

Compare:
- fixed UTF-8 byte fallback;
- existing ADGI ByteBPE;
- standard Hugging Face ByteLevel BPE;
- standard SentencePiece BPE;
- any future materially different phrase-aware tokenizer.

Use identical train/validation/holdout document-family splits. Fit tokenizers on train only. Report actual vocabulary size, per-language/domain token counts, bytes/token, tokens per character, exact round-trip, source offsets, dictionary/model-file size, training time and encode/decode throughput.

### Experiment B — physical storage coding

Take the exact same token-ID sequences and compare:
- fixed-width bit packing;
- variable-length integer coding;
- selected entropy coding;
- textual decimal/hex/base-12/base-100 serialization only as diagnostic controls.

Report serialized bytes including headers, vocabulary/dictionary, index and framing overhead. The model-token sequence must remain identical. This experiment cannot claim reduced Transformer context or attention cost.

### Experiment C — L5 template representation

Compare ordinary text input against typed parameterized template input on the same semantic tasks. Measure exact slot/value accuracy, scope, negation, modality, time, quantity, exception preservation, abstention and downstream task correctness.

### Experiment D — L6 cross-language alignment

Use independently adjudicated Chinese/English paraphrase pairs and held-out expression families. Measure semantic-equivalence precision/recall, exact anchor accuracy, ambiguity handling, abstention, cross-language task transfer and annotation/adjudication cost.

### Experiment E — integrated learning ablation

Only after A-D have credible results and a compute/data plan exists, compare:
- standard tokenizer + ordinary text;
- standard tokenizer + auxiliary L5/L6 supervision;
- any justified compact representation + explicit paired natural-language bridge.

Keep model architecture, parameter count, training data provenance, compute budget and evaluation set controlled. Report training FLOPs, wall-clock, tokens, optimizer steps, memory, convergence and held-out task performance. No claim of reduced training cost is allowed from token count alone.

## 12. Metrics and acceptance criteria

### Tokenizer metrics
- actual vocabulary size;
- held-out logical token count;
- tokens per Unicode character and per CJK character;
- bytes per token;
- unknown/fallback rate;
- exact round-trip and source-span coverage;
- tokenizer artifact size;
- embedding/output-head parameter overhead;
- training and encode/decode throughput.

### Physical coding metrics
- serialized bytes per original text;
- dictionary/index/header overhead;
- encode/decode throughput;
- exact reconstruction;
- no change to logical model-token count.

### Semantic metrics
- exact entity/relation/predicate accuracy;
- polarity, negation, modality and scope accuracy;
- time, quantity, unit and threshold accuracy;
- semantic-equivalence precision/recall;
- ambiguity detection and abstention;
- provenance traceability;
- downstream task/execution correctness.

### Model metrics
- held-out task quality;
- cross-lingual transfer;
- compositional generalization;
- robustness to rare words and unseen phrases;
- training compute and wall-clock to a fixed quality target;
- inference latency and memory.

**Acceptance rule:** a new tokenizer must beat standard BPE on held-out data and remain favorable after total artifact and model-parameter costs. A semantic layer must independently improve task performance or data efficiency without unacceptable semantic errors. A physical codec is accepted only for a demonstrated storage/transport benefit and must not be described as a model-context optimization.

## 13. Corpus, compute and scaling constraints

The previously circulated 1.45M number is not a verified token count. It was derived from a repository byte count. Before any scaling-law or model-size calculation, generate a checksum-addressed corpus manifest with:
- source and license/authorization evidence;
- exact documents and byte counts;
- tokenizer name/version/digest and exact token count;
- deduplication and near-duplicate policy;
- train/validation/holdout split-family assignments;
- language/domain distribution;
- quality and provenance status.

Do not plan hundreds of millions of training tokens or a 35M-parameter multi-arm study until the actual corpus and compute budget are measured. Chinchilla-style token/parameter ratios are heuristics for compute-optimal scaling, not a hard universal minimum and not something token compression can satisfy by relabeling the same text.

## 14. Checkpoint, compatibility and security rules

- Every tokenizer/semantic schema has an immutable version and digest.
- Checkpoints record tokenizer digest, vocabulary size, special-token map and embedding/output-head dimensions.
- A checkpoint cannot load under a different token-ID mapping unless an explicit, tested migration is performed.
- Runtime semantic candidate IDs are scoped to tenant, request, schema version and authorization context; they are references, not authority.
- Preserve original text and source spans for audit, recovery and re-decoding.
- Do not allow semantic normalization to silently remove negation, thresholds, time, scope or uncertainty.
- Unknown or malformed IDs, schema mismatches and digest mismatches fail closed.
- Do not execute generated code or plans merely because a compact representation parses.

## 15. Phased roadmap and deliverables

### Phase 0 — consolidate decisions (current)

Deliverables:
- this unified roadmap;
- HALC/BPE measured result and negative decision;
- separate L5/L6 semantic research boundary;
- no production integration.

Exit: owners agree on layer boundaries and no duplicate tokenizer experiment remains active.

### Phase 1 — establish the real corpus

Deliverables:
- immutable source manifest and license/provenance records;
- exact tokenizer token counts (not byte estimates);
- deduplication report and split-family policy;
- representative Chinese, multilingual, code and document-domain evaluation slices.

Exit: corpus is sufficient for the intended tokenizer comparison and the exact data is reproducible.

### Phase 2 — establish the standard tokenizer baseline

Deliverables:
- reproducible standard BPE artifacts at matched and practical vocabulary sizes;
- exact held-out token/byte/latency/round-trip report;
- vocabulary and embedding/output-head cost calculation.

Exit: stable baseline and clear measured gaps. No custom tokenizer work without a specific gap it addresses.

### Phase 3 — physical code experiment

Deliverables:
- radix/bit-packing/variable-length/entropy-code comparison on identical token IDs;
- complete artifact and framing accounting.

Exit: choose a storage codec only if it materially reduces physical bytes. Do not change model-tokenization based on this phase.

### Phase 4 — L5 typed expression pilot

Deliverables:
- narrow typed template grammar;
- slot schema and semantic invariants;
- paired examples and independent validation set;
- accuracy, ambiguity and abstention report.

Exit: demonstrated semantic fidelity and task utility.

### Phase 5 — L6 cross-language pilot

Deliverables:
- adjudicated bilingual equivalence set;
- canonical semantic schema and provenance trace;
- held-out equivalence and downstream transfer evaluation;
- annotation cost and uncertainty report.

Exit: reliable semantic alignment without forcing uncertain equivalence.

### Phase 6 — model integration experiment

Deliverables:
- paired original/compact data pipeline;
- immutable tokenizer/schema artifacts;
- controlled model-training ablation;
- checkpoint compatibility and rollback tests;
- measured compute/quality comparison.

Exit: a demonstrated end-to-end gain over standard-tokenizer baseline. Only then may a separate production proposal be considered.

## 16. Explicit stop / continue rules

| Finding | Action |
|---|---|
| Character/word/phrase dictionary loses to same-size BPE | Stop custom L1-L4 merge/tokenizer work |
| Radix changes only printed digits | Treat as serialization only; no model-token claim |
| Physical codec saves bytes but adds unacceptable latency/metadata | Reject or restrict to archival/transport use |
| L5 preserves typed semantics and improves task/data efficiency | Continue L5 independently |
| L6 equivalence cannot be independently validated | Do not merge meanings; retain source text and uncertainty |
| Compact-only training harms ordinary-language understanding | Keep natural-language bridge and paired training |
| New tokenizer reduces token count but increases total model cost or harms quality | Reject tokenizer change |
| Corpus provenance/token count is unknown | Block scaling claims and large training experiments |

## 17. Current implementation and evidence index

- HALC prototype and matched BPE evaluation: PR #180, research-only.
- Measured tokenizer report: docs/HALC_STANDARD_BPE_BASELINE_RESULTS_20261217.md.
- HALC prototype history: PR #179; superseded by the integrated evaluation in PR #180.
- Semantic representation research boundary: docs/ADGI_SEMANTIC_REPRESENTATION_LAYER_RESEARCH_V0_1.md.
- Current measured HALC result: workflow #50077897331; HALC focused tests and compile check passed, and the benchmark artifact was uploaded.
- The alpha66 diagnostic corpus is not a general-language pretraining corpus.
- No production tokenizer replacement, model retraining, checkpoint migration, merge, release or deployment is included.

---

## Appendix A. Example of the complete distinction

Source Chinese:

“如果订单金额超过1000元，就需要经理审批。”

1. **Original text:** retained exactly.
2. **Lossless tokenizer:** maps characters/subwords to stable IDs; decoding reproduces the source.
3. **Physical serialization:** packs those same IDs into fewer storage bytes, if beneficial.
4. **L5 template:** IF amount > 1000 CNY THEN require manager approval.
5. **L6 alignment:** an English sentence with exactly the same predicate, threshold, currency, modality and approval condition may map to the same canonical semantic representation.
6. **Model output:** validated result is rendered back into Chinese or another requested language.

The L5/L6 form is not a reversible spelling of the source. It is a structured interpretation. It must therefore retain a link to the original and be validated separately.

## Appendix B. Non-negotiable invariants

- No loss of negation, modality, threshold, unit, time boundary, scope or exception.
- No semantic merge based only on similar wording.
- No test/holdout leakage into tokenizer or dictionary construction.
- No confusion between bytes, characters, logical tokens, vocabulary size and semantic units.
- No claim that radix notation creates token savings.
- No model/checkpoint tokenizer change without explicit version binding and migration tests.
- No large training plan without verified corpus and measured compute budget.
