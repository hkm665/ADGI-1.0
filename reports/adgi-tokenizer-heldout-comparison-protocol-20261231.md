# ADGI tokenizer held-out comparison protocol

Date: 2026-12-31
Status: protocol draft; no tokenizer candidate training or model pretraining authorized by this document.

## 1. Research question

Determine whether a genuinely distinct, open-growth tokenizer can improve held-out natural-language representation efficiency over the current reversible UTF-8 byte and byte-level BPE baselines, without losing exact text reconstruction or making encoding/decoding impractical.

The current append-only Byte-BPE extension is a vocabulary lifecycle mechanism, not yet a distinct phrase-first/word-next representation. Do not report append-only growth itself as a compression or language-learning advantage over ordinary BPE.

## 2. Frozen data boundary

Use the audited OpenAssistant OASST1 source snapshot only as a reproducible pilot:

- Source revision: `a2c461b87baf5f2c581c20ca75d13d4e7b21c5cb`
- Source archive SHA-256: `2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7`
- Existing filtered split: 3,630 train trees and 403 validation trees.
- Train-side tokenizer fitting may use only the 3,630 training trees.
- Validation trees are held out by complete conversation tree and must never influence vocabulary discovery, merge learning, phrase extraction, frequency thresholds, normalization rules, or hyperparameter selection.

This OASST1 pilot is English/Chinese filtered dialogue data, not evidence of broad multilingual coverage. Report English and Chinese separately, plus a combined result. Any broader multilingual claim requires a separately frozen corpus and split before evaluation.

Do not upload raw source archives or prepared corpus rows as workflow artifacts. Reuse the existing audited source manifest and deterministic split provenance.

## 3. Candidate set

Evaluate these as distinct systems:

1. UTF-8 byte fallback baseline: exact reversible byte representation with reserved control IDs.
2. Standard byte-level BPE baseline: trained only on the training split, using deterministic tie-breaking and the same normalization policy as the candidate.
3. ADGI open-growth candidate: a separate implementation whose unit-discovery mechanism is explicitly specified before coding. It may discover reusable multi-character phrases, words, and smaller fallback units from observed text, but:
   - no fixed semantic-domain partitions or permanent language-specific ID ranges;
   - no hard-coded grammar or semantic labels;
   - no arbitrary fixed vocabulary ceiling;
   - new IDs append without changing existing IDs or byte meanings;
   - unknown/unseen text always has a lossless character/byte fallback;
   - phrase/word boundaries must be learned or observed from text, not inferred from token-ID prefixes;
   - all learned units remain auditable through a deterministic snapshot fingerprint and lineage.

The candidate must be materially different from the BPE baseline. A literal fixed n-gram inventory is not sufficient novelty and must not repeat the rejected HALC L2-L4 literal n-gram route.

## 4. Fairness and vocabulary accounting

- Fit every learned tokenizer on exactly the same training documents and text normalization.
- Never fit on validation text.
- Report each tokenizer's natural stopping vocabulary size and stopping rule.
- Also report matched-size comparison points where candidates can be compared at similar vocabulary sizes. These are measurement points only, not hard vocabulary limits or architecture constraints.
- Include reserved/control IDs in total vocabulary accounting and separately report usable text-unit count.
- If a candidate requires side tables, boundary metadata, or auxiliary dictionaries, include their serialized byte size in storage accounting.
- Do not compare token counts alone while ignoring metadata or runtime cost.

## 5. Required held-out metrics

Report each language separately and combined:

### Representation efficiency
- total text tokens, excluding BOS/EOS and other control tokens;
- tokens per Unicode code point and tokens per UTF-8 byte;
- UTF-8 bytes per text token;
- compression ratio against raw UTF-8 bytes and against byte fallback;
- P50/P90/P95/P99 token counts per document;
- per-document distribution, not only corpus-wide averages.

### Fidelity and fallback
- exact decode/round-trip success rate;
- count of malformed UTF-8 outputs;
- unknown/fallback coverage and fraction of text represented by fallback units;
- exact preservation of whitespace, punctuation, casing, emoji, and mixed Chinese/English text.

### Runtime and storage
- encode throughput in UTF-8 MB/s and documents/s;
- decode throughput in UTF-8 MB/s and documents/s;
- median and P95 per-document latency after warm-up, with at least five measured repetitions;
- peak process memory during fit, encode, and decode;
- tokenizer snapshot serialized size, including auxiliary metadata.

### Distribution and auditability
- vocabulary size and number of units actually used on held-out data;
- held-out frequency coverage by unit rank/frequency bucket;
- share of vocabulary never used in held-out data;
- deterministic fingerprint stability across repeated runs;
- append-only ID stability after extension;
- explicit report of training/validation tree counts and corpus fingerprints.

## 6. Execution controls

- Keep all scripts, raw metric JSON, reports, and workflow outputs in the Get Hope GitHub repository/cloud environment.
- Run tokenizer-only fitting and evaluation. Do not instantiate a Transformer, run forward/backward, call optimizer.step, or update model weights in this protocol stage.
- Freeze source revision, filters, split fingerprint, normalization, candidate config, and code commit before the held-out evaluation.
- Run each tokenizer from a clean deterministic state; record code commit and tokenizer fingerprint.
- No candidate may be selected based only on aggregate token reduction if it fails exact reconstruction, language-specific coverage, or practical runtime requirements.

## 7. Decision gates

A candidate may proceed to pair-aware window-budget evaluation only if all are true:

1. 100% exact round-trip reconstruction on held-out text.
2. No hidden use of validation text during fitting or candidate selection.
3. It improves held-out representation efficiency over standard byte-BPE at a comparable vocabulary/storage budget, with language-specific results reported.
4. It does not achieve the compression result by moving equivalent cost into unreported side metadata or prohibitive runtime/memory.
5. Its append-only growth and snapshot lineage tests pass without changing prior token IDs or byte meanings.

A pass here is tokenizer evidence only. It does not establish improved model learning, dialogue ability, or permission for production pretraining.

## 8. Current status

- This is a protocol draft, not an experiment result.
- The current Byte-BPE implementation remains the reversible baseline.
- The phrase-first/word-next candidate has not yet been implemented or evaluated.
- No tokenizer was selected, no production tokenizer was changed, no sampler was modified, and no model weights were updated.
- OASST1 production eligibility remains `NOT_APPROVED`.


## 9. Explicit serialized-cost convention (frozen before candidate scoring)

For tokenizer-only representation/storage comparisons, use one reproducible training-input representation:

- Encode each document independently to its text token IDs, excluding BOS/EOS and padding.
- Serialize each token ID as a fixed-width unsigned 64-bit little-endian integer (8 bytes per ID). This matches the width of PyTorch `torch.long` tensors used by the native data pipeline; it is a comparison/storage convention, not a claim about a future packed on-disk corpus format.
- Serialize tokenizer metadata as UTF-8 JSON from the tokenizer's canonical `to_metadata()` mapping, using sorted keys and separators `(',', ':')`, with no ASCII escaping. Count the exact resulting byte length, including all phrase/merge entries, fingerprints, lineage, schema and auxiliary metadata.
- Total comparison bytes = concatenated per-document token-ID stream bytes + canonical tokenizer metadata bytes. Report token count and metadata bytes separately as well as the total.
- Exclude BOS/EOS, batch padding, model weights, optimizer state and runtime process memory from this representation-size metric; measure runtime/memory separately as required in Section 5.

For greedy BAPL phrase selection, each proposed addition must be evaluated by the exact marginal reduction in the above total bytes, not by subtracting token counts from an unrelated approximate dictionary-byte constant. Re-encode the affected training documents under the current and proposed phrase dictionaries (or prove an equivalent exact incremental calculation), and compute the canonical metadata byte delta from the actual metadata serializer. This is especially important after earlier phrase selections, when a later candidate may contain an existing phrase token. A candidate is eligible only when the exact marginal total-byte change is strictly beneficial. Keep the scoring algorithm deterministic and work-budgeted.

If the native data pipeline later changes its token-ID representation or checkpoint metadata serialization, version this convention and report both the frozen comparison and actual deployment representation; do not silently mix units.


### Extension snapshots and parent-lineage accounting

For `extend()`, the baseline is the actual parent snapshot: encode only the supplied extension documents with the parent tokenizer and include the parent's complete canonical metadata. A proposed child candidate must be constructed with the exact `parent_fingerprint`, appended `lineage_fingerprints`, all existing phrase entries, and the proposed new phrase. Compare the full candidate-child total against the actual parent total. Do not compare against a hypothetical child with lineage already installed, because that would hide the storage cost of creating the child snapshot.

Mining sequences for extension must preserve existing phrase-token matches as atomic units; contiguous byte-fallback runs are reassembled and passed through the same reversible lexical-span segmentation before new candidates are mined. This allows later additions to contain existing phrases without changing their IDs or byte meanings.

The extension objective covers the newly supplied extension documents plus the full parent/child tokenizer metadata. It does not include historical documents from earlier training rounds unless those documents are explicitly supplied again. Therefore it is an exact incremental-extension accounting rule for the supplied extension corpus, not a claim about cumulative compression over all prior training text.

If no candidate has strictly positive total-byte gain against the actual parent snapshot, `extend()` returns the original parent object and does not create a lineage-only child.
