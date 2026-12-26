# ADGI 12-Layer Integrated Learning Plan

## Status and scope

This is the 12-layer research candidate for the next real-data dialogue training pilot. The assignments are learning emphases and diagnostic hypotheses, not fixed or exclusive layer functions. The objective is to test whether a compact 12-layer decoder can acquire the capabilities needed for ordinary Chinese/English dialogue. These descriptions are not hand-coded semantic modules.

## Architecture contract

- 12 Transformer blocks; dense SwiGLU feed-forward network.
- Candidate dimensions: d_model=512, 8 query heads, 4 KV heads, d_ff=1408.
- Tied token embeddings and RoPE positional encoding; active sequence window is specified by the run.
- Next-token prediction remains the primary pretraining objective. Dialogue SFT supervises assistant response tokens and EOS only.
- Preserve causal self-attention, residual pathways and full hidden-state communication across all 12 blocks. No hard layer isolation or one-task-per-layer masks.

## Twelve integrated learning emphases

| Layer | Main emphasis | Fine-grained phenomena | Diagnostic evidence |
|---|---|---|---|
| 1 | Text/token foundations | UTF-8-safe token sequences, character/subword composition, whitespace, punctuation, digits, positions and boundaries | Round-trip, boundary minimal pairs, mixed-script continuation |
| 2 | Lexical/morphological composition | Chinese word patterns, English morphology, compounds, phrases, rare-word composition, contextual polysemy | Held-out word completion and contextual sense contrasts |
| 3 | Basic syntax | Word order, phrase attachment, subject/predicate/object, modifiers, function words, particles and prepositions | Grammatical minimal pairs and role-reversal contrasts |
| 4 | Complex syntax/scope | Clauses, coordination, embedding, long dependencies, negation, quantifier scope, conditionals and comparison | Controlled clause, negation and scope tests |
| 5 | Entities/events | Entity mentions, types, attributes, event structure, participants, actions and states | Entity tracking and event-role questions |
| 6 | Semantic relations | Time, space, quantity, degree, cause, condition, purpose, result, comparison and category relations | Relation classification and answer consistency |
| 7 | Context/discourse tracking | Coreference, ellipsis, implicit arguments, topic continuation/switching and context recovery | Multi-sentence reference and context-restoration tests |
| 8 | Long-form structure/logic | Sentence relations, discourse structure, temporal/causal chains, evidence, conclusions, counterexamples and contradictions | Multi-paragraph consistency and evidence-grounded questions |
| 9 | Dialogue understanding | User intent, dialogue acts, multi-turn state, follow-up, correction, clarification and constraint tracking | Multi-turn sets with controlled history changes |
| 10 | Response planning | Decomposition, relevant fact selection, prioritization, answer structure, explanation, examples, comparison and summary | Task completion, relevance, coverage and instruction-following |
| 11 | Language realization | Fluent Chinese/English, grammar, collocation, cohesion, tone, register and cross-lingual consistency | Human-rated fluency and language-specific error analysis |
| 12 | Output integrity | Question-answer alignment, completeness, contradiction/repetition control, safe stopping, EOS and coherent final response | EOS termination, truncation, repetition and completeness audits |

## Cross-layer requirements

1. Every block receives the normal causal context through attention and residual streams. A layer emphasis does not prevent it from representing other phenomena.
2. Lexical, syntactic, semantic, discourse and generation information can emerge across multiple depths. This table is a diagnostic map, not a claim of strict localization.
3. EOS and output control are learned throughout next-token prediction and dialogue SFT; Layer 12 is not the only place that learns stopping.
4. Do not add 12 independent auxiliary losses by default. First establish a next-token/SFT baseline and run layer-wise probes. Add auxiliary objectives only after controlled ablations demonstrate benefit.
5. A probe decoding information from a hidden state does not prove generation causally uses it. Use minimal pairs, controlled context changes and, where feasible, activation interventions.

## Layer-wise attention learning contract (required before the next training run)

### What is specified, and what is not

The layer map below specifies the *relations and information dependencies* each block must be tested for. It does not assign a permanent semantic job to an individual attention head, force attention maps to imitate hand-written patterns, or claim that a particular phenomenon is exclusively represented at one depth. All blocks retain causal access to the preceding context, residual communication, and the ability to represent any useful feature.

The current 8-query-head / 4-KV-head grouped-query attention shares each KV head across two query heads. Therefore, do not describe the eight query heads as eight independent memory channels. Head indices are not given fixed language roles. Attention weights alone are not evidence of understanding: each claimed capability needs a held-out behavioral test and, where feasible, a causal intervention.

### Per-layer attention targets and evidence

| Block | Relations attention should be able to use | Controlled evidence (held-out) |
|---|---|---|
| 1 | Local token neighborhood, token boundary, punctuation, whitespace, byte/subword continuity, nearby position | Boundary and punctuation minimal pairs; mixed Chinese/English token continuation; compare with local-context masking |
| 2 | Non-adjacent pieces of a word/phrase, repeated lexical mentions, morphology and contextual sense cues | Rare-word composition, phrase completion and same-word/different-context sense contrasts |
| 3 | Predicate-to-argument links, subject/object role, modifier attachment, function-word scope within a sentence | Word-order and role-reversal minimal pairs; attachment ambiguity pairs |
| 4 | Long-distance clause links, nested clause boundaries, negation, conditionals, comparison and quantifier scope | Same-sentence pairs differing only in negation/scope; long-dependency tests with distractors |
| 5 | Entity mentions across a sentence, entity-to-attribute links, event predicate to participants and temporal/state cues | Entity swaps, attribute binding, event-role swaps and multi-mention tracking |
| 6 | Cross-token semantic relations: cause/effect, time, space, quantity, purpose, condition and comparison | Relation-controlled pairs; change one relation while holding lexical overlap high |
| 7 | Coreference, ellipsis recovery, implicit arguments, topic continuity and topic-shift cues across turns/sentences | Antecedent swaps, omitted-argument recovery, topic-switch and history-removal tests |
| 8 | Evidence-to-claim links, discourse transitions, causal/temporal chains, contradiction and counterexample relations over longer spans | Multi-paragraph evidence questions; reorder/remove one premise and test answer changes |
| 9 | User-intent cues, dialogue-act dependencies, turn-to-turn constraints, corrections and follow-up references | Multi-turn paired histories; alter one prior constraint and test whether response follows the changed history |
| 10 | Query-to-relevant-context selection, constraints-to-answer-plan links, evidence selection and comparison dimensions | Distractor-heavy prompts, constraint addition/removal, coverage and relevance tests |
| 11 | Long-range agreement, collocation, bilingual context, style/register and coherence dependencies during response realization | Chinese and English generation sets; controlled register and agreement changes; human fluency ratings |
| 12 | Whole-response consistency, unresolved-question coverage, repetition cues, answer-to-prompt alignment and stopping context | Completeness, contradiction, repetition, truncation and EOS tests; compare continuation with stop decisions |

These are depth-wise emphasis hypotheses, not isolated capabilities. A later block may still need lexical or syntactic information, and an earlier block may encode useful discourse signals.

### Executable block-attention intervention diagnostic

The first executable intervention tool is `scripts/diagnose_layer_attention_ablation.py`. It evaluates held-out contrast cases with a positive and negative candidate answer, then repeats scoring while zeroing one Transformer block's self-attention output at a time. Residual and FFN paths remain intact. The report contains baseline preference margins, per-layer sensitivity, Chinese/English breakdowns and per-relation-family results.

Input is UTF-8 JSONL, one case per line, with these required non-empty string fields:

- `case_id`: unique case identifier;
- `language`: `zh` or `en`;
- `relation_family`: one of the controlled dependency families (for example `coreference_ellipsis`, `scope_negation_condition`, `predicate_argument`);
- `context`: controlled preceding context;
- `question`: query to answer;
- `positive`: answer supported by the context;
- `negative`: plausible contrast answer contradicted by the context.

Example only (not an evaluation result):

```json
{"case_id":"zh-coreference-001","language":"zh","context":"小王把书放在桌上。后来他离开了。","question":"谁离开了？","positive":"小王。","negative":"桌子。"}
```

Run after a checkpoint and a separately held-out case file exist:

```bash
python scripts/diagnose_layer_attention_ablation.py --checkpoint path/to/model.pt --cases path/to/heldout-attention-cases.jsonl --output attention-ablation-report.json
python -m unittest discover -s tests -p 'test_layer_attention_diagnostics.py' -v
```

This first tool measures block-level attention contribution, not individual query-head specialization. `data/diagnostics/12_layer_attention_smoke_v1.jsonl` is a 24-case bilingual smoke suite with one case per relation family per language; it validates the execution path only and is far too small to support layer-role conclusions. A formal suite still needs repeated templates, lexical-overlap controls, distractors, matched-length candidate pairs, source/split provenance and adequate sample counts per family/language. Add matched random/control ablations before making causal claims. Do not use diagnostic cases for training.

### How these targets are learned

1. Keep causal self-attention, RoPE, residual streams and the shared hidden-state pathway intact. Do not impose layer-specific causal masks that remove useful context.
2. Keep next-token prediction as the main language-model objective. For dialogue SFT, continue masking user/context tokens and supervising assistant targets plus EOS.
3. Build a separate, versioned layer-diagnostic suite from controlled minimal pairs and held-out examples. Each example must record the target relation, language, source/split and expected behavioral change.
4. First measure the baseline with frozen-model probes and behavioral tests. A probe is diagnostic only; it is not itself a training objective and does not prove the model uses the feature.
5. For causal evidence, compare normal inference with carefully defined attention-head, layer-output or context-edge ablations/interventions. Report loss and task-behavior changes against matched controls. Do not infer causality from attention heatmaps or head visualizations.
6. Only introduce an auxiliary objective if a reproducible deficit is found and a controlled ablation shows that the objective improves held-out behavior without harming general language modeling. Do not add twelve arbitrary per-layer losses.
7. Report each layer's diagnostic results separately for Chinese and English, plus aggregate results, confidence intervals or repeated-seed variation where feasible, and negative results. Do not label a layer as having learned a target merely because its attention weights look plausible.

### Training gate

A run must not be described as having validated the 12-layer attention-learning design unless it records:
- the exact model/configuration and data/tokenizer fingerprints;
- baseline held-out next-token metrics and generated responses;
- layer-wise diagnostic results for all twelve blocks;
- controlled intervention results for the tested dependencies;
- Chinese/English breakdown and regression checks.

The currently running OASST1 expansion run was launched before this contract was added. It remains useful as a training-pipeline and baseline experiment, but it does **not** validate this layer-wise attention contract. Do not retrofit this claim onto its results. The next training run must include the diagnostic suite; any additional attention-specific training objective requires evidence and a separately reviewed ablation first.

## Training and evaluation sequence

### A. Tokenizer and data integrity
- Train the tokenizer on training text only; never fit it on validation/test text.
- Report vocabulary coverage, UTF-8 round-trip failures, tokens per byte, and language/domain/length strata.
- Preserve Chinese and English representation and report both separately.

### B. Language-model learning
- Use broad, rights-cleared Chinese/English text for next-token pretraining.
- Keep validation and test sources isolated from training.
- Track train/validation loss, token counts, gradient health, throughput, checkpoint integrity and sample generations.
- Falling loss alone is not evidence of conversational ability.

### C. Dialogue adaptation
- Use tree-isolated multi-turn conversations.
- Mask loss on user/context tokens; supervise assistant targets and EOS.
- Evaluate unseen conversation trees and generate deterministic and sampled responses for human review.

### D. Layer diagnostics and comparison
- Capture hidden states and evaluate layer-wise probes from the table.
- Compare 12-layer and deeper candidates with the same tokenizer, data, token budget and evaluation protocol.
- Report Chinese and English separately, including multi-turn context, long-answer integrity, repetition, hallucination, EOS and human preference.
- Do not claim parity with a 48-layer model until matched-budget experiments support it.

## Acceptance gates

A run is an engineering success only if it records non-zero optimizer steps, a valid checkpoint hash, fresh-process restore, held-out evaluation and generated samples. A language-capability claim additionally requires human review and held-out task results. A small OASST1 pilot is dialogue training, not broad pretraining or general-purpose model qualification.

## Current pilot limitation

The first 12-layer OASST1 run is a limited CPU dialogue-SFT experiment to validate training, checkpointing, restoration and generation. Its corpus size, sequence window and training budget are insufficient to establish general conversational competence. Broad language pretraining remains a separate required stage and must use a rights-approved corpus.