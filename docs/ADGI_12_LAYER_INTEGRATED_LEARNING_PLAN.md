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