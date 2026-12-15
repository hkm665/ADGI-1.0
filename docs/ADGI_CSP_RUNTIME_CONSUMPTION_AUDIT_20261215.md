# ADGI NLP → Runtime CSP Consumption Audit (2026-12-15)

## Scope and evidence

Audited the branch `chatgpt/nlp-system-integrated-20261214` by reading:
- `adgi/language_provider.py`
- `adgi/nlp_system.py`
- `adgi/task_model.py`
- `adgi/capability_registry.py`
- `adgi/capability_schemas.py`
- `adgi/runtime.py`
- `adgi/task_candidate_compiler.py`
- `tests/test_nlp_task_candidate_csp_runtime.py`

This is a static call-path and contract audit, not a claim that the full branch CI is green.

## Confirmed integration path

1. The language provider validates a bounded intent draft with typed fields including entities, relations, constraints, temporal context, coreferences, ambiguities, clarification questions and discourse updates.
2. NLP persistence associates the interpretation and semantic graph with a specific conversation turn.
3. `prepare_task_model_candidate` checks the semantic graph against the persisted semantic frame and source turn, projects graph nodes/edges into typed semantic fields, and carries those fields into the TaskCandidate.
4. The CSP Runtime capability is registered through `capability_registry.handlers()`; `runtime._HANDLERS` expands that registry. The Runtime tests invoke the actual handler table, not just the compiler function.
5. The v2 proposal handler reads the persisted exact-turn candidate, normalizes the caller-authored versioned trusted-domain contract, and invokes `compile_task_candidate_to_csp`.
6. The compiler verifies candidate digest/provenance/authority flags, accepts only supported comparison constraints, checks types and finite domains, enforces the Cartesian search-space budget before returning, and emits a review-only proposal with no dispatch authority.

## What is genuinely consumed, and what is not

| Semantic field | Current demonstrated consumer | Boundary |
|---|---|---|
| Constraints | TaskCandidate → CSP compiler | Only explicit comparison constraints over caller-supplied finite domains are compiled. |
| Entities | Semantic graph projection → TaskCandidate | Not used by the CSP compiler's constraint semantics. |
| Relations | Semantic graph projection → TaskCandidate | Not translated into CSP constraints or independently verified. |
| Temporal context | Semantic graph projection → TaskCandidate | Preserved, but no temporal reasoning in the CSP compiler. |
| Coreferences | Semantic graph projection → TaskCandidate | Preserved, but not resolved by CSP compiler. |
| Ambiguities / clarification questions | TaskCandidate unresolved slots | Block compilation until resolved; this is a gate, not a semantic resolver. |
| Discourse updates | Candidate proposal metadata/policy | Append-only proposal; not applied as authoritative state by this CSP path. |

Therefore the claim “semantic graph is now an actual TaskCandidate consumer input” is supported; the stronger claim “the CSP solver reasons over the full semantic graph” is not supported.

## Contract and digest boundaries

- The legacy `nlp_task_model_candidate` response adds `conversation_store_scope` and recomputes an envelope digest. The raw candidate returned by `_prepare_task_candidate_from_payload` is used by the CSP handlers without runtime metadata mutation.
- v2 contract digest covers normalized schema, contract_id, version and all variable specs, including meaning, unit, source and domain.
- Runtime validates nested variable specs; the capability schema only structurally validates the outer contract and `variables` object because dynamic variable names are not expressible in the current schema subset.
- `caller_asserted_not_independently_verified` is the correct epistemic label. A digest proves byte-level integrity of the supplied contract, not caller authority, source authenticity, unit correctness, or correspondence to real-world business meaning.
- CSP output remains `executable=false`, `dispatch_authority=none`, `world_state_mutated=false`, with human review and explicit confirmation requirements.

## Remaining integration work

1. Add domain adapters that map reviewed entity IDs and relation types to caller-authorized variable names, with source/authority and version provenance. Do not let the language model mint trusted domains.
2. Add temporal semantics explicitly (timezone, interval boundaries, recurrence, effective date, and duration unit) before any temporal constraint is compiled.
3. Add a coreference resolution contract that preserves antecedent turn/entity provenance and refuses unresolved or multiply matching references.
4. Add end-to-end causal tests where a supported entity/relation/temporal interpretation changes the resulting CSP solution set, plus counterfactual tests proving that unsupported fields do not silently affect the solution.
5. Keep review-only and no-dispatch gates until independent identity/authority, user confirmation, and action authorization are designed and tested.

## Acceptance boundary

This branch demonstrates a real, bounded NLP-to-Runtime-to-CSP proposal path for comparison constraints. It does not yet demonstrate full semantic-graph reasoning, verified business ontology grounding, open-domain natural-language understanding, or safe autonomous execution.
