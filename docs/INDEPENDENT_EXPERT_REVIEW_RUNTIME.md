# Independent Expert Review Runtime

## Purpose and boundary

This module adds claim-level cross-review without changing the existing planner,
worker, executor, or reconciler contracts. It does not declare reviewed claims true,
does not replace source claims, and cannot grant capability or dispatch authority.

## Per-expert model configuration

Call `build_expert_provider_map({expert_id: provider_instance, ...})` with an
explicit mapping. Each expert can use a separately configured
`OpenAICompatibleExpertProvider` instance (including its own endpoint, model,
timeout, and token budget). There is no implicit fallback for omitted experts.
Reusing the same provider/model identity is allowed for ordinary work but is
**not** treated as independent review.

## Review lifecycle

1. Produce the ordinary plan-bound worker results.
2. Call `prepare_independent_review_round(plan, raw_worker_results, providers)`.
   It validates plan provenance and actual author identity, then creates one
   review assignment per claim. A reviewer must have a different configured
   provider/model pair from the author. Otherwise the claim is explicitly
   marked `independence_unavailable`.
3. Call `execute_independent_review_round(...)`. The reviewer receives the
   original claim and only its supplied evidence references. Its output must
   identify the exact claim and use one of the controlled finding classes:
   factual contradiction, unsupported, missing assumption, logic flaw,
   scope violation, or uncertainty.
4. The resulting review record has its own digest and references the immutable
   claim digest. A reviewer cannot alter the source claim or introduce evidence
   references not supplied with it.
5. The original author may respond through
   `validate_review_rebuttals`. The response is bound to the original author
   identity and review-record digest. This produces a rebuttal set for human
   adjudication; no automatic majority vote or truth promotion occurs.

## Independence and limitations

A different provider/model identity is only configuration-level separation.
It does not prove statistical independence, absence of shared training data,
or freedom from correlated errors. Runtime-reported identity is checked against
the assigned provider instance, but operators remain responsible for truthful
provider configuration. Evidence references are provenance handles, not proof
that the referenced material supports a claim; semantic support still requires
evidence inspection.

## Acceptance tests

`tests/test_independent_review_runtime.py` covers same-model fallback rejection,
missing reviewers, plan provenance, assignment digest tampering, claim-level
review, evidence-reference fabrication, reviewer identity separation, and
author-bound rebuttals. All outputs remain advisory and human-gated.
