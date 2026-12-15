# TaskCandidate → finite-domain CSP compiler v1

## Scope

This is the first deliberately narrow semantic consumer. It does **not** compile arbitrary natural language or the full TaskCandidate schema. It accepts only candidate constraints with this exact shape:

```json
{"kind":"comparison","variable":"hours","operator":"ge","value":8}
```

The caller must supply a trusted finite-domain mapping such as `{"hours":[6,8,10,12]}`. The compiler never invents variables, domains, units, entity identities, calendar semantics, or operators from model text.

## Safety and provenance contract

- Input must be an `adgi-task-model-candidate-v1` with a valid canonical digest.
- The candidate must be clarification-free, context-complete, and in `awaiting_user_confirmation`.
- The candidate must remain non-executable, unconfirmed, and without dispatch authority.
- Every constraint must match the supported schema. One unsupported or malformed constraint rejects the entire compilation; no partial silent drop.
- Every variable must exist in the caller's trusted domains; literal types must match.
- Output is a review-only `adgi-task-candidate-csp-proposal-v1`, with per-field source turn/interpretation mapping.
- The output has no execution or dispatch authority and does not mutate world state.

## What this demonstrates

A supported candidate comparison is no longer merely copied into a review object: it becomes a typed finite-domain constraint consumed by `problem_engine.solve_problem`. Positive and counterfactual tests prove that adding/removing a supported constraint changes the solution set.

## What this does not demonstrate

- Open-domain Chinese language understanding or robust extraction of the supported constraint schema.
- Authentication that the user's interpretation, variable mapping, domain, unit, or real-world premise is correct.
- Conversion to the separate action-planning DSL in `adgi.dsl`.
- User confirmation, authorization, capability selection, external tool dispatch, or real-world execution.

Unsupported constraints remain a hard error pending clarification or a future domain-specific compiler. Do not broaden this contract by guessing.

## Versioned caller-trusted domain contract (Runtime v2)

The Runtime exposes `nlp_task_candidate_csp_proposal_v2` alongside the original v1 capability. The v2 input replaces the bare `trusted_domains` map with an explicit caller-authored contract:

```json
{
  "schema": "adgi-trusted-domain-contract-v1",
  "contract_id": "retail-store-hours",
  "version": "2026-12",
  "variables": {
    "hours": {
      "meaning": "营业时长",
      "unit": "hours_per_day",
      "source": "approved-store-policy:rev-3",
      "domain": [6, 8, 10, 12]
    }
  }
}
```

The Runtime rejects missing/extra contract fields, unknown schema versions, empty meaning/unit/source, unspecified units, and empty domains. The normalized contract metadata and SHA-256 digest are attached to the review proposal. The digest detects accidental or unauthorized mutation of the supplied contract bytes; it does not authenticate the caller or source.

The proposal labels this metadata `caller_asserted_not_independently_verified`. A populated meaning, unit, source reference, version, or digest is **not** proof that the assertion is true. The current capability schema validates the outer request shape; the handler performs strict nested contract validation and the compiler continues to validate primitive homogeneous finite domains and comparison compatibility.

The original v1 capability remains available for compatibility, but new integrations should use v2 when a business variable has a unit or domain meaning that must be auditable.
