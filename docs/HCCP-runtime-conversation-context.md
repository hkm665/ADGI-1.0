# HCCP Runtime — everyday conversation context management

## Why this is a runtime component

HCCP applies in both offline corpus preparation and online inference. During a
conversation, the session history grows every turn. Replaying all prior raw
messages into every model call wastes tokens and compute; destructive summary
replacement risks losing corrections, constraints, references and conversational
intent. Runtime context assembly therefore separates immutable raw turns from
derived, versioned evidence.

## Runtime model

- **Recent raw turns:** kept verbatim to preserve discourse flow, pronouns,
  ellipsis, tone, negation, local references and the immediate conversational
  task. These are protected from silent pruning.
- **Long-lived evidence:** extracted facts, constraints, decisions, preferences,
  unresolved questions and corrections, each with a stable ID, claim key,
  source turn, timestamp/version and confidence/importance metadata.
- **Correction graph:** a correction must explicitly point to the evidence IDs
  it supersedes and preserve claim scope. A later contradictory statement is
  not automatically a correction.
- **Materialization:** inject recent raw turns plus active evidence from older
  turns. Evidence already present in recent verbatim turns is not injected a
  second time, including when a recent duplicate was collapsed behind an older canonical record.
- **Budget:** count with the exact serving tokenizer. If protected recent turns
  alone exceed the budget, fail closed and request a larger budget or an
  explicit user-approved policy; never silently truncate.

## Training and inference share semantics, not storage lifecycle

Offline training uses corpus-level provenance and frozen labels. Online runtime
uses session-scoped state, per-turn updates and a bounded materialized prompt.
Both use the same evidence types, correction semantics, duplicate rules and
evaluation cases. Online session state must be tenant/session isolated and
persisted through a governed backend in production; the in-memory implementation
here is a reference adapter only.

## Integration requirements

1. Call runtime append only after the raw turn is durably recorded.
2. Extract candidate evidence separately; model-generated candidates remain
   unverified and cannot authorize actions.
3. Validate evidence schema, source turn and correction references.
4. Materialize before the language model call using the exact model tokenizer.
5. Log hashes, counts, lineage/version and latency; raw text logging remains
   subject to privacy policy.
6. Evaluate full-history baseline versus runtime materialization on frozen
   multi-turn tests: correction, negation, reference resolution, temporal scope,
   repeated emphasis, user preference changes, and topic switches.
7. Keep a full-history fallback for offline comparison and explicit recovery.

## Reference implementation limits

HCCPRuntime is process-local and in-memory. It does not provide durable storage,
cross-process locking, ACL, retention, tenant isolation enforcement, or a learned
semantic extractor. Do not treat it as production-ready memory infrastructure.
