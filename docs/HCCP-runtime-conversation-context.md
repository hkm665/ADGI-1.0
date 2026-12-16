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
  source turn, timestamp/version and confidence/importance metadata. Older
  evidence is injected in conversation append order so temporal progression is
  not scrambled by arbitrary record IDs.
- **Correction graph:** a correction must explicitly point to the evidence IDs
  it supersedes and preserve claim scope. A later contradictory statement is
  not automatically a correction.
- **Materialization:** inject recent raw turns plus active evidence from older
  turns. Evidence already present in recent verbatim turns is not injected a
  second time, including when a recent duplicate was collapsed behind an older canonical record.
- **Budget:** the counter callback receives the complete candidate context
  (recent turns plus selected older evidence) and must apply the exact serving
  chat template and tokenizer. Do not sum independently tokenized fragments:
  chat-template tokens and token-boundary merges make that inaccurate. If
  protected recent turns alone exceed the budget, fail closed; never silently
  truncate.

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
   unverified and cannot authorize actions. The runtime requires a trusted,
   injected `evidence_verifier` callback for assistant/model-generated evidence;
   a caller-supplied `verified: true` field is not an authority.
3. Validate evidence schema, source turn and correction references.
4. Materialize before the language model call using the exact model chat
   template and tokenizer; count the entire candidate prompt on every selection
   step, not independent text fragments.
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
