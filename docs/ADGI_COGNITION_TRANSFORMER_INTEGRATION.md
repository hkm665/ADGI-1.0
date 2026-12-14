# ADGI cognition-to-Transformer integration

ADGI's task, constraint, memory, evidence, expert-result and independent-review records must enter the model as typed, provenance-bearing context, not as an unstructured prompt dump. `cognitive_context.py` maps these six channels to stable learned channel IDs and preserves source references and trust labels (untrusted/candidate/verified). Encoding never upgrades trust.

The Transformer prepends these records to the user sequence and adds a learned channel embedding. All decoder blocks can attend to them through causal attention. Context positions are excluded from the next-token loss. The same cognitive prefix is now accepted by both `forward()` and autoregressive `generate()`, so the learned conditioning path is available at inference as well as training.

## Authority boundary

The neural model interprets language and proposes structures. Existing deterministic ADGI validators remain authoritative for task schemas, plan digests, evidence resolution, expert identity, review provenance, permissions, approvals, execution and audit. A text string claiming verified status is not proof; trusted runtime code must assign that label after provenance checks.

## Training requirements

Training/evaluation must distinguish sourced facts from unsupported claims, verified evidence from untrusted provider content, goals from hard constraints, stale memory from current state, expert disagreement from consensus, review challenges from adjudicated corrections, and proposals from authorized actions. Channel embeddings alone do not confer these capabilities; they require explicit supervised/self-supervised objectives and held-out evaluations. Do not equate retrieval with truth or an expert output with authority.