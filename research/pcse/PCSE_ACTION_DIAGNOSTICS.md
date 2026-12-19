# PCSE action-aware multi-state diagnostics

This finite-state research prototype adds:
- Multi-state transition tables, with state-dependent action outcomes.
- Action-conditioned outcome distributions under the current mechanism posterior.
- Expected information gain (entropy reduction) for selecting a mechanism-discriminating probe.
- Feedback diagnosis that separates confirmed execution, unconfirmed execution, and observations unsupported by all candidate mechanisms.

## Critical boundaries
1. Information gain is about distinguishing the supplied candidate mechanisms, not discovering unknown causal structure.
2. If every candidate predicts the same outcome, the action is non-informative even if the outcome itself is predictable.
3. An unconfirmed action does not update the mechanism posterior.
4. An observation outside all candidate predictions is marked unexplained; the model does not invent a new mechanism.
5. The prototype assumes deterministic transitions with optional symmetric observation noise. It does not yet infer latent state uncertainty or execution faults probabilistically.

Run focused contracts:
`python -m unittest -v test_pcse_action_diagnostics`
