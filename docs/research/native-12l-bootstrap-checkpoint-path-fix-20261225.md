# 12-layer bootstrap checkpoint path correction

The 12-layer bootstrap training workflow writes its checkpoint to `build/oasst1-causal/native-12l-bootstrap.pt`.

The held-out generation evaluation and artifact upload must consume that exact same path. The previous workflow accidentally retained the 2-layer filename `native-2l-causal.pt`, which would cause the post-training evaluation stage to fail after a successful 12-layer training stage.

The focused follow-up workflow validates the corrected evaluation and artifact path. This is a workflow-integrity correction only; it does not alter model architecture, training data, optimizer settings, or training budget.

OASST1 remains `INTERNAL_RESEARCH_PILOT_ONLY`; production training eligibility remains `NOT_APPROVED`.
