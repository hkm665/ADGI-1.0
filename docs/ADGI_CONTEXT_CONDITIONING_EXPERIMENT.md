# ADGI context-conditioning experiment v2

## Research question
Does typed task context improve learning consistently, and do model predictions
causally depend on the supplied task context rather than a spurious prompt cue?

## Paired multi-seed design
Five deterministic seeds each train two identical small decoder-only Transformers:
- Baseline: receives only a shared user-token sequence.
- Treatment: receives the same sequence plus one typed task-context token.

The two task classes require different next-token targets while the visible user
prompt remains identical. Model size, optimizer, batch size, update count and
paired seed are held constant.

## Counterfactual intervention
After training, evaluate the treatment model twice on the same held-out examples:
1. Correct context token.
2. Swapped context token (task A context supplied to task B and vice versa).

If the context pathway is causally used, correct-context accuracy should be high
and swapped-context accuracy should collapse. This is a stronger test than
measuring ordinary treatment accuracy alone.

## Metrics and acceptance gate
Report per-seed and aggregate validation loss/accuracy. The gate requires:
- Mean treatment loss / baseline loss < 0.65.
- Mean treatment accuracy >= 0.95.
- Mean swapped-context accuracy <= 0.10.

The thresholds are predeclared and the run fails closed when any gate is missed.

## Limits
This is a synthetic mechanism test. It does not establish Chinese semantic
understanding, factual grounding, memory retrieval, complex reasoning, or
production readiness. A later stage must use independently authored Chinese
tasks, human-reviewed labels, repeated data splits, and a trained tokenizer/model.
