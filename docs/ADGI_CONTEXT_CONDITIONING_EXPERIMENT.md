# ADGI context-conditioning experiment

## Question
Can the current typed cognitive-context prefix carry information that helps the
Transformer distinguish otherwise identical prompts with different correct targets?

## Controlled design
- Two latent task classes share the exact same user-token sequence.
- Task A requires target token 20; task B requires target token 30.
- The no-context baseline receives only the shared prompt and therefore cannot
  identify which target applies.
- The treatment receives one typed task-context token (40 or 41).
- Both models use the same architecture, initialization seed, training examples,
  optimizer, batch size and number of updates.
- The holdout generator uses a different deterministic random seed.

## Measurements and gate
The script records initial/final holdout cross-entropy and target accuracy. The
mechanism gate requires typed-context loss to be less than 65% of baseline loss
and typed-context accuracy to reach at least 95%.

## Interpretation boundary
This is a deliberately small synthetic mechanism experiment. Passing shows that
the context path can carry task-disambiguating information under a controlled
training setup. It does NOT show natural-language understanding, factuality,
memory quality, reasoning, or production readiness. A real direction decision
requires repeated seeds, held-out Chinese tasks, a trained tokenizer/model, and
human-reviewed semantic scoring.
