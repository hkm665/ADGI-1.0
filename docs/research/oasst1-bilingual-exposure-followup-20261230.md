# OASST1 bilingual target-token exposure follow-up (2026-12-30)

## Evidence from the completed random-init pilot

The exact artifact from workflow run `52123905021` (commit
`27d6527924c4d9eb8ce6b7222410b9752cec764c`) was downloaded and inspected.
It contains the source manifest, training report, checkpoint, and 12 bilingual
held-out continuations.

The pilot completed 9 epochs with 2,346,880 parameters, 12 layers,
`d_model=128`, vocabulary 1,024, sequence length 128, and a 200,000-byte
tokenizer sample. The corpus manifest reports 2,700 training documents and
300 validation documents.

The actual training target-token totals were:

| Language | Target tokens / epoch |
|---|---:|
| English | 2,090,010 |
| Chinese | 208,421 |

English therefore received approximately 10.03 times as many supervised
target tokens as Chinese. The training workflow explicitly passed
`--language-sampling none`, even though the native data loader already
implements a deterministic token-balanced sampler.

The 12 generated continuations were not coherent enough to pass the human
readability gate. Greedy generation had a mean repeated n-gram ratio of
50.2%; sampled generation reduced this to 3.6%, but both modes still produced
semantically disconnected or repetitive text. UTF-8 validity alone was not a
language-quality pass.

## Controlled follow-up

This branch changes only the training exposure policy:

- Keep the same pinned OASST1 archive and tree-isolated 3,000-tree selection.
- Keep seed 17, 12 layers, width 128, vocabulary 1,024, 200KB tokenizer sample,
  sequence length 128, batch 8, 9 epochs, learning rate, and CPU runtime.
- Switch `--language-sampling none` to `--language-sampling token_balanced`.
- Require realized Chinese/English target-token exposure to remain within
  0.90–1.10 for every completed epoch.
- Require every unique zh/en training block to be covered in every epoch.
- Retain held-out generation and its artifact for human readability review.

The sampler's full-coverage mode visits every block and replays the minority
language until realized zh/en target-token counts are approximately equal.
This increases repeated exposure of Chinese blocks; the artifact must report
both unique-block coverage and total sampled tokens so that the trade-off is
visible rather than hidden.

## What this experiment can and cannot establish

A successful run can establish that the existing sampler is wired into the
real OASST1 training path and that the configured bilingual exposure contract
is realized and checkpoint-resumable under this exact setup.

It cannot by itself establish general language competence, prove the 1,024
vocabulary is adequate, or isolate model-width/context limitations. Those
remain known capacity constraints. Vocabulary and model width are deliberately
held constant here so this run isolates the previously measured 10:1 exposure
imbalance.

No large-scale training, production data approval, merge, release, or
deployment is authorized by this pilot. OASST1 remains
`INTERNAL_RESEARCH_PILOT_ONLY`; production training remains
`NOT_APPROVED`. Keep this PR Draft until exact-head cloud CI and the generated
samples have been reviewed.
