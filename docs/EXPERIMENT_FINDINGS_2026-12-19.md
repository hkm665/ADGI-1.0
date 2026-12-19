# Experiment findings — 2026-12-19

This ledger records bounded and negative results from the PR252 source lineage. None is evidence of natural-language generalization.

## Main baseline and checkpoint lifecycle
- PR245 main baseline HEAD `e38591fac428debdbedbf804e212821d0bb99e0d`: compile, full collection, available main tests and explicit legacy-module skip all passed (run `50452961120`; preceding run `50452953667` also passed).
- PR252 HEAD `109dd79a2eb21d71f140d40662db1b742621cb1b`: focused workflow passed; partial checkpoint loads for inference and optimizer resume is rejected before parameter mutation. Full-suite and Native are separate gates.

## Held-out factor composition
Artifact `17295646925`: seen split 100%; held-out content 40/40; channel/joint 39/40 (mean 0.975). Sole miss: seed 42424, pair [2,1], permutation 1; valid format, no invalid output. Per-seed 0.95 gate still fails (7/8); preserve the miss.

## LCSI final-readout ablation
Artifact `17296025193`; script SHA `61719105f95391b4ae2ce95766ec188813ea47478aabc77ee03142833efb7aa2` matches source.
- Query-only held-out joint mean 0.95; role-conditioned final-readout mean 0.85; paired delta -0.10.
- Final readout adds channel errors in seeds 2718 and 42424. Seed 31415 misses the first/content token in both arms; query-only predicts the second token correctly when given the gold first token.
- Keep final-readout disabled by default.
- Earlier AWS and later Azure runs have the same script SHA, initial fingerprints, batch schedules, PyTorch version and single-thread deterministic settings, yet seed 2718 final-readout accuracy changed 0.50→0.75. Cross-CPU bitwise reproducibility is not established.

## Factorized auxiliary supervision
Artifact `17295667986`: main-only held-out joint mean 0.95; raw auxiliary mean 0.65, min 0.25, paired delta -0.30; 3/5 seeds regress. This matches the earlier negative shared-layer gradient-cosine diagnostic. The auxiliary head is training-only; negative transfer is through shared gradients. PR250 closed without accepting PCGrad.

## Scope corrections
- The old LCSI multi-hop script reads all typed records at once and predicts one final token; it is not the explicit per-hop Iterative KV executor.
- The recurrent-depth study repeats a shared block over static records and predicts one final token; it does not implement per-hop variable-binding read/write transitions. Order invariance alone is not binding competence.

## Next single experiment
After the main baseline is green, compare main-only, raw auxiliary and global PCGrad with identical initialization, optimizer and batch schedule. Projection must be over the concatenated shared-parameter gradient vector (not per tensor); preserve auxiliary-only head gradients. Report global and per-module gradient cosines, projection frequency and per-seed held-out metrics. No production model change follows from this experiment alone.
