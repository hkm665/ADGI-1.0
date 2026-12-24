# ADGI package boundaries

ADGI builds two different Python distributions from the same internal source tree.

- Internal developer distribution (adgi): includes pretraining, fine-tuning,
  checkpoint-store, corpus acquisition/review, benchmark, experiment and research
  tools. It is for controlled engineering use only and must not be handed to customers.
- Inference-only runtime (adgi-runtime): built from the explicit allowlist in
  scripts/build_adgi_runtime_distribution.py. It includes the serving/provider path,
  tokenizer, model definition, retrieval/context components and restricted inference
  checkpoint reader. It excludes trainers, optimizers, pretraining CLIs, checkpoint
  stores, data-review tools and research/benchmark utilities.

The package workflow builds and clean-installs both distributions independently,
audits the runtime wheel contents, and exercises inference checkpoint loading and
generation with a tiny synthetic smoke checkpoint. The smoke validates packaging
and execution only; it is not model-quality evidence.

The runtime package still contains Python model and serving source. An allowlist
reduces the exposed implementation surface but does not provide cryptographic source
protection. If source confidentiality is a release requirement, use a controlled
server-side inference boundary or a separately reviewed compiled delivery approach.
Model weights are separate artifacts and are not included in either wheel.

Neither artifact is customer-approved by this workflow. Release authorization,
model quality qualification, checkpoint provenance and customer deployment are
separate gates.
