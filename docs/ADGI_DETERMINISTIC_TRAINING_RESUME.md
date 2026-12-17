# ADGI deterministic training resume

## Supported guarantee

The native training loop writes checkpoints at completed epoch boundaries. The
checkpoint now records the RNG state needed to reproduce the next epoch when the
same training environment and built-in DataLoader generator contract are used.

Captured state:
- Python `random` state;
- PyTorch CPU RNG state;
- all available CUDA RNG states;
- `DataLoader.generator` state when a generator is attached.

On resume, these states are restored after model/optimizer checkpoint validation
and before the next training iterator is created.

## Result classification

- `exact_epoch_boundary`: all captured streams were restored on a compatible
  runtime.
- `partial_cuda_rng_unavailable`: checkpoint had CUDA RNG state but current
  runtime cannot restore it.
- `partial_cuda_rng_missing`: checkpoint did not have CUDA RNG state but
  current runtime exposes CUDA.
- `partial_dataloader_rng_unavailable`: checkpoint did not have an explicit
  loader generator state but current loader uses one.
- `legacy_rng_state_missing`: checkpoint predates RNG-state persistence.

A CUDA device-count mismatch or a checkpoint that requires an explicit loader
generator when none is supplied is rejected rather than silently described as
exactly reproducible.

## Scope limits

- This guarantee is for completed epoch boundaries, matching the current
  checkpoint cursor contract.
- Mid-epoch sampler cursor, partially accumulated gradients, and worker-process
  state are not persisted.
- Cross-device or cross-version bitwise determinism is not claimed.
- Custom samplers with private RNG state must expose and persist that state in a
  future sampler-specific checkpoint contract.
- NumPy or third-party RNG streams are not currently captured.

## Acceptance

The regression test compares uninterrupted two-epoch CPU training with
one-epoch training followed by checkpointing and resumed training using fresh
model/optimizer/loader objects. It requires exact final model and optimizer
state equality and the `exact_epoch_boundary` classification.
