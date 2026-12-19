# Multi-document CMR pretraining experiment

Status: opt-in implementation; not yet part of the default `adgi.native_pretrain`
path and not a production-trained model claim.

## Why this exists

The ordinary native pretraining loader trains independent token blocks. It does
not carry recurrent CMR state from one block to the next. The new runner invokes
`LongContextCausalTrainer.backward_document()` directly and keeps each source
document as an independent causal stream.

## Guarantees

- Each document is tokenized independently with BOS/EOS.
- Every document starts with empty request-local memory; state is never passed
  from one document to another.
- A document with one predictor chunk contributes to LM training but is
  explicitly counted as base-only exposure, not CMR memory training.
- LM gradients are weighted by each document's fraction of target tokens.
- Memory consistency gradients are weighted by each document's fraction of
  consumed memory writes.
- Gradients accumulate across independent documents; optimizer steps occur only
  after a document group is complete.
- Exact-once target coverage and predicted-vs-observed memory write counts are
  checked during training.
- The checkpoint uses the long-context causal checkpoint v4 contract,
  including tokenizer, data, trainer, memory-backend configuration and optimizer identity. The identity pins `memory_backend`, `memory_slots`, `causal_retrieval_slots`, `causal_temporal_decay`, chunk size, gradient horizon and objective settings.
- Held-out documents are evaluated with memory enabled and disabled using the
  same trained Transformer weights and target positions.
- The report captures a held-out baseline before the first optimizer step and
  post-epoch memory-on/memory-off evaluations.
- Training telemetry includes token-weighted LM loss, write-weighted memory
  consistency loss, per-CMR-parameter pre/post-clip gradient norms, final
  per-parameter checkpoint deltas, and the recurrent-state schema, field shapes,
  dtypes, element counts and storage bytes. State digests use pure PyTorch tensor
  bytes and do not require NumPy.

Two memory backends are available in this opt-in runner:

- `latent_reducer` (default): recurrent latent tensor with shape
  `[batch, memory_slots, d_model]`.
- `causal_retrieval`: structured `CausalMemoryState` containing keys, values,
  importance, timestamps, memory IDs, parent-memory IDs and the next memory ID.
  The memory count can vary by document and is bounded by `memory_slots`; the
  structural schema and trailing dimensions must remain stable.

For the latent reducer with `d_model=256` and float32:
- 64 slots = 65,536 bytes (64 KiB);
- 32 slots = 32,768 bytes (32 KiB).

The causal-retrieval layout is reported field-by-field, including memory-count
minimum and maximum across documents. Every document starts from an explicitly
constructed empty state for its selected backend; the reset audit hashes that
actual state rather than treating `None` as proof of reset.

These are tensor payload sizes only; allocator overhead, temporary activations,
checkpoint tensors and other runtime buffers are separate. Do not equate this trainer's state payload with the model's 128K/256K-token context budget; these are different resource dimensions.

## Example

Prepare a JSONL corpus whose records include `id`, `text`,
`license_status`, `license_ref`, and `acquisition_ref`. The license status
must be explicitly reusable (for example `internal_owned`, `public_domain`,
`cc0`, `cc_by`, `licensed`, or `permission_granted`). Non-commercial,
no-derivatives, and share-alike licenses are excluded from this default training
path pending explicit rights review; unknown or unsupported rights are rejected.
Remove exact duplicates and preserve source/rights evidence before training.

First create an immutable tokenizer artifact using the repository tokenizer
artifact tooling. Then run:

```bash
python -m scripts.run_multidocument_cmr_pretrain \
  --data /path/to/documents \
  --tokenizer-artifact /path/to/tokenizer-artifact.json \
  --profile adgi_48l \
  --chunk-size 256 \
  --gradient-horizon-chunks 4 \
  --documents-per-step 4 \
  --epochs 1 \
  --device cuda \
  --output /path/to/cmr-checkpoint.pt \
  --report /path/to/cmr-report.json
```

For fast plumbing tests, use `--profile smoke` and CPU. To exercise the structured causal-retrieval backend, add `--memory-backend causal_retrieval --causal-retrieval-slots 8 --causal-temporal-decay 0.0001`. The selected backend and all causal-retrieval settings are recorded in the report and checkpoint identity.

## Acceptance boundary

A successful process exit proves only that the opt-in training path executed
and produced a checkpoint. It does not prove that CMR improves long-context
understanding. Promotion requires repeated held-out evaluation across multiple
independent documents and seeds, comparing both the pre-training baseline and
post-training memory-on/memory-off loss, with memory-on loss consistently below
the matched memory-off loss, finite nonzero CMR gradients and parameter updates,
and passing document-isolation and exact-target-coverage tests.

The default native pretraining path is intentionally unchanged until these
results justify promotion. This runner does not claim that 128K/256K runtime context quality or target-hardware feasibility has been validated.
