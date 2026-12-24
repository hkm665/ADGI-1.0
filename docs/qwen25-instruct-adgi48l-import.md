# Qwen2.5-Instruct checkpoint import into ADGI 48-block model

## Purpose

This is a candidate route to stop cold-starting the language model. It imports a
pinned, multilingual instruction-tuned checkpoint into ADGI's native decoder
and verifies numerical equivalence before any further training.

Source: [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

- Revision: `7ae557604adf67be50417f59c2c2f167def9a775`
- Declared license: Apache-2.0
- Source architecture: Qwen2 decoder, 24 layers, hidden size 896, intermediate size 4864,
  14 query heads / 2 KV heads, vocabulary 151,936, tied embeddings.
- RoPE theta: 1,000,000; RMSNorm epsilon: 1e-6.
- Model card reports multilingual support including Chinese and English.

## Conversion contract

The native ADGI attention path now has an opt-in `qkv_bias` architecture field.
Its default remains false; legacy checkpoints and base fingerprints with the
historical bias-free architecture remain compatible.

The converter maps every source Qwen parameter into an ADGI 48-block model:

- Qwen source layers 0–23 map, in order, to ADGI target layers 0, 2, 4, …, 46.
- ADGI target layers 1, 3, 5, …, 47 are exact identity residual blocks:
  attention `o_proj.weight` and SwiGLU `down_proj.weight` are zero.
- No source tensor is resized, averaged, or discarded.
- The input/output embedding tie is checked and preserved.
- The exact tokenizer JSON and chat template are stored with the checkpoint.

The identity insertion preserves the original 24-layer function at import time
while making 48 physical blocks execute. It does **not** mean the 24 inserted
blocks already contain learned transformations. They can only acquire useful
transformations through subsequent approved training.

## Cloud acceptance

Workflow `.github/workflows/qwen25-adgi48l-import.yml` downloads the exact pinned
revision in GitHub Actions, converts it, and compares Qwen and ADGI logits on
Chinese and English chat-template prompts. It checks top-1 equality and bounded
logit error, then saves and reloads the ADGI checkpoint into a fresh model
object and checks the logits again.

The workflow uploads the imported checkpoint and a report containing source
file hashes, mapping, tokenizer fingerprints, parity metrics, checkpoint SHA256,
and parameter counts.

## Rights and training boundary

The source model repository declares Apache-2.0 for the model artifact. That
does not supply the per-document upstream training-corpus manifest currently
required by ADGI's base-checkpoint SFT gate. The import report therefore marks
`training_eligibility: NOT_APPROVED`. This checkpoint is an inference/import
compatibility candidate only. Do not start SFT or continued pretraining from it
until the upstream rights/provenance review is completed and explicitly
approved; the existing SFT loader must continue to fail closed.

## Not yet established

- This workflow is not an ADGI language-training run or dialogue-quality
  acceptance.
- 4 GiB inference/training fit has not been measured.
- ADGI-specific cognitive-state/LCSI mechanisms are not trained by the source
  model and are not enabled in this import.
- The 48-block expanded model's memory, latency, and quality must be measured
  separately after the import gate passes.
