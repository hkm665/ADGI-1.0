# ADGI fixed-width natural-language information-unit coding — prototype v0.1

## Scope

This prototype encodes the original Unicode text itself. It does **not** accept
ordinary tokenizer IDs as input, and it does not convert those IDs into a new
numbering scheme. Its pipeline is:

`raw natural-language text -> multi-granularity information-unit matching -> fixed-width ADGI codes`.

Approved dictionary entries may represent characters, words, compound words,
phrases, idioms, or fixed expressions. Unmatched text falls back to one code
per Unicode scalar value. Matching is lossless and preserves exact source
surface forms; no normalization or automatic semantic merging is performed.

## Fixed-width wire format

Every emitted code unit is an unsigned 32-bit integer serialized big-endian
(4 bytes). Reserved ranges are:

- `0`, `1`, `2`: PAD, BOS, EOS.
- `0x00110000 .. 0x0021FFFF`: direct Unicode-scalar fallback.
- `0x00400000 .. 0xFFFFFFFF`: stable, explicitly assigned dictionary codes.

A codebook is immutable for a given version. Existing codes must never be
renumbered; extensions append new code assignments and produce a new version.
Metadata includes a SHA-256 digest so a model checkpoint can bind to the exact
codebook used during training.

## Multilingual handling

Each surface form has its own stable code and language tag. Different-language
forms may carry the same reviewed `concept_id` as a cross-language relation,
but this prototype deliberately does not collapse them to one code: doing so
would make exact source-language reconstruction ambiguous without extra
language/surface side information. Whether the final model should consume
surface codes, shared concept codes, or both is a model-interface research
question, not an automatic tokenizer decision.

## Compression claims and measurements

The codec reports two independent measures:

1. Sequence-length ratio against Unicode scalar count.
2. Actual fixed-width byte ratio against the original UTF-8 byte length.

A shorter model sequence does not imply smaller storage: each code occupies
four bytes. For some text, especially English or text with few approved
multi-character entries, this representation can be larger than UTF-8. No
compression claim is accepted until measured on held-out, source-manifested
multilingual/code corpora and compared with byte-BPE and HALC under identical
data splits.

The prototype currently establishes only the codec contract: direct raw-text
matching, fixed-width packing, exact round-trip, offsets, versioned codebook
integrity, and separate sequence/storage metrics. It is not yet wired into
Transformer training. The next model work must define a sparse/factorized
embedding lookup for 32-bit codes and an output head capable of generating
dictionary codes and arbitrary Unicode fallback without allocating a dense
embedding/output matrix for all Unicode scalar values.

## Local verification

`python -m unittest discover -s tests -p 'test_natural_language_codec.py' -v`

The tests cover Chinese and English entries, unknown Unicode, emoji, control
characters, exact round-trip, stable metadata, fixed-width byte packing, and
separate storage/sequence measurements.


## Initial micro-measurement (illustrative only)

A local smoke measurement with six manually approved entries (three Chinese
and three English multi-character expressions) produced:

| Sample | UTF-8 bytes | Unicode scalars | ADGI code units | 32-bit code bytes | Encoded/source bytes |
|---|---:|---:|---:|---:|---:|
| Chinese sentence | 60 | 20 | 9 | 36 | 0.60 |
| English sentence | 78 | 78 | 37 | 148 | 1.90 |
| English sentence with one matched phrase | 52 | 52 | 37 | 148 | 2.85 |
| Mixed Chinese/English phrase sample | 66 | 50 | 7 | 28 | 0.42 |

These are hand-authored smoke examples, not a representative benchmark. They
show the central trade-off: dictionary coverage can reduce sequence length,
but 32-bit fixed-width storage can still expand English text substantially.
The next experiment must compare alternative fixed widths and codebook
coverage on a held-out multilingual corpus, and must measure model compute
separately from serialized storage.


## Model-side interface prototype

A separate PyTorch interface now provides:

- A sparse dictionary-code embedding table addressed by the stable 32-bit codes.
- Factorized Unicode fallback embeddings: the scalar is split into 5/8/8-bit
  high, middle and low components rather than allocating 1.1 million full-width rows.
- A factorized output head with separate special-code, dictionary-code, and
  Unicode-fallback branches.
- A training loss for the code-family selector and the corresponding subheads,
  plus greedy generation that masks invalid surrogate codepoints and PAD.

This keeps the fixed-width code as the stable external identity. The embedding
lookup is a parameter-address mechanism, not a second text tokenizer. The
interface is currently tested as a standalone PyTorch module; it has **not**
yet been integrated into `ADGINativeTransformer.forward`, the pretraining
dataloader, checkpoint loading, or the end-to-end generation provider. Those
integration contracts are the next gate.

Local isolated verification now covers 15 tests across the codec and model
interface, including backpropagation through dictionary and Unicode output
branches. This is interface-level evidence, not an end-to-end language-model
training result.


The 5/8/8 Unicode decomposition uses 529 learned component rows (17 + 256 + 256)
instead of 4,352 rows for a two-part high/low decomposition. At d_model=256,
that is about an 8.7x reduction in the Unicode component embedding rows and
output projections. This is a parameter-count comparison only; it does not
measure quality or throughput, and the factorized components make an
approximation to the full Unicode categorical distribution.


## Status correction — native model path (2026-12-20)

The earlier statement above that the codec is not wired into Transformer
training describes the initial standalone interface stage and is superseded
by the later native-code path in this PR. The repository now contains
`ADGINativeContextEncoder`, `ADGINativeCodeLanguageModel`, native raw-text
encoding, a next-code objective, corpus-training/checkpoint utilities, and
context-vector export. The targeted GitHub Actions workflow verifies these
components' unit and integration contracts.

This is still not evidence of large-scale pretraining or language-quality
parity. No representative multilingual corpus result, full training run,
held-out perplexity comparison against a conventional tokenizer baseline,
or same-budget quality comparison has been established.

Important distinction:
- **Model sequence length** is the number of native ADGI code units consumed
  by the native model.
- **Serialized storage** is the byte count of the chosen wire representation,
  including headers and codebook metadata.
- **Conventional tokenizer length** is a third measurement and must be
  produced by an explicitly named, version-pinned tokenizer on the same raw
  text. The current repository does not declare or use a conventional
  tokenizer baseline in this research path; therefore no claim of fewer model
  tokens than a conventional tokenizer is currently supported.

Future benchmark reports must keep these three measurements separate and
include the tokenizer name/version/configuration when that baseline is added.
