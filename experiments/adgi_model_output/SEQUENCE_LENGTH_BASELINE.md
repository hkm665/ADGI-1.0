# Native ADGI sequence-length baseline

This experiment compares the number of native ADGI code units with the output
unit count of one explicitly identified external tokenizer. It is separate from
the compact-symbol storage benchmark.

## Adapter contract

Pass `--tokenizer-adapter path/to/adapter.py`. The trusted local Python file
must expose `load_tokenizer()`, returning an object with:

- `encode(text)`: returns a sequence of token IDs/units;
- `metadata`: mapping with non-empty `name`, `version`, `revision`, and
  `normalization_policy` strings.

The adapter must identify the exact tokenizer/model revision and whether special
tokens are included. The benchmark passes the original JSONL text string
unchanged to both encoders; it does not normalize or pre-tokenize the text.
ADGI BOS/EOS are excluded. Tokenizer special-token behavior is adapter-defined
and must be declared.

## Run

```bash
python -m experiments.adgi_model_output.benchmark_sequence_lengths \
  --corpus evaluation.jsonl \
  --codebook codebook.json \
  --tokenizer-adapter adapters/my_tokenizer.py \
  --output sequence-length-report.json
```

The report includes source SHA-256 manifests, total and per-document counts,
aggregate ratio, and per-document ratio statistics.

## Interpretation and limits

- Ratio = total ADGI native code units / total tokenizer units.
- Ratio below 1 means fewer ADGI units on this evaluation corpus only.
- This is not a storage-byte ratio, training-FLOP measurement, throughput
  result, or language-quality comparison.
- A fair formal comparison requires the same original documents, a named and
  version-pinned tokenizer, declared special-token behavior, and document/source
  disjointness between codebook construction/calibration and evaluation.
- This harness does not install or download a tokenizer and makes no claim that
  any particular tokenizer has been beaten. The repository currently has no
  selected conventional-tokenizer baseline.
