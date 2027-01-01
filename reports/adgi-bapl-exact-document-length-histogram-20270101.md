# Exact document-length histogram for BAPL candidate gain bounds

Date: 2027-01-01
Branch: `research/oasst1-pair-aware-history-20261231`
Status: implementation committed; cloud regression validation pending.

## Motivation

Profiling identified `_candidate_gain_upper_bound` as a material hotspot. For every distinct candidate phrase, the previous implementation iterated over every document to compute:

```python
sum(len(document) // len(phrase) for document in document_bytes)
```

This is a safe optimistic occurrence bound: each document of N bytes can contain at most floor(N / phrase_bytes) disjoint occurrences. The bound is intentionally conservative and does not inspect or alter exact candidate positions.

## Exact histogram transformation

For each mining call, build a histogram:

```python
document_length_counts[length] += 1
```

Then evaluate the same bound as:

```python
sum(count * (length // len(phrase))
    for length, count in document_length_counts.items())
```

The two expressions are algebraically identical because grouping equal document lengths does not change a sum. This does not weaken the upper bound, alter metadata deltas, or change branch-and-bound comparison rules.

The histogram is built once and reused across candidate phrases. If the corpus has D documents and U distinct document byte lengths, candidate bound aggregation changes from O(D) per phrase to O(U) per phrase after one O(D) histogram construction. Worst case U=D, so no asymptotic improvement is claimed for all corpora. The actual end-to-end gain must be measured; histogram build and iteration work are charged to the existing work budget.

## Correctness coverage added

- Direct differential test compares histogram and original per-document computations on repeated-length, varied-length, and randomized document collections.
- Pruned-vs-unpruned mining differential test checks selected phrase sequences on multilingual, repeated, and embedded-prefix cases.
- Existing raw-byte candidate retokenization path is untouched. The previously rejected KMP-token-offset shortcut remains rolled back.

## Commits

- `542af971756bded8da585e1902f6347566affcd8`: reuse exact document-length histogram in candidate gain bounds.
- `cb44abb021d48ef31ee2ee1de9e600da8052dfea`: add exact histogram and pruning-equivalence regression tests.

## Validation

Cloud workflows triggered by the source commit are still in progress:
- Embedding integration workflow run 53103262792.
- Pair-aware dialogue / BAPL regression workflow run 53103262787.

These runs are on the source commit and may not include the later test-only commit. A subsequent push is needed to validate the latest combined tree. No timing improvement or correctness pass is claimed until the cloud jobs finish against the complete revision.

## Scope

Synthetic-only. No OASST1 data was accessed. No default tokenizer behavior, merge, release, or deployment is authorized by this research note.
