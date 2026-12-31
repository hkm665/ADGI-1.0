# ADGI OASST1 pilot corpus coverage

**Scope:** selected OASST1 pilot documents only; not the full OASST1 release and not production approval.

- Source revision: `a2c461b87baf5f2c581c20ca75d13d4e7b21c5cb`
- Source archive SHA-256: `2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7`
- Documents SHA-256: `1c7d17b84cd1b67b752682805c613f3e2ecc4f46584a3caefb7c63add433e4f1`
- Documents: 3,000
- UTF-8 bytes: 5,382,657
- Unicode code points: 5,062,240
- Distinct code points: 3,608

## Unicode script/class distribution

| Bucket | Code points | UTF-8 bytes |
|---|---:|---:|
| arabic | 6 | 12 |
| combining_marks | 65 | 143 |
| control_or_unassigned | 18 | 44 |
| cyrillic | 808 | 1,616 |
| devanagari | 5 | 15 |
| greek | 640 | 1,280 |
| han | 140,652 | 421,956 |
| hebrew | 84 | 168 |
| hiragana | 301 | 903 |
| katakana | 8 | 24 |
| latin | 3,784,183 | 3,784,615 |
| numbers | 37,980 | 38,023 |
| other_letters | 9 | 24 |
| punctuation | 201,479 | 233,377 |
| symbols | 17,745 | 21,934 |
| whitespace | 878,257 | 878,523 |

## Document length percentiles

| Measure | Min | P50 | P90 | P95 | P99 | Max | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| UTF-8 bytes | 33 | 1491 | 3453 | 4246 | 6748 | 12689 | 1794.22 |
| Code points | 24 | 1394 | 3344 | 4095 | 6280 | 12575 | 1687.41 |

## Long-tail summary

- ASCII-letter word tokens: 787,993 (30,384 distinct)
- Singleton ASCII words: 11,010
- Han code points: 140,652 (3,108 distinct)
- Distinct Han bigrams: 40,372
- Distinct Han trigrams: 70,454
- Singleton characters: 731

## Interpretation limits

- Unicode script buckets are not language identification. Han characters can occur in Chinese and Japanese.
- Latin word counts are an ASCII-letter diagnostic, not multilingual word segmentation.
- Han bigrams/trigrams are contiguous Han runs, not linguistically validated words or phrases.
- The source artifact contains selected documents from 3,000 conversation trees, not every source tree or message.
- This report does not measure tokenizer efficiency or compare vocabulary capacities; those require a separate tokenizer benchmark.
- The source manifest marks this data INTERNAL_RESEARCH_PILOT_ONLY and production_training_eligibility NOT_APPROVED.

## Cloud execution provenance

- Initial workflow run: [52939488362](https://github.com/hkm665/ADGI-1.0/actions/runs/52939488362)
- Corrected exact-HEAD workflow run: [52939891271](https://github.com/hkm665/ADGI-1.0/actions/runs/52939891271)
- Final exact workflow HEAD: `1781047310c188c5b5592a4a549b50ee82d43ede`
- Focused audit tests on final HEAD: passed (4 tests)
- Pinned source artifact: run `52123905021`, artifact `17985001010`
- Artifact ZIP SHA-256: `d7eeed577bafedc05ad5bdb7724be1f041847994fd509e93ddc0df9ee8ed7890`
- Initial report artifact: `18317824010`
- Final corrected report artifact: `18319527510`

This is a corpus inventory, not a tokenizer-capacity benchmark, not a model-training result, and not production corpus approval.
