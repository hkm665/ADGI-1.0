# ADGI Semantic Representation Layer — research boundary

**Status:** independent research track; not part of HALC tokenizer acceptance.  
**Version:** 0.1  
**Purpose:** preserve the value of parameterized expressions and cross-language semantic reuse without coupling them to a tokenizer experiment.

## 1. Scope

This track studies two capabilities that are not ordinary subword tokenization:

1. **Parameterized expression templates:** represent reusable sentence structures with typed slots.
2. **Validated semantic alignment:** map different surface expressions to a shared semantic representation when equivalence is established.

These capabilities are independent of whether HALC's L1–L4 literal dictionary beats standard BPE. A negative HALC result must not cancel this work.

## 2. Parameterized templates

Example surface forms:

- If the order amount exceeds 1000, manager approval is required.
- If an employee is late three times consecutively, notify the supervisor.

Reusable logical skeleton:

`IF <CONDITION> THEN <ACTION>`

Slots are typed and carry explicit values. At minimum, the representation must preserve:

- predicate and comparison boundary (`>` is not `>=`);
- subject, object, and action;
- negation and modality;
- temporal scope and timezone where applicable;
- quantity, unit, precision, and null semantics;
- exception and scope;
- provenance and confidence.

The template is a semantic/action representation, not a compression token. It must not be used as a substitute for general language understanding.

## 3. Semantic alignment

Different languages or paraphrases may share a representation only when their meanings are equivalent for the task at hand.

This is not solved by string matching. It requires an explicit semantic contract and an evidence process. A model-generated equivalence judgment is a candidate, not ground truth.

Recommended workflow:

1. Preserve original text and provenance.
2. Generate a candidate structured interpretation.
3. Validate required semantic fields and type constraints.
4. Use adjudicated examples, deterministic checks, or domain rules where available.
5. Mark uncertain or partial matches rather than forcing a merge.
6. Retain the source-to-representation trace and version every schema.

For a first pilot, restrict the semantic scope to a narrow set of predicates and relations. Do not attempt a universal AMR/UMR-level representation as an implicit subtask of HALC.

## 4. Evaluation

Evaluate separately from tokenization:

- exact slot/value accuracy;
- predicate and scope accuracy;
- negation, modality, time, quantity, and exception preservation;
- semantic-equivalence precision and recall on independently adjudicated pairs;
- abstention on ambiguous or underspecified input;
- downstream task correctness;
- cross-language transfer on held-out expression families.

Report annotation volume, adjudication cost, model-assisted labeling error, and uncertainty. Do not claim scalable equivalence labeling without measuring its human and compute cost.

## 5. Boundary and decision rule

- HALC L1–L4 owns lossless lexical tokenization and its comparison against standard BPE.
- This document owns parameterized templates and semantic alignment.
- Domain-specific typed IR/DSL execution remains a separate capability track with its own schema, compiler, authorization, and correctness tests.
- No semantic-normalization output may silently replace original training text.
- A failed HALC tokenizer experiment does not invalidate this semantic-layer research.
