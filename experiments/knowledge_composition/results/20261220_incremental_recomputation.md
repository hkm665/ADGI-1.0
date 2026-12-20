# Incremental Derived-State Recomputation Benchmark

- Date: 2026-12-20
- Branch: `experiments/composition-generalization-20261220`
- Tested revision: `3770ce25aab0bc780075efe3794af8f2d4ba57fe`
- CI run: [#65](https://github.com/hkm665/ADGI-1.0/actions/runs/50697013247)
- Artifact: [17394925707](https://github.com/hkm665/ADGI-1.0/actions/runs/50697013247/artifacts/17394925707)
- Artifact SHA-256: `f8d2b8ca31dffcc8d6cb5689829f0402fee6f45f62d75cac16e10b524685e8e0`

## Question

Can reverse-dependency invalidation preserve exactly the same derived states and version fingerprints as full recomputation, while avoiding recomputation of unaffected nodes?

## Method

A test-only in-memory evaluator was compared against a full topological evaluation over a fixed synthetic implication DAG:
- 64 base nodes
- 144 derived nodes
- 288 dependency edges

The incremental evaluator maintains derived-node cache entries and a reverse dependency index. On base-state change, it walks the transitive reverse dependency cone, invalidates each affected derived node once, and recomputes only those nodes. All derived outputs and dependency-derived version fingerprints are compared with a fresh full evaluation.

## Results

**6/6 checks passed.** The downloaded artifact was parsed as valid JSON and inspected.

| Scenario | Full recompute | Incremental recompute | Result |
|---|---:|---:|---|
| Initial population | 144 | 144 | Exact match |
| One base leaf changes | 144 | 10 | Exact match; 93.1% fewer derived evaluations |
| Two overlapping base leaves change | 144 | 12 | Exact match; 91.7% fewer derived evaluations |
| No-op update | — | 0 | All cached results reused |
| Conflict introduced at one base | — | 10 | Conflict propagation matches full evaluation |
| Base restored at a new version | — | 10 | States and version fingerprints match |

The overlapping multi-leaf case confirms that a shared downstream node is invalidated and recomputed once, not once per changed premise.

## Interpretation

This supports the feasibility of selective recomputation for this fixed graph and evaluator. It demonstrates a reduction in **derived-node evaluation count**, not wall-clock speed, memory efficiency, or production throughput.

## Limitations

This is a synthetic Boolean implication DAG with an in-memory cache, fixed graph, and externally supplied base versions. It is not integrated into the event ledger or production ADGI runtime. It does not test persistent cache recovery, concurrent writers, transactional atomicity, distributed execution, dynamic graph edits, or arbitrary-scale graph behavior. The result should not be generalized to all ADGI knowledge workloads without larger graph and workload benchmarks.

The experiment remains isolated on the research branch; main branch and release packages are unchanged.
