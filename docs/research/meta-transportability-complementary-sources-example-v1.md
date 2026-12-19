# Worked Example: Complementary Sources in Meta-Transportability

Status: theory / benchmark-design note only. No implementation or tests.

## 1. Problem

Consider a causal chain:

X -> Z -> Y

- X: treatment/intervention of interest;
- Z: intermediate variable;
- Y: final outcome;
- T: target environment, where only passive observational data are available;
- A and B: heterogeneous source environments, where interventions can be performed.

The target query is the total causal effect:

R_T = P_T(y | do(x)).

The key point is that neither source is individually sufficient to transport R_T, but the sources can provide different identifiable pieces of a decomposition.

## 2. Decomposition

The target causal query can be decomposed as:

R_T
= sum_z P_T(y | do(x), z) P_T(z | do(x))
= sum_z P_T(y | do(x), do(z)) P_T(z | do(x))
= sum_z P_T(y | do(z)) P_T(z | do(x)).

The first equality is conditioning on Z under the intervention on X. The subsequent equalities require the graph-specific do-calculus conditions stated in the source paper; they are not algebraic identities valid for an arbitrary graph. In particular, the graph must license replacing the relevant conditional/interventional terms as shown.

## 3. Complementary source contributions

The two source selection diagrams differ:

- Source A satisfies the graph condition that makes the target relation P_T(z | do(x)) directly transportable from A.
- Source B satisfies the graph condition that makes P_T(y | do(z)) directly transportable from B.
- Neither source satisfies the direct-transport condition for the full P_T(y | do(x)) query.

Thus:

R_T = sum_z [P_A(z | do(x))] [P_B(y | do(z))],

where the bracketed terms are interpreted as target-valid relations under their respective source-specific selection-diagram assumptions. The source labels are provenance, not arbitrary ensemble weights.

The original derivation states the source-specific conditions graphically:
- For source A: (S ⟂ Z | X) in the intervention-modified graph D_X^(A).
- For source B: (S ⟂ Y | Z) in the intervention-modified graph D_Z^(B).

These conditions are diagram-specific. They must be checked against the actual source A and B selection diagrams; they cannot be inferred merely because the data appear statistically similar.

## 4. Data inventory

| Data source | Required experimental relation | Observational role | What it contributes |
|---|---|---|---|
| Source A | P_A(Z | do(X=x)) over required x values | Supports source model and graph assumptions | Target-valid intermediate response to X |
| Source B | P_B(Y | do(Z=z)) over required z values | Supports source model and graph assumptions | Target-valid outcome response to Z |
| Target T | P_T observational data, as required by the graph and variable definitions | Target population and measurement context; may support checks | No target intervention is assumed in this example |

The exact observational terms required depend on the complete graph and algorithm output. The compact displayed formula above is the transport formula for the paper's worked graph, not a universal formula for every X -> Z -> Y system.

## 5. Why each source alone fails

A alone lacks a source-valid relation for the downstream response P_T(Y | do(Z)); B alone lacks a source-valid relation for the upstream response P_T(Z | do(X)). The full target effect therefore cannot be obtained by directly copying either source's total effect.

Combining sources succeeds because the target query can be decomposed into two subrelations, each individually transportable from a different source. This is the central meta-transportability principle.

## 6. Required failure controls

A future SCM benchmark should include:

1. Both source-specific graphical conditions hold: the combined formula recovers the known target effect.
2. Source A's condition fails: the compiler must not silently use P_A(Z | do(X)).
3. Source B's condition fails: the compiler must not silently use P_B(Y | do(Z)).
4. Both conditions fail: the combined formula must be rejected.
5. The graph does not license the do-calculus decomposition: reject the formula even if the numeric result happens to match in one generated dataset.
6. Required Z support is absent in either source: reject full-population estimation or return an explicitly restricted/partial target.
7. Measurement of Z differs across domains: require an identified calibration mapping before composing terms.
8. The two sources use different intervention versions for X or Z: require version alignment or reject consistency.
9. Target outcome or intervention information leaks into source fitting: mark the evaluation invalid.
10. Two SCMs agree on all supplied source/target distributions but imply different target effects: return UNIDENTIFIED.

## 7. ADGI compiler trace for this example

The compiler should emit a proof trace, not just a scalar estimate:

1. Parse query R_T = P_T(Y | do(X=x)).
2. Load target graph and each source-specific selection diagram D_A, D_B.
3. Attempt direct transport from A; record the failed graphical condition for the full query.
4. Attempt direct transport from B; record the failed graphical condition for the full query.
5. Decompose the target query into the two subrelations, but only if the target causal graph licenses the do-calculus steps.
6. Prove the first subrelation transportable from A and the second from B.
7. Emit the symbolic formula and exact data provenance for each factor.
8. Check support, treatment versions, variable semantics, and measurement comparability.
9. Estimate each component with design-appropriate uncertainty, then propagate uncertainty through the sum.
10. Return TRANSPORTABLE only conditional on all declared graph/data assumptions; otherwise return CONDITIONAL, PARTIAL, UNIDENTIFIED, or INSUFFICIENT_EVIDENCE as appropriate.

## 8. Source

Bareinboim, E. & Pearl, J. (2013). Meta-Transportability of Causal Effects: A Formal Approach. PMLR 31, 135–143. See Section 4, especially the decomposition and source-specific transport conditions on pp. 138–139.
https://proceedings.mlr.press/v31/bareinboim13a.html
