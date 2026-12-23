# CT-EXP-018 §71.16 — Asymmetric external-gap perturbation study

## Scope and status

This is a non-formal, deterministic, finite-matrix sensitivity experiment. It does not modify production SVD canonicalization, CT sampling, or Transformer architecture. It does not infer a model's layer count or capacity.

## Run 207 evidence reviewed

GitHub Actions Run `51072309118` tested workflow commit `8ab37d0a59e4abbc9b1152dc4873b4fbd4b32035` and completed successfully:
- 104 unit tests passed in 8.913 seconds.
- The controlled symmetric perturbation sweep produced 21 rows (7 perturbation/gap ratios × 3 coupling directions).
- The CT engineering smoke produced 30 rows across 6 cells and 5 replicates per cell; the independent validator returned `VALIDATED_COMPLETE_AND_RECOMPUTED`.
- Formal coverage job was skipped. No 30,000-replicate run was performed.
- Artifact ID: `17552159868`.
- ZIP SHA256: `e16683c0614ef263cbc7a4e2a301c73b3de34d1c67913cce62d804a0f0b0db62`.
- `spectral_perturbation_stability_sweep.json` SHA256: `3b20634aaa36075d34f9afad3184efa2f7bd3a3050b3fbcb0aa86dfe06d4bcde`.

The symmetric baseline spectrum was `[1, 2, 2, 3]`, with equal unit external gaps. The maximum overlap-matched principal angle increased monotonically from 0 to approximately 0.50610 radians as epsilon/gap increased from 0 to 0.8. The observed sine of the maximum angle remained below the recorded clipped `epsilon/(gap-epsilon)` envelope in all 21 records. At ratios 0.6 and 0.8, the envelope clipped to 1 and was therefore trivial. Lower-only and upper-only results matched because the baseline is mirror-symmetric; this is not evidence that asymmetric directions are generally equivalent.

## Why an asymmetric follow-up is necessary

A symmetric baseline cannot expose the effect of unequal external spectral gaps. The follow-up fixes the target rank at two but uses spectrum `[1, 2, 2, 2.5]`: lower gap 1.0, upper gap 0.5. Lower-only, upper-only, and two-sided couplings use the same perturbation operator norm `epsilon = fraction × 0.5`. This isolates the directional effect of the unequal gaps while keeping the perturbation norm comparable.

For every row, record:
- requested and actual perturbation operator norms;
- lower, upper, and minimum baseline external gaps;
- both overlap-matched principal angles and their minimum/maximum;
- fixed-rank versus overlap-matched geometry;
- matched external spectral separation and selected spectral components;
- the clipped comparison `min(1, epsilon/(delta-epsilon))`, where `delta=0.5`;
- whether the comparison is nontrivial and whether the observed maximum sine angle is below it.

The expected geometric control is that upper-only coupling (the smaller gap) rotates the target subspace more than lower-only coupling for the same operator norm; two-sided coupling should produce two distinct principal angles. These are deterministic construction checks, not a coverage claim.


## Run 208 results: unequal gaps change directional sensitivity

Run `51074677095` completed successfully on commit `9da4f374abca50725e1892deacade600c4737128`:
- `engineering-smoke`: SUCCESS.
- `formal-coverage-study`: SKIPPED.
- Asymmetric sweep: 21 records, all completed.
- CT smoke: 30 rows, 6 cells, 5 replicates per cell; independent validator `VALIDATED_COMPLETE_AND_RECOMPUTED`.
- Artifact ID: `17553457873`; ZIP SHA256 `4b1f03c874bd2c6f7dc32b88401bc13245df0733657fb2cc964864973ae9eeed`.
- Formal coverage was not run. The smoke summary explicitly remains `ENGINEERING_SMOKE_NOT_COVERAGE_EVIDENCE`; all 6 cells have 5/5 observed hits but the one-sided Bonferroni exact CP lower bound is only `0.38385194963737745`, far below the acceptance floors.

For equal perturbation operator norms, the upper-only coupling (smaller baseline gap 0.5) consistently rotates more than lower-only coupling (gap 1.0). At epsilon = 0.1 (fraction 0.2 of the minimum gap):
- lower-only maximum principal angle: `0.09869778` rad;
- upper-only maximum principal angle: `0.19025319` rad;
- two-sided principal angles: `0.09869778` and `0.19025319` rad.

At epsilon = 0.2 (fraction 0.4):
- lower-only maximum angle: `0.19025319` rad;
- upper-only maximum angle: `0.33737047` rad;
- two-sided angles: those same two values.
The difference is visible even though actual operator norms are equal. At fraction 0.8, the upper-only maximum angle reaches `0.50609851` rad versus `0.33737047` rad lower-only. All 21 observed maximum sine angles are within the recorded clipped comparison. For fractions 0.6 and 0.8 the comparison clips to 1 and is trivial; at fraction 0.4 its bound is `2/3`.

## Important distinction: continued target subspace versus spectral multiplicity cluster

The zero-perturbation baseline has one isolated rank-2 spectral component. After any nonzero external coupling in this construction, the repeated eigenvalue pair splits: overlap matching still tracks the rank-2 target subspace `[1,2]`, but the residual-aware spectral-component diagnostic reports two separate rank-1 components. Thus:
- overlap-matched target-subspace rank remains 2;
- selected spectral rank sum remains 2;
- selected component count changes from 1 to 2.

This is not a contradiction. A subspace continued from a formerly repeated eigenvalue may remain a useful rank-2 geometric object even after its eigenvalues become individually resolved. Conversely, the spectral-component count describes numerical spectral grouping, not the number of latent computational layers. This experiment provides direct evidence against equating a detected spectral multiplicity block with a Transformer layer count.

A regression test now pins this distinction: the baseline is one rank-2 component, while the perturbed case remains overlap-matched rank 2 but is represented as two rank-1 spectral components. This is a semantic contract test, not a proof that overlap matching is uniquely identifiable in arbitrary matrices.

## Theorem boundary

The Davis–Kahan-style expression is meaningful only when the target spectral cluster is isolated and the perturbation norm and baseline gap correspond to the theorem's Hermitian subspace setting. The overlap-matching algorithm is a diagnostic continuation rule, not the theorem's definition of the target subspace. A clipped bound of one is mathematically safe but conveys no useful stability information. The finite sweep cannot establish a universal eigensolver backward-error certificate, statistical coverage, causal transportability, or any Transformer layer-growth threshold.

## Implementation and CI

- Runner: `experiments/causal_transportability/asymmetric_gap_perturbation_sweep.py`
- Tests: `tests/test_asymmetric_gap_perturbation_sweep.py`
- Workflow output: `artifacts/ct_exp018/spectral_asymmetric_gap_perturbation_sweep.json`
- This note records the Run 207 evidence and the follow-up design. The asymmetric sweep results remain pending the next GitHub Actions run.


## §71.19 — Run 222 cross-axis violation-onset refinement

Run `51089169713` completed successfully on exact workflow HEAD `406a501f8f8e287628ede016d53a4098ef7835de`:
- 114 unit tests passed in 14.162 seconds.
- Fixed-draw Gaussian factor diagnostic completed under the default OpenBLAS dispatch and forced Haswell/SkylakeX dispatches where host ISA support permitted; canonical factor comparison passed.
- Subspace random/adversarial coupling, tri-state gap-boundary and dimension sweeps, controlled perturbation, asymmetric external-gap, side-envelope, cross-axis coupling, fine-grid onset refinement, coordinate-leakage summary, and near-degenerate cluster-boundary sweeps all completed.
- Full-parent finite-population MMD resource smoke completed.
- Engineering smoke: 30 raw rows, 6 cells, 5 replicates per cell; independent validator returned `VALIDATED_COMPLETE_AND_RECOMPUTED`, with seed mapping, summary, and coverage flags recomputed from raw rows.
- Artifact ID `17560311188`; formal coverage job SKIPPED. This is engineering-smoke evidence only, not a 30,000-replicate coverage result.

### Fine-grid onset result

The cross-axis onset grid used step 0.0005 over [0, 0.025], holding direct coupling at 0.02 and external gaps at (1.0, 0.5). The first observed coordinate-leakage exceedances were:
- Left external coordinate: last non-violating cross coupling 0.0040 (leakage 0.02038336767148833); first violating point 0.0045 (leakage 0.020487095279629094); side envelope 0.020408163265306124. Thus the grid-localized onset lies in (0.0040, 0.0045].
- Right external coordinate: last non-violating cross coupling 0.0060 (leakage 0.04166068219228794); first violating point 0.0065 (leakage 0.04195795458140882); side envelope 0.04166666666666667. Thus the grid-localized onset lies in (0.0060, 0.0065].

These are first sampled exceedances on this deterministic finite grid, not continuous exact critical values. The unequal onset intervals show that the two coordinate leakages respond differently in this asymmetric construction. They do not establish a general side-specific perturbation theorem or a universal cross-axis threshold.

The workflow also ran the fixed-draw Gaussian factor diagnostic under forced OpenBLAS Haswell and SkylakeX dispatch settings and compared canonical factors. This provides a controlled numerical-dispatch probe relevant to reproducibility investigations, but its result alone does not establish that BLAS dispatch caused the earlier XOR divergence. The diagnostic remains separate from the XOR training trajectory experiment.


## §71.20 — Cross-axis onset parameter sensitivity (Run 225 validated)

A finite-grid sensitivity study tests whether the Run 221 onset brackets are specific to one direct-coupling/gap configuration. The fixed matrix varies left/right external-gap ratio and direct coupling relative to the minimum external gap across five cases (gap ratios 1.5–3.0; direct/min-gap ratios 0.02–0.08).

Each case uses cross coupling from 0 to 0.025 in increments of 0.00025 (101 points). The output reports the first sampled coordinate-leakage exceedance separately for left and right, including the immediately preceding non-violating point. If no exceedance is observed, it reports `NO_VIOLATION_WITHIN_GRID`; it does not invent an infinite threshold. Each case checks positive definiteness and whether the global min-gap comparison remains available and covers both coordinate leakages.

This is a finite deterministic 4x4 matrix diagnostic. It does not assert monotonicity between grid points, infer a continuous critical value, or establish a universal side-specific theorem. Exact-head Get Hope CI validation is recorded in the Run 225 result immediately below.


### Run 225 exact-head result

GitHub Actions Run `51091527733` completed SUCCESS on exact HEAD `449b27b875f0df854b133c93bf733427b0d59d87`:
- Engineering-smoke job SUCCESS; all 119 unit tests passed in 13.802 seconds.
- Five-case cross-axis onset sensitivity runner completed (101 cross-coupling points per case over [0, 0.025], step 0.00025).
- All 505 matrix records were positive definite; the global min-gap comparison was available on all records and covered both left and right coordinate leakages on every record.
- Full-parent finite-population MMD resource smoke completed.
- CT engineering smoke: 30 raw rows, 6 cells, 5 replicates per cell; independent validator returned `VALIDATED_COMPLETE_AND_RECOMPUTED`.
- Artifact ID `17560457352`; ZIP SHA256 `2f54df15ebe87ae5babf2d91abd69fbb68a2a1bd451a52d72b88adf6e565e57e`.
- Formal coverage job SKIPPED. The 5-replicate engineering smoke is not coverage evidence and cannot pass the formal gate.

| Case | Left onset interval | Right onset interval |
|---|---:|---:|
| gaps (1.0, 0.5), direct 0.02 | (0.00400, 0.00425] | (0.00600, 0.00625] |
| gaps (0.75, 0.5), direct 0.02 | (0.00475, 0.00500] | (0.00600, 0.00625] |
| gaps (1.5, 0.5), direct 0.02 | (0.00325, 0.00350] | (0.00600, 0.00625] |
| gaps (1.0, 0.5), direct 0.01 | (0.00125, 0.00150] | (0.00200, 0.00225] |
| gaps (1.0, 0.5), direct 0.04 | (0.01200, 0.01225] | (0.01800, 0.01825] |

Each interval brackets the last sampled non-violation and the first sampled exceedance, not a continuous critical point. The observed onsets move substantially with direct-coupling magnitude and the asymmetric external gaps; therefore the Run 221 brackets are configuration-specific, not reusable constants. All five configurations retained positive definiteness throughout the sampled grid.

The global min-gap comparison covered both coordinate leakages for all 505 records, consistent with the projector-distance implication tested separately in Run 223. This is finite-matrix numerical evidence under the declared construction; it does not prove a general side-specific theorem, certify arbitrary perturbations, or imply any Transformer layer-growth threshold.

The artifact's separate CT-EXP-018 coverage summary remains explicitly `ENGINEERING_SMOKE_NOT_COVERAGE_EVIDENCE`; each of the six cells has only 5/5 hits and a Bonferroni one-sided exact Clopper–Pearson lower bound of 0.3838519496, far below the registered cell floors. Candidate all-cell coverage gate is null/not passed. No adoption decision follows from this smoke.


## §71.21 — Cross-axis coupled row-wise leakage bound (conditional block theorem)

### Mathematical setup

Partition the symmetric matrix into a two-dimensional target block and two external coordinates:

\[
A=\begin{bmatrix}A_T&C^\\top\\C&A_E\end{bmatrix},\qquad
A_T=2I_2,\quad A_E=\operatorname{diag}(2-g_L,2+g_R).
\]

The entire target-to-external coupling is in
\[
C=\begin{bmatrix}d&x\\x&d\end{bmatrix},
\]
where each row contains **both** the direct and cross-axis terms. This is the key correction to the invalid independent-block comparison: the lower coordinate uses \(\|C_{L,:}\|_2=\sqrt{d^2+x^2}\), and the upper coordinate uses \(\|C_{R,:}\|_2=\sqrt{x^2+d^2}\), not merely \(d\).

Assume the target subspace is the invariant graph of \(X\in\mathbb R^{2\times2}\), represented by columns of \([I;X]\). Its invariance equation is
\[
C+A_EX=X A_T+X C^\\top X.
\]
For external row \(i\), let \(x_i\) and \(c_i\) be the corresponding rows of \(X\) and \(C\). Since \(A_T=2I\) and the external block is diagonal, the row equation and reverse triangle inequality give
\[
g_i\|x_i\|_2\leq \|c_i\|_2+\|x_i\|_2\|C\|_2\|X\|_2.
\]
Consequently, if \(g_i>\|C\|_2\|X\|_2\),
\[
\|x_i\|_2\leq
\frac{\|c_i\|_2}{g_i-\|C\|_2\|X\|_2}.
\]
The orthogonal projector onto the graph is \(Q=[I;X](I+X^\\top X)^{-1}[I;X]^\\top\), so the external-coordinate leakage obeys
\[
\sqrt{Q_{ii}}\leq\|x_i\|_2.
\]

A global Davis–Kahan comparison can upper-bound the graph norm. With \(\epsilon=\|C\|_2\), \(g_{\min}=\min(g_L,g_R)\), and the conservative sine comparison \(s=\epsilon/(g_{\min}-\epsilon)\), if \(\epsilon<g_{\min}\) and \(s<1\), then
\[
\|X\|_2=\tan(\theta_{\max})\leq
t:=\frac{s}{\sqrt{1-s^2}}.
\]
Thus a computable conditional row bound is
\[
\boxed{
\sqrt{Q_{ii}}\leq
\min\!\left(1,\frac{\|c_i\|_2}{g_i-\|C\|_2t}\right)
}
\]
provided the denominator is positive. If the global tangent or denominator is unavailable, the implementation returns no bound rather than extrapolating.

### Exact scope and limitations

This derivation uses a symmetric block matrix, scalar target block \(A_T=2I\), diagonal external block, and all target/external interactions represented in \(C\). It does not cover arbitrary target-block perturbations, off-diagonal external-block perturbations, non-normal matrices, or an arbitrary selected invariant subspace without the stated graph representation. The global sine comparison is deliberately conservative; the row bound is conditional on its strict domain. This is a finite-dimensional block result, not a universal side-specific Davis–Kahan theorem.

### Get Hope implementation and verification

- Implementation: `experiments/causal_transportability/cross_axis_coupled_row_bound.py`.
- Tests: `tests/test_cross_axis_coupled_row_bound.py`.
- Workflow artifact: `artifacts/ct_exp018/spectral_cross_axis_coupled_row_bound.json`.
- The sweep evaluates 41 cross-axis coupling levels from 0 to 0.20. It records full coupling-row norms, the global tangent comparison, corrected side denominators, observed coordinate leakage, and whether each available bound holds.
- Status remains non-formal. This is deterministic finite-matrix validation, not statistical coverage evidence and not a production SVD/Transformer change.


## §71.22 — Banach contraction bound for the cross-axis invariant graph

### Contraction argument

For the same symmetric block matrix and graph representation as §71.21, write
\[
G=\operatorname{diag}(-g_L,g_R),\qquad
GX=XC^\\top X-C.
\]
The fixed-point map is
\[
T(X)=G^{-1}(XC^\\top X-C).
\]
Let \(q=\|C\|_2/g_{\min}\), where \(g_{\min}=\min(g_L,g_R)\). For \(0<q<1/2\), define
\[
r=\frac{1-\sqrt{1-4q^2}}{2q},
\]
and set \(r=0\) at \(q=0\). It satisfies \(q(1+r^2)=r\) and \(2qr=1-\sqrt{1-4q^2}<1\).

For every \(X\) with \(\|X\|_2\le r\),
\[
\|T(X)\|_2
\le q(\|X\|_2^2+1)
\le q(r^2+1)=r.
\]
For any \(X,Y\) in this ball,
\[
\|T(X)-T(Y)\|_2
\le 2qr\|X-Y\|_2.
\]
Thus Banach's fixed-point theorem gives a unique fixed point in the ball, with \(\|X\|_2\le r\). Along the path \(sC\), \(0\le s\le1\), the same strict contraction condition holds; the fixed point continues from \(X=0\) at \(s=0\). The Weyl separation lower bound \(g_{\min}-2s\|C\|_2>0\) prevents the rank-two target cluster from crossing the external spectrum. Under these assumptions, the fixed point is the target-branch invariant graph.

The graph projector satisfies \(Q_{EE}=X(I+X^\\top X)^{-1}X^\\top\), hence \(\sqrt{Q_{ii}}\le\|x_i\|_2\). The row equation gives
\[
(g_i-\|C\|_2r)\|x_i\|_2\le\|c_i\|_2.
\]
Therefore, when the denominator is positive,
\[
\boxed{\sqrt{Q_{ii}}\le
\min\!\left(1,\frac{\|c_i\|_2}{g_i-\|C\|_2r}\right).}
\]

### Relationship to §71.21

This contraction radius is an alternative, sharper global graph-norm control for the stated block family. It replaces the prior global sine-to-tangent comparison. The row numerator remains the full row norm of \(C\), and the side denominator retains the corresponding external gap. The condition \(q<1/2\) is sufficient, not claimed necessary.

### Cloud implementation and checks

- Implementation: `experiments/causal_transportability/cross_axis_graph_contraction_bound.py`.
- Tests: `tests/test_cross_axis_graph_contraction_bound.py`.
- Workflow artifact: `artifacts/ct_exp018/spectral_cross_axis_graph_contraction_bound.json`.
- The sweep compares the fixed-point graph projector with the overlap-matched eigenspace projector and checks both row-wise bounds. Tests include unequal coupling rows and unequal left/right gaps, the strict contraction boundary, and the zero-coupling limit.
- This remains a deterministic finite-dimensional theorem/engineering check, not coverage evidence or a claim about arbitrary matrices or Transformer layer counts.


### Run #230 cloud result (coordinate-order correction included)

- Run: `51102004702`, SUCCESS, exact tested HEAD `17a9e31b586af06b938ea1d83f5cc9c9789c8d8e`.
- Complete test suite: 129 tests passed in 6.801 seconds.
- Banach contraction sweep: 41/41 records in the strict contraction domain; both left and right row-wise bounds held for every record.
- Fixed-point graph projector versus overlap-matched eigenspace projector: maximum operator-norm disagreement \(3.6113823255691516\times10^{-15}\). This confirms numerical agreement for this deterministic finite-dimensional sweep after correcting the coordinate ordering; it is not a general eigensolver guarantee.
- Engineering smoke: 30 raw rows, 6 cells, 5 replicates per cell; independent validator returned `VALIDATED_COMPLETE_AND_RECOMPUTED`. This remains `ENGINEERING_SMOKE_NOT_COVERAGE_EVIDENCE`; candidate all-cell coverage gate is null/not passed.
- Artifact: `17566341523`, SHA256 `ebec9b6f417580311eb5a2604f684e311fc289d5c0fd97868d2519f3c8f39ca5`.
- Formal 30,000-replicate coverage job: `SKIPPED`.

The first attempt (Run #229) failed two projector-comparison assertions because the graph basis was emitted in target-first order while the matrix used left-external / target / right-external coordinate order. The implementation was corrected to reorder the graph basis into the matrix's original coordinate order. The corrected exact-HEAD run above passed all 129 tests. The failure and correction are both retained in Issue #1.


## §71.23 — Near-boundary behavior of the Banach contraction condition

### Question

Section §71.22 gives a sufficient strict condition \(q=\|C\|_2/g_{\min}<1/2\). The current sweep covered moderate values but did not resolve how its certified radius and contraction factor behave close to the boundary. This deterministic follow-up approaches the boundary from below without treating the boundary itself as admissible.

### Design

- Keep the §71.22 symmetric block family, with \(g_L=1\), \(g_R=g_{\min}=0.5\).
- Use a single nonzero coupling entry in the right external row, with magnitude \(0.5q\), so the realized operator-norm ratio is the requested \(q\).
- Evaluate \(q\in\{0.10,0.25,0.40,0.45,0.49,0.499,0.4999\}\).
- For each point record the theorem radius \(r\), contraction constant \(2qr\), right row-wise leakage bound, observed matched-eigenspace coordinate leakage, fixed-point iterations/residual, and graph/projector disagreement.
- The diagnostic rejects \(q\ge1/2\); it does not attempt to extend the theorem outside its strict domain.

### Interpretation

The formula predicts \(r\to1\) and \(2qr\to1\) as \(q\uparrow1/2\). Thus the theorem remains valid arbitrarily close to the boundary but its uniform contraction guarantee degenerates: the certified radius grows and the worst-case contraction factor approaches one. The row-wise bound can consequently become loose. This is a property of the sufficient proof bound, not evidence that the actual invariant subspace becomes singular at \(q=1/2\).

The finite sweep is only a deterministic 4×4 block-family diagnostic. It cannot establish that \(q<1/2\) is necessary, characterize behavior for arbitrary matrices at or beyond the boundary, or justify relaxing fail-closed behavior.

### Implementation and cloud verification target

- Runner: `experiments/causal_transportability/contraction_boundary_sweep.py`.
- Tests: `tests/test_contraction_boundary_sweep.py`.
- Workflow artifact: `artifacts/ct_exp018/spectral_contraction_boundary_sweep.json`.
- Expected status: non-formal deterministic diagnostic; the formal 30,000-replicate job remains separate and skipped unless explicitly authorized.


### Run #235 cloud result — §71.23 near-boundary diagnostic accepted

- Exact tested HEAD: `210b696d14e4c8d3e3efb1e4bb385781fb06895e`; workflow run `51249619432` (#235), `engineering-smoke=SUCCESS`.
- Complete unittest suite: **132 tests passed** in 13.917 seconds. The dedicated §71.23 boundary tests ran in this suite; the job also completed the explicit runner compilation and all existing CT engineering smoke steps.
- Boundary artifact: `artifacts/ct_exp018/spectral_contraction_boundary_sweep.json`; 7 records for q = 0.10, 0.25, 0.40, 0.45, 0.49, 0.499, 0.4999. `all_bounds_hold=true`; radius and contraction constant are both monotone non-decreasing.
- At q=0.4999: radius = 0.9801970394328884; contraction constant = 0.9800010000250018; fixed-point iterations = 36; residual = 2.55351295663786e-15; observed right leakage = 0.3826372332903279; certified right row bound = 0.9801970394328885; projector disagreement = 3.214189994021607e-15.
- Across the seven records, maximum graph-projector versus overlap-matched eigenspace-projector operator-norm disagreement = 3.214189994021607e-15.
- Engineering smoke raw data: 30 rows, 6 cells × 5 replicates; independent validator returned `VALIDATED_COMPLETE_AND_RECOMPUTED`, recomputing coverage flags, seed mapping, and summary from raw rows. This is explicitly `ENGINEERING_SMOKE_NOT_COVERAGE_EVIDENCE`; candidate all-cell coverage gate remains null.
- Artifact ID: `17632517878`; ZIP SHA256: `7b05d030f3c8629ff18a024e5d4fae641b4581179c8e7e8957e20f619999dbac` (685,011 bytes).
- `formal-coverage-study`: **SKIPPED**. No 30,000-replicate study was run or inferred from this smoke.

Interpretation is restricted to the deterministic 4×4 symmetric block family stated above. The observed approach to q=1/2 agrees with the theorem's conservative bound degeneration; it neither proves necessity of q<1/2 nor establishes behavior for arbitrary matrices at or beyond the boundary.


## §71.24 — Directional allocation stress test for the contraction row bounds

### Question

The §71.23 near-boundary sweep approaches q=1/2 using a single nonzero coupling entry in the right external row. That is a useful scalar boundary diagnostic, but it does not test how the two row-wise leakage bounds behave when the same operator-norm coupling is redistributed across both external rows and both target coordinates.

### Design

- Retain the §71.22 symmetric 4×4 block family and fixed gaps gL=1, gR=gmin=0.5.
- Construct nonnegative rank-one coupling blocks C=(gmin*q) u v^T, where u=(cos(theta), sin(theta)) and v=(cos(phi), sin(phi)) are unit vectors.
- Sweep q in {0.10, 0.25, 0.40, 0.49, 0.4999}; independently sweep theta and phi over {0, pi/8, pi/4, 3pi/8, pi/2}, yielding 125 deterministic configurations.
- Record realized operator-norm ratio, both row norms, both certified row bounds, both observed coordinate leakages, fixed-point residual/iterations, and projector disagreement.
- Keep the strict q<1/2 domain; reject boundary/out-of-domain q and invalid angle grids.

### Interpretation boundary

This is a directional stress test over a rank-one, nonnegative coupling subfamily, not a proof for arbitrary signed or full-rank C. It tests whether the existing row-wise bounds remain numerically consistent under redistribution of coupling mass; it does not establish sharpness, necessity, or generality beyond the stated finite-dimensional family. Formal 30,000-replicate coverage remains separate and skipped.

### Implementation

- Runner: `experiments/causal_transportability/directional_contraction_sweep.py`.
- Tests: `tests/test_directional_contraction_sweep.py`.
- Workflow artifact: `artifacts/ct_exp018/spectral_directional_contraction_sweep.json`.
- CI compiles and tests the dedicated runner and emits the deterministic artifact in the engineering-smoke job.


### Run #238 cloud result — §71.24 directional stress diagnostic accepted

- Exact tested HEAD: `38c338c6b97a99f4e256e9f91f3222b526dd374e`; workflow run `51313715420` (#238), overall `SUCCESS`; `engineering-smoke=SUCCESS`.
- The workflow explicitly compiled the dedicated runner and executed the dedicated tests. The targeted CT unittest command completed **134 tests passed** in 14.595 seconds; the final unittest result was `OK`.
- Directional artifact: `artifacts/ct_exp018/spectral_directional_contraction_sweep.json`; 125/125 configurations; `all_row_bounds_hold=true`. Maximum fixed-point residual = `2.571101308994795e-15`; maximum graph/projector disagreement = `3.845132423708427e-15`.
- Across the grid, maximum observed left/right coordinate leakage = 0.22971398884679817 / 0.38263723329032795; corresponding maximum certified row bounds = 0.3310597122741687 / 0.9801970394328885. Every record satisfied both row-wise bounds.
- Independent engineering-smoke validation: 30 raw rows, 6 cells × 5 replicates; validator returned `VALIDATED_COMPLETE_AND_RECOMPUTED`, recomputing coverage flags, seed mapping, and summary from raw rows. This remains `ENGINEERING_SMOKE_NOT_COVERAGE_EVIDENCE`; candidate all-cell coverage gate is null, and no cell passed a formal acceptance gate from this five-replicate smoke.
- Artifact ID: `17653749406`; ZIP SHA256: `96991046979eb314b023552e547f0b3b9b38e1a1980a2176632206cb0e1db26b` (691,730 bytes). Directional JSON SHA256: `de7b53c85e978246ce0260197c958c91faf8e041b6040cef7f46b66064c533fd`.
- `formal-coverage-study`: **SKIPPED**. No 30,000-replicate formal coverage experiment was run.

The result supports numerical consistency of the two row-wise bounds over the tested nonnegative rank-one directional family only. It does not establish sharpness, necessity, or validity for arbitrary signed/full-rank coupling matrices.



## §71.25 — Run #239 cloud result: full-parent MMD resource smoke and artifact validation

GitHub Actions Run `51315936499` (#239) completed `SUCCESS` on exact HEAD `af49a9909e322cab537650e95924fc06102837be`:
- `engineering-smoke`: SUCCESS; the dedicated CT test command completed **134 tests passed** in 14.261 seconds.
- All 31 engineering-smoke steps completed, including the full-parent finite-population MMD resource smoke, five-replicate-per-cell smoke, independent validator, and artifact upload.
- `formal-coverage-study`: **SKIPPED**. No formal 30,000-replicate coverage run was started.
- Artifact ID: `17654812822`; 22 files; 691,711 bytes; ZIP SHA256 `66ced8ded1b11bceca6c171c500f1747268196755a24257760ceedb8bdcb9b78`.

### Full-parent finite-population MMD resource diagnostic

The non-formal resource smoke emitted 12 full-parent records, 12 sample-size records, and 60 asymmetric-imbalance sensitivity records (seed `20261220`, per-domain subsample 512):
- Full-parent scenarios used parent sizes 2,400/2,400 (moderate) and 700/2,400 (severe small-source), with 512 selected observations per domain. The corresponding Gram storage estimates were 131.84 MiB and 60.50 MiB.
- Full-parent runs took approximately 0.93–1.68 seconds per record; observed process peak RSS across the 12 records was 357.10–402.84 MiB.
- In the moderate scenario, full-parent population-MMD upper bounds were about 0.1864–0.1867, while the subsample-based upper bounds in comparable records were about 0.6677–0.6887.
- In the severe-small-source scenario, full-parent upper bounds were about 0.3131–0.3159, while comparable subsample-based upper bounds were about 0.8065–0.8279.
- The separate sample-size grid covered per-domain parent sizes 1,024, 1,536, 2,048, and 2,816. Its observed peak RSS was 502.66 MiB.

These paired values show that, in these frozen synthetic cases, using the full finite parent materially tightens the reported population-MMD upper bound relative to the 512-per-domain subsample calculation. This is a deterministic engineering/resource comparison, not a coverage theorem, not evidence of causal-effect invariance, and not a production adoption decision.

### Severe imbalance / cap-hit diagnostic

The 60-record asymmetric nested-source-prefix sweep used source sizes 512, 700, 1,024, and 1,536 against a target size of 2,816, with three c2 values and five seed offsets. Peak RSS reached 740.30 MiB. The source cap was hit in 55/60 records; the target cap was hit in 20/60 records. This is a material warning: the current cap mechanism is frequently active under this severe imbalance construction, especially on the source side. The observed outputs must not be interpreted as evidence that the cap is rarely binding or that its finite-sample behavior is validated. A follow-up should isolate cap calibration and cap-hit sensitivity before any candidate adoption.

### Engineering smoke remains non-formal

The CT smoke runner emitted 30 raw rows across 6 cells × 5 replicates. The independent validator returned `VALIDATED_COMPLETE_AND_RECOMPUTED`, with 30 unique keys and independently recomputed seed mapping, interval-endpoint/truth coverage flags, and summary. All six cells showed 5/5 observed hits, but the Bonferroni one-sided exact Clopper–Pearson lower bound was only `0.38385194963737745`; this is below the registered cell floors (0.965 for MMD and 0.94 for target ATE). No cell passed its gate and the candidate all-cell gate remained null. This smoke is explicitly `ENGINEERING_SMOKE_NOT_COVERAGE_EVIDENCE`.

The artifact and exact-head workflow result are retained for reproducibility. The result supports only the stated deterministic synthetic/resource diagnostics; it does not establish formal coverage, causal transportability, or candidate adoption.


## §71.26 — Run #242 cloud result: predictable-weight cap and observation-order sensitivity

GitHub Actions Run `51320665175` (#242) completed `SUCCESS` on exact HEAD `0e6694b53ccd0594d107db11dc020b959e5c5ff1`:
- `engineering-smoke`: SUCCESS; the dedicated CT unittest command completed **137 tests passed** in 10.009 seconds (`OK`). This includes the new cap-sensitivity tests.
- The workflow compiled the dedicated runners, executed the cap/order diagnostic, emitted the five-replicate engineering smoke, independently validated its raw artifact, and uploaded the artifact.
- `formal-coverage-study`: **SKIPPED**. No formal 30,000-replicate coverage experiment was run.
- Artifact ID: `17656098769`; 23 files; 770,416 bytes; ZIP SHA256 `72207b014f8de2d942a7b5bf8369acc3e210c2fa1aca55ef87fc536ad2d020cb`.
- Cap diagnostic: `artifacts/ct_exp018/cap_sensitivity.json`; 64 records, 2 data-seed offsets × 2 observation orders × 4 source sizes × 2 c1 values × 2 c2 values. The runner labels the result `ENGINEERING_CAP_SENSITIVITY_NOT_COVERAGE_EVIDENCE`.

### Cap-hit sensitivity

Pooled over both seeds, both observation orders, and both c2 values:

| Source n | c1 | Mean source cap-hit fraction | Maximum consecutive cap-hit run | Mean source radius | Mean MMD upper |
|---:|---:|---:|---:|---:|---:|
| 512 | 0.5 | 1.000000 | 512 | 0.164394 | 0.329764 |
| 512 | 0.8 | 0.000977 | 1 | 0.181150 | 0.346624 |
| 700 | 0.5 | 0.912143 | 662 | 0.142782 | 0.302652 |
| 700 | 0.8 | 0.000714 | 1 | 0.144782 | 0.304689 |
| 1,024 | 0.5 | 0.001465 | 2 | 0.112618 | 0.270652 |
| 1,024 | 0.8 | 0.000488 | 1 | 0.112780 | 0.270849 |
| 1,536 | 0.5 | 0.000326 | 1 | 0.087975 | 0.244166 |
| 1,536 | 0.8 | 0.000326 | 1 | 0.088093 | 0.244309 |

Increasing c1 from 0.5 to 0.8 nearly removes persistent source-side cap hits in the two smallest source populations, but it also increases the mean source radius and MMD upper in those rows. This is a trade-off, not evidence that the larger cap is statistically preferable. No c1/c2 change is adopted.

### Observation-order sensitivity

Identity order was compared with an independently generated random permutation, not a feature-sorted order. Across paired records, cap-hit fractions and maximum run lengths were unchanged in most strata; the largest visible cap-hit difference was in n=700, c1=0.5, where mean absolute paired fraction difference was about 0.00857 and maximum-run difference at most 12 observations. Mean absolute source-radius differences were at most 0.00059 across the tested strata. These two-seed synthetic results suggest order is a smaller driver than source size/c1 in this design; they do not establish order invariance generally.

### Engineering smoke and scope

The separate five-replicate-per-cell smoke emitted 30 raw rows across 6 cells × 5 replicates. The independent validator returned `VALIDATED_COMPLETE_AND_RECOMPUTED`; this remains `ENGINEERING_SMOKE_NOT_COVERAGE_EVIDENCE`, with no formal candidate all-cell gate. The cap sweep is a deterministic engineering sensitivity diagnostic on the frozen synthetic severe-small-source Gaussian DGP. It does not validate finite-sample coverage, establish causal transportability, justify changing production fallback/cap parameters, or authorize candidate adoption.
