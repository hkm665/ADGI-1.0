# Causal Transportability — Multi-estimator Agreement and Common-mode Error

**Status:** Research contract; not production implementation.  
**Scope:** Density-ratio estimation diagnostics and evidence independence.  
**Compatibility:** CT-EXP-013 conditional L1 certification; EXP-009 remains frozen.

## 1. Problem

A common proposal for difficult density-ratio estimation is to fit several algorithms (logistic regression, boosted trees, neural classifiers, direct ratio estimators), compare their outputs, and treat agreement as evidence that the ratio is reliable. This inference is invalid without a truth-anchored guarantee.

Let the true ratio be \(w=dP_T/dP_S\) and candidate estimates be \(\widehat w_1,\ldots,\widehat w_J\). Pairwise agreement controls differences among candidates, not their common displacement from \(w\). For example, every estimator may omit the same rare region, share the same biased representation, or inherit the same source/target sampling defect.

## 2. Triangle-inequality contract

If one anchor estimator has a valid certificate
\[
E_S|\widehat w_1-w|\le b_1
\]
and another independently justified result bounds
\[
E_S|\widehat w_j-\widehat w_1|\le d_{j1},
\]
then
\[
E_S|\widehat w_j-w|\le b_1+d_{j1}.
\]

The first term must be a certificate against truth. A pairwise discrepancy estimate alone cannot replace it. A finite-sample confidence bound for \(d_{j1}\) must account for the actual sampling design, dependence, domain and function class; empirical average disagreement without uncertainty control is merely descriptive.

## 3. Simultaneous certificates

Suppose each candidate has a valid certificate \(P(B_j\text{ fails})\le\alpha_j\), all for the same target object and declared scope. Then
\[
P(\text{all }B_j\text{ hold})\ge1-\sum_{j=1}^J\alpha_j.
\]
This union-bound guarantee does not require estimator independence. On the simultaneous event, selecting the smallest certified upper bound is valid, provided all certificates refer to the same source measure, target measure, domain, snapshot, ratio normalization and estimand. If the certificates concern different scopes or assumptions, their numerical bounds are not directly selectable.

Independence may improve diversity or power in a particular design, but it is not a substitute for certificate validity. Correlated errors do not invalidate a valid union bound; they do invalidate informal claims that several agreeing outputs are independent confirmations.

## 4. Typed independence and common-mode graph

Do not encode independence as one boolean. Record a vector for each estimator pair:

| Dimension | Evidence to record | Common-mode failure |
|---|---|---|
| Data provenance | source/target dataset IDs, collection process, sampling frame | shared sampling omission |
| Sampling split | unit IDs, overlap, temporal split, bootstrap lineage | leakage or duplicated units |
| Model class | architecture, basis, regularization, hyperparameters | shared approximation bias |
| Assumptions | support, smoothness, tail envelope, stationarity | shared false assumption |
| Representation | feature map, preprocessing, missingness and measurement mapping | shared blind region |
| Implementation | code digest, library/build, numeric policy | shared software defect |
| Validation authority | who generated and checked each certificate | circular self-validation |
| Time/snapshot | data cut, protocol version, drift interval | shared stale evidence |

Represent these relations as a dependency graph. “Different model families” only supports diversity in the model-class dimension. It does not imply independent data, assumptions, representations, builds or validation.

## 5. Two-sample tests: asymmetric interpretation

A test can provide evidence against a specified null when its assumptions and power are adequate. A rejection is evidence of discrepancy at the test's resolution and scope. Non-rejection is not proof of equality: it may reflect low power, poor test direction, high dimension, multiple testing, weak sample size or a mismatch between the tested statistic and the relevant tail.

Every test result must bind:
- null and alternative class;
- statistic and tuning parameters;
- sample provenance and dependence;
- significance level and multiplicity correction;
- power or detectable-effect analysis;
- domain and time scope;
- implementation/build and reproducibility record.

Do not turn a non-rejection into PASS or a global ratio certificate.

## 6. Combining this with CT-EXP-013

The conditional logistic L1 certificate remains conditional on a justified envelope \(0<m\le w\le M<\infty\), bounded classifier outputs, independent source/target training samples, a prespecified finite class, and a valid approximation-error bound. Its ERM oracle inequality includes the factor 2:
\[
\mathcal E_\alpha=\varepsilon_{app}
+2B\left[
\sqrt{\frac{\log(4K/\alpha)}{2n_S}}+
\sqrt{\frac{\log(4K/\alpha)}{2n_T}}
\right].
\]
The downstream L1 bound is
\[
E_S|\widehat w-w|\le2(1+M)^2\sqrt{\mathcal E_\alpha/2}.
\]
This is not global for EXP-009 severe Gaussian because its ratio is unbounded. Multiple estimators cannot manufacture the missing envelope or approximation certificate.

## 7. Compiler diagnostics

Emit separate typed fields:
- `ESTIMATOR_PAIRWISE_DISAGREEMENT`
- `ESTIMATOR_COMMON_MODE_DEPENDENCIES`
- `ESTIMATOR_DATA_INDEPENDENCE`
- `ESTIMATOR_MODEL_CLASS_DIVERSITY`
- `ESTIMATOR_ASSUMPTION_DIVERSITY`
- `ESTIMATOR_VALIDATION_AUTHORITY_INDEPENDENCE`
- `TRUTH_ANCHORED_RATIO_CERTIFICATE`
- `TWO_SAMPLE_TEST_POWER_AND_SCOPE`

Pairwise agreement must never directly set `TRUTH_ANCHORED_RATIO_CERTIFICATE=PASS`. A changed data snapshot, domain, representation, estimator class, assumptions or build invalidates the corresponding evidence according to its dependency edges.

## 8. Acceptance tests

1. Give all estimators the same omitted rare region; verify near-perfect pairwise agreement does not create a truth certificate.
2. Give all estimators a shared biased feature map; verify common-mode dependency is recorded.
3. Supply one valid truth-anchored bound and valid pairwise discrepancy bounds; verify triangle-inequality propagation.
4. Supply J valid certificates with allocated \(\alpha_j\); verify simultaneous failure bound uses \(\sum_j\alpha_j\), without requiring independence.
5. Give certificates for different domains/snapshots; verify the system refuses to select the numerically smallest as if scopes matched.
6. Simulate a low-powered two-sample test; verify non-rejection remains inconclusive.
7. Make multiple algorithms share a dataset, preprocessing pipeline and validator; verify independence vector reflects shared dependencies.
8. Change one estimator's feature map or build digest; verify dependent diagnostics are invalidated.
9. Verify no ensemble agreement can override failed support, identification, tail-moment, causal-graph or governance gates.

## 9. Readiness

This contract is theory and compiler-specification work only. It does not implement a production ratio estimator, distribution-free global L1 certificate, clipping rule or causal decision policy. EXP-009 artifacts and runner remain unchanged. Overall readiness remains **NOT READY FOR IMPLEMENTATION FREEZE**.
