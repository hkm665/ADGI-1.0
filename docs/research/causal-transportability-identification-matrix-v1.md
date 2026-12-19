# Causal Transportability Identification Matrix v1

Status: research specification only. Documentation-only; no implementation, tests, CI, merge, or deployment.

This document extends `causal-transportability-framework-v1.md` with a graph-to-data decision matrix. It is not a substitute for a complete transportability identification algorithm.

## 1. Semantic contract for selection nodes

Let S denote environment membership (square node), and let V be a substantive variable. An edge S -> V records a possible discrepancy in the structural mechanism assigning V or in the distribution of its exogenous causes. Absence of S -> V is an invariance assumption, not an empirical discovery. Multiple selection nodes may be needed when distinct mechanisms vary independently.

Do not conflate:
- transportability selection S -> V: environment changes the mechanism/distribution of V;
- sample-selection/censoring: inclusion into the observed sample is itself selected;
- treatment assignment A: a changed assignment policy is not automatically a changed causal response;
- measurement M: a changed observation channel can make same-named variables incomparable.

A selection diagram is a causal assumption object. Marginal distribution similarity alone cannot identify which mechanism changed.

## 2. Graph-to-data decision matrix

The entries below are diagnostic patterns, not one-arrow complete theorems. The full graph, query, available source experiments, target observations, and do-calculus reduction determine the answer.

| Suspected difference | Typical selection annotation | Candidate identifying information | Common failure / required gate |
|---|---|---|---|
| Population composition | S -> X | Target P_T(X), source conditional causal response | Target support must be covered by source; X must capture selection-related effect modification |
| Treatment policy | S -> A | Valid source intervention distribution; target assignment data if needed | A-policy shift alone need not alter P(Y|do(A)); distinguish randomized assignment from confounding and treatment-version change |
| Outcome mechanism | S -> Y | Target intervention data, or measured variables that render relevant response mechanism invariant conditional on them | If target response mechanism changes in an unmeasured way, source experiment alone generally cannot identify target effect |
| Effect modifier distribution | S -> Z where Z modifies A -> Y | Target P(Z), source conditional effect by Z | If Z omitted or target Z outside source support, standardization fails |
| Effect-modifier mechanism | S -> mechanism for Z or A,Y relation | Target-specific intervention/validation data or additional structural assumptions | Distributional reweighting cannot repair changed conditional response |
| Confounding structure | S -> U or changed U -> A / U -> Y mechanisms | Valid randomization in source; target measured confounders or target experiment | Unmeasured target confounding is not repaired by source randomization alone |
| Measurement channel | S -> M, M -> X_obs | Common anchor items, validation subsample, calibration mapping, invariant measurement model | Same label does not imply same construct; uncalibrated measurement shift invalidates covariate adjustment |
| Support/positivity | S -> X plus disjoint support | Target covariate distribution and source support diagnostics | Structural zero support means no nonparametric identification for that target stratum from source alone |
| Intervention version | S -> A or S -> implementation node | Version-specific treatment definitions and outcomes | Consistency fails if nominally same A denotes materially different interventions |
| Missingness/censoring | S -> R, R -> observed data | Explicit missingness graph; follow-up or censoring weights under assumptions | Complete-case comparisons can induce selection bias; MAR is an assumption, not a default |
| Interference | S -> network/exposure mechanism | Exposure mapping, cluster/network data, partial-interference assumptions | Unit-level SUTVA-based transport formula may be invalid |
| Temporal drift | S/time -> mechanism | Time-indexed environments, stability windows, drift diagnostics | Historical invariance is not guaranteed to persist; specify target time horizon |

Important: S -> A is not equivalent to S -> Y. A changed treatment prevalence or allocation policy may leave the interventional response invariant. Conversely, absence of a direct S -> Y arrow is not sufficient if other changed mechanisms and latent confounding create a non-transportable graph structure. Use a complete graph criterion/algorithm, not a local arrow heuristic.

## 3. Estimand-specific formulas and gates

### 3.1 Target ATE by covariate standardization

For source S=1 and target S=0, a sufficient special case is:

ATE_T = sum_x P(X=x | S=0) { E[Y | A=1, X=x, S=1] - E[Y | A=0, X=x, S=1] }.

This requires source treatment exchangeability (e.g. valid randomization), conditional transportability of the causal response given X, target P(X), treatment-version consistency, treatment positivity, target-to-source selection positivity, comparable outcome/covariate measurement, and no relevant interference. For continuous X, replace the sum with an integral.

This formula is not a universal transport formula. If the selection diagram does not imply conditional response invariance given X, the formula is unjustified.

### 3.2 Target CATE

Target CATE(x) = E_T[Y | do(A=1), X=x] - E_T[Y | do(A=0), X=x].

A source CATE model may identify this only where the relevant response mechanisms are transportable and x is in supported source regions. ATE transportability does not imply every subgroup CATE is identified, and vice versa.

### 3.3 Mechanism transport

A structural mechanism parameter is transportable only under a parameter/functional invariance claim for that mechanism and compatible parent-variable semantics. Do not infer mechanism invariance from stable predictive accuracy or a stable marginal ATE.

### 3.4 Predictive versus causal transport

Predictive transport asks whether a prediction rule or conditional distribution remains useful under target loss. Causal transport asks whether an intervention query is uniquely computable. Good target prediction does not establish correct intervention effects; a causal effect can transport while marginal prediction changes due to population composition.

### 3.5 Effect scale

The estimand must freeze its scale (risk difference, risk ratio, odds ratio, hazard ratio, etc.). Conditional and marginal effects can differ, particularly on non-collapsible scales. A modifier set adequate for one scale need not suffice for another. Do not silently convert a conditional source effect into a marginal target effect.

## 4. Target-data tiers and permitted conclusions

| Tier | Target information | What can be estimated/checked | What remains unidentified without extra assumptions/data |
|---|---|---|---|
| T0 | No target observations | Graph-based symbolic transportability; assumption audit; theoretical formula | Target covariate weights, empirical overlap, target calibration, target mechanism checks |
| T1 | Unlabelled target X | Target standardization distribution; measured-covariate overlap/weight diagnostics | Target outcome mechanism, hidden effect modifiers, target causal effect absent valid transport assumptions |
| T2 | Target outcome labels Y, but no reliable treatment A information or insufficient treatment variation | Predictive calibration, outcome/measurement shift checks; limited outcome-mechanism diagnostics under a specified design | ATE or counterfactual effects from P(Y,X) alone |
| T3 | Target observational (X,A,Y) | Target observational identification under sufficient confounding control; combine with source evidence | Hidden confounding, positivity failure, invalid measurement, treatment-version mismatch |
| T4 | Target randomized/interventional data | Direct target effect estimation and source-target mechanism comparison for tested interventions | Finite-sample uncertainty, untested subgroups/interventions, interference, version/measurement mismatch |

Canonical tier rule: T0–T4 classify target-side information type only. Sample size, measurement quality, representativeness, missingness and statistical power are separate quality dimensions. Limited labels do not define a separate tier. The detailed contract is in causal-transportability-target-data-and-sensitivity-v1.md.

## 5. Identification and abstention protocol

For every requested transport query, the compiler must produce:

1. **Estimand record:** target population/time, intervention and comparator versions, outcome definition, horizon, effect scale, marginal/conditional target.
2. **Graph record:** source/target selection diagram(s), assumptions, latent variables, measurement nodes, and graph uncertainty.
3. **Data inventory:** each source's observational/interventional distributions and each target tier's available variables, sampling frame, and measurement versions.
4. **Identification result:** identified / not identified under the supplied graph; if identified, a symbolic transport formula with each term assigned to a named data source.
5. **Support result:** target mass outside source support, treatment positivity, effective sample size and weight concentration where applicable.
6. **Estimation result:** point estimate plus uncertainty method matched to sampling design and clustering; distinguish sampling, model, graph, measurement, and transport uncertainty.
7. **Sensitivity/partial-identification result:** explicit parameters or bounds for unmeasured effect modification/confounding; no hidden extrapolation.
8. **Decision state:** TRANSPORTABLE, CONDITIONALLY_TRANSPORTABLE, PARTIALLY_TRANSPORTABLE, NON_TRANSPORTABLE, UNIDENTIFIED, INSUFFICIENT_EVIDENCE, or CONFLICTED, with machine-readable reasons.

A failed identification proof must not be bypassed by a predictive model. A failed support gate must not be bypassed by clipping extreme weights and then claiming full-population identification. Clipping changes the estimator/target and must be reported as such.

## 6. Multi-source meta-transportability

Given sources i=1..K, each source has its own selection diagram D_i and available observational/interventional distributions. The target query is meta-transportable only if it is uniquely computable from the union of those distributions and target observational information under the joint assumptions.

Operational rules:
- Do not average source ATEs by default.
- Do not pool sources before checking which mechanisms are invariant in each source.
- A source can contribute one identifiable factor/mechanism while another source contributes a different factor.
- The compiler must show the exact formula and provenance of each factor; a source with no relevant identifying contribution should not receive arbitrary weight.
- If the joint source set still leaves a non-identifiable component, return UNIDENTIFIED or PARTIALLY_TRANSPORTABLE.

The formal meta-transportability literature gives necessary/sufficient conditions and a complete procedure for deriving such fusion formulas; this is a graph-identification task, not generic ensemble learning.

## 7. Required negative controls and falsification checks

Before any future implementation is accepted, the unified SCM benchmark must include:
- invariant response + changed X composition (standardization should recover target ATE);
- changed A allocation only (causal response remains invariant);
- changed outcome mechanism with no target intervention evidence (must abstain or show non-identification);
- hidden effect modifier and omitted modifier;
- target support disjointness and near-positivity;
- measurement scale/intercept drift and construct mismatch;
- treatment-version mismatch;
- source-specific confounding and target unmeasured confounding;
- multiple sources where each alone fails but the joint set identifies;
- multiple sources where joint fusion still fails;
- same observed distributions but different causal models (observational equivalence);
- negative-control outcome/exposure where the assumed causal pathway should be absent;
- target label leakage into source fitting and post-hoc diagnostics.

Metrics must separately report estimand bias/error, interval coverage and width, false transport rate, false abstention rate, partial-identification width, support/ESS, calibration, source contribution/provenance correctness, and target-data cost.

## 8. Architecture implications

The Transportability Compiler must separate:
- LLM-assisted hypothesis/graph proposal;
- typed estimand and variable ontology validation;
- deterministic graph identification and formula derivation;
- data-source binding and provenance;
- support and measurement gates;
- estimator/uncertainty execution;
- abstention and governance.

The LLM must not certify its own graph assumptions. Every inferred edge or invariance claim needs provenance and an evidence status (user-specified, domain-expert asserted, data-supported candidate, or unresolved). OGM memory records must retain environment scope, estimand, graph/version, data provenance, validity conditions, counterexamples, ACL, and invalidation triggers. A globally unique memory entity does not mean the underlying mechanism is globally invariant.

## 9. Core references

- Bareinboim, E. & Pearl, J. (2013). A General Algorithm for Deciding Transportability of Experimental Results. Journal of Causal Inference, 1(1), 107–134. https://doi.org/10.1515/jci-2012-0004
- Bareinboim, E. & Pearl, J. (2013). Meta-Transportability of Causal Effects: A Formal Approach. PMLR 31, 135–143. https://proceedings.mlr.press/v31/bareinboim13a.html
- Pearl, J. & Bareinboim, E. (2014). External validity: From do-calculus to transportability across populations. Statistical Science, 29(4), 579–595. https://doi.org/10.1214/14-STS486
- Peters, J., Bühlmann, P. & Meinshausen, N. (2016). Causal inference by using invariant prediction: identification and confidence intervals. JRSS B, 78(5), 947–1012. https://doi.org/10.1111/rssb.12167

