# Meta-Transportability Data Contracts, Formula Evaluation, and Graph Uncertainty v1

Status: research specification only. No implementation, tests, CI, PR, merge, or deployment.

## 1. Scope and governing distinction

This specification defines how a future Transportability Compiler should bind source/target distributions to a derived transport formula, evaluate that formula without source/variable/version leakage, and report uncertainty when the causal graph itself is not known with certainty.

Three questions must remain separate:

1. **Identification:** Under a specified causal graph/selection-diagram set and assumptions, is the target estimand uniquely computable from the available distributions?
2. **Estimation:** Given an identified functional, how accurately can its distributional terms be estimated from finite data?
3. **Graph uncertainty:** Which causal graphs/selection diagrams remain plausible, and do they agree on identification and on the target estimand?

A narrow confidence interval for one graph does not resolve uncertainty about whether that graph is correct.

## 2. Distribution and intervention data contract

Every empirical distribution referenced by a formula must be represented by an immutable, versioned data contract.

### 2.1 Required dataset identity

Each dataset object must include:

- dataset_id and immutable dataset_version/content digest;
- environment_id and role: SOURCE / TARGET;
- sampling frame, eligibility criteria, calendar interval and geography/context;
- unit of analysis and unique-unit definition;
- sampling design, clustering/stratification/weights, inclusion mechanism;
- observational vs randomized/interventional status;
- intervention protocol/version and assignment mechanism, if applicable;
- variable dictionary version, units, coding, missingness and measurement instrument;
- consent/ACL/purpose restrictions and allowed computations;
- provenance: originating study, extraction pipeline, transformations and responsible owner.

An environment label alone is not a data identity. Revisions must create new versions; formula results must pin the exact versions used.

### 2.2 Variable semantic contract

Each variable must have a stable semantic identifier, not merely a column name:

- concept_id and definition;
- role in the SCM: treatment, outcome, confounder, modifier, mediator, selection/inclusion, measurement, etc.;
- operationalization, unit, scale, coding and valid values;
- measurement instrument, timing and reference period;
- transformation/normalization and missing-value semantics;
- cross-environment mapping status: EXACT, CALIBRATED, PROXY, NON_COMPARABLE, UNKNOWN;
- mapping evidence, calibration sample and uncertainty.

Two columns called age, severity, skill_level or response are not automatically the same variable. A proxy or calibrated mapping must not be silently promoted to exact equivalence.

### 2.3 Intervention contract

An intervention is a versioned action, not just a treatment column value:

- intervention_id and version;
- treatment strategies, dose/intensity, delivery and adherence rules;
- comparator definition;
- assignment vs receipt distinction;
- co-interventions and allowed concomitant care;
- time zero, follow-up, washout and outcome horizon;
- interference/exposure mapping assumptions.

Consistency requires that the intervention versions represented by a source term correspond to the intervention version in the target query, or that a justified version-mapping model is supplied. Similar labels do not establish intervention equivalence.

### 2.4 Distribution object

A distribution object is a typed reference such as:

- OBSERVATIONAL: P_e(V) or P_e(V | W);
- INTERVENTIONAL: P_e(V | do(W=w));
- RANDOMIZED_ASSIGNMENT: P_e(V | A assigned to w), with protocol and compliance semantics;
- TARGET_SAMPLING: P_T(X), P_T(Sample=1 | X), etc.;
- MEASUREMENT_CALIBRATION: P_e(M, X_reference) or an identified measurement map.

It must state the environment, variable semantic IDs, conditioning set, intervention set, population restriction, time window, dataset version, estimator status, and uncertainty object. A conditional observational distribution must never be accepted where the formula requires an interventional distribution.

## 3. Formula AST and provenance

The compiler should represent transport formulae as a typed abstract syntax tree (AST), not as unstructured strings.

### 3.1 Minimal node types

- QueryNode: target estimand and population.
- DistributionNode: observational/interventional distribution reference.
- ConditionNode: conditioning variables and values.
- InterventionNode: do-operator and intervention contract.
- Sum/IntegralNode: marginalization variable and support.
- ProductNode: factor composition.
- RatioNode: only where mathematically licensed and denominator positivity is established.
- TransformNode: declared scale/link/standardization operation.
- AssumptionNode: graph condition or statistical assumption authorizing a rewrite.
- SourceBindingNode: source dataset/distribution supplying a term.
- UncertaintyNode: estimator, covariance/dependence structure and uncertainty method.

Every derived node must retain:
- parent expression IDs;
- graph/version and do-calculus proof-step ID;
- data bindings and exact dataset versions;
- variable/intervention semantic IDs;
- support/positivity obligations;
- transformations and estimator versions;
- assumption provenance and evidence status.

### 3.2 Typed formula checking

Before evaluation, perform static checks:

1. Variable IDs and semantic mappings match across all terms.
2. Every term's environment matches its declared source binding.
3. Observational terms are not substituted for interventional terms.
4. Intervention versions match or have an explicit validated mapping.
5. Conditioning variables are available and measured at compatible times.
6. Sum/integral variables have defined domains and compatible measures.
7. Required support and positivity conditions are stated.
8. Units and outcome scales are dimensionally compatible.
9. Target population and time horizon match the root estimand.
10. No target outcome is used to fit a source-only estimator unless the formula explicitly requires target data.
11. ACL/purpose checks pass for every data term.
12. The expression's proof trace licenses each substitution.

Any failed check blocks point estimation. It must not be converted into a warning that users can overlook.

## 4. Worked binding: complementary-source formula

For the specific meta-transportability example in Bareinboim & Pearl (2013), the target graph licenses:

P_T(y | do(x)) = sum_z P_T(y | do(z)) P_T(z | do(x)).

The source-specific selection diagrams license:
- P_T(z | do(x)) = P_A(z | do(x));
- P_T(y | do(z)) = P_B(y | do(z)).

Therefore:

P_T(y | do(x)) = sum_z P_A(z | do(x)) P_B(y | do(z)).

The formula AST must bind:

| Formula factor | Required data object | Source role | Critical validation |
|---|---|---|---|
| P_A(z | do(x)) | Source A interventional distribution under X protocol | Upstream causal transition | X protocol, Z measurement, x support, randomization/identification |
| P_B(y | do(z)) | Source B interventional distribution under Z protocol | Downstream causal response | Z intervention version, Y definition/horizon, z support |
| sum over z | Shared semantic domain of Z | Composition | Common Z ontology, compatible scale and complete/explicit support |

This example's do-calculus steps and source-specific graphical conditions are special to its published selection diagrams; the AST must carry those proof steps. The formula is not a generic chain rule for arbitrary X→Z→Y systems.

The evaluator must reject the expression if:
- A's X intervention differs materially from the target X intervention;
- B's Z intervention is not the same intervention on the same construct as the Z in A;
- Z has incompatible units, categories, timing or measurement across A and B;
- either source lacks support for values of z with positive contribution to the target query;
- source terms are merely observational when the AST requires do-distributions;
- the graph does not license the decomposition.

If only some z strata are supported, the evaluator must not silently drop them and report the full target estimand. It may return an explicitly restricted target estimand or a justified partial-identification bound.

## 5. Formula evaluation and uncertainty propagation

### 5.1 Separate identification from numerical evaluation

The symbolic formula is produced first. Numeric evaluation is permitted only after all type, provenance, support and assumption gates pass.

For discrete Z, a plug-in estimate may take the form:

R_hat_T(y|do(x)) = sum_z p_hat_A(z|do(x)) p_hat_B(y|do(z)).

This plug-in expression alone does not specify a valid variance estimator. The variance depends on how each factor was estimated, sampling design, shared units, clustering, nuisance estimation and dependence between factors.

### 5.2 Independent versus dependent source samples

If A and B are genuinely independent study samples, uncertainty propagation may exploit independence only after study-level independence is justified. If they share participants, sites, controls, data pipelines, or estimated calibration mappings, covariance terms must be retained.

For a vector of estimated formula inputs theta_hat and smooth functional g(theta), a delta-method approximation is:

Var[g(theta_hat)] ≈ grad g(theta)^T Cov(theta_hat) grad g(theta).

This is an estimation approximation conditional on the selected graph and identification assumptions. It is not graph uncertainty or identification uncertainty.

For small samples, sparse strata, boundary probabilities, complex weights, or non-smooth functionals, use design-respecting bootstrap, randomization inference, likelihood/Bayesian methods with explicit assumptions, or other justified methods. Resampling unit must match the independent sampling/randomization unit, not default to rows.

### 5.3 Shared nuisance and mapping uncertainty

If the same estimated measurement map, propensity model, calibration function, or ontology mapping enters multiple factors, its uncertainty creates dependence. The evaluator must either:
- jointly estimate and propagate the shared nuisance uncertainty; or
- use a valid sample-splitting/cross-fitting design and still account for shared data dependencies.

Treating factor estimates as independent simply because they came from different source labels is invalid.

### 5.4 Report separate uncertainty layers

The result package must separately report:
- sampling interval conditional on a graph and assumptions;
- estimator/model uncertainty;
- support/weight instability;
- measurement-mapping uncertainty;
- sensitivity region over declared bias parameters;
- graph/model-set identification region.

Never collapse these into one unqualified confidence score.

## 6. Causal graph uncertainty: a set-valued analysis

In practice, the analyst may not know one selection diagram with certainty. Let G be a pre-specified set of plausible causal/selection diagrams consistent with expert constraints and available evidence.

For each graph G_j:

1. Check graph validity and variable semantics.
2. Run the relevant identification algorithm for the same root estimand and available data inventory.
3. Record IDENTIFIED with formula F_j, PARTIALLY_IDENTIFIED with set B_j, or UNIDENTIFIED.
4. Record assumptions and evidence supporting inclusion of G_j.
5. Do not select the graph because it produces the most favorable estimate.

### 6.1 Robust point identification

A target query is robustly point identified over graph set G exactly when the graph-robust identified set is a singleton:

I_G(D) = union_j I_j(D) = {theta*}.

If every graph point-identifies the query, this requires all graph-specific identified values to coincide. The symbolic formulae do not have to be identical: distinct valid formulae may evaluate to the same target value for the supplied distributions. Conversely, algebraically similar formulae do not establish robust identification if their data bindings or assumptions differ.

If one admissible graph leaves the query non-point-identified, its full graph-specific identified set must be retained in the union; robust point identification therefore fails unless the declared graph set or assumptions are legitimately narrowed. The system must not hide that graph by averaging only successful models.

### 6.2 Identification region across graphs

Let I_j(D) be the target-value set compatible with observed/interventional data D under graph G_j and its declared assumptions. The graph-robust identification region is:

I_G(D) = union over G_j in G of I_j(D).

If a graph yields no informative bound beyond the outcome's logical range, that broad set must be retained. The intersection of graph-specific intervals is not the robust region; intersection would discard models that remain possible.

For a scalar outcome known to lie in [y_min, y_max], a nonidentified graph may imply only that logical range (or a narrower graph-derived range). Do not invent a narrower interval.

### 6.3 Graph probabilities are not automatic

A weighted average across graphs requires a defensible probability model over graphs, priors or calibrated model probabilities, and a clearly defined Bayesian/model-averaged estimand. It is not the same as robust identification. Default behavior should report graph-indexed results and the union region, not an arbitrary weighted average.

### 6.4 Evidence can eliminate graphs only under an explicit procedure

Observational fit, invariance tests, negative controls, expert knowledge and interventions may update or exclude candidate graphs, but:
- failure to reject a graph is not proof it is true;
- low power can make incompatible graphs observationally indistinguishable;
- multiple graphs may be Markov/observationally equivalent;
- hidden confounding and measurement error can invalidate naive graph selection;
- target outcomes used to choose a graph must not then be reused as independent confirmation of the selected graph.

Graph set construction, pruning criteria, tests, power and remaining ambiguity must be recorded.

## 7. Graph uncertainty and partial identification interaction

For each graph, compute its own identification status and region. Then combine:

- If the union of all graph-specific identified sets is a singleton: robust point identification (conditional on the graph set being exhaustive); symbolic formulae may differ while yielding the same identified target value.
- If all yield informative but different intervals: report their union as graph-robust region.
- If some graphs point-identify and others partially identify: union all compatible regions.
- If at least one plausible graph is unrestricted/unidentified: the robust region may be correspondingly broad; report that the data/assumptions do not robustly identify the query.
- If graph set contains contradictory semantic mappings or estimand definitions: return CONFLICTED before numeric aggregation.

Do not average point estimates from graphs and call the result a robust causal effect.

## 8. Required provenance and evidence statuses

Every graph edge, missing edge/invariance claim, source binding and semantic mapping must carry an evidence status:

- USER_SPECIFIED;
- DOMAIN_EXPERT_ASSERTED;
- DESIGN_DOCUMENTED;
- DATA_SUPPORTED_CANDIDATE;
- INTERVENTION_SUPPORTED;
- UNRESOLVED.

DATA_SUPPORTED_CANDIDATE does not mean causally proven. Absence of an edge is an assumption and must be represented explicitly. Every claim must include author/source, timestamp, scope, graph version, evidence, counterevidence and invalidation trigger.

The LLM may propose graph edits or mappings, but cannot certify its own proposal. Deterministic validation and human/domain review must remain separate.

## 9. Compiler output contract

A complete TransportabilityResult must contain:

1. Root estimand contract and target population.
2. Graph set, graph provenance and uncertainty/pruning procedure.
3. Per-graph identification status and proof trace.
4. Formula AST for each identified graph.
5. Per-term data binding and immutable dataset version.
6. Variable and intervention semantic compatibility report.
7. Support/positivity diagnostics by formula factor.
8. Numeric estimates only for expressions that pass all gates.
9. Sampling/model/measurement uncertainty, with dependence assumptions.
10. Sensitivity parameters and partial-identification regions.
11. Graph-robust identification region.
12. Abstention reason, target restriction or evidence needed next.
13. ACL, purpose limitation and audit log.

## 10. Unified future benchmark additions

The later unified SCM benchmark should include:
- correct source-to-factor binding versus deliberately swapped source binding;
- observational term substituted for an interventional term;
- same variable name but different construct/scale;
- same treatment name but different intervention version;
- incompatible mediator support across sources;
- shared calibration nuisance incorrectly treated as independent;
- overlapping source samples with omitted covariance;
- graph set where all graphs share one formula;
- graph set where formulas differ but all identify;
- graph set containing an unidentified graph;
- observationally equivalent graphs with different target effects;
- graph-pruning procedure that leaks target outcomes;
- correct graph-specific partial bounds and their union;
- false precision caused by intersecting rather than unioning graph-specific regions.

These are future design requirements, not tests run in this research phase.

## 11. Literature basis

- Bareinboim, E. & Pearl, J. (2013). Meta-Transportability of Causal Effects: A Formal Approach. PMLR 31, 135–143. https://proceedings.mlr.press/v31/bareinboim13a.html
- Bareinboim, E. & Pearl, J. (2013). A General Algorithm for Deciding Transportability of Experimental Results. Journal of Causal Inference 1(1), 107–134. https://doi.org/10.1515/jci-2012-0004
- Bareinboim, E. & Pearl, J. (2014). Transportability from Multiple Environments with Limited Experiments: Completeness Results. NeurIPS 27. https://proceedings.neurips.cc/paper_files/paper/2014/hash/29d8ab58bcd65e45a831feeaed051d23-Abstract.html

The meta-transportability algorithm is complete for its formal class of selection-diagram inputs, but its guarantees assume the analyst supplies adequate causal/selection structure. It does not remove uncertainty about whether the supplied graph set is correct or exhaustive.
