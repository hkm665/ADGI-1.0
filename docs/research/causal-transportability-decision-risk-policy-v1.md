# Causal Transportability Decision-Risk Policy v1

Status: research specification only. This document proposes decision semantics and evidence gates; it does not claim implementation, validation, regulatory approval, or suitability for any particular high-stakes domain.

## 1. Purpose and central separation

A transportability compiler answers an epistemic question: what target causal quantity is identified, estimated, and supported under a declared graph, data, assumptions, and scope?

A decision system answers a different question: which action should be selected, given consequences, preferences, constraints, and uncertainty?

A transport claim can be scientifically well-supported yet have little decision value. Conversely, an uncertain causal claim may still support a low-regret reversible action, provided the uncertainty and action are explicitly represented. Therefore:

- scientific transport status must not be inferred from decision utility;
- decision utility must not be inferred from a scientific status label or confidence score;
- the compiler must preserve an identified set or uncertainty set into the decision layer;
- decision thresholds and loss weights must come from an authorized decision owner or governance process, not be learned opportunistically from the same outcome data used to validate transport.

The policy has two independent gates:

1. **Evidence gate:** Is the causal quantity identified/partially identified, estimated, sufficiently precise, and transport-assessed for the exact target scope?
2. **Decision gate:** Does an action have acceptable expected/worst-case loss under the declared utility model and uncertainty set, for the intended use class?

Passing one gate does not imply passing the other.

## 2. Formal decision object

Let:
- (e) be the target environment and population;
- (psi_e) be the exact target estimand (including population, treatment contrast, outcome, effect scale, time zero, follow-up, and any restricted-support population);
- (	heta) be the causal quantity relevant to the decision;
- (Theta_I(D,G,A)) be the identified set under data (D), graph set (G), and declared assumptions (A);
- (mathcal{P}) be the set of plausible sampling/data-generating distributions consistent with the evidence and sensitivity analysis;
- (mathcal{A}) be the feasible actions, including abstain/defer/collect-more-data;
- (L(a,	heta,e)) be the loss of action (a) when the relevant target state is (	heta).

The decision layer must receive the full identified set and uncertainty representation, not only a point estimate. If the causal target is partially identified, then (Theta_I) remains a set. Sampling uncertainty around estimated bounds is a separate layer and must not be collapsed into the identification region.

For a fixed state (	heta), define risk:
[
R(a,	heta)=mathbb{E}[L(a,	heta,e)].
]

If a defensible probability distribution over (	heta) is available, a Bayes action minimizes posterior expected loss:
[
a_B=argmin_{ainmathcal{A}}mathbb{E}_{	hetamid D}[R(a,	heta)].
]

If only an ambiguity set is defensible, a robust action may minimize worst-case risk:
[
a_{MM}=argmin_{ainmathcal{A}}sup_{Pinmathcal{P}}mathbb{E}_{	hetasim P}[R(a,	heta)].
]

A minimax-regret action instead minimizes worst-case regret relative to the best feasible action in each state:
[
a_{MR}=argmin_{ainmathcal{A}}sup_{	hetainTheta_I}
left(R(a,	heta)-min_{a'inmathcal{A}}R(a',	heta)ight).
]

These criteria are not interchangeable. The chosen criterion, ambiguity set, loss function, and rationale must be explicit. Pure worst-case minimax can be excessively conservative; a nominal expected-loss rule can be fragile to misspecification. ADGI must not select one criterion silently or disguise a policy preference as a statistical fact.

## 3. Two different error problems

### 3.1 Transport-claim classification errors

Let (T) mean that the declared transport claim is valid for its exact target scope under the stated assumptions. The compiler can make:
- false acceptance: report transportable when (T) is false;
- false rejection: report non-transportable when (T) is true;
- correct acceptance/rejection.

However, `UNIDENTIFIED` and `INSUFFICIENT_EVIDENCE` are not synonyms for `NON_TRANSPORTABLE`. Lack of evidence is not evidence of failure. A classifier that converts every unknown into false is not conservative science; it is a semantic error.

The cost of false acceptance includes downstream harm from treating an unsupported causal effect as valid, scope contamination, repeated reuse of a false claim, and loss of auditability. The cost of false rejection includes missed beneficial actions, delayed learning, duplicated studies, and unnecessary data collection. Their relative magnitudes depend on the domain and action, and must be specified rather than hard-coded globally.

### 3.2 Action errors

Even if the transport claim is valid, an action can still be wrong because the action threshold, feasibility, cost, side effects, or stakeholder utility is wrong. Conversely, an action may be defensible under robust bounds despite no point-identified effect.

Therefore, evaluate action loss directly. Do not use transport classification error as a proxy for all downstream decision error.

## 4. A loss model for transport acceptance

For governance review, use an explicit error-cost matrix as a diagnostic, not as the only decision objective:

| Reality / compiler output | ACCEPT_TRANSPORT | REJECT_TRANSPORT | DEFER / INSUFFICIENT |
|---|---:|---:|---:|
| Claim valid in scope | low/zero classification loss | false-rejection loss | delay / information cost |
| Claim invalid in scope | false-acceptance loss | low/zero classification loss | delay / information cost |
| Truth not currently identifiable | unsupported overclaim if accepted | incorrect negative if called non-transportable | appropriate uncertainty-preserving outcome |

The false-acceptance loss may be asymmetric and much larger where actions are irreversible, affect many people, create safety/security exposure, or cannot be monitored. False-rejection loss may dominate where delay itself causes severe harm or where a low-risk reversible action is available.

Do not assign universal numerical ratios. Record:
- loss owner and affected stakeholders;
- unit of consequence (health, money, time, rights, service quality, etc.);
- time horizon and discounting convention;
- severity, reversibility, scale, and distribution of harm;
- uncertainty in the loss estimates;
- conflict-of-interest declarations;
- approval and review date.

A numerical weight is a normative choice. It is not a property inferred from the transport dataset.

## 5. Risk-sensitive use classes and evidence gates

Use classes describe what the system is allowed to do with a claim. They are not scientific validity states and must remain orthogonal to the identification/estimation/transport/operational axes.

### U0 — Historical audit / research artifact

Purpose: preserve, inspect, reproduce, challenge, or compare evidence.

Minimum conditions:
- exact claim/revision/scope and immutable provenance;
- visible identification set and assumptions;
- unknown, conflicted, revoked, or stale statuses remain explicit;
- no presentation as an established target causal fact.

UNIDENTIFIED and CONFLICTED material may be retained and studied here, with labels.

### U1 — Explanatory context

Purpose: explain what a study or candidate transport formula says.

Minimum conditions:
- exact target scope is shown;
- source and target environments are distinguished;
- evidence class and SCC status are shown;
- point estimate, identified set, sampling uncertainty, and sensitivity range are not conflated;
- limitations and non-verified assumptions accompany the explanation.

An explanation may describe a candidate result even if it is not decision-grade, but it must not imply a causal conclusion beyond its identification status.

### U2 — Advisory / option generation

Purpose: generate options, scenario comparisons, or recommendations for a qualified decision-maker.

Minimum conditions:
- U1 conditions;
- feasible actions and loss/utility assumptions are explicit;
- compare at least one baseline/default option;
- report expected and/or worst-case loss across the full supported uncertainty set;
- show how the preferred action changes across plausible loss weights, target populations, and sensitivity parameters;
- include a no-action/defer/data-collection option;
- clearly mark when the advice depends on unverified assumptions.

Where the result is only partially identified, advice must be robust to the full identified set or explicitly conditional on a narrower, separately identified estimand.

### U3 — Human-reviewed consequential action

Purpose: support a consequential action that a designated accountable human must approve.

Minimum conditions:
- U2 conditions;
- point identification or a decision-relevant partial-identification region with bounded worst-case loss;
- current SCC and revocation status;
- target support and measurement/intervention compatibility for the actual decision population;
- independent scientific review and separate governance approval;
- documented alternatives, expected harms, monitoring, stop conditions, and reversal/appeal path;
- named decision owner who sees the uncertainty and has authority to decline.

Human approval cannot repair a missing causal identification condition, a failed integrity check, a scope mismatch, or an unbounded critical harm. A signature is accountability evidence, not a substitute for proof.

### U4 — Automated consequential decision

Purpose: allow a system to execute an action without per-case human approval.

This is the strictest class. It additionally requires:
- a pre-authorized, narrow action envelope and exact population/scope;
- validated operating characteristics in the target environment, including calibration where probabilities drive thresholds;
- bounded worst-case loss under the approved ambiguity set;
- no unresolved critical assumption or unknown mandatory predicate;
- independent validation, monitoring, drift alarms, and a tested fallback/kill switch;
- rate/volume limits and safe handling of out-of-distribution cases;
- explicit expiry and periodic reauthorization;
- auditability of every input, model/validator version, decision, action, and override.

A valid SCC alone is never sufficient for U4. U4 is prohibited when the action depends on an unidentified causal quantity, when the target lies outside support without an accepted partial-identification decision analysis, or when the cost of a false acceptance cannot be bounded to the approved tolerance.

These use classes are proposed internal policy tiers, not claims about legal or regulatory classification.

## 6. A decision gate based on bounds, not a confidence badge

For a binary action with benefit (B(	heta)) and harm (H(	heta)), define incremental utility:
[
Delta U(	heta)=U(a_1,	heta)-U(a_0,	heta).
]

A robustly favorable action requires:
[
inf_{	hetainTheta_I,;Pinmathcal{P}}mathbb{E}_{P}[Delta U(	heta)] > 0
]
under the declared uncertainty model, or a separately approved risk constraint such as:
[
sup_{Pinmathcal{P}}mathbb{E}_{P}[L(a_1,	heta)]leq ho.
]

If the lower bound is positive, the action is favorable across the declared set. If the upper bound is negative, it is unfavorable across the set. If the interval crosses zero, the data do not establish a uniform preference; the system must show the trade-off, seek more information, or select a reversible low-regret option.

These are sufficient decision rules under their assumptions, not universal requirements for all decisions. A risk-neutral decision-maker with justified probabilities may choose by expected utility; a safety-critical policy may impose worst-case constraints. The choice is governance-owned.

## 7. Value of information and when to abstain

The action set must include:
- `ACT`;
- `DO_NOT_ACT`;
- `DEFER`;
- `COLLECT_TARGET_DATA`;
- `RUN_VALIDATION_OR_PILOT`;
- `REQUEST_EXPERT_REVIEW`;
- `ABSTAIN`.

The expected value of sample information (EVSI) is the expected improvement in decision utility after obtaining additional data, before subtracting collection cost. The compiler should distinguish:
- data that can resolve identification (e.g. missing treatment variation or a needed target distribution);
- data that only improve precision;
- data that validate a measurement or intervention mapping;
- data that reduce sensitivity to a declared unmeasured mechanism;
- data that cannot resolve a structural non-identification problem without new design information.

Do not request more samples when the missing ingredient is a graph/assumption or a treatment intervention that observational sample size cannot identify. Conversely, do not reject a potentially useful claim permanently when a specific feasible data acquisition can resolve the key uncertainty.

Abstention is a legitimate action, not a failure state. Its cost must be represented (delay, lost benefit, review burden), but it must remain available when all active actions violate the risk envelope.

## 8. Human approval cannot override hard scientific and security stops

The following are non-waivable by a single human approval:
- invalid signature/content digest or unresolved manifest dependency;
- current authority/revocation status unknown for a use class requiring freshness;
- claim/revision/target scope mismatch;
- target estimand not defined;
- formula proof missing or graph assumptions contradicted by required evidence;
- required treatment or outcome support absent and no valid partial-identification analysis;
- known leakage contaminating the only claimed validation;
- a critical sensitivity parameter outside its approved range;
- a decision's worst-case harm exceeds a binding safety/legal/governance limit.

A qualified review may accept a documented, bounded scientific assumption for a specified U2/U3 use where policy permits. It cannot convert the assumption into a machine-verifiable fact or waive hard stops. Any exception must be narrowly scoped, time-limited, independently approved, and recorded as an exception—not as PASS.

## 9. Sensitivity to preferences and non-asymmetric populations

Losses are often heterogeneous. An average positive net benefit can conceal severe harm to a subgroup or shift costs to people who do not receive the benefit.

The decision manifest must therefore specify:
- whose utility is counted and whose is excluded;
- subgroup-specific benefit/harm where relevant;
- distributional constraints and minimum service/safety floors;
- whether losses are additive, lexicographic, or constrained;
- whether benefits to one group can compensate for harms to another (never assume they can);
- the acceptable range of stakeholder preference weights.

When preferences are disputed or uncertain, report a preference-robust region: the set of actions optimal across an approved range of weights. If no action dominates, report the conflict rather than manufacturing a unique recommendation.

## 10. Decision policy object and audit fields

A `DecisionPolicyV1` should be immutable and versioned, separate from ClaimIdentity and RevisionManifest. It binds:
- policy_id/version/digest and owner;
- use_class (U0–U4);
- target action scope and eligible population;
- action set and feasibility constraints;
- loss/utility function, units, horizon, subgroup rules;
- probability/ambiguity model and identified-set input;
- approved risk criterion (expected loss, worst-case risk, minimax regret, chance constraint, or hybrid);
- acceptable loss/risk limits and preference ranges;
- mandatory evidence/SCC/validator/revocation gates;
- monitoring, expiry, fallback, human approval and appeal rules;
- conflicts of interest, approval record, effective interval, and supersession link.

Every decision record binds:
- exact ClaimIdentity, RevisionManifest and SCC digests;
- exact DecisionPolicyV1 digest;
- actual input population/scope and support assessment;
- identified set and uncertainty summary used;
- candidate actions and computed risk/regret values;
- rejected alternatives and reason codes;
- selected action, use class, human approver or automation identity;
- timestamp semantics, monitoring plan, expiry and override events.

The same causal revision may be used under multiple decision policies, but a decision result must never be cached or reused across a different target population, action scope, loss function, or policy version without re-evaluation.

## 11. Failure and escalation taxonomy

Use typed outcomes rather than a single “low confidence” result:
- `EVIDENCE_BLOCKED`: integrity, provenance, dependency closure, or authority gate failed;
- `IDENTIFICATION_BLOCKED`: target causal quantity is unidentified for the requested estimand;
- `TRANSPORT_BLOCKED`: evidence supports a finding of non-transportability for the requested scope;
- `PRECISION_BLOCKED`: estimable but precision is inadequate for this use class;
- `SENSITIVITY_BLOCKED`: decision changes across plausible assumptions beyond approved tolerance;
- `UTILITY_UNSPECIFIED`: no authorized loss/preference policy exists;
- `RISK_LIMIT_EXCEEDED`: action violates an approved risk bound;
- `SCOPE_MISMATCH`: actual action/population differs from the approved scope;
- `HUMAN_REVIEW_REQUIRED`: use class requires accountable review;
- `DEFER_FOR_INFORMATION`: a specified additional data/design step has positive expected value;
- `ABSTAINED`: no action is justified within the current policy envelope.

Do not map `IDENTIFICATION_BLOCKED` to `TRANSPORT_BLOCKED`, or `UTILITY_UNSPECIFIED` to a default utility chosen by the model.

## 12. Worked symbolic example

Suppose an intervention's target incremental effect is only partially identified:
[
	heta_Tin[0.02,0.11].
]
The action yields benefit (b	heta_T) but incurs fixed burden (c), so:
[
Delta U(	heta_T)=b	heta_T-c.
]

- If (0.02b-c>0), the action is favorable throughout the identified set under this simplified utility.
- If (0.11b-c<0), it is unfavorable throughout.
- If (0.02b-cleq0leq0.11b-c), the preferred action depends on the unidentified value. A point estimate inside the interval does not eliminate this decision ambiguity.

Now add sampling uncertainty around the endpoints: the interval itself may have a confidence region. The decision calculation must propagate that uncertainty rather than treating estimated endpoints as exact. If the effect is subgroup-specific, the target weighting and distributional harms must also be included.

This example demonstrates that point identification is not always necessary for a decision, but decision robustness requires evaluating the entire supported region and explicit utilities.

## 13. Research conclusions

1. Causal transportability and action selection are separate gates; neither a transport status nor an SCC is a decision recommendation.
2. False transport acceptance and false rejection have domain-specific, often asymmetric consequences. There is no universal loss ratio or global threshold.
3. Partially identified effects can support some robust decisions, but only when the full identified set and decision loss are propagated.
4. Unknown evidence is not equivalent to non-transportability; lack of support must not be silently relabelled as scientific failure.
5. U0–U4 use classes require progressively stronger evidence, validation, governance, and monitoring. They are proposed product-policy tiers, not regulatory labels.
6. Human approval is not an override for missing identification, failed integrity, scope mismatch, or binding risk constraints.
7. Abstention, deferment, and targeted information acquisition are first-class actions.
8. Decision policies and records must be separately versioned and bound to the exact causal revision and target scope.
9. This remains a proposed specification; no decision engine, loss elicitation workflow, policy enforcement, or runtime use gate is claimed to exist.

## 14. References and evidence boundary

- Vickers & Elkin (2006), *Decision curve analysis: a novel method for evaluating prediction models*, Medical Decision Making. Establishes net-benefit framing that incorporates the relative consequences of false positives and false negatives. https://pmc.ncbi.nlm.nih.gov/articles/PMC2577036/
- Vickers et al. (2019), *A simple, step-by-step guide to interpreting decision curve analysis*. Emphasizes that clinically reasonable thresholds should be established from relative harms/preferences before interpreting decision curves; model superiority does not itself define a treatment threshold. https://link.springer.com/article/10.1186/s41512-019-0064-7
- Stoye (2012), *New Perspectives on Statistical Decisions under Ambiguity*, Annual Review of Economics. Reviews minimax and ambiguity-aware decision rules, including partially identified parameters. https://www.annualreviews.org/content/journals/10.1146/annurev-economics-080511-110959
- Bitar (2024), *Distributionally Robust Regret Minimization*. Studies minimizing worst-case expected regret over a distributional ambiguity set and notes the conservatism trade-off in robust optimization. https://arxiv.org/abs/2412.15406
- Manski-related recent statistical decision work (2026 manuscript) illustrates hybrid treatment of partial-identification ambiguity and sampling uncertainty; its specific optimality results depend on its formal assumptions and should not be generalized without review. https://www.restud.com/wp-content/uploads/2026/02/MS33570manuscript.pdf

---
Freeze: research specification only. No code, tests, CI, PR, merge, or deployment changes are included.


Unresolved cross-authority or scientific conflicts are governed by the [Cross-Authority Conflict Resolution and Evidence Reconciliation Contract v1](causal-transportability-cross-authority-conflict-resolution-and-evidence-reconciliation-v1.md): U0 may expose conflicts as historical evidence, U1 must disclose them, U2 widens defensible uncertainty or defers, and U3/U4 stop affected consequential scopes unless closure and unaffected-scope independence are positively established.
