# Unified Cognitive Fabric: Cross-Domain Research Design

**Status:** research design / implementation specification  
**Scope:** ADGI general-purpose intelligence research  
**Baseline:** repository `main` at the time this branch was created  
**Important:** this document records an architectural synthesis and an executable research plan. It does not claim that a general-purpose neural model has been trained, or that the proposed integrated runtime has already passed end-to-end tests.

## 1. Product objective: broad competence, not a narrow business assistant

ADGI's training and evaluation scope must not be bounded by one business domain. The target is a general-purpose model able to understand and communicate about ordinary life, work, education, science, technology, culture, society, and unfamiliar topics.

The domain inventory is deliberately open-ended. Initial coverage should include:

- everyday life: home, shopping, cooking, travel, repair, family and social communication;
- language and culture: multilingual communication, writing, translation, history, philosophy, literature and arts;
- formal knowledge: mathematics, statistics, logic and scientific reasoning;
- natural sciences: physics, chemistry, biology, earth and environmental science;
- people and society: psychology, education, health information, law, economics and public services;
- work and production: business, management, agriculture, engineering, manufacturing and logistics;
- computing: programming, databases, cybersecurity, AI and digital systems;
- open-world topics not anticipated by the initial taxonomy.

This list is a coverage aid, not a closed ontology. The model must be able to ask clarifying questions, identify missing knowledge, and reason cautiously when a topic falls outside known coverage.

## 2. Do not copy the industry's historical development sequence

Pretraining, instruction tuning, preference optimization, retrieval, tool use and memory emerged under different historical constraints. Their historical order is not a mandatory ADGI implementation sequence.

ADGI should work backwards from the target behavior, identify interacting capabilities, and test combinations in parallel. Training stages remain useful as optimization techniques, but they must not be mistaken for an immutable cognitive hierarchy.

The architecture is therefore a **cooperative fabric**, not a rigid pipeline:

- a shared, versioned semantic state represents the current interpretation of the task and its evidence;
- multiple reasoning strategies may run concurrently and produce competing hypotheses;
- evidence and constraints determine which conclusions survive;
- new information invalidates only dependent conclusions, not unrelated knowledge;
- the controller chooses which capabilities to invoke based on the problem, uncertainty, cost and risk;
- response generation communicates the conclusion, uncertainty and next useful action.

## 3. Shared state contract

The shared state is an auditable runtime representation. It is not equivalent to a shared Transformer hidden state, and it does not automatically reduce the number of tokens supplied to separate model calls.

A proposed state snapshot contains:

| Field | Meaning |
|---|---|
| `run_id`, `revision` | identity and monotonic state revision |
| `user_goal` | current user intent, with provenance |
| `entities` | entities and typed mentions |
| `relations` | asserted relations with source evidence |
| `constraints` | explicit requirements, ranges and exclusions |
| `hypotheses` | competing explanations, never silently promoted to facts |
| `evidence` | source, timestamp, content digest and independence group |
| `dependencies` | claims and hypotheses affected by each premise |
| `unknowns` | unresolved slots and questions |
| `decision` | selected answer/action proposal and its review status |

Every factual claim must retain provenance. Model confidence is not evidence. A hypothesis can be useful without being treated as true.

## 4. Parallel reasoning and evidence competition

Reasoning strategies should be selected by task needs, not run as a fixed list on every prompt. Candidate strategies include:

- semantic and discourse interpretation;
- retrieval and knowledge association;
- deductive and constraint-based reasoning;
- inductive pattern discovery;
- causal explanation and intervention analysis;
- counterfactual reasoning;
- quantitative calculation and optimization;
- analogy and cross-domain transfer;
- creative generation and alternative construction;
- verification, safety and uncertainty assessment.

Each strategy returns a typed proposal: conclusion, assumptions, evidence references, counterevidence, dependencies, uncertainty and resource cost. The coordinator compares proposals using evidence quality, logical consistency, constraint satisfaction and independent verification. It must preserve unresolved conflicts rather than average incompatible claims into a false certainty.

## 5. Causal and counterfactual boundary

A causal explanation must distinguish observation from intervention. Correlation, temporal order and a plausible story are not sufficient to establish causation.

A counterfactual result must state the structural assumptions or equations used. If the causal model is not identified, the system should return a conditional scenario or explain what evidence is missing, not present a simulated result as a real-world prediction.

## 6. Dynamic capability selection

The controller should choose a minimal sufficient set of capabilities and permit replanning when new evidence arrives.

Selection inputs:
- task type and expected output;
- semantic ambiguity and missing slots;
- evidence availability and source quality;
- required precision and consequence of error;
- available tools, latency and compute budget.

Selection outputs:
- chosen strategies and their execution dependencies;
- parallelizable work;
- verification requirements;
- stopping criteria;
- explicit abstention or clarification conditions.

A controller decision is a proposal, not authority to mutate external world state. Execution remains behind existing authorization and safety boundaries.

## 7. Repository integration map

The current repository already contains related research components. The next implementation should integrate and audit these rather than create duplicate subsystems.

| Existing component | Relevant role | Integration question |
|---|---|---|
| `adgi/language_core.py` | compositional language learning | how does its output populate shared semantic state? |
| `adgi/cognition.py` | persistent evidence-backed claims | can it serve as durable provenance storage without conflating candidate and validated claims? |
| `adgi/causal_grounding.py` | intervention-based causal grounding | how are assumptions and identification limits exposed to the coordinator? |
| `adgi/adaptive_representation.py` | bounded representation grammar search | how can discovered representations become testable hypotheses, not facts? |
| `adgi/memory.py` | append-only run history | what belongs in run history versus reusable semantic memory? |
| existing runtime / capability registry | dispatch and authorization | where should dynamic strategy selection enter without bypassing existing gates? |

No component should be described as integrated merely because it can be imported or tested independently. Integration requires a real runtime call path and an end-to-end test through that path.

## 8. General-purpose training data: coverage and quality

The corpus plan must cover many domains and many forms of cognition, not merely collect domain-specific question-answer pairs.

Sample families:
1. factual knowledge and concept definitions;
2. explanations of mechanisms and principles;
3. multi-turn dialogue with reference resolution;
4. instructions, planning and task decomposition;
5. quantitative and symbolic problem solving;
6. causal reasoning with confounders and interventions;
7. counterfactuals with explicit assumptions;
8. comparison, classification and analogy;
9. writing, translation, summarization and creative tasks;
10. error detection, correction and calibrated abstention;
11. cross-domain transfer and unfamiliar-topic handling;
12. multimodal grounding when licensed data and evaluation are available.

Each sample should carry source/license metadata, language, domain tags, task tags, quality review status, provenance, deduplication fingerprint and split assignment. Training, validation and blind-test partitions must be separated before tuning. Synthetic data must be marked as synthetic and must not be allowed to validate itself.

The taxonomy must remain extensible. Coverage metrics should report both breadth (domains and task families) and depth (difficulty, compositionality, ambiguity, long-context requirements and adversarial robustness).

## 9. Combined experiment programme

Run these tracks in parallel, then compare both individual and combined performance:

**A. Shared-state ablation**
- baseline: current component behavior without a shared state;
- treatment: common versioned state with provenance and dependency tracking;
- measure: cross-module information loss, contradiction handling, stale-claim invalidation and task success.

**B. Parallel-hypothesis competition**
- compare single-path reasoning, independent parallel paths, and parallel paths with evidence-based adjudication;
- measure: accuracy, calibration, diversity of useful hypotheses, false consensus and compute cost.

**C. Causal / counterfactual reasoning**
- test observational, randomized-intervention and non-identifiable scenarios separately;
- measure: correct causal boundary, assumption disclosure, intervention effect recovery and abstention.

**D. Dynamic capability routing**
- compare fixed all-module execution, fixed pipeline and adaptive selection;
- measure: task success, unnecessary invocation rate, latency, cost and missed-critical-capability rate.

**E. Cross-domain transfer**
- train/evaluate across household, educational, scientific, technical, cultural, social and commercial topics;
- hold out combinations of domains and task forms, not just random rows;
- measure: transfer performance and degradation on unfamiliar combinations.

**F. End-to-end dialogue**
- multi-turn tasks with correction, ellipsis, changing constraints, conflicting evidence and delayed information;
- measure: user-intent preservation, reference accuracy, localized updates, provenance and coherent response.

## 10. Acceptance gates

A research component is not accepted solely because its unit tests pass.

1. Unit tests validate local contracts and adversarial edge cases.
2. Integration tests prove the actual runtime call path.
3. End-to-end benchmarks measure complete task behavior.
4. Blind tests use examples not used to author rules or tune prompts.
5. Ablations demonstrate that a proposed component adds value over a baseline.
6. Cross-domain tests show that improvements do not merely overfit one domain.
7. Regression tests protect existing ADGI capabilities and safety boundaries.
8. Results include failures, confidence intervals where appropriate, compute cost and exact artifact/commit identity.

Do not claim a capability is learned by a neural model when only a deterministic rule prototype or software test has been validated.

## 11. Immediate engineering sequence

1. Audit current runtime and registries to identify actual consumers of language, cognition, causal and memory components.
2. Define a typed shared-state contract and provenance/dependency invariants.
3. Implement an adapter layer around existing components; avoid duplicate storage and duplicate reasoning engines.
4. Add parallel proposal collection and evidence-based adjudication behind a feature flag.
5. Add dynamic routing and replanning with explicit resource and safety limits.
6. Build a broad-domain benchmark and freeze a blind split.
7. Run ablations and cross-domain experiments before promoting any design to the default runtime.

## 12. Current evidence and limitations

This branch records the architecture and experiment plan derived from the recent research discussion. The earlier isolated local prototype directory is not available in the current execution environment, so its claimed source files and test results have not been copied or represented as repository artifacts. The existing repository components listed above were inspected on the base branch, but this document itself has not yet been validated by the project's CI.

The next code change must be implemented against the actual repository interfaces and tested through the real runtime. This branch intentionally avoids claiming that a new integrated cognitive fabric or a trained general-purpose model already exists.
