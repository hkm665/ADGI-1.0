# PCSE: 动态机制切换检测 v1

## 目标
比较静态贝叶斯、固定遗忘和 Bayesian Online Change-Point Detection（BOCPD），检验预测状态层能否发现环境机制切换。

## 实验协议
- 两个已知机制：同一个 probe 行动在 A 下产生 0，在 B 下产生 1。
- 噪声：0.05、0.15、0.25；每条件 40 seeds；每条序列 240 步。
- 轨迹：单次切换 t=80；交替切换 t=60/120/180；频繁切换 t=40/80/120/160/200。
- 配对设计：同一 seed/条件下三算法接收完全相同的观测流。
- 只向算法提供当前观测；真实机制标签只用于离线评分，无未来信息泄漏。
- 固定遗忘折扣 0.90，BOCPD hazard 0.04，不按测试轨迹调参。

## 指标
Accuracy、平均预测 log-loss、切换后新机制后验首次达到 0.8 的检测延迟，以及稳定区间（距切换点至少 3 步）真实机制后验低于 0.2 的误报率。

## 代表结果：交替切换轨迹
| 噪声 | 算法 | Accuracy | 检测延迟 | 误报率 | Log-loss |
|---:|---|---:|---:|---:|---:|
| .05 | Static Bayes | .514 | 38.88 | .476 | 12.292 |
| .05 | Fixed forgetting | .925 | 6.46 | .035 | .808 |
| .05 | BOCPD | .984 | 1.05 | .002 | .048 |
| .15 | Static Bayes | .522 | 38.52 | .472 | 11.111 |
| .15 | Fixed forgetting | .918 | 7.14 | .032 | .440 |
| .15 | BOCPD | .956 | 2.77 | .008 | .125 |
| .25 | Static Bayes | .534 | 37.93 | .443 | 8.044 |
| .25 | Fixed forgetting | .898 | 8.65 | .030 | .297 |
| .25 | BOCPD | .918 | 6.29 | .014 | .220 |

完整 3×3 噪声与切换频率结果见同目录 pcse_regime_shift_results.json。

## 结论
在当前合成任务和固定参数下，BOCPD优于静态贝叶斯与固定遗忘；噪声升高时优势收窄。静态模型因不遗忘而在反复切换时严重滞后；固定遗忘可恢复但响应较慢。结果支持把机制切换检测作为 PCSE 独立能力模块继续研究，不支持宣称已具备开放世界因果发现能力。

## 限制与下一步
只有两个已知机制、单一信息性探测行动、对称噪声；没有多状态部分可观测、行动选择、机制未知或真实环境干预。下一步应增加多个动作/状态、无信息动作、执行未确认、渐变切换和未知机制，并把预测快照与反馈关联，之后再评估是否接入 ADGI ACS。


## Forecast snapshot contract (v0.2)
The companion `pcse_forecast_ledger.py` prototype pins each forecast to an immutable state/context snapshot and a monotonically increasing state version. Feedback is scored against that original forecast before any posterior update. Forecast IDs are single-use; an out-of-order forecast from an older state version is rejected explicitly rather than silently updating the wrong state. Unconfirmed action execution does not update the dynamics posterior. An observation unsupported by all candidate mechanisms is marked unexplained and does not fabricate a new mechanism.

Focused contracts: `python -m unittest -v test_pcse_forecast_ledger test_pcse_regime_shift` (10 tests).


## Action-aware multi-state extension (v0.3)
`pcse_action_diagnostics.py` adds finite multi-state transitions and chooses a probe by expected information gain over the current candidate-mechanism posterior. It distinguishes informative probes from actions whose outcomes are identical under all candidates. Feedback has explicit branches for unconfirmed execution and observations unsupported by every candidate.

Focused validation: `python -m unittest -v test_pcse_action_diagnostics` — 6 tests passed. The test suite exposed and fixed an edge case where a zero-posterior candidate with an undefined transition was still evaluated during prediction; zero-mass candidates are now skipped by predictive distribution construction.

Still not implemented: probabilistic latent-state estimation, execution-fault inference, unknown-mechanism expansion, stochastic transition learning, and real-world environment validation.


## Joint hidden-state and mechanism belief (v0.4)
`pcse_joint_belief.py` maintains a normalized joint posterior over candidate mechanism and latent state. Observation symbols are modeled separately from latent states, avoiding the earlier prototype's conflation of an observation label with the next state. It computes action-conditioned expected information gain, supports cost-penalized action choice, and updates the joint belief only when execution is confirmed. Unconfirmed execution and observations unsupported by all candidates leave the belief unchanged.

Cloud validation is defined in `.github/workflows/pcse-research.yml`: Python 3.12 compilation, focused tests across the PCSE modules, and a machine-readable benchmark artifact. The first cloud run exposed an incorrect test expectation: the default joint prior is uniform over both mechanisms and both latent states, so the initial state marginal is 0.5/0.5, not 1.0/0.0. The assertion was corrected. A later cloud benchmark run exposed an incomplete transition fixture for candidate B at latent state s1; that fixture was completed. The subsequent cloud run passed: 22 focused tests, benchmark assertions, and artifact upload all succeeded.

Boundaries: the current joint filter uses finite, known, discrete transition/emission tables; the benchmark does not yet infer execution faults or generate unknown mechanisms, and is not a natural-language capability evaluation.


Latest cloud validation (run 50456987806, source `ff278c63fee46f1130efcb1b95465e3a89118b4b`): **success**. Benchmark EIG: probe=0.693147, idle=0.346574; selected action=probe. After confirmed observation `red`, mechanism posterior A=1.0/B=0.0 and state posterior s1=1.0. Artifact ID 17297187266 (uploaded by the successful rerun of run 50456871640).

## Execution attribution and unknown-response proposal (v0.5)
`pcse_execution_attribution.py` adds a one-step latent execution channel alongside the candidate world mechanism and latent state. The posterior is over (mechanism, state, execution mode); an intended action can be executed normally or mapped to a failed/no-op action. Execution telemetry has an explicit likelihood under each mode. The filter reports execution-fault-likely, execution-consistent, ambiguous, or unexplained/sensor-conflict outcomes. It does not force a diagnosis when the evidence is ambiguous or has zero support.

`UnknownResponseProposer` collects only unique, confirmed, actually executed trials. It requires repeated observations across multiple state-action contexts and validates each context against held-out records. A successful result is a proposal only; it is never automatically inserted into the active mechanism posterior.

Cloud validation now includes the new test module and deterministic attribution benchmark. The benchmark covers a failed-no-op event (telemetry + unchanged-state observation), a normal execution under mechanism A, and a repeated unknown response signature with held-out validation. It remains a finite synthetic diagnostic: telemetry likelihoods are supplied, not learned; hidden state and mechanism are finite; and no open-world causal discovery is claimed.


Cloud diagnostic correction: the first execution-attribution run correctly exposed a flaw in the initial diagnosis threshold. A high execution-mode posterior can simply inherit a strong prior even when the current event provides no identifying evidence. The filter now requires both posterior confidence and a Bayes factor of at least 4 relative to the pre-event execution-mode prior before labeling a cause. The ambiguous-case test now makes both telemetry and observation non-identifying; it must remain ambiguous. This is a substantive calibration guard, not a test-only relaxation.


## Evidence-calibrated attribution refinement (v0.5.1)
A posterior mode probability alone is insufficient for causal attribution when the prior is already concentrated. The filter now requires event-level Bayes-factor evidence (>=4) relative to the pre-event execution-mode prior. When no world mechanism explains the observation, execution telemetry is evaluated separately: strong normal-execution evidence yields `normal_execution_but_observation_unexplained`, but the world/mechanism belief remains unchanged. Weak telemetry plus an unsupported observation remains ambiguous. The benchmark now includes this third case. Execution-mode priors are applied to the initial joint belief rather than being metadata only.

Latest cloud validation on current PR HEAD (run 50457502654, source `32900fcb058ddb6895eae6fcb2c500921d7c589c`): **success**. Python 3.12 compile passed; **33/33 focused tests passed**; both joint-state and execution-attribution benchmarks passed; artifact **17297635512** uploaded. The three attribution outcomes were separately observed: `execution_fault_likely`, `execution_consistent`, and `normal_execution_but_observation_unexplained`.


## Event-time replay and multi-step attribution (v0.6)
`pcse_temporal_attribution.py` extends the one-step diagnostic into a finite discrete sequence model. Its joint belief tracks candidate mechanism, latent state, execution mode, and sensor mode. Mechanism, execution-mode, and sensor-mode persistence/switching are explicit transition matrices; execution telemetry and sensor confusion channels are separate likelihoods.

Feedback is stored by unique event ID with event time. If an older event arrives late, the filter deterministically replays all accepted events from the initial prior in event-time order (event ID breaks ties). This avoids applying stale feedback directly to the latest state. Duplicate IDs are rejected. An event that has zero support under every candidate is retained in the event ledger but skipped for belief update, preserving the last supported posterior.

The cloud benchmark compares chronological arrival with out-of-order arrival, and separately checks failed action versus stuck sensor attribution and multi-step latent-state progression. This is a conservative replay baseline; it is O(n) per insertion and does not yet implement checkpointing, learned transition matrices, continuous state, or production event-store integration.


## Confidence-gated online transition learning (v0.7)
\`pcse_online_transition_learning.py\` adds a Bayesian Dirichlet transition learner. It maintains a separate transition posterior for each (context, action) pair. Confirmed execution and a state-estimate confidence threshold are mandatory before evidence can update the model. Unconfirmed/failed execution and low-confidence state estimates are retained but quarantined. Soft previous/next-state posteriors contribute fractional expected counts instead of hardening the most likely state into a fact. Duplicate event IDs are rejected; replay from the immutable event ledger makes the learned counts independent of feedback arrival order.

The held-out benchmark learns two different transition distributions in two supplied contexts and compares predictive log-loss with a uniform prior baseline. It includes quarantined unconfirmed and low-confidence events. This is a finite-support Dirichlet learner, not yet a joint POMDP/EM solution: state posteriors, execution confirmation, and context identity are supplied externally; context drift detection and online context creation remain future work.


Latest v0.7 cloud validation: run **50458176350**, exact source **8a1ae394deae3e3883f62acd3a6aeae4fc5c4f38**. Python 3.12 compile passed; **48/48 focused tests passed**; joint-belief, execution-attribution, temporal-attribution, and online-transition-learning benchmarks all passed; artifact **17296804412** uploaded. On the synthetic held-out transition samples, regime-a log-loss improved from uniform baseline 1.0986 to 0.5625 (accuracy 0.80), and regime-b from 1.0986 to 0.1274 (accuracy 1.00). The benchmark contains only 10 held-out outcomes per context and must not be interpreted as generalization evidence beyond this finite synthetic setup.


## Prequential online sensor-to-attribution coupling (v0.8)

`pcse_online_sensor_attribution.py` couples the time-varying trusted-anchor sensor learner to `TemporalAttributionFilter`. Each event is first replayed through attribution using a sensor-channel snapshot estimated from **strictly earlier event-time anchors**. Only after that event's inference is complete is its own trusted anchor admitted to the sensor learner. This prequential ordering prevents an event from calibrating the observation channel that is then used to score that same event.

A late anchor causes both components to be rebuilt deterministically in event-time order. Each attribution ledger event stores its own sensor-channel snapshot; historical events are not retroactively scored using the latest global sensor matrix. Untrusted sources and low-confidence or absent anchors remain quarantined. Model predictions are never promoted to sensor ground truth.

The online adapter currently requires an explicitly configured sensor mode and externally trusted anchors. It does not solve unsupervised sensor-mode identifiability, anchor authenticity, continuous observations, checkpointed replay, or real-world fault attribution. The adapter tests must run in addition to the time-varying sensor learner tests; passing the latter alone does not validate online coupling.


## Unanchored sensor/environment identifiability boundary (v0.9)

`pcse_sensor_identifiability.py` constructs two distinct generative explanations with exactly the same observation law: (A) the latent environment bit changes with hazard q and all sensors observe it with independent noise; (B) the environment stays fixed while a shared common-mode sensor inversion changes with the same hazard q. For every sensor count and every observation trajectory, the likelihoods are equal under this construction.

This is a formal boundary, not a detector failure: more redundant sensors do not identify a shared common-mode fault when all channels move together. Without trusted anchors or an asymmetric independent constraint, PCSE must preserve both explanations instead of asserting an environment change or sensor fault. Potential symmetry-breaking evidence includes independently grounded action/dynamics constraints, trusted external anchors, or defensible non-common-mode fault assumptions. Such evidence must be separately validated and must not be generated by the same model being diagnosed.

The exhaustive synthetic benchmark enumerates all binary observation trajectories for 1, 2, 3, and 5 sensors over 2 and 3 steps. It proves equality only for the specified model pair; it does not claim that all real-world sensor/environment problems are unidentifiable.


## Action-conditioned symmetry breaking without sensor anchors (v1.0)

`pcse_action_identifiability.py` tests whether an independently validated action can break the equivalence between a latent environment change and a shared common-mode sensor inversion. The finite construction compares (A) an environment latent bit with healthy sensors against (B) a fixed zero-valued environment with a shared sensor inversion. A `confirmed_reset_zero` action forces the environment latent state to zero in A, but is assumed not to affect the sensor fault process in B.

The negative controls are essential:
- Passive-only actions preserve the observation-only equivalence exactly.
- An unconfirmed reset is not treated as an intervention and therefore cannot break the symmetry.
- A confirmed reset can make likelihoods differ, but a finite observation trace may still be ambiguous; the mere presence of an action is not proof of identification.

This result depends on an independently validated reset transition, independent execution confirmation, and the assumption that the action does not itself control or reset the common-mode fault. If execution is unconfirmed, dynamics are misspecified, or the fault is action-coupled, the diagnosis must retain ambiguity. This is a finite binary synthetic identifiability study, not an integrated planner or real-world causal guarantee.


## Action-conditioned identifiability boundary (v1.0)

Observation-only data can leave a latent environment switch observationally
equivalent to a shared common-mode sensor inversion. A confirmed reset action
can break that symmetry only when its reset-to-state dynamics are independently
validated and execution is externally confirmed. A commanded or unconfirmed
reset is not intervention evidence. Even with a valid action constraint, some
finite observation trajectories can remain ambiguous; the system must preserve
the competing explanations when their likelihoods remain equal.

The synthetic action-identifiability benchmark exhaustively compares passive,
confirmed-reset, and unconfirmed-reset action sequences. It does not claim that
actions always identify the cause, and it does not permit the diagnosed model
to certify its own action execution or reset semantics.


## Uncertainty-aware action constraints and fault coupling (v1.1)

`pcse_action_model_uncertainty.py` removes the unrealistic binary assumption that a reset action is either certainly executed under certainly valid dynamics or completely useless. Its effective environment intervention probability is the product of independently grounded execution-success and dynamics-validity probabilities. If either evidence source is untrusted, that factor is quarantined and the action is treated as non-interventional.

The competing common-mode fault model has its own action-coupling probability. If the action also resets/changes the sensor fault with the same probability as it resets the environment, the observational symmetry returns. This is a key negative control: a likelihood gap is only useful if the action's causal effect on the environment is independently supported and its effect on the sensor-fault process is separately constrained.

The benchmark sweeps execution success, dynamics validity, and fault/action coupling. It is a finite binary synthetic likelihood study; the probabilities are supplied assumptions, not learned or calibrated probabilities. It does not yet infer those probabilities from telemetry or perform joint Bayesian parameter learning.


## Independent action-evidence calibration (v1.2 research prototype)

`pcse_independent_evidence_calibration.py` estimates execution-success and dynamics-validity probabilities from separate Beta-Bernoulli evidence streams. Only final, independently verified records from allowlisted sources, in the active regime and with a distinct failure domain, update calibration posteriors. Validation-partition records are scored but never update the posterior. Small samples remain ineligible for action constraints even when the posterior mean is extreme.

The effective action-intervention estimate is exposed only when **both** independent calibrators meet their minimum sample count. Its point estimate is the product of the two posterior means; the reported interval is the product of the marginal 95% Wilson bounds. This interval does not model dependence between execution and dynamics validity. If the two evidence streams share an unmodeled failure source, the independence assumption is invalid and the product must not be interpreted causally.

A regime change starts a fresh calibration epoch. Old records remain in the audit ledger but are not pooled into the new regime. Untrusted sources, non-final labels, unverified telemetry, shared/unknown failure domains, and stale-regime records are quarantined.

The benchmark uses separate synthetic calibration and held-out validation groups and includes untrusted-source, shared-failure-domain, unverified-telemetry, validation non-update, and regime-drift controls. It is not evidence of real-world telemetry authenticity, probability calibration under deployment shift, or causal validity. Cloud validation is defined in `.github/workflows/pcse-independent-telemetry-calibration.yml`.


Leakage-group enforcement is symmetric and arrival-order invariant: if calibration and validation records for the same target/regime share a group ID, both sides are retroactively quarantined. A validation record can therefore never become training evidence merely because it arrived first.


## Joint action reliability under correlated failures (v1.3 research prototype)

`pcse_joint_action_reliability.py` estimates the paired probability
`P(execution_success AND dynamics_valid)` directly with a four-cell
Dirichlet-multinomial model: (1,1), (1,0), (0,1), and (0,0). It does not
factor this probability into two marginal estimates. It reports the marginal
product only as a diagnostic comparator, alongside the posterior dependence
delta/correlation and Fréchet bounds.

Paired outcomes may be statistically dependent, which is the phenomenon under
study. Their *measurement provenance* must still be independently verified:
the two labels require distinct allowlisted sources and distinct evidence
failure domains, each separated from the diagnosed failure domain. Shared
measurement sources/domains are quarantined. Calibration/validation group
overlap is quarantined in either arrival order; validation pairs are scored but
never update the posterior. Regime changes reset the active evidence epoch.

The synthetic benchmark contrasts near-independent, positively correlated
common-cause, and negatively correlated/trade-off outcomes. It also checks
shared-source/domain quarantine, held-out non-update, and regime reset.
This is a finite paired categorical prototype, not proof that real telemetry
can establish provenance or that all common causes have been discovered.
The action-constraint probability remains unavailable until the minimum number
of independently verified paired records is reached.


## Posterior uncertainty propagation into action likelihoods (v1.4 prototype)

`pcse_joint_action_likelihood.py` consumes the paired joint calibrator's Beta
marginal parameters for the (execution succeeds AND dynamics valid) event.
For a trajectory with multiple reset actions, it enumerates the latent
success/failure pattern and weights each pattern by its exact Beta-Bernoulli
posterior predictive probability. This integrates one shared unknown
reliability parameter across the whole trajectory; it does not independently
plug the posterior mean into every reset or treat the same uncertain
reliability as freshly sampled at each step.

If paired evidence is below threshold, reset actions are treated as passive
under both hypotheses and the likelihood comparison remains ambiguous. The
alternative common-mode sensor-fault action coupling remains an explicit
external assumption and is not learned by this adapter. Enumeration is capped
at 16 reset actions per trajectory. The benchmark compares integrated
posterior-predictive likelihood with the posterior-mean plug-in and checks
that insufficient evidence disables action constraints.
