## 1.0-alpha.89 — Native Transformer and cognitive-runtime integration candidate (Draft; not released)

- Integrates the canonical 48-layer Native Transformer implementation, tokenizer and native training/checkpoint paths with LCSI typed cognitive-state inputs.
- Integrates bounded long-context window execution, token-based request budgeting, causal-memory runtime paths, and explicit source/evidence lineage. These are software/runtime integration capabilities; they do not by themselves qualify long-range semantic understanding.
- Adds immutable model-version packaging and registry lifecycle components, plus multi-round knowledge extraction/pretraining lineage checks.
- Context targets are expressed in tokens: 128K is the first stable end-to-end acceptance milestone and 256K is the first-generation design target. Neither is claimed as qualified until demonstrated with a real checkpoint, production tokenizer and held-out long-range evaluation.
- The Alpha.89 wheel and sdist were built and clean-installed on the earlier code-bearing candidate snapshot. A newer documentation/evidence snapshot is undergoing its own exact-HEAD CI checks.
- No production-quality trained model checkpoint is included; the model remains NOT_TRAINED for release qualification. PR #133 remains Draft, with no formal GitHub Release or PyPI publication.

## 1.0-alpha.88（第三轮）— 归因三态与全量跨进程复算

- `attrib88`：归因由两态改为三态 `ATTRIBUTED / NOT_ATTRIBUTED / UNRESOLVED`。缺对照、对照 `se > 0.10`、单位不足 → `UNRESOLVED`；安慰剂显著偏零、台账不符、执行失败 → `NOT_ATTRIBUTED`。`UNRESOLVED` 不得升级为已归因，也不得计为反证，且必须计数而非删除。
- `pipeline88`：新增任务 `L_placebo_underpowered`（安慰剂 0.02 ± 0.30），测量标 `UNRESOLVED` 后排除在因果搜索之外，状态 `UNDERDETERMINED`，8 种子一致率 0.875。
- `engine88.closed_loop_digest` + 新门 G14：子进程重算 12 任务 × 8 种子的完整闭环摘要（含 blocked / undecided 路由），与本地一致。alpha.87 的 G6 只重算单任务短摘要，G14 补齐全量。
- 单测 936 → 941（新增 `test_alpha88_closure.py` 三态四条 + G14 一条）。

## 1.0-alpha.88（第二轮）— 把十六项审查写成代码，结论随之下修

- 新增 `adgi/acs/space88.py`：参数计数修正（`lc = 4k−1`，`lc_mediator/lc_proxy = 3k+1`），按族重拟合 `refit_family` 供 held-out 审计使用。修正后两分类中介在八格表上 `df = 7 − 7 = 0`。
- 新增 `adgi/acs/attrib88.py`：安慰剂与负对照改为**强制项**（缺失即阻断）；新增 `UnitRow` 单位台账与四条阻断码（`UNIT_LEDGER_MISMATCH` / `EXECUTOR_REPORT_INCONSISTENT` / `TARGET_MISMATCH` / `ESTIMATE_UNDEFINED`）；`applied_share` 收窄为合规率并由台账复算。
- 新增 `adgi/acs/infer88.py`：`df < 1` 不再给 p 值，标 `untestable_by_table`；每个 survivor 做 held-out 审计（前半重拟合、后半跑七类电池），全被否掉落 `MODEL_INCOMPLETE`（语法不足）而不是 `CONTRADICTED`（证据矛盾）。
- 新增 `adgi/acs/pipeline88.py`：单一闭环管道，11 个任务；未获 `CAUSALLY_ATTRIBUTED` 的测量整条丢弃，状态随之退化。
- 新增三道门：G11（未定义的检验不得被锐化，AST + 行为探针）、G12（无因果许可的测量不得塑造搜索）、G13（每个任务都达到 alpha.87 的 0.875 门槛，且 parity 任务的 `IDENTIFIED` 误判率为 0）。
- **G13 未通过**：A/F 一致率 0.75、两个 parity 任务误判率 0.50。`machine.decide_alpha88` 新增失败态 `IDENTIFICATION_NOT_ROBUST_AFTER_PARAMETER_CORRECTION`，并据此撤回 alpha.87 的识别结论。
- 新增 `tests/test_alpha88_closure.py`（15 项）：缺对照必阻断、自报与台账不一致必阻断、参数计数逐族核对、df=0 无 p 值、闭环丢弃、门对误判的敏感性。
- 未修项如实列出：G6 未扩全量、架构审计非递归、`find_discriminator` 无全局预算、capability 未注册 88、无 CI workflow。

## 1.0-alpha.88（第一轮）— 把审查意见变成会失败的门

- 新增 `adgi/acs/engine88.py`：两个语法外任务 `G_parity_margins` / `H_parity_extreme`（`y = 1[x1 == x2]`，x1、x2 独立但边缘不等），八个种子全部落在 `MODEL_INCOMPLETE`。alpha.87 预注册里"没有任务能触发 `MODEL_INCOMPLETE`"的说法被实测推翻，本版更正并给出反例。
- 新增 `adgi/acs/verify88.py`：用拟合参照（120/200/300/600/1200 行）重测验证器。120 行参照下 alpha.87 的电池把正确模型判为 FAIL 的比例是 1.0，200 行是 0.875；300–600 行参照会落在边界参数上、零概率格把电池降级为 `VERIFIER_POWER_INSUFFICIENT`。因此 alpha.87 的 1.0 检出率是"参照近乎精确"时的上界，不能作为外部审计证据。
- 新增分辨率门槛：参照的逐格 bootstrap 标准差超过 0.025 时，审计返回 `REFERENCE_UNDERDETERMINED`，不给判决。误判率由 0.875–1.0 降为 0，代价是弱参照下不再出结论（这是拒绝，不是证据）。
- 新增 `adgi/acs/prereg88.py`：声明式预注册 + 规范化 SHA-256 + 篡改探针（改一个期望状态，摘要必变）。明确写 `author_independence: False`：哈希链证明顺序，不证明独立性。
- 新增 `adgi/acs/gates88.py`：保留 alpha.87 的 G1–G6，新增 G7（预注册可复核）、G8（五个状态都必须被任务触发）、G9（必须先把"参照越准检出越高"的负面事实测出来，再要求弱参照拒绝而不是误判）、G10（当前链路上的 AST 审计：无 `hash()` 调用、无 `random` 导入；历史模块的 `random` 单独列出不隐藏）。
- `machine.decide_alpha88`：G7/G8/G9/G10 各自对应一个可命名的失败态（`PREREGISTRATION_NOT_INTACT` / `STATE_MACHINE_PARTIALLY_EXERCISED` / `VERIFIER_POWER_IS_REFERENCE_DEPENDENT` / `SEED_DERIVATION_UNAUDITABLE`）。
- 新增 `scripts/run_alpha88.py`、`tests/test_alpha88.py`（19 项）、集成用例 `alpha88_the_dead_state_is_reached_and_a_thin_reference_refuses`（矩阵 61 例）。
- 明确未解决：自主形式生成（语法仍由设计者给定，本版只证明系统能识别"我的语法不够用"）、外部独立实现者（`author_independence=False`）、真实干预与真实环境。

## 1.0-alpha.87 — 自主认知结构的可识别性与开放形式生成

- 新增 `adgi/acs/space87.py`：结构语法（潜类 k∈{1,2,3}、潜在中介、处置前副本、链、单因、XOR、独立、阈值）、`stable_seed`（SHA-256，替代 `hash()`）、行为签名与去重。
- 新增 `adgi/acs/infer87.py`：存活假设集合与五状态 `IDENTIFIED / UNDERDETERMINED / MODEL_INCOMPLETE / CONTRADICTED / INSUFFICIENT_EVIDENCE`；`IDENTIFIED` 以结构计数而非行为计数；干预检验容差含模型自身的观测残差。
- 新增 `adgi/acs/attrib87.py`：`REQUESTED → ACKNOWLEDGED → APPLIED → EFFECT_OBSERVED → CAUSALLY_ATTRIBUTED`；分配记录、交付一致性、安慰剂、负对照四道条件；`batch_agreement` 被记录但不参与判定。
- 新增 `adgi/acs/verify87.py`：七类检验（均值/二阶矩/协方差/全表/对称/条件独立/时间分段）、三种强度下的功效表、`VERIFIER_POWER_INSUFFICIENT` 状态。
- 新增 `adgi/acs/engine87.py`：六个任务（A_separable / B_obs_only / C_equivalence / D_inconsistent / E_underpowered / F_positive）与七个归因试验。
- 新增 `adgi/acs/gates87.py`：G1–G6，G6 用子进程重算摘要比对。
- `machine.decide_alpha87`：健全性失败（G1/G2）优先于功效失败；结论固定为 `IDENTIFIABILITY_SUPPORTED_FORM_GENERATION_NOT_ESTABLISHED`，`autonomous_form_generation` 恒为 `NOT_ESTABLISHED`。
- 新增 `scripts/run_alpha87.py`、`tests/test_alpha87.py`（27 项）、集成用例 `alpha87_a_structure_is_only_claimed_when_it_is_the_only_one_alive`。
- 结果：902 单测 / 60 集成 / 6 门全过。报告与改动说明见根目录。
- 明确未做：自主形式生成（语法仍由设计者给定）、外部独立实现者、成本核算、主动实验选择五臂。

## 1.0-alpha.86.1 — 对账修订（无数值、无判定变更）

- 新增 `scripts/reconcile_alpha86.py`：只从 `engine86` 行级记录重算全部格子，先打印分母（8 种子 × 6 任务 × 5 臂 = 240）再逐臂比对，任何一格不符即非零退出。
- 新增三条不变量测试：每臂集数 = 种子 × 任务；效用可由行级记录重算到 1e-9；弃权必须拆分为"强制拒绝"与"统计漏判"（F86 的 17 次弃权中 16 次是设计要求的强制拒绝）。
- `evidence86.EffectWitness` 文档字符串写明边界：见证只证明被操纵列达到请求分布（APPLIED），**不证明该变化由本次干预引起**；归因需要第五段 `CAUSALLY_ATTRIBUTED`，本版没有。配套测试 `test_witness_does_not_claim_attribution`。
- 报告新增 §0 对账节（说明 alpha.85 的 34/0/30 是 64 集、alpha.86 的 31/0/17 是 48 集，两张表分母不同）、§2.3 见证的证明范围、§8.2 三层主张（统计结构 / 生成机制 / 现实实体）。
- **六道门槛、效用数值与 `VARIABLE_DISCOVERY_PARTIAL` 判定均未改变。**

## 1.0-alpha.86 — 自主变量发现与认知结构生成

- 新增 `adgi/acs/evidence86.py`：四段证据链 `REQUESTED → ACKNOWLEDGED → APPLIED → EFFECT_OBSERVED`。`Acknowledgement` 是执行器可伪造的声明，`EffectWitness` 只读被操纵列的实际取值分布（realised_share ≥ 0.90 才算 APPLIED）；`naive_stage` 保留旧逻辑用于对照。
- 新增 `adgi/acs/discover86.py`：`gap()` 用观测效应与 do 效应之差（z ≥ 2.5）判定混杂；`coupling()` 对协变量做条件独立检验，找出能 screen off 的变量即"间接"，否则"直接"；`fit_latent_class` 为 EM 五次确定性重启；类别数由 LRT（df=3, α=0.001）+ BIC margin > 0 共同判定；`verify()` 用两个新鲜 do 批次检验"do 效应为 0"的预测（z ≤ 3 接受）。**任务族从不告知隐变量存在、连接哪两个变量、有几个类别。**
- 新增 `adgi/acs/engine86.py`：六个任务（hidden_direct / hidden_via_mediator / no_hidden / decoy / forged_ack / underpowered）、五臂（S 纯拟合 / T 固定模板 / R 随机搜索 / A85 / F86）。`forged_ack` 的执行器对每个请求回执成功却不动处理变量；`underpowered` 只有弃权是正确答案（`only_refusal`）。
- 新增 `adgi/acs/gates86.py`：预注册（8 种子、δ=0.10、主对比 F86 vs A85、Holm、风险加权效用表）+ 六道门槛 + 成本权重与弃权惩罚双扫描。
- `machine` 新增 `decide_alpha86`：把失败分成**健全性失败**（G1/G4/G5，直接阻断）与**功效不足**（G2/G3，给出 `VARIABLE_DISCOVERY_PARTIAL`），后者不否定机制。
- 修三个真问题：① 打分用整字典比较，导致 F86 因 claim 带 `derived_from`/`fit` 被判错；② 类别数原用固定 BIC margin 10，等价于双重保守，改为 LRT+BIC 双判据；③ 无可执行批次时原本会退化为"无隐变量"的断言，改为 `no_evidence` 拒绝推断。
- 结果：G1/G4/G5/G6 PASS，**G2 15/16、G3 7/8 FAIL（漏判以弃权收场，无一次错判结构）**；决策效用 F86 **+0.096** vs T −1.043 / A85 −1.268 / S −1.435 / R −1.238；F86 错 0 次（对照 27–32 次）；双扫描稳健。判定 `VARIABLE_DISCOVERY_PARTIAL`。
- 测试 845→871，集成 58→59。

## 1.0-alpha.85 — 预算约束下的自主认知控制与开放世界修订

- 新增 `adgi/acs/audit85.py`：独立执行审计通道 + 四状态分类（INFORMATIVE / UNINFORMATIVE / FAILED / UNKNOWN）。`EXECUTION_UNKNOWN` 禁止升级为干预证据；保留 alpha.84 的统计启发式用于度量（32 探针误判 12，37.5%）。
- 新增 `adgi/acs/openworld85.py`：四空间状态（SUPPORTED / UNDERDETERMINED / CONTRADICTED / MODEL_INCOMPLETE）、隐变量族 `latent(U→x1, U→y)` 最大似然拟合、盲批次验证（对数似然优势 +1.080）。
- 新增 `adgi/acs/budget85.py`：五单位成本账本（experiment / retry / computation / revision / verification）、全任务汇总、决策效用（正确 +1 / 错误 −1 / 弃权 0 / 成本 0.15）。
- 新增 `adgi/acs/engine85.py`：八个任务（含混杂、审计缺失、无解、已定、昂贵）、六臂、预注册停止规则（IG_frac × 6.0 > cost）、孤立候选检验、诱饵挑战。
- 新增 `adgi/acs/gates85.py`：预注册 + 六道门槛 + 成本权重扫描（6 档）。
- `machine` 新增 `decide_alpha85` 与 `UTILITY_IS_A_WEIGHT_CHOICE` 拒绝态（优势不稳健时不允许给出支持结论）。
- 结果：G1–G6 全 PASS；F−E 决策效用 **+0.314**（CI +0.273..+0.355），权重扫描全正；F 错误 0（对照 24）、预算耗尽 0（对照 8）。
- 测试 817→845，集成 57→58。

## 1.0-alpha.84 — 自主因果辨别与干预选择

- 新增 `adgi/acs/polarity84.py`：极性编码复核。`fixed_cost_variant` 忠实复现"对称标志位"变体（差值 3.55e-14，tie 存活）；`conditional_cost_variant` 实测 +1.000 bit；`label_flip` 显示全局翻转不可检测（`detects_the_flip: false`）。结论固定为：编码不对称已修，极性仍不可辨识。
- 新增 `adgi/acs/causal84.py`：六个候选因果假设、四个场景（观测等价 / 效应诱饵 / 执行失败 / 真不可辨识）、`do()` 执行器含静默失败注入与冻结变量。
- 新增 `adgi/acs/design84.py`：六臂干预选择（A 随机 / B 固定顺序 / C 最大分歧 / D 最大信息增益 / E 单位成本信息增益 / F 自主）。F 额外具备三项能力：挑战孤立且便宜的观测解释、把"无信息"判为未执行并重做、不可辨识时弃权。`information_gain`、`disagreement`、`cost_to_identify` 全部可审计。
- 新增 `adgi/acs/revision84.py`：模型登记表完全追加式（register / downgrade / narrow_scope 三类事件 + 哈希链），`revise()` 保留旧版本、降级并收窄适用范围；`promotion_attempt()` 拒绝把 simulated 升级为 field。
- 新增 `adgi/acs/gates84.py`：预注册（8 个种子、δ=0.10、主对比 F vs E、次对比 F vs D/C/A、Holm）+ 六道门槛。
- `machine` 新增 `decide_alpha84` 与 `CAUSAL_DISCRIMINATION_ESTABLISHED_PAYOFF_UNCONFIRMED`。
- 结果：G1–G5 pass，**G6 FAIL**（F 识别成本 1.75 vs E 1.00）；识别率 F 0.750 vs E 0.531（+0.219，CI +0.158..+0.280）；对照臂逐种子"自信错误"各 7/8，F 为 0；不可辨识场景仅 F 弃权。
- 测试 795→817，集成 56→57。

## 1.0-alpha.83 — 自主结构发现与 L4 跨生成机制不变性

- 新增 `adgi/acs/generators83.py`：七个数据生成机制（显式规则/表组合/状态转移/马尔可夫累加/运行时随机语法/表面孪生/诱饵），`independence_audit()` 用代码体比对证明实现不同。
- 新增 `adgi/acs/discovery83.py`：232 个候选由原语闭包构造（深度 ≤2、按真值表去重、按算子计描述长度），六臂 A–F，预算是候选评估次数。
- 新增 `adgi/acs/invariance83.py`：冻结结构跨机制转移，四种结局（invariant / underdetermined / requires_revision / failed），`underdetermined` 用**逐格等价**判定而非容差。
- 新增 `adgi/acs/intervention83.py`：do(x1) 与 do(z) 干预，把"效应诱饵"与"真实原因"分开。
- 新增 `adgi/acs/prior_audit83.py`：AST 静态隔离 + 入口签名隔离 + 运行时引用检查 + 盲种子不重叠；显式记录 `author_independence: False`。
- 新增 `adgi/acs/gates83.py`：预注册配置 + 六道门槛 + 逐种子记录 + bootstrap + Holm。
- `machine` 新增 `decide_alpha83` 与六个失败态（含 `AUTONOMOUS_DISCOVERY_ESTABLISHED_PAYOFF_UNCONFIRMED`）。
- 修两个真 bug：① MDL 极性未付费 → 会挑出"处处错误但熵低"的规则（加 1 bit 极性位）；② `underdetermined` 误用固定容差 → 改为逐格等价。
- 结果：G1–G5 pass，**G6 FAIL**（F−E=+0.000 < δ=0.10）；转移为 2 invariant + 2 underdetermined + 1 failed；干预 0.912→0.442。
- 测试 767→795，集成 55→56，能力 59→60。

## 1.0-alpha.82 — 身份可归因，不等于身份为真

- 新增 `adgi/acs/identity.py`：`RecordIdentity` / `ObservationIdentity` / `EntityClaim` / `TrustStore` / `Ledger`（哈希链、可审计、只追加）。五种身份关系含 `UNKNOWN` 与 `POSSIBLY_*`。
- 新增 `adgi/acs/resolution.py`：签名→证据两级判定；`signed_but_unsupported` 允许"可信来源犯错"；冲突检测四类（碰撞/拆分/重复/矛盾）；撤销后重建。
- 新增 `adgi/acs/identity_mdl.py`：未验证链接不得共享模型 → 错误合并收益恒为 0，无惩罚旋钮；争议状态比任一支路多付位数。
- 新增 `adgi/acs/identity_gates.py`：G1 来源真实性 / G2 身份完整性 / G3 不确定性 / G4 结构抗污染 / G5 反例修订。
- 新增 `adgi/acs/adversarial.py`：P1–P8 八个构造式对抗场景，八/八命中。
- 新增 `adgi/acs/coding_audit.py`：编码敏感性审计（标志成本 1–4 bit × 四种参数定价方案），给出临界值：G1 临界标志成本 4.708 bit，G2 临界标签单价 2.670 bit。
- `machine` 新增 `IDENTITY_UNVERIFIED` / `IDENTITY_INTEGRITY_FAILED` / `IDENTITY_FORCED` / `STRUCTURE_CONTAMINATED` / `REVISION_UNSUPPORTED` / `IDENTITY_PROVENANCE_ESTABLISHED` 与 `decide_acs06`，显式携带 alpha.81 的 `GAIN_NOT_CONFIRMED`，不允许两个结果合并陈述。
- 关键审计结论：**G1 结构性成立，G2 编码方案敏感**（标签单价 ≥ 2.67 bit 时局部拆分不回本）。
- 测试 743→767，集成 54→55，能力 58→59。

## 1.0-alpha.81 — 从数据入口修，而不是从评分器末端修

- 新增 `adgi/acs/rawdata.py`：`Observation(instance_id, cell, label, step, attrs)`、`Dataset`、`require_identity()`（对聚合输入抛 `AggregatedData`）、`aggregate()`（仅用于展示丢失的信息）。
- 新增 `adgi/acs/structure.py`：两段式 MDL，候选 `constant`/`cell_table`/`feature_split`/`instance_reuse`/`partial_split_<cell>`；修正两处定价（复用标志 1 bit、参数 1 bit/标签）。
- 新增 `adgi/acs/loop.py`：`compute_compression_signal` / `compute_information_gain_signal` 两个入口彻底分离；`units_from_dataset` 三道 bit 门；`triggers()` 四态；七臂 A/B/C/D/E/F/R；`replication()`。
- 新增 `adgi/acs/gates.py`：G1–G4 顺序门槛 + 种子级 bootstrap LCB。
- 新增 `adgi/acs/calibration.py`：闭式最小二乘 + 斜率截断 + 常数基线对照；`consequence_loop`。
- `machine` 新增 `GAIN_NOT_CONFIRMED`：区间跨过均值但下界不达标时必须用这个状态，不允许写成已确认。
- `runner.run_acs05`：`INTERACTION_DELTA = 0.05` 硬编码，显式不复用注册的 0.02。
- 结果：G1/G2/G3 pass、G4 FAIL（LCB 0.0357 < 0.05）、Γ +0.0714、校准未过 → `GAIN_NOT_CONFIRMED`。
- 测试 719→743，集成 53→54，能力 57→58。

## 1.0-alpha.80 -- Two processes, not two scorers: the trace says why the pair collapsed

- **The audit is on inputs, not on scores.** `adgi/acs/trace.py` wraps the state in a recorder and runs the scorers the runner actually calls. `M_compression` never touches `observed`: its only view of the data is `violations`/`weights`. `I_information` reads the same two fields. Confluence points 1, 2, 3 hold; point 4 holds in the stronger sense that both are functions of one statistic.
- **A pair with identical counts and very different structure scores bit-identically.** Two observation sets, each with two (cell, label) blocks, one built from two distinct objects and the other from one object repeating: identical violations, identical compression scores, differences below 1e-12. A compressibility measure that cannot see a repeated object is not measuring compression of the data.
- **The 4.355 slope is a property of the trajectory, not of the functions.** Off the runner's path the projection of M onto I ranges **0.292 .. 1.727** over 28 states. Alpha.79 reported the affine fit as if it described the functions; it describes one path through one environment.
- **New environment where the two processes differ in what they may do.** `adgi/acs/twoprocess.py`: the structure process may split a cell of the representation by an unused feature and so change the hypothesis space (16 -> 32 tables); the discrimination process may buy one labelled row and cannot change the space. The label is the diagonal except inside one cell, where parity decides, so the coarse ceiling is **0.875** and the refined ceiling is 1.0.
- **Splitting pays exactly when the data already contains a counterexample.** With 0 rows in the special cell the split changes accuracy by **0.0000**; with 2 or more mixed rows it gains **+0.125**. The first guess -- that a split can never pay without new evidence, because collapsing preserves the marginal -- is wrong, and the release records why: the refined space contains non-constant extensions, which fit mixed rows better than any coarse table.
- **Four-cell cross, 7 seeds, 10 actions each.** A 0.875 / B 0.875 / C 0.875 / D 0.9464; delta_M **0.0000**, delta_I **0.0000**, delta_MI **+0.0714**, interaction Gamma **+0.0714**. Neither process pays alone: structure cannot start without a counterexample, and evidence alone is capped by a representation that cannot express parity. The pair pays, and the whole gain is the interaction.
- **Order is not free.** Fixed evidence-then-structure scores **0.9643** against fixed structure-then-evidence **0.8750**, which is the unsplit baseline. A structure change made before the evidence exists buys nothing.
- **The closed loop extrapolates badly and says so.** The arm that predicts each action's gain and stops when both are small reaches 0.9464 using 5 actions, but its predicted-gain sign agrees with the realised accuracy change only **15%** of the time. It is a reasonable controller and a bad forecaster, and the report keeps the two apart.
- **Architecture decision, pre-registered.** `two_processes_one_scorer_disputed`: the pair is worth more than either half, but neither half is individually worth its budget, so the process should propose and a shared constraint should select. Not `merge`, because Gamma > 0; not `two_independent_processes`, because neither delta clears 0.05 alone.
- **State machine gains a stage and stays honest.** `PROCESS_SEPARATION_FAILED` is a new state. The run still ends **MECHANISM_UNRESOLVED**: the deployed scorers are unchanged and still one function, so what is established is a claim about action sets, not about the current scores. `later_stages_may_not_be_cited` remains true.
- New script `scripts/run_acs04.py` -> `artifacts/acs04_report.json` (about 5 s), capability `acs04_separation` (57 total), integration case `acs04_two_processes_are_not_two_scorers` (53 cases), `tests/test_acs04.py` (15 tests).

## 1.0-alpha.79 -- Mechanism identification first: M and I are one function, and delta is unreachable

- **Audit before theory.** `adgi/acs/audit.py` reads `signals.SCORERS` (the scorers the runner uses, not a re-implementation). On 28 mid-run states the compression score is affine in the information score: slope **4.355**, max residual **4e-16**, affine fraction **1.0**. Both produce 1.75 distinct scores over a 48-row, 4-cell pool. "Three readings of one posterior" is replaced by "one function up to scale".
- **ACS-ORTH.** `adgi/acs/orthogonal.py` freezes `Z=(H,P,D,R)` and manipulates one component at a time. Target response 3/3 (E +0.0641, M +0.3281, I +0.00168); non-target equivalence 6/6 with **exactly zero** change, checked by TOST against a pre-registered tolerance rather than by a non-significant difference.
- **2x2 factorial.** Compressibility x disagreement: M +0.1323 / 0.0000, I 0.0000 / +0.9775, E 0.0000 / 0.0000.
- **The freeze is then lifted.** Under natural updating the affine relation returns (fraction 1.0, slope 4.355): separation is a property of the controlled construction, not of the deployed pair.
- **Statistics redone.** `adgi/acs/design.py`: paired sd 0.2918, Holm at rho=1 charges alpha/3, **1878** seeds at delta=0.02; at n=100 the smallest detectable effect is **0.0867** (4.3x delta), so delta is not reachable at any feasible sample size. Stopping rule refuses interim looks and optional continuation.
- **State machine.** `adgi/acs/machine.py`: BLOCKED / MECHANISM_UNRESOLVED / NO_DEMONSTRATED_GAIN / NOT_REPLICATED / REPLICATED_CONSTRAINED. Result: **MECHANISM_UNRESOLVED** — H-Gate and router passed, mechanism identification did not.
- New script `scripts/run_acs03.py` -> `artifacts/acs03_report.json`, capability `acs03_mechanism` (56 total), integration case `acs03_mechanism_gap_is_not_a_gain` (52 cases), `tests/test_acs03.py` (25 tests).

## 1.0-alpha.78 -- ACS 0.2 as executable constraints, and the first run it refuses

- **New package `adgi/acs/`.** `protocol.py` (immutable pre-registration, bootstrap CI, Holm, three-state verdict, `GateBlocked`), `environment.py` (16-hypothesis cell space, scarce discriminating cell), `signals.py` (error / compression / information / random, with an explicit abstention tolerance), `counterfactuals.py` (three manipulations, each returning a manipulation check), `gaps.py` (multi-label gap vector, router, router validation), `budget.py` (cost ledger, cost-matched budgets, price sensitivity), `h_gate.py` (hypothesis-set transfer gate), `runner.py` (L0-L6 assembly).
- **The gate blocks, in code.** If no frame-key representation passes H-Gate the runner returns `overall: blocked` with `L2_signals: None`. Literal keys: recognition **0.0**, gain -0.033. Layout keys: recognition **1.0**, gain +0.433, invariance 1.0, migration 0.05.
- **First registered run is underpowered and is reported as such.** Three signals +0.4107 vs random +0.2786 at 8 actions over 7 seeds; delta **+0.1321**, CI [-0.032, 0.360], p=0.089, none survives Holm. Power at delta=0.02 with sd 0.277 requires **1505** seeds.
- **Equal-cost arm removes the advantage.** Cost-matched, random gets 32 actions and matches at **+0.4414 / delta 0.0000**. Price sensitivity: random wins at prices 10 and 1000, M wins at 100000.
- **Specificity is not established, and is not claimed.** All three manipulations collapse all three signals (non-target collapse rate 0.833) because the signals read one posterior.
- **Router measured separately.** 6 injected gap states, exact match 6/6, unknown-gap state left unlabelled; thresholds were set on the same cases, so this is a consistency check rather than a generalisation result.
- New script `scripts/run_acs02.py` -> `artifacts/acs02_report.json`, capability `acs02_protocol` (55 total), integration case `acs02_gate_blocks_a_selection_pass` (51 cases), `tests/test_acs02.py` (25 tests).

## 1.0-alpha.77 -- Alignment earned from fillers, and a correction to alpha.76

- **Frame alignment can be read off the slot fillers.** `_slot_support` scores a row under a candidate frame's own slot distributions as a sum of floored log-probabilities; `_match_pattern` uses it only when no literal agrees and the width is shared, and accepts the winner only by a margin (`ALIGNMENT_MARGIN = 1.0` nats). On `alpha77_alignment_evidence.json` — two same-width frames, every frame literal replaced in the holdout, role-specific fillers — **200/200 rows align correctly**. Nothing was retrained and no literal from the holdout appears in training.
- **alpha.76 was wrong to call that situation "no evidence".** Its own corpus, whose new-vocabulary half was refused outright, now scores **100/100 at 0.92** there. The refusal was not wrong in kind — unknown fillers with an unseen layout are still refused, and that half remains at 0 scored, 100 refused — but the blanket claim was too strong and is corrected.
- **The falsification probe partly fails, and is reported as such.** New corpus `alpha77_smeared_slots.json` keeps the frames and removes the evidence: every slot draws from one shared pool and the frame literals come from that pool too. **800 of 960 rows are refused, and all 160 decided rows are wrong.** The margin gate reduces false alignment without eliminating it; a noise-built margin can still clear a fixed threshold.
- **No transfer is claimed where the corpus has none.** On the evidence corpus alignment is perfect while marker prediction sits at 0.5 = unigram, because that corpus carries no filler classes. Recorded as a chance-level result rather than as a win.
- New script `scripts/build_alpha77_alignment.py`, experiments `scripts/run_alpha77_experiments.py` -> `artifacts/alpha77_experiment_report.json`, capability `frame_alignment_from_fillers`.
- Verification: 654 unit tests, 50/50 integrated acceptance cases, compileall clean, 54 registered capabilities.

## 1.0-alpha.76 -- Frame keys are selected, and a confound in alpha.75 is removed

- **New module `adgi/frame_selection.py`.** Five candidate frame keys (`literal`, `layout`, `width`, `gaps`, `shape`) are scored against criteria fixed in the module docstring before evaluation: C1 at least two classes, C2 invariance under a bijective renaming of the whole vocabulary, C3 development accuracy, C4 fewer distinct frame identities, C5 fewer key components. The full table is returned so the decision is auditable, and keys that tie on every measurement are reported rather than resolved silently.
- **The renaming probe rejects the literal key on evidence.** `rename_tokens` replaces every token under a bijection that preserves all identity and difference structure; the literal key's invariance is 0.0, every shape-based key's is 1.0. Nothing was hand-tuned to reject it.
- **The protocol rejects a wrong level when the corpus exposes it.** New corpus `alpha76_layout_vs_width.json` makes both training frames eight tokens wide, so `width` merges them, the objects collapse into one class, and C1 removes the key before the test half is touched. On `alpha75_frame_shift.json`, where widths differ, the same key survives.
- **Alignment ambiguity is now a measured refusal.** When a row has no literal agreement with any learned pattern and several patterns share its width, the row carries no evidence for which frame it instantiates. Matching previously took the first candidate, which produced **0.92 by luck** on one half and **0.00 with 100 assigned and 0 fallbacks** on another. `_match_pattern` now returns the ambiguity, `_row_cell` refuses, and `alignment_ambiguous_examples` reports it.
- **Consequence for alpha.75's claim.** Its new-vocabulary 0.92 was carried by unambiguous alignment (one pattern per width), not by `layout` being the right abstraction. The key and the alignment were confounded; this release separates them and states the smaller claim.
- New script `scripts/build_alpha76_layout_vs_width.py`, experiments `scripts/run_alpha76_experiments.py` -> `artifacts/alpha76_experiment_report.json`, capability `frame_key_selection`.
- Verification: 648 unit tests, 49/49 integrated acceptance cases, compileall clean, 53 registered capabilities.

## 1.0-alpha.75 -- A class survives a new vocabulary, not a new skeleton

- **Frame identity became a parameter, and the parameter decides the result.** `frame_key` selects how a sentence's frame is named: `literal` (the learned pattern's fixed words), `layout` (the pattern's slot positions), or `shape` (how many slots, deliberately too coarse). The three keys give three different answers on the same model, which is the point: the measurement isolates what the choice of key buys.
- **Layout key reaches the ceiling on an unseen frame.** New corpus `alpha75_frame_shift.json`: training keeps alpha.74's two frames; `holdout_unseen_frame` is `f3` -- f1's slot layout with every literal replaced and no shared vocabulary; `holdout_unseen_shape` is `f4`, a nine-token skeleton. Literal key scores 0 of 100 on `f3`; layout key scores 100 of 100 at **0.92** with zero fallbacks and no retraining. Layout does not regress on the seen frame (0.92 both keys).
- **Silent dropping is now measured.** The literal key's failure is not a wrong answer but an absent one: `evaluate_joint_transfer` returns `unscored_examples`, so a holdout of 100 that produced 0 scored rows shows up as 100 dropped rather than as an accuracy computed over the empty set.
- **Too coarse is as bad as too fine.** With `shape` as the key, both training frames collapse onto one identity, the objects merge into a single class of twenty, and the induction correctly reports `classifiable=False` instead of pretending to transfer.
- **Layout is not shape.** Under the layout key the nine-token frame still scores 0 of 100. The transfer demonstrated here is surface substitution within one skeleton, not structure discovery.
- New script `scripts/build_alpha75_frame_shift.py`, report `artifacts/alpha75_experiment_report.json`, capability `frame_shift_class_transfer`.
- Verification: 635 unit tests, 48/48 integrated acceptance cases, compileall clean, 52 registered capabilities.

## 1.0-alpha.74 -- Classes that exist only as an interaction between two anchors

- **The object vocabulary is now classifiable, and only jointly.** `induce_joint_fill_classes` projects each word onto the set of cells it occupies, where a cell is a (frame, anchor) pair, and clusters words by Jaccard overlap of those sets. With `dims=("frame",)` or `("anchor",)` every word projects onto the same set and the induction correctly reports `classifiable=False`; with the pair, the objects split 10/10 and match the generator's groups exactly.
- **Unseen-object transfer beats the unigram control.** On 100 holdout sentences whose objects never appear in training, marker prediction reaches **0.91** (unigram 0.51, noise ceiling 0.92). Evidence budgets 1/2/3/5/all all give 0.91: the two classes' cell sets are disjoint in every cell, so a single observation identifies the class. This is recorded as a property of the benchmark, not as a strength of the method.
- **The criterion alpha.73 wrote is met; its second criterion is not.** alpha.73 required that (a) objects become classifiable with a gain over unigram -- done -- and (b) classes form a hierarchy where two levels strictly beat one -- **not attempted**, and stated as open rather than quietly dropped.
- **Failure modes are pinned by tests.** A single dimension must not separate the classes; a third, higher-cardinality dimension must not be silently accepted; an unclassifiable design must return `classifiable=False` with no accuracy claim rather than a number that happens to be computable.
- **Corpus design error, kept on record.** The first two versions of the benchmark were wrong: encoding the class as `subject_class XOR frame` made the class a property of the sentence instead of the word, so every word sat at purity 0.5 and no clustering could work. The fix was to make the class intrinsic to the word and let the cell decide which words may appear there -- a selection restriction, not a correlation.
- New corpus `alpha74_joint_anchors.json` (200 train / 100 holdout, 2 frames, marker noise 8%), script `scripts/build_alpha74_joint_anchors.py`, report `artifacts/alpha74_experiment_report.json`, capability `interaction_filler_class_transfer`.
- Verification: 624 unit tests, 47/47 integrated acceptance cases, compileall clean, 51 registered capabilities.

# ADGI 1.0-alpha.73 — 学出来的填充类别与歧义的不可辨识性

- 更正 alpha.72 的第一条判据：要求"未见主语词使条件 top-1 显著高于 unigram"在信息论上不可达（标记由未见主语唯一决定，输入里没有该信息）。改为类别层的可测判据。
- 新增 `adgi/lexical_classes.py`：`induce_fill_classes` 从条件表读出填充词的分布集中度，按锚槽取值分组；`class_anchor_table` 给 P(锚值|类)；`transductive_membership` 用评测集内部的共现给未见词归类；`evaluate_novel_word_transfer` 同时报字面键、unigram、类别键三条基线并按证据预算扫描。
- 新增 `alpha73_novel_subjects.json`（546 训练 / 200 留出，20 个留出主语词全部未见，每词 10 次，标记带 10% 自由变异）。
- 实测：字面键 0.475、unigram 0.515、类别键证据 1 次 0.515、2 次 0.875、3 次及以上 **0.905**（天花板 0.90，因为标记本身有 10% 变异）。宾语槽 30 个词全部拒绝归类，主语槽干净分成 10/10。
- 纯度扫描 0.55–0.90 均可用（0.90 时类缩到 4/3 但准确率不变），0.95 时拒绝归类——超过噪声底就不硬塞。
- 新增 `alpha73_ambiguous_pair.json`：12 条留出句各带两棵不同金标准树、共享同一 token 串；实测两根金标准 **12/12 都在解析集内**，证明表面不含可辨识信息。深度预算 2 把 4 叶子的候选从 5 个压到 1 个——约束能删候选，不能排序候选。
- 能力注册新增 `learned_filler_class_transfer`（49 → 50）；新增 `tests/test_alpha73_classes_ambiguity.py`（13 例）；集成验收 44 → **46**；单测 602 → **615**。
- 边界：类别由字面共现统计定义，换语言或换框架需重新学；未见词的类别是转导赋值，需要评测集内部的证据，1 次证据时等同机会水平；歧义仍是不可辨识，不是待改进项；真实中文盲测仍未运行。

# ADGI 1.0-alpha.72 — 跨生成器迁移、有界递归、槽位硬顶移除

- 新增 `adgi/transfer.py`：`transfer_ledger` 把一个模型同时应用到多份语料，逐行同时报 span F1（边界在不在）与遮盖还原 top-1（词对不对），避免"布局匹配"被当成"泛化"。附 `per_position`。
- 新增四份同结构不同表面的生成器语料（`alpha72_gen_a` / `b1_reordered` / `b2_disjoint` / `b3_newcontent`），每个变体只改一个表面因素，使 0 可归因。
- 实测迁移：重排或换词表 → span F1 **0.000**、可预测位置 **0**；同框架换内容词 → span F1 **1.000** 但条件 top-1 **0.1494 = unigram**。标记位条件增益在域内 1.000，换成未见主语即塌回 **0.4483 = unigram**，因为条件表的键是字面值。
- 新增 `adgi/recursive_patterns.py`：从归纳出的 `<槽> <字面> <槽>` 模式读出产生式 `R -> R <op> R | W`，做深度受限的图表解析；`catalan`、`canonical_bracketing`、`evaluate_recursive`。训练深度 1–2、留出 3–4。
- 实测递归：深度上限 3 时深度 4 金标准不在解析集内（平均 6 个解析，Catalan 应 14）；上限 4 时 1.000。左右两种结合语料在同一策略下准确率分别为 1.000 / 0.000，说明并列选择是约定而非学习。
- `max_slots` 允许为 `None`（除必须固定的位置外全部可变）。五槽语料上 `max_slots=4` 时 exact 0.000、`None` 时 1.000；三槽语料上 `None` 与 `3` 完全等价。
- 新增 `alpha72_five_variable.json`、`alpha72_nested_{right,left}.json` 及三份生成脚本；`scripts/run_alpha72_experiments.py` → `artifacts/alpha72_experiment_report.json`。
- 能力注册新增 `cross_generator_transfer`、`bounded_recursive_parsing`（47 → 49）；新增 `tests/test_alpha72_transfer_recursion.py`（17 例，含三条锁住负结果的断言）；集成验收 42 → **44**；单测 585 → **602**。
- 边界：四份生成器语料均为合成且共享同一抽象结构；span F1 是位置量，可与词汇正确率脱钩；递归深度是显式参数，歧义未被消解，并列选择是命名约定；真实中文盲测仍未运行（封存 26 条的 gold 属于 ds5000 管线，本包无法合法评测）。

# ADGI 1.0-alpha.71 — 条件填充统计、熵门控与规模上的跨模板假规则

- 槽位从"边缘预测器"升级为"条件预测器"：归纳期额外统计 `P(fill_i | 其他槽位已绑定值)`（`slot_context_counts`），解码时三级回退（完整上下文 → 单槽上下文混融 → 边缘），阈值 `ctx_min_support` 默认 2。
- 新增熵门控 `min_entropy_gain`：条件分布不比边缘更锐利时直接退回边缘。是否使用上下文由两个分布的熵比较决定，不由启发式决定。
- `reconstruct_masked` 同时报告 `marginal_top1_accuracy` 与 `conditional_top1_accuracy`，两条基线并列，禁止只报优的一侧。
- `unify_slots` 新增 `require_shared_anchor`（默认 True）：只有共享至少一个字面锚点的模式之间才允许合并槽位；逐对输出 `evidence`（Jaccard、锚点重叠数、是否同偏移、决策）与 `pairs_rejected`。规模语料上严格口径 6 个规范槽位 / 15 对全拒，宽松口径塌缩为 3 个并报 medium 过度合并风险。
- 成分槽位的分解选择改由熵决定：新增 `mean_slot_entropy`，排序键为 `(-coverage, 熵, mode_rank, -instances)`。合并两个独立位置会让填充集变成笛卡尔积、熵升高，因此低熵者胜。
- **修复跨模板假规则**：包含性剪枝从"逐条与某条更长模式比子串"改为"对所有已选模式的子串并集与实例并集判断"。宽度较小的窗口可以横跨两个模板（把主语、标记之外的位置全当变量），原先没有任何单条更长模式包含它的全部实例，因此拦不住。规模语料 22 → 2 条模式，五份历史语料结果不变。
- 新增规模基准 `examples/structural_discovery/alpha71_agreement_scale.json`（20 主语 × 30 宾语 × 2 模板，1140 训练 / 60 留出）与生成脚本 `scripts/build_alpha71_scale_benchmark.py`。
- 新增 `scripts/run_alpha71_experiments.py` → `artifacts/alpha71_experiment_report.json`；新增 `tests/test_alpha71_conditional.py`（13 例）；集成验收新增 `conditional_statistics_at_scale_and_cross_template_pruning`（41 → 42）。单测 572 → 585。
- 实测：标记位边缘 top-1 0.500 → 条件 top-1 1.000（alpha.70 的 0.000 天花板被跨过）；主语位 0.033 → 0.000、宾语位 0.033 → 0.000 为机会水平的抽样噪声，是无依赖位置的对照而非增益。
- 边界：语料仍为合成；条件表是挂在已归纳槽位上的计数表，不是注意力；不做未见词相似度迁移；跨生成器迁移、递归结构、真实中文盲测三项缺口一个都未关闭；`max_slots=4` 仍为硬顶。

# ADGI 1.0-alpha.63 — 可重复分层学习曲线

- 将学习曲线从按文件前缀取样改为确定性、按句式分层的重复子采样，避免数据排列顺序决定训练样本组成。
- 固定同一份 holdout，逐次校验训练/holdout ID 无交集。
- 每个标注规模重复训练并报告整体 span F1、exact match、OOV span F1 的均值与标准差，以及各句式分组表现。
- 输出每次实验的训练 ID 和随机种子，支持复现和审计。
- 少于 1,000 条标注时不报告每千条收益，不对未采集数据做外推，不使用合成标签冒充人工标注。
- 新增 `induce-zh curve --sizes ... --repeats ... --seed ...` 参数。
- 新增 5 项学习曲线协议测试；集成验收增加重复分层学习曲线检查。
- 严格边界：现有最大训练集仅 18 条，曲线仅验证测量协议，不回答 500/1,000/5,000 条时的性能；当前模型与 BIO 表示固定，未评估容量或表示上限。

# ADGI 1.0-alpha.62 — 句式迁移诊断、拒答与动作证据门槛

- 新增六类中文句式 benchmark：状语、把字、被字、动补、双宾、连动；18 条训练标注、12 条固定 holdout，每类独立报告 exact match 和 span F1。新增 RECIPIENT BIO 角色。
- 增加 top-2 合法 BIO 路径及归一化分数差；低 margin 返回 `ambiguous`。明确分数差不是概率，状态标记 `uncalibrated_sequence_margin`，不虚称已完成概率校准。
- 动作表面形式在参数化效果签名一致时建立观察性等价簇；不宣称词典同义或因果等价。
- 前置条件至少要求 5 个去重后的 blocked 对照；重复主体/对象/状态不重复计数。低于门槛返回 `insufficient_contrast`，预测端拒绝适用性判断。
- `world-zh` CLI 和统一 runtime 改用学习出的语言/动作模型；缺少模型或结构证据时 fail-closed。旧正则 `language_world_state.py` 降级为显式历史基线，不再是默认入口。
- 集成验收增加六句式独立报告；新增句式迁移、动作等价簇、对照去重与 CLI 默认路径测试。
- 边界：每类 holdout 仅 2 条；数据仍为人工标注受控例子；top-2 margin 未做概率校准；效果签名聚类不是语义同义证明；5 个对照是最低工程门槛，不构成因果证明。

# ADGI 1.0-alpha.61 — 从语言结构到可学习动作模型

- 新增 `adgi/induced_action_models.py`：复用 alpha.60 学到的 ACTOR/ACTION/OBJECT 跨度，从语言—before/after 状态配对中归纳参数化动作模型。
- 从成功样例的共同状态差分中学习 add/delete 效果模板；从成功与 blocked 对照中提出 observational precondition candidates。
- 支持 `$actor` / `$object` 参数绑定、条件适用性检查和新实体组合的效果预测。预测只返回 proposed delta，不直接修改输入状态。
- 新增独立 holdout、OOV 参数字符率、成功/受阻对照测试，以及完整 CLI。
- 明确边界：示例状态对为人工构造的合成演示数据，状态谓词由数据提供；前置条件只是观察性候选，不是因果证明；当前交集启发式不是 DreamCoder wake-sleep/MDL 搜索。动作身份仍按已学习 ACTION 跨度表面形式分组，同义表达归并和多动作组合尚未解决。
- 新增 7 项专项测试，并将动作模型学习纳入集成验收。

# ADGI 1.0-alpha.60 — 数据驱动中文结构归纳与局部作用域

- 新增 `adgi/induced_language_grounding.py`：字符级结构化感知机，从 BIO 标注样例学习主体、动作、宾语、状语、连接词和否定跨度；不调用预训练解析器、不依赖依存树库、不含人工动词白名单或正则填槽。
- 通过学习到的 CONJ/NEG 跨度建立分句局部否定表示；未知句式在缺少 ACTION 证据时 fail-closed，不暴露角色解析结果、不产生状态差分。
- 新增 `induce-zh train/predict/curve` CLI、10 条训练标注、4 条固定 holdout、OOV 独立 F1 和标注量学习曲线诊断。
- 新增 7 项专项测试及集成验收，覆盖状语与主体分离、并列否定局部作用域、把字句/动补未知句式安全拒绝、OOV 指标、训练/留出隔离。
- 当前实验结果：10 train / 4 holdout；span F1 约 0.955、OOV span F1 约 0.917、holdout exact 0.75。4 条 holdout 仍有 1 条并列结构混淆，学习曲线非单调；样本太小，不报告每 1,000 条标注收益。
- 明确边界：这是监督跨度归纳的初级基线，不是完整句法分析器；标注例子仍由人提供；尚未学习一般化组合语法、事件原语库、STRIPS 前置条件或真实因果关系；`state_delta` 不自动执行。

# ADGI 1.0-alpha.58 — 无监督中文词汇结构学习

- 新增 `adgi/unsupervised_chinese.py`：对无空格分词、无 gold segmentation 的原始中文句子，统计 n-gram 频率、最小切分 PMI、左右边界熵，提出可检查的候选词项；用动态规划完成新句子的候选分段。
- 新增词项模型指纹、训练语料来源、参数记录、未知字词回退和分布特征邻近查询；明确邻近度不是语义相似度。
- 新增 `learn-zh train/segment/neighbors` 命令，并接入统一 runtime 的训练、分段和联合学习任务。
- 新增原始中文无监督语料样例与 8 项专项测试；集成验收增加原始中文词汇学习场景。
- 方法边界：属于统计无监督词项发现的受限实现；没有词性/句法/指代/时态/模态理解，没有世界 grounding，不等同中文自然语言理解或大模型。

# ADGI 1.0-alpha.57 — 组合式语言认知核心

- 研发重心从垂直业务扩展转回基础语言认知主线；本轮不新增税务等业务规则。
- 新增 `adgi/language_core.py`，将词汇 grounding、关系角色/语法归纳、否定算子归纳和二元连接词归纳组装为一个可版本化、可序列化的组合式语言模型。
- 模型输出统一语义图：实体、谓词、命题、agent/action/patient 角色边和命题极性；保留语料 SHA-256 指纹、组件状态与明确能力边界。
- 新增统一 CLI：`language-core train` 与 `language-core interpret`；新增两个 runtime task，可从统一工作流训练和调用语言核心。
- 新增 `examples/language_core_seed.json`，将既有四类受控语义语料组合为一个训练入口；20 个组件留出案例全部通过。
- 新增 8 项专项测试及第 27 项集成验收，覆盖模型训练、未见角色组合、否定、词汇组合、连接词、未知词拒绝、CLI 与 runtime 接入。
- 严格边界：语料仍为空格分词的受控 token corpus；语义学习依赖外部对齐观察；不具备开放域中文分词、跨句指代、时态/模态/量词理解，也不验证现实真伪。此为组合式语言核心的工程整合，不是大模型级理解能力的证明。

# CHANGELOG

## 1.0-alpha.56

- 新增中国居民个人综合所得年度汇算业务垂直切片：受限中文业务陈述编译、收入额折算、年度扣除、七档累进税计算、年终奖单独/合并计税比较、减免税额和预缴税额结算。
- 新增 22 个中文业务黄金用例，覆盖零收入、税率档位边界、四类综合所得、扣除组合、年终奖计税选择及结算场景。
- 金额支持阿拉伯数字和常用中文整数；显式要求确认居民个人身份和年度累计口径；重复字段、缺少金额、负数及超出规则集年份范围均 fail-closed。
- 新增 `python -m adgi tax-zh` 统一 CLI，并将 `chinese_personal_income_tax_annual_settlement` 注册到统一 runtime；新增可执行 workflow 示例。结果包含逐项收入额、扣除、税基、适用档位、年终奖方案、预缴结算、政策来源和边界声明。
- 明确算子语义边界：用户定义算子保持纯函数；规划动作使用独立状态转移契约，不把两者混为一谈。
- 发布验收：440 项单元测试通过、27/27 项集成验收通过、22 个业务黄金用例全部通过；独立 workflow 执行成功。
- 边界：仅处理已确认居民个人的境内综合所得年度条件性测算；不判定居民身份、扣除资格、资料真实性、境外所得、非居民计税、特殊优惠或申报义务；年终奖单独计税还要求用户明确确认奖金符合政策条件；不是税务申报软件。


## 1.0-alpha.52

- 将 `discovery.py` 的精确有理数发现能力接入统一运行时，新增 `exact_symbolic_discovery` 任务类型。
- 新增发现→训练集精确复算→预先隔离留出检验的完整工作流示例。
- 新增包级统一入口：`python -m adgi`、`workflow`、`solve`、`validate`、`capabilities` 子命令。
- `adgi.__init__` 导出 `run_workflow` 和版本号；新增 `adgi.__main__`。
- 保留旧的 `python -m adgi.cli <problem.json>` 调用兼容性。
- 集成验收新增核心发现入口测试。
- 边界：精确发现仍是有限特征语法的符号回归，不代表开放式自主发现或现实因果识别。

## 1.0-alpha.34
- 新增 `adgi.model_misspecification`：基于训练集残差与额外已观测特征的乘积和，提出有限的遗漏特征候选。
- 将额外特征显式加入扩展模型，围绕种子模型按调用方给定的有限系数增量枚举候选；训练集生成、独立留出集验证。
- 输出逐条训练残差、特征关联诊断、扩展候选和竞争模型完整报告；不修改原始数据。
- 新增合成示例与 5 项测试；完整自动化测试 209 项通过。
- 边界：仅检查调用方已经提供的额外特征；残差关联不是因果证据；有限系数网格可能漏掉真实参数；当前使用精确一致性，不适用于带噪声数据。

## 1.0-alpha.28
- 新增 `discover_noisy()`：在有限特征语法内，使用精确有理数正规方程最小二乘处理带误差观测。
- 新增显式绝对容差参数；容差单位为目标变量单位，训练集与留出集使用同一阈值。
- 报告设计矩阵秩、残差自由度、最大绝对残差、平方残差和留出误差；零残差自由度及留出失败候选保留为诊断，不升级为可靠发现。
- 新增噪声线性示例及 10 项测试；完整测试套件 158 项通过。
- 边界：有限特征语法、单一绝对容差、无自动异常点处理/置信区间/区间推断/噪声分段；精确有理数正规方程可能产生分数膨胀。

# Changelog

## 1.0-alpha.48 — 无括号语义结构发现（受控实验）
- 新增 `adgi/semantic_structure_discovery.py`：不提供括号或 gold parse tree，枚举保持词序的二叉解析森林，并使用重复真值观察筛选候选结构。
- 唯一结构、结构歧义、无一致结构和未知输入分别报告；证据不足时不强行选择。
- 新增未见原子组合留出、欠定歧义、未知词、格式错误、搜索边界等专项测试。
- 集成验收增加第 17 项无括号结构发现。
- 边界：固定有限语法、单一二元连接、前缀否定、最多八项；原子真值外部提供，不代表开放域自然语言句法理解。


## 1.0-alpha.47 — 递归语义作用域与嵌套组合（受控实验）
- 新增 `adgi/semantic_scope.py`：复用 alpha.45/46 从对照样本归纳的否定与二元连接标记，对完全括号化表达式递归构造 AST 并计算嵌套真值。
- 新增 `examples/semantic_scope_seed.json`：覆盖整体否定与局部否定、左右嵌套差异、未知原子及格式错误。
- 新增 `tests/test_semantic_scope.py`：12 项专项测试。
- 集成验收增加第 16 项递归语义作用域测试。
- 边界：表达式括号语法预先给定，原子真值外部提供；不是开放域自然语言理解或现实事实验证。


## ADGI 1.0-alpha.25
- Added external observation ingestion and batch-level reassessment of competing candidate equations.
- Requires explicit actual-measurement status, ISO-8601 observation time, value unit, source, method, independence group and record reference. Simulated/proposed values are rejected.
- Compares each candidate prediction with the observed value under an explicit tolerance; distinguishes supported-on-batch, challenged-by-batch and mixed evidence.
- Optionally records the observation provenance and candidate claims in the persistent cognitive ledger; model claims remain `candidate` and are never auto-validated.
- Added CLI `python -m adgi.observation_update` and an end-to-end example.
- Added 8 tests covering provenance, record status, unit consistency, duplicate IDs, tolerance, ledger integration and timestamps.
- Explicitly does not authenticate sources, prove causality or establish global model validity.

## ADGI 1.0-alpha.4
- Added verified episodic experience retrieval.
- Added guarded plan transfer: recalled action sequences are reconstructed under the current initial state and DSL, then independently replay-verified.
- Run history now records the source DSL and experience-reuse metrics.
- Added tests for valid recall, rejection of unverified/unknown actions, and reconstruction against the current initial state.

## ADGI 1.0-alpha.3
- Added runtime declarative operator registry.
- Added independent source-level reference interpreter and trace checking.
- Added bounded multi-candidate plan synthesis.
- Added a second Boolean-state example.

## ADGI 1.0-alpha.5
- Added bounded constant-integer-delta operator induction from observed state transitions.
- Added held-out validation; inconsistent training patterns and held-out counterexamples are rejected.
- Added CLI `python -m adgi.induce` and runnable observation/counter examples.
- Demonstrated that an induced operator can be registered into a new problem, searched, and independently verified.
- Added 4 induction tests; full suite now has 24 tests.

## ADGI 1.0-alpha.6
- Added persistent cognitive state ledger for evidence, claims, provenance, dependencies, and event history.
- Added validation guards requiring evidence and validated dependencies.
- Evidence revisions and upstream claim downgrades invalidate dependent claims transitively to `unknown`.
- Added evidence independence-group reporting and cognition CLI.
- Added 6 cognitive-state tests; full suite now has 30 tests.


## ADGI 1.0-alpha.7
- Added positive finite per-operator costs to the DSL (default cost 1).
- Added uniform-cost search alongside breadth-first search.
- Candidate synthesis supports cost-ordered exploration; runtime selects according to the declared search objective.
- Independent source-level replay recomputes cumulative cost and rejects a forged or inconsistent reported plan cost.
- Added a contrasting example where the fewest-step plan is not the least-cost plan.

## ADGI 1.0-alpha.8
- Added a conservative deterministic natural-language modeler for a bounded integer-counter problem family.
- Generates a candidate DSL only when initial value, fixed step, direction, and target are explicit and arithmetically compatible.
- Preserves source text, recognized family, assumptions, and an explicit human-confirmation flag.
- Rejects unsupported, contradictory, or unreachable descriptions instead of silently guessing.
- Added end-to-end tests from Chinese text to DSL compilation, planning, and independent verification.

## 1.0-alpha.9
- 扩展自然语言建模：支持两个整数变量按固定步长同步变化。
- 加入到达步数一致性、方向冲突和不支持表达拒绝机制。
- 新增端到端测试：自然语言输入 -> DSL -> 搜索 -> 独立验证 -> 最终状态。


## 1.0-alpha.10
- 扩展 Problem DSL：新增 `invariants` 状态不变量，初始状态必须满足不变量，每个候选动作转移后也必须满足。
- 独立源级验证器逐步重放时重新检查不变量，不信任搜索器的编译执行结果。
- 自然语言建模器新增双变量“可选择动作”模板，可在 `increase_x` 与 `increase_y` 等独立动作之间搜索。
- 支持显式 `x+y<=N` 状态约束；约束违反的动作不会进入搜索状态图。
- 对未明确同步还是二选一的双变量描述拒绝建模并要求澄清。
- 修复 DSL 编译器中操作闭包绑定错误，恢复不同操作各自的转移语义。
- 新增 4 项测试；完整测试套件 44 项通过。


## 1.0-alpha.11
- 新增 `model_candidates()` 与 `--candidates` 命令行模式。
- 对一种明确支持的双变量歧义表达，分别生成“每步同步更新”与“每步选择一个动作”两套竞争性问题模型。
- 每个候选模型均独立经过 DSL 编译校验，并保留原始输入、解释类型、假设和人工确认标记。
- 对不满足模型约束的解释记录拒绝原因；不得因候选内部可执行而自动认定其符合原文意图。
- 新增 3 项测试；完整自动化测试 47 项通过。


## 1.0-alpha.12
- 新增有限变量关系归纳模块 `adgi/relation_induction.py`。
- 从整数状态观察中枚举两变量和恒定、差恒定及大小关系候选。
- 使用留出状态逐项验证；反例会拒绝候选，并保留检查记录与拒绝原因。
- 新增 `examples/relationship_observations.json` 与关系归纳 CLI。
- 新增 4 项测试；完整自动化测试 51 项通过。
- 明确边界：有限模板枚举，不是开放式关系发现；候选不自动升级为事实。


## 1.0-alpha.13
- 扩展关系归纳假设空间：对 3—4 个整数变量枚举有界系数的仿射不变量（系数绝对值默认不超过 2，可配置 1—3）。
- 使用规范化的原始整数系数向量，减少等比例表达式重复；候选仍需通过独立留出状态检查。
- 新增 `--ledger`：将观察数据登记为证据，将通过留出检查的关系登记为 `candidate` 认知项，不自动升级为 `validated`。
- 认知账本记录证据来源与独立性分组；证据修订仍可触发下游认知项失效。
- 新增三变量关系示例与反例测试；完整自动化测试 55 项通过。
- 边界：仅限 3—4 变量、整数系数有界的线性等式假设类；留出样本通过不等于普遍规律证明，也不代表因果关系。

## 1.0-alpha.14
- 新增 `adgi/relation_reasoning.py`：使用精确有理数运算组合显式输入的仿射等式，不使用浮点近似。
- 支持从多个线性关系推导可证明的线性组合，并对用户提出的目标关系判断是否由前提必然推出。
- 增加关系组一致性检查；若方程组推出 `0 = 非零常数`，报告关系组不一致，但不擅自判断哪条来源关系错误。
- 增加跨问题关系迁移检查：目标场景必须提供匹配变量的观察状态，逐条检验关系；有限观察通过不等于普遍迁移证明。
- 新增 5 项测试与关系组合示例。该模块是有限范围的精确线性代数推理，不是任意知识推理或现实规律验证。

## 1.0-alpha.15
- 新增 `adgi/question_generation.py`：从显式仿射关系集合自动生成有界的证明型问题，包括单变量定值、两变量和/差是否可确定。
- 每个可推出答案均提供精确有理数线性组合证明及来源关系 ID；无法推出时明确标记 `not_determined_by_current_relations`，不猜测答案。
- 新增关系冗余分析：逐条移除关系，判断其是否可由其余关系推出，并保留推导系数。
- 对不一致关系集停止生成答案，避免从矛盾前提出发输出任意结论。
- 新增 4 项测试，覆盖定值推导、欠定判断、冗余识别和矛盾拒绝。
- 边界：问题生成范围限于变量定值与两变量和/差；不代表开放式自主问题发现、因果发现或通用定理生成。


## 1.0-alpha.16
- 新增 `adgi/active_exploration.py`，从显式仿射约束中识别当前无法唯一确定的变量与线性形式；可推出的量附带精确证明来源。
- 新增探索问题排序，评分项为不确定性、变量影响范围和结构成本代理值，权重可配置并输出计算解释。
- 新增竞争性仿射模型区分实验，在明确给定的有限整数域内穷举寻找预测差异见证；明确标注为模拟输入而非现实证据。
- 新增 9 项测试，覆盖未知识别、已确定量排除、评分稳定性、模型区分、有限域无见证边界、非法域与矛盾前提。
- 边界：仅限显式线性关系和有限整数域；启发式排序不是客观价值判断，有限域无见证不证明全域等价。

## 1.0-alpha.17
- 新增 `adgi/exploration_loop.py`，把有限域竞争模型区分扩展为可追溯的“实验方案提出 -> 外部观察提交 -> 假设重新评估”闭环。
- 方案阶段只提出候选输入与模型预测，明确标记 `proposal_only_no_observation_yet`；不会自行制造观测值。
- 观察提交要求提供观察值与来源，使用精确有理数比较各模型预测，并将观察写入认知账本。
- 单点吻合的模型仅标记为 `conditional`，不升级为普遍验证；单点矛盾可反驳该确定性模型在该点的预测。
- 每条模型评估均绑定证据 ID、实验 ID 和认知事件历史；证据修订可触发既有认知账本的依赖失效机制。
- 新增 6 项测试；完整自动化测试 79 项通过。
- 边界：当前只支持有限整数域上的显式仿射竞争模型；观察由外部提供，系统不负责传感器真实性鉴定、实验执行或因果推断。

## ADGI 1.0-alpha.18
- 新增 `adgi/model_revision.py`：从显式仿射假设出发，在用户声明的有限编辑集合内生成邻近候选模型，并用全部外部观察逐项筛除不一致候选。
- 支持模型竞争集分裂（按观察一致性保留多个候选）与严格等价合并（仅当仿射系数和常数项完全相同时合并，不以有限样本上的巧合相等代替全域等价）。
- 输出每次系数/常数项修改的来源、编辑幅度、观察来源、假设和限制；候选模型不会自动升级为已验证知识。
- 可选写入认知账本：观察作为证据，修订模型作为 `candidate` 主张；支持依赖既有认知主张，后续证据修订可触发下游失效。
- 新增 7 项模型修订测试；完整自动化测试 86 项通过。
- 边界：当前只支持确定性仿射模型、单参数有限步长修改；这是有界模型修补/假设搜索，不是开放式理论创造，也不能证明模型在观察域之外正确。

## 1.0-alpha.19
- 新增 `adgi/structure_revision.py`：在明确的有限增量集合中生成多参数联合修改的仿射候选，支持最多 4 个参数的联合编辑，并设置候选数量上限。
- 新增单阈值、双分支分段仿射候选：阈值由观察样本中相邻取值的中点产生，分支模型来自受限仿射候选池。
- 使用精确有理数对所有输入观察逐项核验；保留不一致候选的反例明细。
- 新增透明的候选复杂度代理分并按复杂度排序；明确该分数不是统计学模型选择准则。
- 新增结构修订示例和 5 项测试，覆盖联合参数修改、分段结构识别、精确分数、非法变量和搜索边界。
- 边界：仅限有界仿射编辑与单阈值双分支结构；有限样本一致不证明全域正确或因果关系，也不等于开放式理论创造。


## 1.0-alpha.20
- 新增 `adgi/representation_reconstruction.py`：当基础线性特征无法解释观察时，在声明的有限特征语法中搜索扩展表示。
- 支持单变量平方与变量两两乘积特征，采用精确有理数高斯消元。
- 对候选逐条重算观察预测，记录拒绝原因、特征系数、复杂度代理分数和来源。
- 明确区分唯一可识别与欠定表示；欠定结果不会被伪装成唯一模型。
- 新增合成示例及 8 项测试；完整自动化测试 99 项通过。
- 边界：仅在有限声明的特征语法中搜索；有限样本一致不证明普遍性、因果性或外推有效性。

## 1.0-alpha.21
- 新增 `adgi/representation_validation.py`：显式训练/留出分离，对有限特征表示候选执行精确有理数拟合与留出预测。
- 训练集欠定候选不再任意选系数，而是标记并跳过；留出反例会降低候选表现，不一致模型不会被宣称泛化成功。
- 候选按留出匹配数优先、声明复杂度其次排序；保留并列候选，不强行选择唯一表示。
- 新增 `examples/representation_validation.json` 和 8 项测试。
- 全套测试 107 项通过；边界明确：有限留出检验不证明全域真理、因果或现实迁移。


## ADGI 1.0-alpha.22
- 新增 `adgi/context_transfer.py`：对源情境与目标情境执行保守的迁移兼容性评估。
- 显式检查变量语义与单位；语义缺失/不一致或单位缺失/不一致时拒绝迁移，不擅自猜测映射或换算。
- 在兼容前提下映射源模型参数，并使用目标情境观察检查参数能否直接复用；样本不匹配时拒绝直接参数迁移，但不把公式结构误判为已验证。
- 目标证据不足时保持 `unverified`；所有成功匹配也只表示在给定样本上匹配，不升级为全域验证。
- 新增跨情境迁移示例和 6 项测试；完整自动化测试 113 项通过。
- 边界：仅支持声明式一一变量映射与线性模型；语义/单位标签由调用者提供，尚无自动单位换算、机制识别、因果迁移或开放式跨领域学习。

## ADGI 1.0-alpha.23
- 新增 `adgi/transfer_diagnosis.py`：在跨情境语义/单位门禁通过后，对目标情境数据执行有界表示重建，辅助归因迁移失败。
- 区分参数变化候选、扩展结构候选、多个解释竞争、证据不足，以及当前有限表达语法无法解释等状态。
- 结构候选只统计新增特征具有非零系数的唯一可识别表示，避免把“增加了但系数为零的特征”误报为结构变化。
- 输出源模型参数、目标样本拟合、候选表示、数据来源和明确的推断边界。
- 新增参数变化与平方结构变化示例，以及 5 项测试；完整自动化测试 118 项通过。
- 边界：这不是因果机制识别；只在有限线性/平方/两两乘积特征语法内搜索。有限样本拟合不能证明全域规律，语义和观察来源仍由调用者声明。

## ADGI 1.0-alpha.24
- 新增 `adgi/experiment_design.py`：从 alpha.23 的竞争性迁移解释中提取不同候选方程，在声明的有限输入网格中寻找预测分歧较大的新观察状态。
- 输出候选方程、各候选预测、分歧幅度、网格范围、是否超出既有观察范围，以及明确要求外部执行和测量的协议。
- 支持显式设置网格密度、搜索上限、输出数量和外推范围；无至少两个不同候选模型时不伪造区分性实验。
- 新增多变量竞争模型示例和 5 项测试。
- 边界：最大预测分歧只是有限网格启发式，不是期望信息增益；系统不执行实验、不采集或认证现实数据，也不推断因果机制。

## 1.0-alpha.26
- Added bounded finite floating-point state variables to the core Problem DSL.
- Added multiplication, division, and absolute-value expressions; retained strict finite-number and bounds checks.
- Extended independent source-level replay to validate float transitions.
- Added float-control example and regression tests.
- Explicit limitation: this remains bounded finite-state search with exact Python-float state identity, not a continuous optimizer, numerical-analysis suite, or proof of general intelligence.

## 1.0-alpha.27
- 新增 `adgi/discovery.py`：从有限符号特征语法自动生成候选特征，并使用精确有理数 RREF 直接求解未知系数，不再依赖预设系数网格。
- 新增秩、自由参数与残差自由度诊断；训练集欠定和零残差自由度拟合不会被升级为可靠发现。
- 新增留出数据验证；留出失败的候选不进入可靠发现结果。
- 新增单变量分段仿射动态规划，按最少段数选择，并显式标注两点段缺乏内部冗余。
- 新增 A–G 合成数据集及发现模块测试。
- 边界：特征语法仍有限；精确十进制解析不等于测量精度建模；不支持噪声/容差拟合、区间算术、因果推断或开放式符号回归。

## 1.0-alpha.29
- 新增 `discover_robust()`：在有限特征语法内枚举受上限约束的单点/双点异常观测假设；不修改、不删除原始数据。
- 异常点候选只从训练集残差中产生；留出集不参与异常点选择，且必须通过同一显式绝对容差验证。
- 只有当保留训练集拟合具有正残差自由度、所有保留点在容差内、被排除点在容差外、留出集全部通过时，才报告候选解释。
- 同时保留基线拟合结果、候选模型、疑似观测预测误差、训练/留出来源、子集搜索上限和明确解释边界。
- 新增 `--robust`、`--max-outliers`、`--max-subsets` CLI 参数，以及含一个异常观测的合成样例和 6 项测试。
- 边界：偏离模型不等于测量错误；也可能是遗漏变量、结构变化或新机制。结果仅为数据质量竞争假设，不构成异常点确证，不自动清洗数据；方法是有界子集枚举与既有最小二乘拟合的工程组合，不是原创鲁棒统计算法。


## ADGI 1.0-alpha.30
- Added `discover_affine_intervals()` for exact-rational feasible parameter regions of the single-variable affine model `y=a*x+b`.
- Converts fixed absolute-tolerance observations into paired linear inequalities and enumerates feasible boundary intersections to derive exact slope/intercept projection ranges.
- Separates unique parameter pairs, feasible regions, infeasible observations and unidentifiable inputs; holdout data is excluded from region construction and assessed separately.
- Added a reproducible example and 10 focused tests.
- Explicitly documents that marginal parameter ranges are projections, not a Cartesian feasible box, and per-holdout interval overlap is not joint-parameter validation.
- Boundary: single variable, affine model, fixed absolute tolerance; not probabilistic confidence intervals, arbitrary-dimensional polyhedral inference, causal discovery or an original mathematical algorithm.


## ADGI 1.0-alpha.31
- 新增 `adgi/active_experiment.py`：直接读取 alpha.30 的精确仿射参数可行区域，在调用者声明的有限整数域中，按可行区域顶点预测跨度选择下一次观察候选。
- 自动排除已观测输入，报告候选预测上下界、分歧跨度、训练范围外推状态及距离；不把最大预测跨度称为信息增益。
- 新增外部观测接入：要求唯一观测 ID 和非空来源标签，复制数据后追加观测并重新计算可行区域；不修改原始输入。
- 新增 8 项测试、设计示例和观测接入演示；完整测试套件 183 项通过。
- 边界：单变量仿射模型、固定绝对容差、有限整数候选域；设计分数不是概率或期望信息增益，建议不是现实观测，来源标签不构成认证。

## ADGI 1.0-alpha.32
- Added `adgi/experiment_cycle.py`, an auditable multi-round lifecycle joining exact affine feasible-region analysis, finite-domain observation design, externally supplied measurement ingestion and region recomputation.
- Requires explicit measurement status, timestamp, output unit, source, method, independence-group label and record reference; simulated/proposed records are rejected.
- Preserves input cycle objects and appends round/event records; reports provenance metadata and explicitly marks source authentication as not performed.
- Adds computational stop conditions for unique parameter pair within the assumed model, inconsistent observations, no discriminating candidate in the declared domain and configured round limit.
- Adds CLI start/ingest commands and a synthetic lifecycle fixture.
- Does not execute experiments, authenticate sources, prove statistical independence, infer causal structure or establish real-world law validity.

## ADGI 1.0-alpha.33
- Added `adgi/structure_competition.py` to separate bounded candidate generation from independent holdout evaluation.
- Generates affine parameter edits and one-threshold/two-branch piecewise-affine structures using training observations only; holdout IDs are checked for overlap and never passed into the candidate generator.
- Evaluates every training-consistent candidate on the untouched holdout set with exact rational arithmetic; retains holdout counterexamples and ranks survivors by mismatch count, transparent complexity proxy and stable ID.
- Distinguishes affine parameter candidates from piecewise structure-change candidates and reports no-survivor, one-survivor and multiple-survivor outcomes without asserting global truth or causality.
- Adds a reproducible piecewise-structure example and 10 focused tests; full suite: 204 tests passed.
- Boundary: finite affine edits and one-threshold piecewise-affine candidates only; exact consistency, holdout survival and a single survivor do not prove a unique real-world law. This is a bounded engineering integration of an existing candidate generator and holdout validation, not a new general-purpose model discovery algorithm.

## ADGI 1.0-alpha.35
- Added `adgi/nonlinear_expansion.py`: bounded feature expansion using squares and pairwise products of already observed variables.
- Feature generation uses training observations only; holdout data are transformed only after the feature grammar is fixed, then evaluated by the existing independent structure-competition engine.
- Requires globally unique observation IDs, explicit source fields, complete variable states, and caller-visible feature/candidate caps; rejects generated-name collisions.
- Adds a reproducible quadratic example and focused tests for square recovery, holdout separation, feature caps, empty grammar, and non-causal interpretation.
- Boundary: no latent-variable discovery, arbitrary symbolic regression, continuous coefficient solving, noisy-data tolerance, causal inference, or proof of a universal law. This is bounded feature engineering combined with existing candidate search and holdout checks, not a new general discovery algorithm.

## 1.0-alpha.36
- 扩展 `adgi.nonlinear_expansion.expand_nonlinear()`：新增 `max_joint_edits`，允许在受限上限内同时调整多个生成特征系数，而非每次只启用一个非线性项。
- CLI 新增 `--max-joint-edits`；默认值仍为 1，保持 alpha.35 调用行为兼容。
- 新增双变量合成实验 `y=x²+z²`：单项编辑无法通过，双项联合编辑找到候选，并通过独立留出集。
- 新增 2 项测试；完整自动化测试 216 项通过。
- 边界：仍是平方与两两乘积的有限特征语法；联合编辑受限，系数仍来自有限增量集合；候选留出通过不证明因果或全局规律。

## 1.0-alpha.37
- 新增 `adgi/model_diagnostics.py`：对留出验证后的候选模型计算透明的复杂度代理（非零变量项数 + 非零常数项），并列出零系数冗余项；只用于排序，不将简单模型认定为真实模型。
- 新增有限探测域分析：在调用者显式提供的候选状态上比较模型预测，报告最大预测跨度位置；该跨度不是信息增益、概率或现实可执行实验建议。
- 新增有限域等价分组：仅当模型在全部已提供探测状态上预测一致时归组，明确不推断全局数学等价。
- `expand_nonlinear()` 现可接收 `diagnostic_states`，并把模型诊断结果集成到输出；CLI 新增 `--diagnostic-domain`。
- 新增 5 项测试；完整自动化测试 222 项通过。
- 边界：当前诊断器只支持仿射候选记录；复杂度代理粗糙；探测域的物理可行性由调用者负责；不自动选择唯一真模型，不做因果判断。

## 1.0-alpha.38
- Added `adgi/adaptive_representation.py`: residual-guided prioritization of an explicit bounded composite feature grammar (pairwise sums, differences, ratios, squared sums and squared differences).
- Fits candidates using training observations only, rejects underdetermined fits, then evaluates against caller-designated untouched holdout observations.
- Reports residual-covariance proposal signals, undefined ratio exclusions, candidate limits, complexity and explicit limitations. Residual association is not treated as causal evidence.
- Added a release-level integrated validation matrix covering seven distinct problem families: numeric planning, Boolean planning, nonlinear feature discovery, composite representation discovery, context transfer, competing-model discrimination, and cognitive dependency invalidation.
- Added `adgi/system_validation.py`, `VALIDATION_MATRIX.md`, and `ARCHITECTURE.md`; one command produces a consolidated acceptance report rather than a separate repeated script per feature.
- Corrected holdout isolation: features undefined only on holdout data are no longer pruned before candidate evaluation; they remain candidates and fail at the holdout stage. Added a regression test for this leakage boundary.
- Full acceptance matrix: 7/7 cases passed. Full unit suite: 231/231 tests passed.
- This is adaptive search within a declared finite grammar, not open-ended invention of arbitrary representations.

## 1.0-alpha.39 — Unified Workflow Runtime
- Added `adgi/runtime.py`, a declarative orchestration layer that dispatches finite-state planning, adaptive representation discovery, model competition and cross-context transfer through one ordered workflow contract.
- Added task dependency validation, duplicate-ID rejection, sequential execution, per-task failure isolation and dependency-based skipping. Inputs are JSON data; no user code, `eval`, `exec` or dynamic imports are run.
- Each successful computational task records its output as evidence and creates a **conditional** cognitive claim. The runtime never promotes its own outputs to `validated`; all evidence generated in one run shares one independence group.
- Added a four-domain end-to-end workflow example and runtime tests for successful orchestration, failure isolation, dependency enforcement, duplicate identifiers and non-self-validation.
- Expanded the release acceptance matrix from seven to eight distinct cases by adding the unified runtime workflow.
- Boundary: orchestration is not autonomous goal invention; task types and their input schemas remain explicitly declared. The runtime sequences existing bounded engines and records provenance; it does not prove real-world truth, source authenticity, statistical independence or general intelligence.

## 1.0-alpha.40 — 闭环自主发现任务

- 新增 `adgi/autonomous_discovery.py`：把有限表示发现、固定留出验证、竞争假设预测、有限域主动探测、外部观测接入、再发现串成多轮研究任务。
- 探测点按留出幸存模型之间的最大预测分歧选择；该分歧是确定性启发式，不宣称为概率或信息增益。
- 外部反馈必须提供唯一观测 ID、完整变量状态、数值结果和来源说明；反馈只进入训练数据。
- 原始 holdout ID 集合在整个任务中保持不变，防止反复迭代时把测试集偷偷并入训练集。
- 每轮发现结果写入认知账本，声明保持 `conditional` 或 `unknown`，不自动升级为真实知识。
- 新增 10 项针对闭环、反馈、留出隔离、模型分歧、输入校验和认知账本的测试。
- 明确边界：系统不会执行物理实验、采集现实数据或认证数据来源；表示语法仍是有限显式语法。
- 将 `autonomous_discovery_mission` 注册为统一运行时正式任务类型；新增 alpha.40 五任务工作流，将规划、表示发现、模型竞争、迁移诊断和闭环实验放入一次运行。
- 集成验收矩阵扩展为 9 类；新增统一运行时对闭环任务的端到端验收。
- 主动探测建议增加训练范围诊断，明确标记外推状态及每个变量的训练区间，避免把高分歧外推点误读为低风险实验。


## 1.0-alpha.41
- Added finite-domain problem formulation and constraint reasoning.
- Added safe expression validation, exhaustive bounded search, ambiguity preservation,
  resource-limit Unknown status, and independent solution replay.
- Integrated the solver as a first-class unified-runtime task type.
- Added a standalone problem fixture, end-to-end workflow, and dedicated tests.


## 1.0-alpha.42 — Safe Text-to-Problem Formulation
- Added `adgi/text_formulation.py`: compile a constrained mathematical text grammar into the finite-domain problem IR. Supports arithmetic expressions, equality/inequality comparisons, semicolon/newline-separated constraints, and Chinese punctuation normalization.
- Requires explicit finite variable domains; the system does not guess ranges or silently invent missing variables. Unsupported syntax, chained comparisons, unknown variables, function calls and attribute access are rejected.
- Added first-class runtime task `text_problem_formulation`, end-to-end workflow fixture, six focused tests, and an eleventh integrated acceptance case.
- Boundary: this is safe parsing of a deliberately small mathematical constraint language, not unrestricted natural-language understanding; units, quantifiers, causal semantics, implicit assumptions and free-form prose remain unsupported.


## 1.0-alpha.43 — 自主语义形成实验原型

- 新增 `adgi/semantic_formation.py`：从配对语言 token 与世界事实的多上下文观察中推断候选词项落地。
- 不预置实验 token 的词典映射；通过跨上下文事实交集形成候选意义。
- 对多候选意义保留歧义，对无稳定证据或未见 token 保持未知。
- 对未见过的 token 组合执行组合语义留出测试。
- 新增 `examples/semantic_formation_seed.json` 与 7 项专项测试。
- 集成验收矩阵增加第 12 项：不透明 token 语义形成与组合泛化。
- 边界：该原型不具备开放领域自然语言理解能力，不推断词序、句法或现实世界真值。

## 1.0-alpha.44

- 新增 `adgi/relational_semantics.py`：从不透明词项与配对事件观察中联合归纳词项落地和位置—角色语法。
- 新增 `examples/relational_semantics_seed.json`：包含角色交换、未见组合和未知词留出测试。
- 新增 8 项专项测试；集成验收增加关系角色归纳与角色交换检查。
- 明确边界：仅为受控三词及物事件实验，不是开放域自然语言理解。


## 1.0-alpha.45

- 新增 `adgi/semantic_operators.py`：从配对的肯定/否定事件观察中归纳不透明的单一否定标记及其前缀/后缀位置。
- 新增 `examples/semantic_operator_seed.json`：覆盖新组合迁移、否定极性、未知词和冲突极性测试。
- 新增 `tests/test_semantic_operators.py`：验证算子归纳、极性作用域、组合迁移、未知拒绝和冲突处理。
- 集成验收矩阵增加对照式否定算子归纳测试。
- 能力边界：受控单标记否定实验，不代表开放域自然语言理解。

## 1.0-alpha.46 — 自主发现二元组合语义（受控实验）

- 新增 `adgi/semantic_composition.py`：从不透明连接标记及四种布尔输入组合的对照样本中归纳二元真值函数。
- 新增 `examples/semantic_composition_seed.json`：以 `za` 为未知连接标记，样本覆盖完整真值表；留出样本检验新事件组合、方向不对称、未知词和未知连接标记。
- 新增 `tests/test_semantic_composition.py`：10 项专项测试，覆盖唯一归纳、方向性、组合迁移、未知值、冲突证据、样本不完整及输入校验。
- 集成验收新增 `binary_connective_truth_table_induction`，总计 15 项。
- 严格边界：组件命题真值由外部提供；系统归纳的是受控二元真值函数，不是从自然语言中自动发现完整条件句句法，也不验证现实世界命题真假。


## 1.0-alpha.49 — 无监督序列语法归纳（受控实验）

- 新增 `adgi/grammar_induction.py`：从无标注 token 序列中归纳重复片段规则。
- 使用 MDL 启发式成本约束规则引入，避免无收益的任意压缩。
- 训练/留出严格分离，新增跨序列覆盖评测。
- 新增 12 项专项测试及第 18 项集成验收。
- 明确边界：分布重复不等于句法或语义，当前是贪心近似，不宣称全局最优。

## ADGI 1.0-alpha.50 — 语言与外部状态的弱 grounding

新增 `adgi/grounded_learning.py`：从未标注语义角色的表达序列与独立的 before/after 环境状态观察中，学习 token—状态变化的分布关联；使用 token 出现/未出现的变化率差异形成候选关联，支持留出组合预测、未知词不猜测、显式反馈后重拟合，以及候选模型分歧驱动的有限主动探针选择。统一接口可用于不同状态域，不为灯、门或电机写独立规则。

新增数据 `examples/grounded_event_learning_seed.json` 与 14 项专项测试。集成矩阵增加语言—世界弱 grounding 与主动探针验收。

**边界：**该模块学习的是关联而非因果；依赖外部提供的状态观测和空格分词；不推断词序、句法角色、否定、交互效应或自由文本含义。主动探针是在给定候选集合和候选模型上的信息分歧/成本启发式，不是全局最优实验设计。它是 grounding 研究的可运行基线，不代表自然语言理解已经解决。

## 1.0-alpha.51 — 因子干预 grounding 与组合效应识别
- 新增 `adgi/causal_grounding.py`：在显式声明随机分配的平衡因子实验中，估计不透明 token 因子对数值状态变化的主效应与二阶交互效应。
- 采用完整 factorial block 检查、最小二乘设计矩阵秩检查、训练/留出实验 block 隔离；支持多个数值结果变量。
- 新增合成实验 `examples/causal/factorial_grounding_seed.json`，包含双 token 主效应及非加性交互，独立 holdout block 检验跨实验块预测。
- 新增 14 项专项测试，覆盖主效应、交互、控制组、留出隔离、协议缺失、非随机试验、不完整因子设计、block 泄漏、未知 token、非数值结果及重复 ID。
- 集成验收增加第 20 项因子干预 grounding。
- 严格边界：随机化协议由数据声明，学习器不审计随机化是否真实执行；因果解释依赖一致性、无干扰、无携带效应、测量可比及模型阶数充分等假设。识别的是受控协议中 token-presence intervention 的效应，不证明自然对话中的词义或因果力量。

## 1.0-alpha.53

- 新增显式静态能力注册表 `capability_registry.py`，将 33 项既有能力统一注册为 declarative runtime task；涵盖语言语义、grounding、干预效应、关系归纳、模型竞争/修订、主动实验设计与有限自然语言建模等。
- 新增 `alpha53_semantic_grounding_suite.json`，用一条 workflow 串行调度 9 个不同的语义/grounding 子系统，所有结果统一写入认知状态与 assurance 留痕。
- 新增 `architecture_audit.py`，使用 Python AST 构建静态 import graph，报告运行时入口可达模块、未触达模块、独立兼容 CLI、`main()` 数量与审计边界。
- 新增 `python -m adgi audit`、能力注册表公开 API `describe_capabilities()` 和架构审计 API `audit_architecture()`；公开包 API 同时导出 D/C/T kernel 函数。
- 将实验循环、探索循环、受限自然语言建模和更多语义/结构模块接入统一 runtime；原有独立模块 CLI 保留兼容。
- 集成验收增加第 22 项架构与能力注册验收；新增能力注册测试。
- 边界：注册可调度不等于算法本身已统一或达到开放域智能；AST import reachability 不等于语义数据流覆盖；三个 legacy CLI 和低层 kernel 仍作为独立兼容/库接口，不伪装成 runtime task。


## ADGI 1.0-alpha.54 — 可恢复证据门控认知控制器

- 新增 `adgi/cognitive_controller.py`：将预先写死的 `feedback_batches` 改为持久化、可暂停、可恢复的研究控制器。
- 控制器启动后自主分析当前候选并提出一项有限域区分实验；无区分性候选时安全停止，不虚构实验。
- `resume` 只接受与当前提案状态精确匹配的外部观察，并校验观察 ID 唯一、数值可精确解析、来源说明非空。
- 每次观察吸收后重新发现候选，记录假设集合增删、实验历史、下一项提案；固定 holdout ID 与 holdout 行通过 SHA-256 指纹保护，新观察仅进入训练集。
- 加入轮数预算、探针去重、原子状态写入、状态查询；已存在的控制器状态不会被静默覆盖。
- 新增 `python -m adgi research start|resume|status` 和公开 Python API。
- 新增 8 项控制器专项测试及第 23 项集成验收。
- 严格边界：控制器不会执行现实实验或生成测量值；source 字段只是来源声明，不是来源认证；候选发现仍受有限语法、有限探针空间和现有发现算法限制。

## 1.0-alpha.55

- 新增 `adgi.chinese_nl`：支持有界中文数学/约束语言编译，中文变量名、常用中文数词、算术表达式、比较关系、并列约束和显式范围约束；输出结构化问题并交给有限域求解器。
- 新增 `adgi.operator_programming`：支持 JSON 声明用户算子、参数、表达式、中文标识符、嵌套算子组合、静态校验和有资源上限的安全执行。
- CLI 新增 `understand-zh`、`operator validate`、`operator run`。
- 新增中文理解与算子编程的独立测试和集成验收。
- 安全边界：不执行用户 Python；未知中文句式拒绝而非猜测；有限域由用户明确提供；该版本不宣称开放域中文理解或自动程序综合。
- 发布验收：483 项单元测试全部通过；32/32 项集成验收通过；compileall 通过；架构审计 66 模块、62 runtime 可达、4 个明确隔离的历史入口/基线、0 个未分类不可达模块、37 个 main 入口。


## ADGI 1.0-alpha.64 — 固定结构 OOV 评估协议

- 在中文跨度样例中增加可选 `skeleton_id`，保留原始句式 family 与骨架身份的区别。
- 数据集支持显式 `fixed_oov_ids`；要求探针 ID 唯一且属于固定 holdout、每条探针有骨架 ID、探针骨架不出现在完整训练池。违反条件立即拒绝运行。
- 新增固定探针 `skeleton_oov_span_f1`，所有学习曲线档位共享相同探针 ID；无人工骨架标注时返回 `None`。
- 保留字符 OOV 指标作为辅助诊断，并另报随当前训练子集变化的 `observed_skeleton_oov_span_f1`，避免把移动测试集误读为同一指标。
- 新增 3 项结构 OOV 专项测试：固定探针跨档位稳定、骨架泄漏拒绝、缺少骨架标签时不伪造分数。
- 边界：系统不自动推断骨架；骨架定义和探针金标准必须由标注者提供并版本冻结。现有示例语料未含骨架标签，因此不报告结构 OOV 性能。
- 验收：491 项单元测试、33/33 集成验收、compileall 通过。


## ADGI 1.0-alpha.65 — 结构泛化诊断与特征容量对照

- 固定结构 OOV 协议新增唯一骨架计数和 `min_fixed_oov_unique_skeletons` 多样性门；支持完整训练骨架参考清单，避免训练子集抽样导致 OOV 泄漏。
- 字符级感知机增加 12 特征基线 / 30 特征通用局部上下文配置；模型显式记录 feature profile 与特征数。
- Viterbi 解码改为 backpointer，避免每个候选转移复制完整路径；保持 BIO 合法性约束。
- 推理输出增加全 O 路径对照、top-2 合法路径、NEG 局部特征和转移分数；明确原始分数未校准。
- 新增 `evaluate_structural_probe`，逐条报告 flat-span 错误；新增 30 条结构开发探针、128 骨架清单、5,000 条语料资产和可复现实验脚本。
- 实测：同一 1,000 条分层训练子集、1,000 条 holdout、1 epoch 下，12/30 特征模型 holdout F1 为 0.9856/0.9882，固定结构 OOV F1 为 0.9182/0.9632，30 条结构开发探针 F1 为 0.3022/0.2625，exact 均为 0。
- 严格边界：语料为程序生成、非人工标注；30 条 gold 是扁平跨度而非句法树；POS 对照未运行；该探针是开发集，不是未触碰的最终测试集。

## ADGI 1.0-alpha.66 — 结构化学习修正与显式嵌套结构归纳

- 修复字符级结构化感知机更新：gold 路径特征使用 gold 前序标签，predicted 路径特征使用预测前序标签；旧实现把预测历史复用于两侧，会污染依赖前序标签的特征与转移权重。
- 增加低 margin 合法竞争路径更新：当 gold 路径已是 top-1 但与 top-2 的未校准分数差低于训练门槛时，执行 gold-vs-competitor 更新；模型记录训练目标和门槛。该 margin 仍不是概率校准。
- 增加保守结构支持门：结构跨度中超过一半字符未在训练中出现，或 NEG/CONJ 标记字符未见，输出 Unknown；ACTOR/OBJECT 实体槽允许字符变化。此规则降低结构 OOV 过度自信，但会牺牲部分合法新词/新构式召回。
- 修复样例 ID 校验，训练与留出 ID 在各自分区内必须唯一；显式空 skeleton_id 被拒绝。
- 新增 `adgi.nested_structure`：显式 parent_id 嵌套树校验、非交叉/严格包含约束、父标签与相对位置特征、层级区间动态规划解码、监督感知机训练、树节点 F1 与 exact-tree 评估。
- 嵌套训练强制要求至少一条真实 parent-child 边；仅有扁平跨度的 BIO 标注不得被静默升级为树结构监督。
- 嵌套结构能力接入静态 capability registry 与统一 runtime，任务类型为 `nested_language_structure_training` / `nested_language_structure_parsing`，并导出 Python 公共 API。
- 新增受控手工 toy treebank：4 条训练、2 条 holdout，每条 6 个节点，含 EVENT→PREDICATE→ACTION/OBJECT 层级。该夹具 holdout tree exact 为 1.0、node F1 为 1.0；只验证实现与协议，不是自然语言真实 benchmark。
- 新增全量合成语料容量复测脚本。5,000 条语料的 100/500/1,000/2,000/4,000 学习规模均固定同一 1,000 条 holdout；每档当前只运行一个确定性样本。1,000 条时比较 base/extended 特征，4,000 条 extended 因本轮运行时间限制未完成，明确标记 not_run。
- 修正包版本号从历史残留 `1.0-alpha.62` 更新为 `1.0-alpha.66`。
- 本版所有性能数字仍来自程序生成、非人工标注语料；不能据此推断开放域中文理解或 ADGI 通用智能。
- 新增 `adgi.annotation_audit`：只读检查 ID/text 重复、训练/留出精确文本泄漏、span/tree 标注结构、标签/句式覆盖、字符 OOV、固定结构 OOV 多样性与数据来源声明；接入统一 runtime `annotation_dataset_audit`。
- 数据审计发现原始 alpha.65 5,000 条数据存在 15 条跨训练/留出完全相同的文本，以及 56 个 split 内重复文本组。原始数据保留不改；另生成 `alpha66_5000_leakfree_dataset.json`，去重后为 3,943 条训练、980 条 holdout，跨 split 精确文本泄漏为 0、split 内重复文本为 0；70 条固定 OOV 探针和 26 个唯一骨架全部保留。
- alpha.66 容量复测改用无精确文本泄漏的派生集。单次固定抽样、1 epoch：100/500/1,000/2,000/3,943 条训练的普通 holdout F1 分别为 0.8765/0.9874/0.9889/0.9945/0.9918；固定结构 OOV F1 分别为 0.7692/0.9335/0.9195/0.9554/0.9316。每档只有一个 seed，不能报告方差或据此判断平台期。
- 同一 1,000 条训练 ID 下，base/extended 的普通 holdout F1 为 0.9889/0.9932，固定结构 OOV F1 为 0.9195/0.9771；3,943 条 extended 本轮因运行时间限制未完成，明确标记 `not_run`。
- 数据审计即使发现派生集无重复/无泄漏，也仍将其 `release_readiness` 标记为 blocked，因为语料明确是程序生成、非人工标注；不能将合成数据性能写成真实中文理解能力。

## 1.0-alpha.67 — Unsupervised repeated-chunk structure discovery

- Added `adgi/structural_grammar.py`: deterministic Re-Pair-style repeated-digram induction from raw token sequences. Training ignores span labels, parse trees, and gold annotations.
- Added bounded hierarchical chunk parsing, parent-child reconstruction, rule-expansion validation, cycle/depth/resource guards, model fingerprint verification, and heldout evaluation that can score parent-child edges.
- Added a 26-case controlled compositional benchmark: training contains six reusable opaque-token chunks in unique sentinel contexts; heldout recombines learned chunks into unseen pairings and supplies hierarchy gold only for evaluation.
- Added 20 training-order permutation checks and a no-rule baseline. This demonstrates a bounded repeated-chunk recombination result, not Chinese syntax, semantics, or arbitrary CFG induction.
- Registered the capability in the unified runtime and added `structure-discover train|parse` CLI commands.
- Preserved alpha.66 corpus and all previous release artifacts. The 5,000-row Chinese skeleton corpus remains explicitly synthetic and is not treated as hierarchical gold.

## 1.0-alpha.68 — Unsupervised positional variable-slot abstraction

- Added `adgi.abstract_patterns`: bounded raw-sequence window abstraction that distinguishes invariant literal anchors from variable positions. No labels, spans, POS tags, or parse trees are used during induction.
- Added heldout parsing/evaluation and model fingerprint checks; the target pattern `the [SLOT] greets [SLOT] today` is learned from 12 raw training sequences and accepts six unseen subject/object pairings.
- Added 20 training-order permutation checks, a no-pattern baseline, holdout-gold poisoning tests, and explicit split-pair disjointness checks.
- Registered `unsupervised_variable_slot_abstraction` in the capability registry and unified runtime; added `structure-discover abstract` CLI and public Python API.
- This is positional variable-slot abstraction on a synthetic benchmark, not semantic role induction, Chinese syntax understanding, or arbitrary grammar learning.
- Alpha.68 verification: 539 unit tests passed, 37/37 integrated validation cases passed, compile checks passed. Static audit: 70 modules, 66 runtime-reachable, four explicitly isolated historical/legacy modules, zero unclassified unreachable non-entrypoint modules, and 37 `main()` definitions.


## 1.0-alpha.70 -- Component slots, prediction-based scoring, and the marginal limit

- **Slots became predictable, not just matchable.** Every pattern now stores an empirical fill distribution per slot (`slot_fill_counts`). A slot can now say *what* belongs in it, which is the precondition for any reconstruction task.
- **Scoring moved from agreement to prediction.** `reconstruct_masked` masks one position and asks the pattern library to restore it, reporting top-1/top-3/MRR against a **unigram control**. Gold spans measure memory; reconstruction measures whether the model can say anything about an unseen position.
- **The slot ceiling is now measured, not assumed.** `slot_capacity_curve` sweeps `max_slots` and reports rules / holdout coverage / holdout span F1 / exact. On the new three-variable corpus the first exactly-reproducing ceiling is 3. At a ceiling of 2, coverage already reaches 1.0 while exact match is 0.0 -- which is precisely why coverage was never a valid acceptance criterion.
- **Full coverage no longer implies `accepted`.** `detect_pattern_conflicts` finds tokens asserted as a fixed anchor by one pattern and used as slot fillers by another. Bindings that rest on a disputed token are marked and downgrade the decision to `conditional` with reason `disputed_anchor_binding`. Every decision now carries a `decision_reason`.
- **Component slots (new module `component_patterns.py`).** A slot may consume 1..max_slot_width tokens, matched by bounded dynamic programming. Seeded from the flat abstraction, then a two-hypothesis search: keep the flat decomposition if one token per slot already covers the corpus, and only collapse adjacent slots into one wide component when the data is otherwise unexplainable. On `alpha70_component_slots.json` (fillers `the nara` / `beko`) the flat model never reaches exact at any ceiling while the component model reaches F1 = exact = 1.0.
- **Cross-rule slot identity (`unify_slots`).** Slot references are merged by fill-set Jaccard overlap, with an explicit over-merge diagnostic: when every slot collapses into one, or when a merged group spans patterns with no shared anchor vocabulary, the risk is reported as high/medium rather than hidden.
- New benchmarks, each answering one question: `alpha70_three_variable.json` (ceiling), `alpha70_component_slots.json` (variable-length fillers), `alpha70_correlation.json` (dependent slots).
- **Measured limit: the fill distribution is marginal, not conditional.** On `alpha70_correlation.json` the agreement marker is a deterministic function of the subject. Masking the marker, the model puts the correct token in its top-3 (candidate-set narrowing works) but reaches **top-1 = 0.0 against a conditional ceiling of 1.0**, because no slot is conditioned on another. This is the concrete gap to close next; it is not a tuning problem.
- Verification: 572 unit tests, 41/41 integrated acceptance cases, compileall clean, 20-shuffle fingerprint stability for both flat and component models.

## 1.0-alpha.69 — Deterministic slot abstraction and independent composed-slot benchmark

- Canonicalized learned rule ordering and model identity: the fingerprint now hashes canonical learned patterns and method scope, not training IDs or row order. Twenty shuffled training orders produce one fingerprint.
- Added strict redundancy pruning: a broad supported abstraction suppresses narrower compatible patterns and shorter fragments already explained by it. The alpha.68 fixture contracts from 37 candidate patterns to one dominant two-slot abstraction.
- Promoted slot bindings to first-class predicted spans. Evaluation now scores the sentence span and explicit slot spans rather than only the outer match.
- Made `status` genuinely three-way: `accepted` for complete token coverage, `conditional` for partial structural coverage, and `unknown` when no pattern matches. Low coverage and reordered inputs no longer silently inherit a conditional success.
- Added `alpha69_composed_slots.json`: three training pairings support a two-slot composed pattern; holdout includes a seen pairing and an unseen pairing of individually observed fillers. Gold is independently specified as sentence plus two slot spans.
- Added a 10,000-sequence synthetic scale stress run. It induced one seven-token two-slot pattern and accepted two unseen fillers. This is a throughput/stability stress test, not a real-language scale benchmark.
- Explicitly not claimed: recursive grammar induction, semantic role equivalence, cross-generator migration, or performance on 10,000 real sentences.
- Alpha.69 verification: 544 unit tests, 38/38 integrated validation cases, and compile checks pass.
