# Dynamic-capacity router mechanics contract

**Status:** implementation contract for the mechanics pilot only. It is not a training result and does not select a production architecture.

## 1. Why this contract is needed

The learning protocol names a learned router and a discrete capacity decision, but a confirmatory run cannot begin while the hard-routing rule, gradient estimator, and exact budget rule remain unspecified. This document freezes one pilot candidate so implementation tests do not silently change the algorithm.

The pilot isolates capacity assignment. It does not claim a speedup: the first implementation may use dense masked arithmetic to test semantics and gradients.

## 2. Shared coordinate basis and capacity levels

Let the shared maximum FFN representation width be R, with R divisible by four. All arms use the same learned input/output basis and the same maximum FFN parameter shapes.

Use three dynamic capacity levels:

- low: R/4 active coordinates;
- middle: R/2 active coordinates;
- high: 3R/4 active coordinates.

The full-width A0 reference uses R coordinates and is not part of the dynamic router's quota distribution.

Within this first experiment, active coordinates are a nested prefix of the learned shared basis. This deliberately tests capacity amount, not arbitrary coordinate-subset discovery.

## 3. Exact batch budget

For N valid token positions in a batch, assign:

- floor(N/2) positions to low capacity;
- floor(N/2) positions to high capacity;
- if N is odd, the one remaining position to middle capacity.

The sum of active coordinates is exactly N*R/2, so the batch mean active capacity is exactly R/2. Padding positions are excluded from ranking, quota counts, and the budget. If N=0, return an all-inactive assignment and do not invoke the router loss.

This quota is a deliberate first-pilot simplification. It creates a balanced low/high allocation around the fixed A1 budget and leaves only one middle assignment for odd N. It does not test a freely learned capacity histogram. A later experiment may test a learned histogram only after this controlled test is understood.

## 4. Router score and hard assignment

The router produces logits with shape [B,T,3], one logit per capacity level. Compute softmax probabilities over the three levels and an expected-capacity score using normalized capacities [1/4, 1/2, 3/4].

For each batch independently:

1. collect valid token positions only;
2. rank positions by expected-capacity score, descending;
3. assign the highest floor(N/2) scores to high capacity;
4. assign the lowest floor(N/2) scores to low capacity;
5. if N is odd, assign the remaining middle-ranked position to middle capacity.

Use a stable sort with original flattened token index as the deterministic tie-break. The rule guarantees the exact R/2 mean budget in every nonempty batch. It also makes the assignment depend on the router's relative position scores, not on absolute confidence.

## 5. Frozen gradient estimator for the pilot

The hard rank assignment is non-differentiable. For the mechanics pilot, use a straight-through (ST) surrogate:

- hard level one-hot: produced by the exact ranking/quota rule above;
- soft level probabilities: ordinary softmax(router_logits);
- ST level weights: hard_one_hot - stop_gradient(soft_probs) + soft_probs;
- each level maps to its nested-prefix coordinate mask;
- ST coordinate mask: hard_mask - stop_gradient(soft_mask) + soft_mask, where soft_mask is the probability-weighted sum of the three prefix masks.

Forward values must equal the exact hard binary mask. Backward gradients flow through the soft probability-weighted mask. The same temperature (initially 1.0) is used for the whole mechanics pilot; no annealing or estimator substitution is allowed in this pilot.

The pilot must explicitly test that:
- forward capacity assignments obey the exact quota and exact mean budget;
- hard forward masks are binary and nested prefixes;
- router gradients are finite and nonzero under a non-degenerate differentiable masked-loss fixture;
- padding positions receive no capacity and no router gradient;
- ties are deterministic;
- empty-valid-token batches are safe.

This ST gradient is a candidate estimator, not a claim that it is unbiased or optimal. The confirmatory protocol must retain it unchanged or preregister a separate replacement before examining validation results.

## 6. Controls

- A1 fixed capacity: every valid token uses the R/2 prefix; no router.
- A2 learned dynamic: ranking rule and ST estimator above.
- A3 shuffled: take A2's exact per-batch hard level assignment and permute it among valid positions with a recorded deterministic seed; preserve the exact histogram and budget. For gradient comparison, the permutation is treated as fixed for that step.
- A4 random/detached: generate a seeded random ranking over valid positions and apply the same quotas; no task gradient flows into a router. Use the same assignment seed schedule across paired arms.

A3 and A4 must not alter padding positions or the active-coordinate budget.

## 7. Mechanics-only implementation boundary

The first pilot may construct the ST mask and apply it in dense masked FFN equations. This is solely to verify forward semantics and router gradients. It must be labeled dense execution and must not be reported as sparse compute or speedup.

Do not integrate this code into NativeTransformer. Do not start language-model training until the following are separately checked:
- shared-basis and router gradient flow;
- exact inactive residual preservation;
- finite logits and loss;
- checkpoint save/restore for router parameters and routing configuration;
- uninterrupted versus resumed optimizer-step equivalence;
- A1/A2/A3 exact budget accounting.

## 8. Failure conditions

Reject or revise the pilot implementation if it:
- counts padding positions in the budget;
- fails exact mean capacity R/2 on any nonempty batch;
- changes hard forward masks when the ST surrogate is enabled;
- produces missing/non-finite router gradients in the non-degenerate fixture;
- has nondeterministic tie handling;
- silently changes temperature, quota, capacity levels, or gradient estimator after looking at validation metrics.

No quality, efficiency, or general expandable-representation claim follows from passing these mechanics checks.


## 9. Cloud mechanics-pilot implementation status (2026-12-31)

Implemented in `adgi/experimental_capacity_router.py` as an isolated mechanics module; it is not imported by NativeTransformer and uses dense ST masks, not sparse execution.

Cloud verification on GitHub Actions run `52947642416`, head commit `d757c4d6ee5fb50bffe46e364b4beecfbea8d87d`:

- Python compile check: passed.
- Existing sparse FFN and RMSNorm tests: 19/19 passed.
- Router mechanics tests: 7/7 passed.
- CPU microbenchmark step: completed successfully (this benchmark exercises the sparse FFN references, not router throughput).
- Total focused correctness tests: 26/26 passed.

The seven router tests cover exact mean budget for even and odd valid-token counts, deterministic tie handling, padding exclusion including zero padding gradients, finite nonzero router gradients under a differentiable fixture, empty batches, and invalid inputs.

This validates the isolated mechanics contract only. It does not validate learning efficacy, unbiasedness of the straight-through estimator, sparse compute speedup, GPU performance, checkpoint/resume integration, or full-Transformer behavior. The language-model training gate remains closed.


## 10. Dense FFN integration-boundary and pilot checkpoint tests (2026-12-31)

Added an isolated dense mechanics path in `adgi/experimental_dynamic_capacity_ffn.py`. It applies the router's hard-forward/soft-backward mask to shared SwiGLU projections and preserves inactive residual coordinates exactly in the forward pass. Tests verify gradients reach the router logits, FFN input, and shared gate/up/down parameters, plus the all-inactive residual identity and input validation.

Added `adgi/experimental_capacity_checkpoint.py` as a pilot-only, versioned checkpoint helper. It stores the routing manifest, model state, optimizer state, step, and RNG state. Restore validates the manifest and loads into deep-copied candidate model/optimizer objects, leaving live objects unchanged on preflight failure. It is deliberately separate from the native checkpoint schema pending a later integration design.

Cloud run `52948209269` on commit `9242d55e0c777613aa1f875ee06dfcd446d660ce`:
- compile check passed;
- all four correctness-test commands passed, including sparse FFN/RMSNorm, router, dynamic FFN, and checkpoint/resume suites;
- CPU microbenchmark step was still running at the time of this note.

The checkpoint suite includes model/optimizer round-trip, routing-manifest mismatch rejection without live mutation, invalid manifest rejection, and bit-exact equality between a four-step uninterrupted AdamW run and a two-step save/restore/two-step continuation on identical fixed batches.

This remains a small synthetic mechanics test. It does not prove equivalence of the full ADGI native trainer, native checkpoint store, data cursor, or distributed training resume. It does not authorize language-model training or NativeTransformer integration.


## 11. Compact-forward dynamic-capacity FFN with ST-equivalent surrogate backward (2026-12-31)

Added `adgi/experimental_compact_dynamic_capacity_ffn.py` as an isolated custom-autograd prototype. Its forward path gathers only hard-active coordinates and executes compact gate/up/down projections, then writes updates only to selected residual coordinates. It is checked against both the dense ST reference and the fixed-mask compact reference.

For router learning, its backward recomputes the dense ST surrogate equation to obtain the same vector-Jacobian product for residual, FFN input, shared gate/up/down weights, and router logits. This is an explicit correctness-first compromise:

- Forward FFN projections are compact.
- Backward currently uses dense surrogate recomputation.
- Therefore this prototype does not establish end-to-end training FLOP savings or a training speedup.
- The Python per-position gather/compact loop is a correctness reference, not a fused accelerator kernel.

Acceptance requires forward equality, gradient equality including router logits, exact inactive residual preservation, and safe zero-capacity behavior. A later optimized backward must reproduce these gradients without silently dropping the router surrogate term. No NativeTransformer integration or language-model training is authorized by this prototype.


## 12. Compact-forward / ST-gradient equivalence gate passed (2026-12-31)

Added `adgi/experimental_compact_dynamic_capacity_ffn.py`. The custom forward gathers hard-active coordinates per position and executes compact gate/up/down projections. Its backward recomputes the dense ST surrogate and returns the corresponding vector-Jacobian products through residual, FFN input, shared gate/up/down weights, and the ST mask so router-logit gradients continue through the router graph.

Exact-head cloud Push run [52958259335](https://github.com/hkm665/ADGI-1.0/actions/runs/52958259335) passed on code commit `65651ed68a31e93cce1be10adacd998ccf0c1f10`:
- compile check passed;
- all **75/75 focused tests passed** across ten suites;
- compact dynamic-capacity FFN suite: **4/4**, including compact-vs-dense/fixed-mask forward comparison, gradient comparison including router logits, empty-capacity identity/residual gradient, and invalid-mask rejection;
- CPU benchmark step completed.

The PR workflow on the preceding test commit `bc805494636a36debaafdc9ff81f3e9524c55331` also passed; the exact-head Push run above additionally includes the subsequent custom-backward gradient-mode correction.

Important boundary: only the forward FFN projections are compact. Backward recomputes dense ST equations, so this establishes reference-equivalent gradients for the tested first-order fixture, not end-to-end training compute savings. The Python per-position loop is a correctness reference, not a fused accelerator kernel. No GPU performance, full-Transformer integration, language-model quality, or training-efficiency claim. NativeTransformer/default training paths remain unchanged; PR remains Draft/unmerged.


## 13. Manual compact backward and fixed-mask gate passed (2026-12-31)

Replaced dense-autograd backward recomputation in the compact prototype with an explicit first-order VJP:
- gate/up/down parameter gradients are accumulated only for active columns/rows;
- fixed-mask FFN-input gradients use compact active projections;
- when the ST mask requires gradients, the implementation computes the exact full-width mask VJP, including inactive coordinates, so router gradients match the dense ST reference;
- the learned-router path therefore retains a dense mask-gradient component. This is not fully sparse backward.

Exact-head Push run [52958792523](https://github.com/hkm665/ADGI-1.0/actions/runs/52958792523) passed on commit `7347c3743d653060e56f4ca2ff15e8d8fb4cd61e`:
- compile passed;
- **76/76 focused tests passed** across ten suites;
- compact dynamic-capacity FFN suite: **5/5**, including a new fixed-mask comparison against dense reference gradients and checks that inactive FFN input/parameter slices receive zero gradients;
- CPU benchmark completed.

The analytical operation-count implications are frozen separately in `docs/research/dynamic-capacity-compact-backward-compute-contract-20261231.md`. At matched mean R/2 capacity, the then-current full-width exact-ST A2 was estimated at 7.5 HNR linear MACs versus 5.5 HNR for fixed compact A1 and 10 HNR for dense ST, before router/sort/gather/scatter costs. These are analytical counts, not profiler measurements. The full-width exact-ST router VJP made A2 36.36% more expensive than A1 in that accounting; no dynamic-vs-fixed efficiency advantage is established.

This remains an isolated reference implementation. No target-GPU profiling, fused kernel, NativeTransformer integration, language-model training, or quality claim. PR remains Draft/unmerged.


## 14. Router-gradient support boundary and exact cost correction (2026-12-31)

The router emits three nested-prefix soft masks with capacities R/4, R/2, and 3R/4. Therefore the soft mask and its derivative are identically zero beyond coordinate 3R/4. The compact custom backward now computes the exact ST mask VJP only within this support, including inactive-but-eligible coordinates; it does not approximate away any nonzero router gradient. It also rejects router-gradient masks that activate coordinates beyond 3R/4.

The tests assert that ST mask gradients beyond 3R/4 are exactly zero and that out-of-support hard masks are rejected. Exact-head Push run [52959292173](https://github.com/hkm665/ADGI-1.0/actions/runs/52959292173) passed on `ab3436bf0e7ff3341051eba6d6794653a01e028f`:
- compile passed;
- **77/77 focused tests passed** across ten suites;
- compact dynamic-capacity FFN suite: **6/6**, including exact router-support boundary checks;
- CPU benchmark completed.

Corrected analytical linear-MAC count at mean active capacity R/2:
- fixed compact A1: 5.5 HNR;
- learned dynamic A2 with exact support-limited ST VJP: 6.75 HNR;
- dense ST reference: 10 HNR;
all before router projection and routing overhead. These are operation-count estimates, not measured performance. A2 remains 22.73% more linear MACs than A1 at this matched budget; no dynamic-vs-fixed compute advantage is established.

No target-GPU profiler, fused kernel, NativeTransformer integration, formal training, or language-model quality result is claimed. PR remains Draft/unmerged.
