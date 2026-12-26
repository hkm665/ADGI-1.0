# ADGI Information-Flow, Representation-Use, and Free-Generation Evaluation

## Purpose

Separate three claims that must not be conflated:

1. **Structural connectivity**: residual and attention/FFN paths pass hidden states between layers.
2. **Representational availability**: a property (syntax, coreference, intent, slots, EOS state) can be decoded from a layer representation.
3. **Causal use**: downstream computation and generated behavior actually depend on that information.

Residual connectivity proves (1), not (2) or (3). A successful probe supports decodability, not causal use. A single ablation is also insufficient for a fixed semantic-role claim.

## Architecture facts

The native Transformer block applies attention and FFN residual updates, and the layer stack passes the updated hidden state sequentially. The attention probability matrix is not passed as a separate object to the next layer; the attention result is incorporated into the token hidden states. All claims about what a particular layer specializes in remain hypotheses until tested.

## Evidence from the 12-layer pilot checkpoint

Workflow run: https://github.com/hkm665/ADGI-1.0/actions/runs/51897704801

Artifact: `adgi-12layer-attention-ablation-smoke-73a07ed4f0f542b49a925ab6eea219d5a94f93aa`

Checkpoint: 12 layers, d_model 512, vocab 8192.

The smoke suite contains only 24 cases (12 Chinese, 12 English; one case per relation family per language). It is an execution-path smoke test, not a statistically adequate evaluation set.

Baseline positive-candidate preference:
- Overall: 17/24 = 70.83%.
- Chinese: 11/12 = 91.67%.
- English: 6/12 = 50.00%.

Baseline weak/failing relation families include:
- scope/negation/condition: 0/2;
- discourse evidence: 1/2;
- entity/event/state: 1/2;
- semantic relations: 1/2;
- dialogue act: 1/2.

Block-level attention-output ablation results:
- L1 changes mean margin by +0.0756 overall, but preference rate falls to 15/24; Chinese margin increases while English margin decreases.
- L2 changes mean margin by -0.0645 overall.
- L3-L5 change mean margin by approximately -0.0184, -0.0044, -0.0079.
- L6-L12 each change overall mean margin by less than 0.006 in absolute value, and overall preference remains 17/24.

Interpretation: the current 24-case set shows little robust sensitivity to most individual block attention-output ablations. This does **not** prove those layers are unused: the suite is tiny, the model is weak, residual/FFN paths remain, and the intervention may be distribution-shifting. It does show that the current experiment cannot substantiate the proposed fixed layer-by-layer semantic roles. The first layer's apparent change is not stable evidence of a semantic role.

## Independent 2-layer canary observation (reported by project owner; not independently reproduced here)

A separate 2-layer baseline on 48 unseen randomized templates reportedly showed:
- teacher-forced EOS recall: 100%;
- free-generation EOS stop rate: 68.75%;
- leave_apply free-generation EOS stop: 1/16;
- exact all-fields correctness: 0%.

This is consistent with a teacher-forcing/free-running distribution gap and cascading prefix errors. It is a distinct model/experiment from the 12-layer checkpoint above. The EOS auxiliary-loss comparison remains pending and must not be called effective before matched baseline/auxiliary runs finish.

## Required evaluation protocol

### A. Layerwise probes (availability only)

Train read-only probes on frozen representations from selected layers (at minimum L1, L4, L8, L12; preferably all layers for curves) for:
- syntactic roles and attachment;
- coreference and omitted arguments;
- intent/dialogue act;
- slot/value extraction and constraint retention;
- evidence/contradiction;
- EOS/stop-state prediction.

Use held-out templates, lexical-overlap controls, balanced Chinese/English subsets, and simple baselines. Keep probe capacity and training budget fixed. Report accuracy/F1, calibration, and chance/control performance. Explicitly label this as decodability, not causal use.

### B. Causal use interventions

On the same held-out cases:
- block-level attention-output ablation;
- matched random-direction or matched-norm control perturbation;
- selected token-position activation patching (swap/restore only the representation carrying the target fact);
- layer-output patching between minimal pairs;
- where implementation permits, head-level interventions that respect GQA query-to-KV grouping.

Measure both candidate preference and task behavior. Include no-op controls and verify intervention magnitudes. Avoid claiming a fixed head role from attention heatmaps.

### C. Teacher-forced versus free-generation evaluation

For the same examples, report separately:
- teacher-forced token accuracy/NLL for answer body and EOS;
- free-running EOS stop rate;
- max-length truncation rate;
- repeated n-gram / loop rate;
- exact slot/value correctness;
- complete structured-answer correctness;
- prefix error rate and first-divergence position.

Bucket free-generation failures by first divergence (field name, value, ordering, date drift, premature EOS, missing EOS). An EOS improvement is only acceptable if field accuracy and answer completeness do not regress.

### D. Auxiliary-loss A/B gate

Keep next-token loss as the baseline. Test EOS auxiliary loss only as a controlled A/B:
- identical data, tokenizer, initialization/seed, optimizer, training steps/tokens, and decoding settings;
- baseline and auxiliary runs;
- multiple seeds before strong claims;
- report EOS recall/precision, stop rate, truncation, repetition, slot accuracy, exact-match and held-out NLL.

Reject an apparent EOS gain if it merely causes early stopping or reduces completeness.

## Decision rule

Do not assign hard-coded semantic duties to layers. Use the probes to locate where information becomes decodable; use interventions to test whether downstream behavior causally depends on it; use free-generation evaluation to test whether teacher-forced skill survives autoregressive rollout. Only then decide whether any auxiliary objective or architecture change is justified.
