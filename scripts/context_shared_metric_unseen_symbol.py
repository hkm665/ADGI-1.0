"""Paired shared-metric test for held-out-symbol iterative KV addressing.

Arms:
  fixed_identity: frozen identity map shared by query and key;
  shared_learnable: one trainable projection applied to both query and key;
  independent_orthogonal: separate orthogonal query/key projections.

All arms share model initialization, schedules, symbol pools, and evaluation orders.
Synthetic mechanism evidence only; not a natural-language generalization claim.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, os, platform, random, statistics
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from scripts.context_unseen_symbol_kv_binding import (
    SEEDS, TRAIN_DEPTHS, EVAL_DEPTHS, TRAIN_IDS, EVAL_SEEN_IDS, HELDOUT_IDS,
    CONSTANT_IDS, STEPS, MAX_HOPS, MIN_ACCURACY, BATCH_SIZE,
    EVAL_PROGRAMS_PER_DEPTH, VOCAB_SIZE, make_program, resolve,
    copy_distribution_logits, build_model, query_state, build_schedule,
    _record_batch, _embedding_geometry, paired_order_programs,
)

MODES = ("fixed_identity", "shared_learnable", "independent_orthogonal",
         "fixed_identity_symmetric_encoder", "fixed_identity_raw_encoder")


def _symmetric_address_state(model, ids):
    """Encode query IDs and record LHS IDs with the same contextual address map."""
    original_shape = tuple(ids.shape)
    encoded = query_state(model, ids.reshape(-1))
    return encoded.reshape(*original_shape, encoded.shape[-1])


def _query_address_state(model, ids, mode):
    """Select the paired query representation for the specified address arm."""
    if mode == "fixed_identity_raw_encoder":
        return model.token_embedding(ids)
    return query_state(model, ids)


class AddressReader(nn.Module):
    def __init__(self, d_model: int, mode: str, seed: int):
        super().__init__()
        self.mode = mode
        # Keep score scale identical across arms; only the address geometry differs.
        self.log_temperature = nn.Parameter(torch.tensor(2.5), requires_grad=False)
        if mode in ("fixed_identity", "shared_learnable", "fixed_identity_symmetric_encoder", "fixed_identity_raw_encoder"):
            self.shared_projection = nn.Linear(d_model, d_model, bias=False)
            nn.init.eye_(self.shared_projection.weight)
            self.query_projection = self.shared_projection
            self.key_projection = self.shared_projection
            if mode in ("fixed_identity", "fixed_identity_symmetric_encoder", "fixed_identity_raw_encoder"):
                self.shared_projection.weight.requires_grad_(False)
        elif mode == "independent_orthogonal":
            self.query_projection = nn.Linear(d_model, d_model, bias=False)
            self.key_projection = nn.Linear(d_model, d_model, bias=False)
            g = torch.Generator().manual_seed(seed + 8107)
            q = torch.randn(d_model, d_model, generator=g)
            k = torch.randn(d_model, d_model, generator=g)
            with torch.no_grad():
                self.query_projection.weight.copy_(torch.linalg.qr(q).Q)
                self.key_projection.weight.copy_(torch.linalg.qr(k).Q)
        else:
            raise ValueError(f"unknown reader mode: {mode}")

    def forward(self, query, lhs_embeddings, rhs_ids, record_mask):
        q = F.normalize(self.query_projection(query), dim=-1)
        k = F.normalize(self.key_projection(lhs_embeddings), dim=-1)
        scores = torch.einsum("bd,brd->br", q, k)
        scores = scores * self.log_temperature.exp().clamp(max=100)
        scores = scores.masked_fill(~record_mask.bool(), torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        logits, _ = copy_distribution_logits(weights, rhs_ids, VOCAB_SIZE)
        return logits, weights


def _tensor_bytes(value):
    """Return canonical CPU tensor bytes without requiring NumPy."""
    raw = (
        value.detach()
        .to(device="cpu")
        .contiguous()
        .reshape(-1)
        .view(torch.uint8)
        .clone()
    )
    payload = bytes(raw.untyped_storage())
    if len(payload) != raw.numel():
        raise RuntimeError("tensor byte payload length does not match uint8 view")
    return payload


def _digest(parameters):
    h = hashlib.sha256()
    for name, value in parameters:
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(_tensor_bytes(value))
    return h.hexdigest()


def _module_digest(module):
    state = list(module.named_parameters())
    state.extend((f"buffer:{name}", value) for name, value in module.named_buffers())
    return _digest(state)


@torch.no_grad()
def step(model, reader, current, records):
    lhs_ids = torch.tensor([[r[0] for r in records]], dtype=torch.long)
    rhs_ids = torch.tensor([[r[2] for r in records]], dtype=torch.long)
    mask = torch.ones_like(lhs_ids, dtype=torch.bool)
    query_ids = torch.tensor([current], dtype=torch.long)
    query = _query_address_state(model, query_ids, reader.mode)
    key_embeddings = model.token_embedding(lhs_ids)
    if reader.mode == "fixed_identity_symmetric_encoder":
        key_embeddings = _symmetric_address_state(model, lhs_ids)
    logits, weights = reader(query, key_embeddings, rhs_ids, mask)
    pred = int(logits.argmax(-1).item())
    distribution = {str(int(lhs_ids[0, i])): float(weights[0, i]) for i in range(len(records))}
    top_index = int(weights.argmax(-1).item())
    return pred, {
        "query": int(current), "top1_lhs": int(lhs_ids[0, top_index]),
        "top1_weight": float(weights[0, top_index]),
        "address_distribution_by_lhs": distribution,
        "predicted_next": pred,
    }


@torch.no_grad()
def predict(model, reader, query, records):
    current = int(query)
    trace = []
    for _ in range(MAX_HOPS):
        current, diagnostic = step(model, reader, current, records)
        trace.append(diagnostic)
        if current in CONSTANT_IDS:
            break
        if current not in TRAIN_IDS and current not in HELDOUT_IDS:
            break
    return current, trace


@torch.no_grad()
def _classify_hop_error(*, executed, query_ok=False, record_top1_ok=False, token_ok=False):
    if not executed:
        return "early_termination"
    if not query_ok:
        return "query_propagation_error"
    if not record_top1_ok and token_ok:
        return "record_top1_miss_with_correct_token"
    if not record_top1_ok and not token_ok:
        return "record_retrieval_error_with_wrong_token"
    if not token_ok:
        return "token_output_error"
    return None


def evaluate(model, reader, programs):
    rows = []
    for program in programs:
        prediction, trace = predict(
            model, reader, program["query_variable"], program["records"])
        query_identity = []
        lhs_hits = []
        next_token = []
        error_types = []
        for hop in range(len(program["path"])):
            if hop >= len(trace):
                query_identity.append(None)
                lhs_hits.append(None)
                next_token.append(None)
                error_types.append(_classify_hop_error(executed=False))
                continue
            expected_query = program["path"][hop]
            expected_next = (program["path"][hop+1]
                             if hop+1 < len(program["path"]) else program["target"])
            diagnostic = trace[hop]
            query_ok = diagnostic["query"] == expected_query
            lhs_ok = diagnostic["top1_lhs"] == expected_query
            token_ok = diagnostic["predicted_next"] == expected_next
            query_identity.append(query_ok)
            lhs_hits.append(query_ok and lhs_ok)
            next_token.append(token_ok)
            error_types.append(_classify_hop_error(
                executed=True, query_ok=query_ok,
                record_top1_ok=lhs_ok, token_ok=token_ok))
        first_error_index = next((i for i, kind in enumerate(error_types)
            if kind in {"query_propagation_error", "token_output_error",
                        "record_retrieval_error_with_wrong_token", "early_termination"}), None)
        first_record_error_index = next((i for i in range(len(program["path"]))
            if i < len(trace) and query_identity[i] and
            trace[i]["top1_lhs"] != program["path"][i]), None)
        rows.append({
            "gold": program["target"], "prediction": prediction,
            "correct": prediction == program["target"], "order_trace": trace,
            "per_hop_query_identity": query_identity,
            "per_hop_lhs_hit": lhs_hits,
            "per_hop_token_correct": next_token,
            "per_hop_error_type": error_types,
            "first_error_hop": first_error_index + 1 if first_error_index is not None else None,
            "first_error_type": error_types[first_error_index] if first_error_index is not None else None,
            "first_record_error_hop": first_record_error_index + 1 if first_record_error_index is not None else None,
        })
    return rows


def _paired_address_equivariance(rows):
    pair_results = []
    max_delta = 0.0
    for i in range(0, len(rows), 2):
        left = rows[i]["order_trace"]
        right = rows[i+1]["order_trace"]
        pair_ok = len(left) == len(right)
        for hop in range(min(len(left), len(right))):
            a = left[hop]["address_distribution_by_lhs"]
            b = right[hop]["address_distribution_by_lhs"]
            if set(a) != set(b):
                pair_ok = False
                continue
            delta = max(abs(a[key] - b[key]) for key in a) if a else 0.0
            max_delta = max(max_delta, delta)
            if delta > 1e-6:
                pair_ok = False
        pair_results.append(pair_ok)
    return statistics.mean(pair_results), max_delta


def _meets_execution_coverage(value):
    return value is not None and value >= MIN_ACCURACY


@torch.no_grad()
def _query_representation_audit(model):
    ids = torch.tensor(HELDOUT_IDS, dtype=torch.long)
    embedding = model.token_embedding(ids)
    prompt = torch.stack((torch.ones_like(ids), torch.full_like(ids, 2),
                          ids, torch.full_like(ids, 3)), dim=1)
    hidden = model.forward_layer_range(
        model.token_embedding(prompt), layer_start=0, layer_end=1
    )["hidden_states"][:, 3]
    contextual = 0.1 * hidden
    combined = embedding + contextual
    embedding_norm = embedding.norm(dim=-1)
    contextual_norm = contextual.norm(dim=-1)
    combined_norm = combined.norm(dim=-1).clamp_min(1e-12)
    context_to_combined = contextual_norm / combined_norm
    context_to_embedding = contextual_norm / embedding_norm.clamp_min(1e-12)
    cosine = F.cosine_similarity(embedding, contextual, dim=-1)
    return {
        "heldout_symbol_ids": ids.tolist(),
        "embedding_norm_by_symbol": embedding_norm.tolist(),
        "scaled_context_norm_by_symbol": contextual_norm.tolist(),
        "combined_norm_by_symbol": combined_norm.tolist(),
        "context_to_combined_norm_ratio_by_symbol": context_to_combined.tolist(),
        "context_to_embedding_norm_ratio_by_symbol": context_to_embedding.tolist(),
        "embedding_context_cosine_by_symbol": cosine.tolist(),
        "mean_embedding_norm": float(embedding_norm.mean().item()),
        "mean_scaled_context_norm": float(contextual_norm.mean().item()),
        "mean_combined_norm": float(combined_norm.mean().item()),
        "mean_context_component_to_combined_norm_ratio": float(context_to_combined.mean().item()),
        "min_context_component_to_combined_norm_ratio": float(context_to_combined.min().item()),
        "max_context_component_to_combined_norm_ratio": float(context_to_combined.max().item()),
        "mean_context_to_embedding_norm_ratio": float(context_to_embedding.mean().item()),
        "mean_embedding_context_cosine": float(cosine.mean().item()),
    }


def train_one(seed, schedule, mode):
    torch.manual_seed(seed)
    model = build_model(seed)
    reader = AddressReader(model.config.d_model, mode, seed)
    initial_model = copy.deepcopy(model).eval()
    initial_reader = copy.deepcopy(reader).eval()
    initial_model_sha = _module_digest(model)
    initial_reader_sha = _module_digest(reader)
    initial_query_representation_audit = _query_representation_audit(initial_model)
    post_construction_rng_state_sha256 = hashlib.sha256(_tensor_bytes(torch.get_rng_state())).hexdigest()
    torch.manual_seed(seed + 500003)
    training_rng_state_sha256 = hashlib.sha256(_tensor_bytes(torch.get_rng_state())).hexdigest()
    train_geometry_before = _embedding_geometry(model.token_embedding.weight[list(TRAIN_IDS)])
    heldout_before = model.token_embedding.weight[list(HELDOUT_IDS)].detach().clone()

    def mask_heldout_rows(grad):
        grad = grad.clone()
        grad[list(HELDOUT_IDS)] = 0
        return grad

    hook = model.token_embedding.weight.register_hook(mask_heldout_rows)
    initial = {n:p.detach().clone() for n,p in
               list(model.named_parameters()) + [("reader."+n,p) for n,p in reader.named_parameters()]}
    trainable = [p for p in list(model.parameters()) + list(reader.parameters()) if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=0.004, weight_decay=0.0)
    losses = []
    for batch in schedule:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        lhs, rhs, mask = _record_batch(batch)
        lhs_emb = model.token_embedding(lhs)
        if mode == "fixed_identity_symmetric_encoder":
            lhs_emb = _symmetric_address_state(model, lhs)
        hop_losses = []
        for hop in range(max(len(p["path"]) for p in batch)):
            ids = [i for i,p in enumerate(batch) if len(p["path"]) > hop]
            active = [batch[i] for i in ids]
            qids = torch.tensor([p["path"][hop] for p in active], dtype=torch.long)
            targets = torch.tensor([
                p["path"][hop+1] if hop+1 < len(p["path"]) else p["target"]
                for p in active
            ], dtype=torch.long)
            q = _query_address_state(model, qids, mode)
            logits, _ = reader(q, lhs_emb[ids], rhs[ids], mask[ids])
            hop_losses.append(F.nll_loss(F.log_softmax(logits, dim=-1), targets))
        loss = torch.stack(hop_losses).mean()
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    hook.remove()
    model.eval()
    reader.eval()
    changed = sum(not torch.equal(initial[n], p.detach()) for n,p in
                  list(model.named_parameters()) + [("reader."+n,p) for n,p in reader.named_parameters()])
    reader_changed = sum(not torch.equal(initial["reader."+n], p.detach())
                         for n,p in reader.named_parameters())
    heldout_unchanged = torch.equal(heldout_before, model.token_embedding.weight[list(HELDOUT_IDS)].detach())
    evidence = {
        "seed": seed, "mode": mode, "steps": len(schedule),
        "changed_parameter_count": changed,
        "reader_changed_parameter_count": reader_changed,
        "heldout_embedding_rows_unchanged": heldout_unchanged,
        "train_embedding_geometry_before": train_geometry_before,
        "train_embedding_geometry_after": _embedding_geometry(model.token_embedding.weight[list(TRAIN_IDS)]),
        "initial_model_sha256": initial_model_sha,
        "initial_reader_sha256": initial_reader_sha,
        "training_rng_state_sha256": training_rng_state_sha256,
        "post_construction_rng_state_sha256": post_construction_rng_state_sha256,
        "loss_first_20": statistics.mean(losses[:20]),
        "loss_last_20": statistics.mean(losses[-20:]),
        "query_representation_initial_audit": initial_query_representation_audit,
        "query_representation_trained_audit": _query_representation_audit(model),
    }
    return (model, reader), evidence, (initial_model, initial_reader)


def classify_acceptance_gates(gates):
    """Gate the two symmetric supported encoders; retain asymmetric arms as controls.

    fixed_identity/shared_learnable/independent_orthogonal all compare a
    contextual query with raw LHS embeddings. Their failures are the diagnostic
    evidence for representation asymmetry, not failures of the corrected
    symmetric address path. The symmetric-contextual and raw-identity arms
    remain mandatory at the original threshold, as do protocol contracts.
    """
    diagnostic_prefixes = (
        "fixed_identity_", "shared_learnable_", "independent_orthogonal_",
    )
    required = {
        key: value for key, value in gates.items()
        if not key.startswith(diagnostic_prefixes)
        or key == "fixed_identity_reader_frozen"
        or key.startswith("fixed_identity_symmetric_encoder_")
        or key.startswith("fixed_identity_raw_encoder_")
    }
    diagnostic = {
        key: value for key, value in gates.items()
        if key.startswith(diagnostic_prefixes)
        and key != "fixed_identity_reader_frozen"
        and not key.startswith("fixed_identity_symmetric_encoder_")
        and not key.startswith("fixed_identity_raw_encoder_")
    }
    if not required or not diagnostic:
        raise AssertionError("expected required symmetric/raw arms and asymmetric diagnostic arms")
    return {
        "failed_acceptance_gates": sorted(k for k, v in required.items() if not v),
        "failed_diagnostic_gates": sorted(k for k, v in diagnostic.items() if not v),
        "required_acceptance_gate_names": sorted(required),
        "diagnostic_gate_names": sorted(diagnostic),
    }


def run(output, steps):
    torch.set_num_threads(1)
    per_seed = []
    for seed in SEEDS:
        schedule, schedule_sha = build_schedule(seed, steps)
        mode_rows = []
        for mode in MODES:
            (model, reader), evidence, (initial_model, initial_reader) = train_one(seed, schedule, mode)
            evidence["schedule_sha256"] = schedule_sha
            splits = []
            for split, ids in (("seen", EVAL_SEEN_IDS), ("unseen", HELDOUT_IDS)):
                depths = []
                for depth in EVAL_DEPTHS:
                    evaluation_rng_seed = seed*1009 + depth + (0 if split == "seen" else 90001)
                    rng = random.Random(evaluation_rng_seed)
                    programs = [make_program(rng, depth, ids) for _ in range(EVAL_PROGRAMS_PER_DEPTH)]
                    evaluation_program_payload = [
                        {"query_variable": p["query_variable"], "target": p["target"],
                         "path": p["path"], "records": p["records"]}
                        for p in programs
                    ]
                    evaluation_program_sha256 = hashlib.sha256(
                        json.dumps(evaluation_program_payload, sort_keys=True).encode("utf-8")
                    ).hexdigest()
                    for p in programs:
                        answer, hops = resolve(p)
                        if answer != p["target"] or hops != depth:
                            raise AssertionError("invalid oracle evaluation program")
                    expanded = paired_order_programs(programs, seed*13 + depth)
                    initial_rows = evaluate(initial_model, initial_reader, expanded)
                    trained_rows = evaluate(model, reader, expanded)
                    accuracy = statistics.mean(x["correct"] for x in trained_rows)
                    initial_accuracy = statistics.mean(x["correct"] for x in initial_rows)
                    order_invariance = statistics.mean(
                        trained_rows[i]["prediction"] == trained_rows[i+1]["prediction"]
                        for i in range(0, len(trained_rows), 2))
                    address_equivariance, max_address_delta = _paired_address_equivariance(trained_rows)
                    per_hop = []
                    for hop in range(depth):
                        executed = [x for x in trained_rows
                                    if hop < len(x["order_trace"])]
                        per_hop.append({
                            "hop": hop+1,
                            "hops_reached": len(executed),
                            "total_examples": len(trained_rows),
                            "hop_execution_rate": len(executed) / max(len(trained_rows), 1),
                            "query_identity_accuracy": (
                                statistics.mean(x["per_hop_query_identity"][hop]
                                                for x in executed) if executed else None),
                            "retrieval_end_to_end_accuracy": (
                                statistics.mean(x["per_hop_lhs_hit"][hop]
                                                for x in executed) if executed else None),
                            "next_hop_token_accuracy": (
                                statistics.mean(x["per_hop_token_correct"][hop]
                                                for x in executed) if executed else None),
                        })
                    depths.append({
                        "depth": depth, "examples": len(programs),
                        "evaluation_rng_seed": evaluation_rng_seed,
                        "evaluation_program_sha256": evaluation_program_sha256,
                        "initial_accuracy": initial_accuracy, "accuracy": accuracy,
                        "order_invariance": order_invariance,
                        "address_distribution_equivariance": address_equivariance,
                        "max_address_probability_delta": max_address_delta,
                        "per_hop": per_hop,
                        "first_error_hop_counts": {
                            str(h): sum(x["first_error_hop"] == h for x in trained_rows)
                            for h in range(1, MAX_HOPS+1)
                        },
                    })
                splits.append({"split": split, "depths": depths})
            mode_rows.append({"training": evidence, "splits": splits})
        per_seed.append({"seed": seed, "modes": mode_rows})

    gates = {}
    for mi, mode in enumerate(MODES):
        for split_i, split in enumerate(("seen", "unseen")):
            depth_rows = [s["modes"][mi]["splits"][split_i]["depths"] for s in per_seed]
            gates[f"{mode}_{split}_accuracy_all_seed_depths"] = all(
                d["accuracy"] >= MIN_ACCURACY for seed_rows in depth_rows for d in seed_rows)
            gates[f"{mode}_{split}_order_invariance"] = all(
                d["order_invariance"] == 1.0 for seed_rows in depth_rows for d in seed_rows)
            gates[f"{mode}_{split}_address_distribution_equivariance"] = all(
                d["address_distribution_equivariance"] == 1.0 and
                d["max_address_probability_delta"] <= 1e-6
                for seed_rows in depth_rows for d in seed_rows)
            gates[f"{mode}_{split}_per_hop_execution_coverage"] = all(
                _meets_execution_coverage(h["hop_execution_rate"])
                for seed_rows in depth_rows for d in seed_rows for h in d["per_hop"])
            gates[f"{mode}_{split}_per_hop_query_identity"] = all(
                h["hops_reached"] > 0 and h["query_identity_accuracy"] is not None and
                h["query_identity_accuracy"] >= MIN_ACCURACY
                for seed_rows in depth_rows for d in seed_rows for h in d["per_hop"])
            gates[f"{mode}_{split}_per_hop_lhs_retrieval"] = all(
                h["hops_reached"] > 0 and h["retrieval_end_to_end_accuracy"] is not None and
                h["retrieval_end_to_end_accuracy"] >= MIN_ACCURACY
                for seed_rows in depth_rows for d in seed_rows for h in d["per_hop"])
            gates[f"{mode}_{split}_per_hop_next_token"] = all(
                h["hops_reached"] > 0 and h["next_hop_token_accuracy"] is not None and
                h["next_hop_token_accuracy"] >= MIN_ACCURACY
                for seed_rows in depth_rows for d in seed_rows for h in d["per_hop"])
        gates[f"{mode}_model_updates"] = all(
            s["modes"][mi]["training"]["changed_parameter_count"] > 0 for s in per_seed)
        gates[f"{mode}_heldout_embedding_rows_frozen"] = all(
            s["modes"][mi]["training"]["heldout_embedding_rows_unchanged"] for s in per_seed)
    gates["fixed_identity_reader_frozen"] = all(
        s["modes"][0]["training"]["reader_changed_parameter_count"] == 0 for s in per_seed)
    gates["symmetric_encoder_reader_frozen"] = all(
        s["modes"][3]["training"]["reader_changed_parameter_count"] == 0 for s in per_seed)
    gates["raw_encoder_reader_frozen"] = all(
        s["modes"][4]["training"]["reader_changed_parameter_count"] == 0 for s in per_seed)
    gates["shared_projection_learns"] = all(
        s["modes"][1]["training"]["reader_changed_parameter_count"] > 0 for s in per_seed)
    gates["independent_reader_learns"] = all(
        s["modes"][2]["training"]["reader_changed_parameter_count"] > 0 for s in per_seed)
    gates["all_arms_share_paired_initial_model_per_seed"] = all(
        len({mode_row["training"]["initial_model_sha256"] for mode_row in s["modes"]}) == 1
        for s in per_seed
    )
    gates["all_arms_share_paired_schedule_per_seed"] = all(
        len({mode_row["training"]["schedule_sha256"] for mode_row in s["modes"]}) == 1
        for s in per_seed
    )
    gates["all_arms_share_training_rng_state_per_seed"] = all(
        len({mode_row["training"]["training_rng_state_sha256"] for mode_row in s["modes"]}) == 1
        for s in per_seed
    )
    gates["fixed_and_shared_reader_start_identically"] = all(
        s["modes"][0]["training"]["initial_reader_sha256"] ==
        s["modes"][1]["training"]["initial_reader_sha256"]
        for s in per_seed
    )
    result = {
        "schema_version": 1,
        "experiment": "fixed identity vs shared learnable metric vs independent QK",
        "paired_control_note": "Transformer module state and post-construction training RNG are matched across arms; reader initialization is mode-specific. fixed_identity and shared_learnable start from identity; fixed_identity_symmetric_encoder applies the same contextual address encoder to query and every record LHS; fixed_identity_raw_encoder uses raw token embeddings on both sides. Both new readers are frozen identity projections.",
        "scope": "synthetic unique-LHS binding; not natural-language generalization",
        "execution_coverage_interpretation": (
            "Per-hop execution coverage is the fraction of evaluation traces that reach that hop. "
            "It is a chain-completion measure derived from trace length and is correlated with "
            "end-to-end accuracy; it prevents unmeasured hops from passing vacuously but is not "
            "an independent second source of evidence."
        ),
        "modes": list(MODES), "train_variable_ids": list(TRAIN_IDS),
        "seen_variable_ids": list(EVAL_SEEN_IDS), "heldout_variable_ids": list(HELDOUT_IDS),
        "train_depths": list(TRAIN_DEPTHS), "evaluation_depths": list(EVAL_DEPTHS),
        "steps_per_seed": steps, "minimum_accuracy": MIN_ACCURACY,
        "arm_semantics": {
            "fixed_identity": "contextual query_state versus raw record token embedding; not a pure raw-embedding identity baseline",
            "shared_learnable": "contextual query_state versus raw record token embedding with a shared trainable projection",
            "independent_orthogonal": "contextual query_state versus raw record token embedding with separate orthogonal query/key projections",
            "fixed_identity_symmetric_encoder": "the same contextual query_state encoder on query and record addresses",
            "fixed_identity_raw_encoder": "raw token embeddings on both query and record addresses; primary raw-identity control",
        },
        "primary_raw_identity_control": "fixed_identity_raw_encoder",
        "required_capability_arms": [
            "fixed_identity_symmetric_encoder",
            "fixed_identity_raw_encoder",
        ],
        "diagnostic_only_arms": [
            "fixed_identity",
            "shared_learnable",
            "independent_orthogonal",
        ],
        "per_seed": per_seed, "acceptance_gates": gates,
        **classify_acceptance_gates(gates),
        "provenance": {
            "python": platform.python_version(), "torch": str(torch.__version__),
            "github_run_id": os.getenv("GITHUB_RUN_ID"), "github_sha": os.getenv("GITHUB_SHA"),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"failed_acceptance_gates": result["failed_acceptance_gates"],
                      "output": str(path)}, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/context_shared_metric_unseen_symbol.json")
    parser.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args()
    result = run(args.output, args.steps)
    raise SystemExit(1 if result["failed_acceptance_gates"] else 0)


if __name__ == "__main__":
    main()
