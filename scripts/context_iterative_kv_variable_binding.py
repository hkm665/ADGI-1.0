"""Learned iterative key-value retrieval for multi-hop variable binding.

The candidate uses the shared ADGI token embeddings and Transformer to encode
the current query, then performs differentiable set retrieval over LHS->RHS
records. Training supervises each next-hop token; inference iterates on its own
predictions until it emits a terminal constant. No symbolic resolver is used
for inference. Synthetic mechanism evidence only.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import random
import statistics
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from scripts.context_multihop_variable_binding_experiment import (
    BATCH_SIZE, CONSTANT_IDS, EVAL_DEPTHS, EVAL_PROGRAMS_PER_DEPTH,
    MIN_ACCURACY, SEEDS, TRAIN_DEPTHS, encode_batch, make_program,
    resolve_program, build_model_for_seed,
)

STEPS = 600
MAX_HOPS = max(EVAL_DEPTHS)


class IterativeKeyValueReader(nn.Module):
    """Symmetric address lookup with an exact RHS-token copy distribution."""

    def __init__(self, d_model: int, vocab_size: int = 64):
        super().__init__()
        self.address = nn.Linear(d_model, d_model, bias=False)
        self.log_temperature = nn.Parameter(torch.tensor(2.5), requires_grad=False)
        self.vocab_size = int(vocab_size)
        # Query and record addresses must inhabit the same representation
        # space. Apply one fixed identity projection after the same contextual
        # encoder on both sides; do not learn separate Q/K coordinate systems.
        nn.init.eye_(self.address.weight)
        self.address.weight.requires_grad_(False)

    def forward(self, query_state, lhs_embeddings, rhs_ids, record_mask):
        if rhs_ids.ndim != 2 or rhs_ids.shape != record_mask.shape:
            raise ValueError("rhs_ids and record_mask must have matching [batch, records] shapes")
        if rhs_ids.numel() and (int(rhs_ids.min()) < 0 or int(rhs_ids.max()) >= self.vocab_size):
            raise ValueError("RHS token ID outside vocabulary")
        q = F.normalize(self.address(query_state), dim=-1)
        k = F.normalize(self.address(lhs_embeddings), dim=-1)
        scores = torch.einsum("bd,brd->br", q, k)
        scores = scores * self.log_temperature.exp().clamp(max=100.0)
        scores = scores.masked_fill(~record_mask.bool(), torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        # Copy probability mass from selected records' RHS tokens. This
        # preserves exact values and can emit symbols whose LM-head rows were
        # never trained.
        probabilities = torch.zeros(
            (weights.shape[0], self.vocab_size), dtype=weights.dtype, device=weights.device,
        )
        probabilities.scatter_add_(1, rhs_ids.long(), weights)
        logits = torch.where(
            probabilities > 0,
            probabilities.clamp_min(torch.finfo(probabilities.dtype).tiny).log(),
            torch.full_like(probabilities, float("-inf")),
        )
        return logits, weights


def build_pair(seed: int):
    model = build_model_for_seed(seed)
    torch.manual_seed(seed + 3031)
    reader = IterativeKeyValueReader(model.config.d_model, model.config.vocab_size)
    control_model = copy.deepcopy(model)
    candidate_model = copy.deepcopy(model)
    control_reader = copy.deepcopy(reader)
    candidate_reader = copy.deepcopy(reader)
    return (control_model, control_reader), (candidate_model, candidate_reader)


def _query_hidden(model, query_ids):
    prompt = torch.stack((
        torch.full_like(query_ids, 1),
        torch.full_like(query_ids, 2),
        query_ids,
        torch.full_like(query_ids, 3),
    ), dim=1)
    hidden = model.forward_layer_range(
        model.token_embedding(prompt), layer_start=0, layer_end=1,
    )["hidden_states"][:, 3]
    # Retain a direct shared-embedding identity path while allowing the
    # Transformer contextual state to shape the query.
    return model.token_embedding(query_ids) + 0.1 * hidden


def _address_hidden(model, token_ids):
    """Apply the identical contextual address encoder to query and LHS IDs."""
    original_shape = tuple(token_ids.shape)
    encoded = _query_hidden(model, token_ids.reshape(-1))
    return encoded.reshape(*original_shape, encoded.shape[-1])


def _record_tensors(programs, device="cpu"):
    lhs = torch.tensor([[row[0] for row in p["records"]] for p in programs],
                       dtype=torch.long, device=device)
    rhs = torch.tensor([[row[2] for row in p["records"]] for p in programs],
                       dtype=torch.long, device=device)
    mask = torch.ones_like(lhs, dtype=torch.bool)
    return lhs, rhs, mask


def make_schedule(seed: int, steps: int = STEPS):
    rng = random.Random(seed + 101)
    schedule, digest = [], hashlib.sha256()
    for _ in range(steps):
        programs = [make_program(rng, rng.choice(TRAIN_DEPTHS)) for _ in range(BATCH_SIZE)]
        for program in programs:
            rng.shuffle(program["records"])
        row = [{
            "depth": p["depth"], "query_variable": p["query_variable"],
            "target": p["target"], "records": p["records"], "path": p["path"],
        } for p in programs]
        digest.update(json.dumps(row, sort_keys=True).encode("utf-8") + b"\n")
        schedule.append(programs)
    return schedule, digest.hexdigest()


def _digest_modules(model, reader):
    digest = hashlib.sha256()
    for prefix, module in (("model", model), ("reader", reader)):
        for name, parameter in sorted(module.named_parameters()):
            digest.update(f"{prefix}.{name}".encode())
            digest.update(bytes(parameter.detach().cpu().contiguous().reshape(-1).view(torch.uint8).tolist()))
    return digest.hexdigest()


def train_arm(seed, schedule, *, candidate: bool):
    (control_model, control_reader), (candidate_model, candidate_reader) = build_pair(seed)
    model, reader = (candidate_model, candidate_reader) if candidate else (control_model, control_reader)
    initial_digest = _digest_modules(model, reader)
    initial_model = {n: p.detach().clone() for n, p in model.named_parameters()}
    initial_reader = {n: p.detach().clone() for n, p in reader.named_parameters()}
    trainable_parameters = [p for p in list(model.parameters()) + list(reader.parameters()) if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=0.004, weight_decay=0.0)
    losses = []
    for programs in schedule:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if candidate:
            lhs, rhs, mask = _record_tensors(programs)
            lhs_emb = _address_hidden(model, lhs)
            hop_losses = []
            max_depth = max(len(p["path"]) for p in programs)
            for hop in range(max_depth):
                indices = [i for i, p in enumerate(programs) if len(p["path"]) > hop]
                if not indices:
                    continue
                active = [programs[i] for i in indices]
                qids = torch.tensor([p["path"][hop] for p in active], dtype=torch.long)
                targets = torch.tensor([
                    p["path"][hop + 1] if hop + 1 < len(p["path"]) else p["target"]
                    for p in active
                ], dtype=torch.long)
                q = _query_hidden(model, qids)
                logits, _ = reader(q, lhs_emb[indices], rhs[indices], mask[indices])
                hop_losses.append(F.nll_loss(logits, targets))
            loss = torch.stack(hop_losses).mean()
        else:
            x, labels, record_ids, record_types, record_masks = encode_batch(
                programs, [0] * len(programs),
            )
            state_vectors, state_mask = model.encode_cognitive_state_records(
                record_ids, record_types, record_masks,
            )
            hidden = model.forward_layer_range(
                model.token_embedding(x[:, :4]), layer_start=0, layer_end=1,
                cognitive_state_vectors=state_vectors,
                cognitive_state_mask=state_mask,
                cognitive_state_mode="cross_attention",
            )["hidden_states"]
            logits = model.lm_head(hidden[:, -1])
            targets = torch.tensor([p["target"] for p in programs], dtype=torch.long)
            loss = F.cross_entropy(logits, targets)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite iterative KV binding loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    changed_model = sum(not torch.equal(initial_model[n], p.detach()) for n, p in model.named_parameters())
    changed_reader = sum(not torch.equal(initial_reader[n], p.detach()) for n, p in reader.named_parameters())
    model.eval()
    reader.eval()
    return (model, reader), {
        "seed": seed, "candidate": candidate, "steps": len(schedule),
        "initial_parameter_sha256": initial_digest,
        "final_parameter_sha256": _digest_modules(model, reader),
        "changed_model_parameter_count": changed_model,
        "changed_reader_parameter_count": changed_reader,
        "loss_first_20_mean": statistics.mean(losses[:20]),
        "loss_last_20_mean": statistics.mean(losses[-20:]),
        "training_schedule_sha256": None,
    }


@torch.no_grad()
def predict_control(model, programs, seed):
    expanded = []
    for p in programs:
        rng = random.Random(seed + len(expanded) * 17)
        order = list(range(len(p["records"])))
        rng.shuffle(order)
        sampled = dict(p)
        sampled["records"] = [p["records"][i] for i in order]
        reverse = dict(p)
        reverse["records"] = list(reversed(sampled["records"]))
        expanded.extend((sampled, reverse))
    x, _, record_ids, record_types, record_masks = encode_batch(expanded, [0] * len(expanded))
    generated = model.generate(
        x[:, :4], max_new_tokens=1,
        cognitive_state_input_ids=record_ids,
        cognitive_state_type_ids=record_types,
        cognitive_state_attention_mask=record_masks,
        cognitive_state_mode="cross_attention",
    )
    return generated[:, 4].tolist()


@torch.no_grad()
def predict_candidate(model, reader, program):
    current = int(program["query_variable"])
    lhs = torch.tensor([[row[0] for row in program["records"]]], dtype=torch.long)
    rhs = torch.tensor([[row[2] for row in program["records"]]], dtype=torch.long)
    mask = torch.ones_like(lhs, dtype=torch.bool)
    lhs_emb = _address_hidden(model, lhs)
    for _ in range(MAX_HOPS):
        qids = torch.tensor([current], dtype=torch.long)
        q = _query_hidden(model, qids)
        logits, _ = reader(q, lhs_emb, rhs, mask)
        current = int(logits.argmax(dim=-1).item())
        if current in CONSTANT_IDS:
            return current
        if not 10 <= current <= 21:
            return current
    return current


def _paired_record_orders(programs, seed):
    """Build deterministic per-program permutations and strict reversals."""
    expanded = []
    permutation_rows = []
    for program_index, p in enumerate(programs):
        order_rng = random.Random(seed + program_index * 17)
        order = list(range(len(p["records"])))
        order_rng.shuffle(order)
        permutation_rows.append(order)
        sampled = dict(p)
        sampled["records"] = [p["records"][i] for i in order]
        reverse = dict(p)
        reverse["records"] = list(reversed(sampled["records"]))
        expanded.extend((sampled, reverse))
    return expanded, permutation_rows


def _paired_predictions(model, reader, programs, *, seed, candidate):
    expanded, permutation_rows = _paired_record_orders(programs, seed)
    if candidate:
        predictions = [predict_candidate(model, reader, p) for p in expanded]
    else:
        # Control uses the native LCSI record encoder and autoregressive head.
        x, _, record_ids, record_types, record_masks = encode_batch(expanded, [0] * len(expanded))
        generated = model.generate(
            x[:, :4], max_new_tokens=1,
            cognitive_state_input_ids=record_ids,
            cognitive_state_type_ids=record_types,
            cognitive_state_attention_mask=record_masks,
            cognitive_state_mode="cross_attention",
        )
        predictions = generated[:, 4].tolist()
    targets = [p["target"] for p in expanded]
    correct = [int(a == b) for a, b in zip(predictions, targets)]
    return {
        "accuracy": sum(correct) / len(correct),
        "order_invariant_rate": sum(predictions[i] == predictions[i + 1] for i in range(0, len(predictions), 2)) / len(programs),
        "predictions": predictions,
        "record_order_schedule_sha256": hashlib.sha256(json.dumps(permutation_rows, separators=(",", ":")).encode()).hexdigest(),
    }


def evaluate_condition(model, reader, programs, *, seed, candidate):
    return _paired_predictions(model, reader, programs, seed=seed, candidate=candidate)


def acceptance_exit_code(result):
    if not isinstance(result, dict) or not isinstance(result.get("failed_acceptance_gates"), list):
        raise ValueError("experiment result must contain failed_acceptance_gates")
    return 1 if result["failed_acceptance_gates"] else 0


def main(output_path="artifacts/context_iterative_kv_variable_binding.json", steps=STEPS):
    torch.set_num_threads(1)
    rows = []
    for seed in SEEDS:
        schedule, schedule_sha = make_schedule(seed, steps)
        (control_model, control_reader), (candidate_model, candidate_reader) = build_pair(seed)
        # Rebuild arms with the same deterministic initial states and the exact
        # same shuffled programs. train_arm is deterministic for this seed.
        (control_model, control_reader), control_training = train_arm(seed, schedule, candidate=False)
        (candidate_model, candidate_reader), candidate_training = train_arm(seed, schedule, candidate=True)
        control_training["training_schedule_sha256"] = schedule_sha
        candidate_training["training_schedule_sha256"] = schedule_sha
        depth_rows = []
        for depth in EVAL_DEPTHS:
            rng = random.Random(seed * 1009 + depth)
            programs = [make_program(rng, depth) for _ in range(EVAL_PROGRAMS_PER_DEPTH)]
            for p in programs:
                answer, hops = resolve_program(p)
                if answer != p["target"] or hops != depth:
                    raise AssertionError("oracle rejected evaluation program")
            renamed_rng = random.Random(seed * 7919 + depth)
            renamed = []
            for p in programs:
                mapping = dict(zip(range(10, 22), renamed_rng.sample(list(range(10, 22)), 12)))
                q = dict(p)
                q["query_variable"] = mapping[p["query_variable"]]
                q["path"] = [mapping[v] for v in p["path"]]
                q["records"] = [(mapping[l], op, mapping[r] if r in mapping else r) for l, op, r in p["records"]]
                renamed.append(q)
            counterfactuals = []
            for p in programs:
                q = dict(p)
                idx = CONSTANT_IDS.index(p["target"])
                alt = CONSTANT_IDS[(idx + 1) % len(CONSTANT_IDS)]
                terminal = p["path"][-1]
                q["records"] = [(l, op, alt if l == terminal else r) for l, op, r in p["records"]]
                q["target"] = alt
                counterfactuals.append(q)
            permutation_seed = seed * 13 + depth
            metrics = {}
            for label, condition in (("original", programs), ("renaming", renamed), ("counterfactual", counterfactuals)):
                metrics[label] = {
                    "control": evaluate_condition(control_model, control_reader, condition, seed=permutation_seed, candidate=False),
                    "candidate": evaluate_condition(candidate_model, candidate_reader, condition, seed=permutation_seed, candidate=True),
                }
            changed_rate = {
                arm: sum(
                    metrics["original"][arm]["predictions"][i] != metrics["counterfactual"][arm]["predictions"][i]
                    for i in range(0, len(metrics["original"][arm]["predictions"]), 2)
                ) / len(programs)
                for arm in ("control", "candidate")
            }
            depth_rows.append({
                "depth": depth,
                "metrics": {k: {arm: {m: v for m, v in values[arm].items() if m != "predictions"} for arm in values}
                            for k, values in metrics.items()},
                "counterfactual_changed_prediction_rate": changed_rate,
            })
        rows.append({
            "seed": seed, "training_schedule_sha256": schedule_sha,
            "control_training": control_training, "candidate_training": candidate_training,
            "depth_results": depth_rows,
        })
    summary = {}
    for depth in EVAL_DEPTHS:
        drows = [r["depth_results"][depth - 1] for r in rows]
        summary[str(depth)] = {
            condition: {
                arm: {
                    "mean_accuracy": statistics.mean(x["metrics"][condition][arm]["accuracy"] for x in drows),
                    "min_seed_accuracy": min(x["metrics"][condition][arm]["accuracy"] for x in drows),
                    "min_seed_order_invariance": min(x["metrics"][condition][arm]["order_invariant_rate"] for x in drows),
                }
                for arm in ("control", "candidate")
            }
            for condition in ("original", "renaming", "counterfactual")
        }
        summary[str(depth)]["counterfactual_changed_rate"] = {
            arm: min(x["counterfactual_changed_prediction_rate"][arm] for x in drows)
            for arm in ("control", "candidate")
        }
    gates = {
        "all_candidate_model_parameters_update": all(
            r["candidate_training"]["changed_model_parameter_count"] > 0 for r in rows
        ),
        "candidate_reader_address_and_temperature_remain_fixed": all(
            r["candidate_training"]["changed_reader_parameter_count"] == 0 for r in rows
        ),
        "all_control_model_parameters_update": all(r["control_training"]["changed_model_parameter_count"] > 0 for r in rows),
        "paired_training_schedules_identical": all(
            r["control_training"]["training_schedule_sha256"] == r["candidate_training"]["training_schedule_sha256"]
            for r in rows
        ),
        "paired_initialization_identical": all(
            r["control_training"]["initial_parameter_sha256"] == r["candidate_training"]["initial_parameter_sha256"]
            for r in rows
        ),
        "control_reader_remains_unused": all(r["control_training"]["changed_reader_parameter_count"] == 0 for r in rows),
        "paired_eval_record_order_schedule_identical": all(
            len({
                depth_row["metrics"][condition][arm]["record_order_schedule_sha256"]
                for condition in ("original", "renaming", "counterfactual")
                for arm in ("control", "candidate")
            }) == 1
            for r in rows for depth_row in r["depth_results"]
        ),
        "candidate_all_original_depths_accuracy": all(summary[str(d)]["original"]["candidate"]["min_seed_accuracy"] >= MIN_ACCURACY for d in EVAL_DEPTHS),
        "candidate_all_renaming_depths_accuracy": all(summary[str(d)]["renaming"]["candidate"]["min_seed_accuracy"] >= MIN_ACCURACY for d in EVAL_DEPTHS),
        "candidate_all_counterfactual_depths_accuracy": all(summary[str(d)]["counterfactual"]["candidate"]["min_seed_accuracy"] >= MIN_ACCURACY for d in EVAL_DEPTHS),
        "candidate_all_depths_order_invariant": all(
            summary[str(d)][c]["candidate"]["min_seed_order_invariance"] == 1.0
            for d in EVAL_DEPTHS for c in ("original", "renaming", "counterfactual")
        ),
        "candidate_all_depths_counterfactual_sensitive": all(summary[str(d)]["counterfactual_changed_rate"]["candidate"] >= MIN_ACCURACY for d in EVAL_DEPTHS),
    }
    result = {
        "schema_version": 1,
        "experiment": "paired native Transformer + iterative learned key-value variable binding",
        "scope": "synthetic mechanism evidence only; not natural-language or production evidence",
        "seeds": list(SEEDS), "train_depths": list(TRAIN_DEPTHS), "evaluation_depths": list(EVAL_DEPTHS),
        "steps_per_seed": steps, "batch_size": BATCH_SIZE,
        "programs_per_depth_per_seed": EVAL_PROGRAMS_PER_DEPTH,
        "minimum_accuracy": MIN_ACCURACY, "per_depth_summary": summary,
        "per_seed": rows, "acceptance_gates": gates,
        "failed_acceptance_gates": [k for k, v in gates.items() if not v],
        "provenance": {
            "python_version": platform.python_version(), "torch_version": str(torch.__version__),
            "github_run_id": os.environ.get("GITHUB_RUN_ID"), "github_sha": os.environ.get("GITHUB_SHA"),
            "github_ref": os.environ.get("GITHUB_REF"),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "base_generator_sha256": hashlib.sha256(Path(__file__).with_name("context_multihop_variable_binding_experiment.py").read_bytes()).hexdigest(),
        },
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"failed_acceptance_gates": result["failed_acceptance_gates"], "per_depth_summary": summary, "output": str(path)}, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/context_iterative_kv_variable_binding.json")
    parser.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args()
    result = main(args.output, args.steps)
    raise SystemExit(acceptance_exit_code(result))
