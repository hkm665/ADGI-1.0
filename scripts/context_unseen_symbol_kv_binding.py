"""Held-out symbol generalization for iterative key-value variable binding.

Train on variable IDs 10..41. Evaluate matched seen IDs 10..21 and disjoint,
never-trained IDs 42..53. Held-out embedding rows are gradient-masked and
checked bitwise. A copy distribution over RHS symbols permits unseen IDs to
be emitted without training their LM-head rows. Synthetic mechanism evidence.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, math, os, platform, random, statistics
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from scripts.context_multihop_variable_binding_experiment import (
    SEEDS, TRAIN_DEPTHS, EVAL_DEPTHS, CONSTANT_IDS as BASE_CONSTANTS,
    BATCH_SIZE, EVAL_PROGRAMS_PER_DEPTH, MIN_ACCURACY, build_model_for_seed,
)

TRAIN_IDS = tuple(range(10, 42))
EVAL_SEEN_IDS = tuple(range(10, 22))
HELDOUT_IDS = tuple(range(42, 54))
CONSTANT_IDS = tuple(range(60, 64))
STEPS = 600
MAX_HOPS = max(EVAL_DEPTHS)
VOCAB_SIZE = 64

def make_program(rng, depth, variable_ids):
    if not 1 <= depth <= 8 or depth > len(variable_ids):
        raise ValueError("invalid depth or variable inventory")
    path = rng.sample(tuple(variable_ids), depth)
    target = rng.choice(CONSTANT_IDS)
    assignments = {left: right for left, right in zip(path[:-1], path[1:])}
    assignments[path[-1]] = target
    remaining = [v for v in variable_ids if v not in set(path)]
    rng.shuffle(remaining)
    while len(remaining) >= 2:
        n = min(rng.randint(2, 4), len(remaining))
        chain, remaining = remaining[:n], remaining[n:]
        for left, right in zip(chain[:-1], chain[1:]):
            assignments[left] = right
        assignments[chain[-1]] = rng.choice(CONSTANT_IDS)
    for v in remaining:
        assignments[v] = rng.choice(CONSTANT_IDS)
    records = [(l, 6, r) for l, r in assignments.items()]
    rng.shuffle(records)
    return {"query_variable": path[0], "target": target, "depth": depth,
            "records": records, "path": path}

def resolve(program):
    table = {l:r for l,_,r in program["records"]}
    current, seen, hops = program["query_variable"], set(), 0
    while current not in CONSTANT_IDS:
        if current in seen or current not in table:
            raise ValueError("invalid generated chain")
        seen.add(current); current = table[current]; hops += 1
        if hops > len(program["records"]): raise ValueError("cycle")
    return current, hops

def copy_distribution_logits(weights, rhs_ids, vocab_size=VOCAB_SIZE):
    """Aggregate attention mass by RHS token and return exact log probabilities."""
    if weights.ndim != 2 or rhs_ids.shape != weights.shape:
        raise ValueError("weights and rhs_ids must have matching [batch, records] shapes")
    if rhs_ids.numel() and (int(rhs_ids.min()) < 0 or int(rhs_ids.max()) >= vocab_size):
        raise ValueError("RHS token ID outside vocabulary")
    probs = torch.zeros((weights.shape[0], vocab_size),
                        dtype=weights.dtype, device=weights.device)
    probs.scatter_add_(1, rhs_ids, weights)
    # Absent symbols have exactly zero probability (logit -inf), rather than
    # an artificial epsilon mass that changes the normalized copy distribution.
    logits = torch.where(
        probs > 0,
        probs.clamp_min(torch.finfo(probs.dtype).tiny).log(),
        torch.full_like(probs, float("-inf")),
    )
    return logits, probs


class CopyKVReader(nn.Module):
    def __init__(self, d_model, init_mode, seed):
        super().__init__()
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.log_temperature = nn.Parameter(torch.tensor(2.5))
        if init_mode == "identity":
            nn.init.eye_(self.query.weight); nn.init.eye_(self.key.weight)
        elif init_mode == "independent_orthogonal":
            g = torch.Generator().manual_seed(seed + 8107)
            q = torch.randn(d_model, d_model, generator=g)
            k = torch.randn(d_model, d_model, generator=g)
            self.query.weight.data.copy_(torch.linalg.qr(q).Q)
            self.key.weight.data.copy_(torch.linalg.qr(k).Q)
        else:
            raise ValueError("unknown init mode")
    def forward(self, query, lhs_embeddings, rhs_ids, record_mask):
        q = F.normalize(self.query(query), dim=-1)
        k = F.normalize(self.key(lhs_embeddings), dim=-1)
        scores = torch.einsum("bd,brd->br", q, k)
        scores = scores * self.log_temperature.exp().clamp(max=100)
        scores = scores.masked_fill(~record_mask.bool(), torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        # Exact differentiable copy distribution: no LM-head row is needed
        # for a symbol that never appeared in training.
        logits, _ = copy_distribution_logits(weights, rhs_ids, VOCAB_SIZE)
        return logits, weights

def build_model(seed):
    model = build_model_for_seed(seed)
    if model.config.vocab_size != VOCAB_SIZE:
        raise AssertionError("unexpected vocabulary size")
    return model

def query_state(model, query_ids):
    prompt = torch.stack((torch.ones_like(query_ids), torch.full_like(query_ids, 2),
                          query_ids, torch.full_like(query_ids, 3)), dim=1)
    hidden = model.forward_layer_range(model.token_embedding(prompt),
        layer_start=0, layer_end=1)["hidden_states"][:, 3]
    return model.token_embedding(query_ids) + 0.1 * hidden

def build_schedule(seed, steps):
    rng = random.Random(seed + 101)
    schedule, digest = [], hashlib.sha256()
    for _ in range(steps):
        batch = [make_program(rng, rng.choice(TRAIN_DEPTHS), TRAIN_IDS)
                 for _ in range(BATCH_SIZE)]
        row = [{"query_variable":p["query_variable"], "target":p["target"],
                "records":p["records"], "path":p["path"]} for p in batch]
        digest.update(json.dumps(row, sort_keys=True).encode()+b"\n")
        schedule.append(batch)
    return schedule, digest.hexdigest()

def _record_batch(programs):
    lhs = torch.tensor([[r[0] for r in p["records"]] for p in programs], dtype=torch.long)
    rhs = torch.tensor([[r[2] for r in p["records"]] for p in programs], dtype=torch.long)
    return lhs, rhs, torch.ones_like(lhs, dtype=torch.bool)

def _embedding_geometry(rows):
    singular = torch.linalg.svdvals(rows.detach().float())
    smallest = float(singular.min().item())
    largest = float(singular.max().item())
    return {
        "rank": int(torch.linalg.matrix_rank(rows.detach().float()).item()),
        "singular_values": [float(x) for x in singular.tolist()],
        "condition_number": largest / max(smallest, 1e-12),
    }


def _tensor_bytes(value):
    raw = (
        value.detach().to(device="cpu").contiguous().reshape(-1)
        .view(torch.uint8).clone()
    )
    payload = bytes(raw.untyped_storage())
    if len(payload) != raw.numel():
        raise RuntimeError("tensor byte payload length does not match uint8 view")
    return payload


def _parameter_digest(parameters):
    digest = hashlib.sha256()
    for name, value in parameters:
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(_tensor_bytes(value))
    return digest.hexdigest()


def _module_state_digest(module):
    state = list(module.named_parameters())
    state.extend((f"buffer:{name}", value) for name, value in module.named_buffers())
    return _parameter_digest(state)


def _address_mass_audit(records, expected_lhs, expected_rhs, distribution):
    lhs_ids = [int(lhs) for lhs, _relation, _rhs in records]
    if len(set(lhs_ids)) != len(lhs_ids):
        raise ValueError("record LHS addresses must be unique")
    expected_keys = {str(lhs) for lhs in lhs_ids}
    if set(distribution) != expected_keys:
        raise ValueError("attention distribution must contain each LHS address exactly once")
    probabilities = [float(distribution[key]) for key in expected_keys]
    if any(not math.isfinite(value) or value < 0.0 for value in probabilities):
        raise ValueError("attention distribution must contain finite non-negative mass")
    if not math.isclose(sum(probabilities), 1.0, rel_tol=0.0, abs_tol=1e-5):
        raise ValueError("attention distribution must sum to one")
    gold_records = [row for row in records if row[0] == expected_lhs]
    if len(gold_records) != 1 or gold_records[0][2] != expected_rhs:
        raise ValueError("expected query must identify exactly one gold record with the expected RHS")
    gold_mass = float(distribution[str(expected_lhs)])
    distractors = [
        lhs for lhs, _relation, rhs in records
        if lhs != expected_lhs and rhs == expected_rhs
    ]
    other_rhs = [
        lhs for lhs, _relation, rhs in records
        if lhs != expected_lhs and rhs != expected_rhs
    ]
    distractor_mass = sum(float(distribution[str(lhs)]) for lhs in distractors)
    other_rhs_mass = sum(float(distribution[str(lhs)]) for lhs in other_rhs)
    total_mass = gold_mass + distractor_mass + other_rhs_mass
    return {
        "gold_record_attention_mass": gold_mass,
        "same_rhs_distractor_attention_mass": distractor_mass,
        "other_rhs_attention_mass": other_rhs_mass,
        "total_attention_mass": total_mass,
        "same_rhs_distractor_record_count": len(distractors),
    }


def _mean_present(values):
    present = [value for value in values if value is not None]
    return statistics.mean(present) if present else None

def train(seed, schedule, init_mode):
    torch.manual_seed(seed)
    model = build_model(seed)
    reader = CopyKVReader(model.config.d_model, init_mode, seed)
    # Capture the exact untrained model/reader state to distinguish a useful
    # identity prior from generalization learned during optimization.
    initial_model_snapshot = copy.deepcopy(model).eval()
    initial_reader_snapshot = copy.deepcopy(reader).eval()
    initial_model_sha256 = _module_state_digest(model)
    initial_reader_sha256 = _module_state_digest(reader)
    post_construction_rng_state_sha256 = hashlib.sha256(_tensor_bytes(torch.get_rng_state())).hexdigest()
    torch.manual_seed(seed + 500003)
    training_rng_state_sha256 = hashlib.sha256(_tensor_bytes(torch.get_rng_state())).hexdigest()
    train_geometry_before = _embedding_geometry(model.token_embedding.weight[list(TRAIN_IDS)])
    heldout_before = model.token_embedding.weight[list(HELDOUT_IDS)].detach().clone()
    # Held-out symbol rows may be read, but never receive gradient updates.
    def mask_heldout_rows(grad):
        grad = grad.clone()
        grad[list(HELDOUT_IDS)] = 0
        return grad
    hook = model.token_embedding.weight.register_hook(mask_heldout_rows)
    initial = {n:p.detach().clone() for n,p in list(model.named_parameters())+
               [("reader."+n,p) for n,p in reader.named_parameters()]}
    optimizer = torch.optim.AdamW(list(model.parameters())+list(reader.parameters()),
                                  lr=0.004, weight_decay=0.0)
    losses=[]
    for batch in schedule:
        model.train(); optimizer.zero_grad(set_to_none=True)
        lhs,rhs,mask = _record_batch(batch)
        lhs_emb = model.token_embedding(lhs)
        hop_losses=[]
        for hop in range(max(len(p["path"]) for p in batch)):
            ids=[i for i,p in enumerate(batch) if len(p["path"])>hop]
            active=[batch[i] for i in ids]
            qids=torch.tensor([p["path"][hop] for p in active],dtype=torch.long)
            targets=torch.tensor([p["path"][hop+1] if hop+1<len(p["path"]) else p["target"]
                                  for p in active],dtype=torch.long)
            q=query_state(model,qids)
            logits,_=reader(q,lhs_emb[ids],rhs[ids],mask[ids])
            hop_losses.append(F.nll_loss(F.log_softmax(logits,dim=-1),targets))
        loss=torch.stack(hop_losses).mean()
        if not torch.isfinite(loss): raise RuntimeError("non-finite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(reader.parameters()),1.0)
        optimizer.step(); losses.append(float(loss.detach()))
    hook.remove()
    changed=sum(not torch.equal(initial[n],p.detach()) for n,p in
                list(model.named_parameters())+[("reader."+n,p) for n,p in reader.named_parameters()])
    heldout_after=model.token_embedding.weight[list(HELDOUT_IDS)].detach()
    heldout_unchanged=torch.equal(heldout_before,heldout_after)
    train_geometry_after = _embedding_geometry(model.token_embedding.weight[list(TRAIN_IDS)])
    return (model.eval(),reader.eval()), {
        "seed":seed,"init_mode":init_mode,"steps":len(schedule),
        "changed_parameter_count":changed,"heldout_embedding_rows_unchanged":heldout_unchanged,
        "initial_model_sha256":initial_model_sha256,
        "initial_reader_sha256":initial_reader_sha256,
        "training_rng_state_sha256":training_rng_state_sha256,
        "post_construction_rng_state_sha256":post_construction_rng_state_sha256,
        "train_embedding_geometry_before":train_geometry_before,
        "train_embedding_geometry_after":train_geometry_after,
        "loss_first_20":statistics.mean(losses[:20]),"loss_last_20":statistics.mean(losses[-20:]),
        "schedule_sha256":None,
    }, (initial_model_snapshot, initial_reader_snapshot)

@torch.no_grad()
def step(model,reader,current,records):
    lhs=torch.tensor([[r[0] for r in records]],dtype=torch.long)
    rhs=torch.tensor([[r[2] for r in records]],dtype=torch.long)
    mask=torch.ones_like(lhs,dtype=torch.bool)
    q=query_state(model,torch.tensor([current],dtype=torch.long))
    logits,weights=reader(q,model.token_embedding(lhs),rhs,mask)
    probs=logits.softmax(-1)
    pred=int(probs.argmax(-1).item())
    entropy=float((-(weights*weights.clamp_min(1e-12).log()).sum(-1)).item())
    order=int(weights.argmax(-1).item())
    lhs_values = [int(value) for value in lhs[0].tolist()]
    if len(set(lhs_values)) != len(lhs_values):
        raise ValueError("record LHS addresses must be unique")
    address_distribution = {
        str(lhs_values[index]): float(weights[0, index].item())
        for index in range(lhs.shape[1])
    }
    if len(address_distribution) != len(records) or not math.isclose(
        sum(address_distribution.values()), 1.0, rel_tol=0.0, abs_tol=1e-5
    ):
        raise RuntimeError("logical address attention distribution is incomplete or unnormalized")
    return pred, {"query":current,"top1_lhs":records[order][0],
        "top1_weight":float(weights[0,order].item()),"attention_entropy":entropy,
        "address_distribution_by_lhs":address_distribution,
        "predicted_next":pred}

@torch.no_grad()
def predict(model,reader,query,records):
    current=int(query); trace=[]
    for _ in range(MAX_HOPS):
        current,diag=step(model,reader,current,records); trace.append(diag)
        if current in CONSTANT_IDS: break
        if current not in TRAIN_IDS and current not in HELDOUT_IDS: break
    return current,trace

@torch.no_grad()
def evaluate(model,reader,programs):
    rows=[]
    for p in programs:
        # Inference API receives only query and records. Oracle path is used
        # afterwards by the evaluator to align the diagnostic trace.
        pred,trace=predict(model,reader,p["query_variable"],p["records"])
        correct_lhs=[]; query_identity=[]; retrieval_given_correct_query=[]; hop_token=[]
        per_hop_executed=[]; per_hop_error_type=[]
        gold_record_mass=[]; same_rhs_distractor_mass=[]; other_rhs_mass=[]; total_attention_mass=[]; same_rhs_distractor_count=[]
        for h in range(len(p["path"])):
            expected_query=p["path"][h]
            expected_next=(p["path"][h+1] if h+1<len(p["path"]) else p["target"])
            if h>=len(trace):
                per_hop_executed.append(False)
                query_identity.append(None)
                retrieval_given_correct_query.append(None)
                correct_lhs.append(None)
                hop_token.append(None)
                per_hop_error_type.append("not_reached")
                gold_record_mass.append(None)
                same_rhs_distractor_mass.append(None)
                other_rhs_mass.append(None)
                total_attention_mass.append(None)
                same_rhs_distractor_count.append(None)
                continue
            diag=trace[h]
            per_hop_executed.append(True)
            query_ok=diag["query"]==expected_query
            retrieval_ok=diag["top1_lhs"]==expected_query
            query_identity.append(query_ok)
            retrieval_given_correct_query.append(retrieval_ok if query_ok else None)
            correct_lhs.append(query_ok and retrieval_ok)
            token_ok=diag["predicted_next"]==expected_next
            hop_token.append(token_ok)
            if not query_ok:
                error_type="query_identity_error"
            elif not retrieval_ok and token_ok:
                error_type="retrieval_miss_token_correct"
            elif not retrieval_ok and not token_ok:
                error_type="retrieval_miss_and_token_error"
            elif not token_ok:
                error_type="answer_token_error"
            else:
                error_type=None
            per_hop_error_type.append(error_type)
            if query_ok:
                mass_audit = _address_mass_audit(
                    p["records"], expected_query, expected_next,
                    diag["address_distribution_by_lhs"],
                )
                gold_record_mass.append(mass_audit["gold_record_attention_mass"])
                same_rhs_distractor_mass.append(mass_audit["same_rhs_distractor_attention_mass"])
                other_rhs_mass.append(mass_audit["other_rhs_attention_mass"])
                total_attention_mass.append(mass_audit["total_attention_mass"])
                same_rhs_distractor_count.append(mass_audit["same_rhs_distractor_record_count"])
            else:
                gold_record_mass.append(None)
                same_rhs_distractor_mass.append(None)
                other_rhs_mass.append(None)
                total_attention_mass.append(None)
                same_rhs_distractor_count.append(None)
        first_record_error=next((h+1 for h in range(len(p["path"]))
            if h<len(trace) and (not query_identity[h] or not correct_lhs[h])),None)
        first_error=next((h+1 for h in range(min(len(p["path"]), len(trace)))
            if not query_identity[h] or not hop_token[h]),None)
        if first_error is None and pred != p["target"] and len(trace) < len(p["path"]):
            first_error = len(trace) + 1
        first_error_type=(
            "early_termination" if first_error is not None and first_error>len(trace)
            else per_hop_error_type[first_error-1] if first_error is not None
            else None
        )
        rows.append({"gold":p["target"],"prediction":pred,"correct":pred==p["target"],
            "order_trace":trace,"per_hop_query_identity":query_identity,
            "per_hop_lhs_hit":correct_lhs,
            "per_hop_retrieval_given_correct_query":retrieval_given_correct_query,
            "per_hop_token_correct":hop_token,
            "per_hop_error_type":per_hop_error_type,
            "per_hop_executed":per_hop_executed,
            "hops_reached":len(trace),
            "per_hop_gold_record_attention_mass":gold_record_mass,
            "per_hop_same_rhs_distractor_attention_mass":same_rhs_distractor_mass,
            "per_hop_other_rhs_attention_mass":other_rhs_mass,
            "per_hop_total_attention_mass":total_attention_mass,
            "per_hop_same_rhs_distractor_record_count":same_rhs_distractor_count,
            "first_record_error_hop":first_record_error,
            "first_error_hop":first_error,
            "first_error_type":first_error_type})
    return rows

def paired_order_programs(programs,seed):
    expanded=[]
    for i,p in enumerate(programs):
        rng=random.Random(seed+i*31); order=list(range(len(p["records"]))); rng.shuffle(order)
        a=dict(p); a["records"]=[p["records"][j] for j in order]
        b=dict(p); b["records"]=list(reversed(a["records"]))
        expanded.extend((a,b))
    return expanded

def run(output,steps):
    torch.set_num_threads(1); per_seed=[]; gates={}
    for seed in SEEDS:
        schedule,sched_hash=build_schedule(seed,steps)
        init_rows=[]
        for mode in ("identity","independent_orthogonal"):
            (model,reader),train_ev,(initial_model,initial_reader)=train(seed,schedule,mode)
            train_ev["schedule_sha256"]=sched_hash
            split_results=[]
            for split,ids in (("seen",EVAL_SEEN_IDS),("unseen",HELDOUT_IDS)):
                depths=[]
                for depth in EVAL_DEPTHS:
                    rng=random.Random(seed*1009+depth+(0 if split=="seen" else 90001))
                    programs=[make_program(rng,depth,ids) for _ in range(EVAL_PROGRAMS_PER_DEPTH)]
                    for p in programs:
                        answer,hops=resolve(p)
                        if answer!=p["target"] or hops!=depth: raise AssertionError("bad oracle sample")
                    expanded=paired_order_programs(programs,seed*13+depth)
                    initial_evaluated=evaluate(initial_model,initial_reader,expanded)
                    evaluated=evaluate(model,reader,expanded)
                    acc=statistics.mean(x["correct"] for x in evaluated)
                    initial_acc=statistics.mean(x["correct"] for x in initial_evaluated)
                    invariant=statistics.mean(evaluated[i]["prediction"]==evaluated[i+1]["prediction"]
                                              for i in range(0,len(evaluated),2))
                    initial_invariant=statistics.mean(
                        initial_evaluated[i]["prediction"]==initial_evaluated[i+1]["prediction"]
                        for i in range(0,len(initial_evaluated),2))
                    per_hop_diagnostics=[]
                    for hop in range(depth):
                        hop_rows=[x for x in evaluated if hop<len(x["per_hop_query_identity"])]
                        conditional=[x["per_hop_retrieval_given_correct_query"][hop]
                                     for x in hop_rows
                                     if x["per_hop_retrieval_given_correct_query"][hop] is not None]
                        per_hop_diagnostics.append({
                            "hop":hop+1,
                            "query_identity_accuracy":_mean_present(
                                x["per_hop_query_identity"][hop] for x in hop_rows),
                            "retrieval_end_to_end_accuracy":_mean_present(
                                x["per_hop_lhs_hit"][hop] for x in hop_rows),
                            "retrieval_given_correct_query_accuracy":_mean_present(conditional),
                            "next_hop_token_accuracy":_mean_present(
                                x["per_hop_token_correct"][hop] for x in hop_rows),
                            "hops_reached":sum(x["per_hop_executed"][hop] for x in hop_rows),
                            "hop_execution_rate":statistics.mean(
                                x["per_hop_executed"][hop] for x in hop_rows),
                            "mass_audit_examples":sum(
                                x["per_hop_gold_record_attention_mass"][hop] is not None
                                for x in hop_rows),
                            "mean_gold_record_attention_mass":_mean_present(
                                x["per_hop_gold_record_attention_mass"][hop] for x in hop_rows),
                            "mean_same_rhs_distractor_attention_mass":_mean_present(
                                x["per_hop_same_rhs_distractor_attention_mass"][hop] for x in hop_rows),
                            "mean_other_rhs_attention_mass":_mean_present(
                                x["per_hop_other_rhs_attention_mass"][hop] for x in hop_rows),
                            "mean_total_attention_mass":_mean_present(
                                x["per_hop_total_attention_mass"][hop] for x in hop_rows),
                            "same_rhs_distractor_example_count":sum(
                                x["per_hop_same_rhs_distractor_record_count"][hop] is not None
                                and x["per_hop_same_rhs_distractor_record_count"][hop] > 0
                                for x in hop_rows),
                        })
                    depths.append({"depth":depth,"initial_accuracy":initial_acc,
                        "initial_order_invariance":initial_invariant,
                        "accuracy":acc,"order_invariance":invariant,
                        "examples":len(programs),"per_hop_diagnostics":per_hop_diagnostics,
                        "mean_hop_lhs_hit":_mean_present(
                            v for x in evaluated for v in x["per_hop_lhs_hit"]),
                        "mean_hop_query_identity_accuracy":_mean_present(
                            v for x in evaluated for v in x["per_hop_query_identity"]),
                        "mean_hop_retrieval_given_correct_query":_mean_present(
                            v for x in evaluated for v in x["per_hop_retrieval_given_correct_query"]),
                        "mean_hop_token_accuracy":_mean_present(
                            v for x in evaluated for v in x["per_hop_token_correct"]),
                        "mean_gold_record_attention_mass":_mean_present(
                            v for x in evaluated for v in x["per_hop_gold_record_attention_mass"]),
                        "mean_same_rhs_distractor_attention_mass":_mean_present(
                            v for x in evaluated for v in x["per_hop_same_rhs_distractor_attention_mass"]),
                        "mean_other_rhs_attention_mass":_mean_present(
                            v for x in evaluated for v in x["per_hop_other_rhs_attention_mass"]),
                        "mean_total_attention_mass":_mean_present(
                            v for x in evaluated for v in x["per_hop_total_attention_mass"]),
                        "max_abs_attention_mass_error":max(
                            (abs(v - 1.0) for x in evaluated
                             for v in x["per_hop_total_attention_mass"] if v is not None),
                            default=None),
                        "mass_audit_examples":sum(
                            v is not None for x in evaluated
                            for v in x["per_hop_gold_record_attention_mass"]),
                        "hops_reached_total":sum(x["hops_reached"] for x in evaluated),
                        "mean_hops_reached":statistics.mean(x["hops_reached"] for x in evaluated),
                        "same_rhs_distractor_hop_count":sum(
                            v is not None and v > 0 for x in evaluated
                            for v in x["per_hop_same_rhs_distractor_record_count"]),
                        "mean_attention_entropy":statistics.mean(
                            d["attention_entropy"] for x in evaluated for d in x["order_trace"]),
                        "mean_top1_weight":statistics.mean(
                            d["top1_weight"] for x in evaluated for d in x["order_trace"]),
                        "first_error_hop_counts":{str(h):sum(x["first_error_hop"]==h for x in evaluated)
                            for h in range(1,MAX_HOPS+1)}})
                split_results.append({"split":split,"depths":depths})
            init_rows.append({"training":train_ev,"splits":split_results})
        per_seed.append({"seed":seed,"initializations":init_rows})
    for mode_index,mode in enumerate(("identity","independent_orthogonal")):
        for split in ("seen","unseen"):
            values=[s["initializations"][mode_index]["splits"][0 if split=="seen" else 1]["depths"]
                    for s in per_seed]
            gates[f"{mode}_{split}_accuracy_all_seed_depths"]=all(
                d["accuracy"]>=MIN_ACCURACY for seed_depths in values for d in seed_depths)
            gates[f"{mode}_{split}_order_invariant"]=all(
                d["order_invariance"]==1.0 for seed_depths in values for d in seed_depths)
            gates[f"{mode}_{split}_per_hop_query_identity"]=all(
                h["hops_reached"] > 0 and h["query_identity_accuracy"] is not None
                and h["query_identity_accuracy"]>=MIN_ACCURACY
                for seed_depths in values for d in seed_depths for h in d["per_hop_diagnostics"])
            gates[f"{mode}_{split}_per_hop_retrieval_end_to_end"]=all(
                h["hops_reached"] > 0 and h["retrieval_end_to_end_accuracy"] is not None
                and h["retrieval_end_to_end_accuracy"]>=MIN_ACCURACY
                for seed_depths in values for d in seed_depths for h in d["per_hop_diagnostics"])
            gates[f"{mode}_{split}_per_hop_next_token"]=all(
                h["hops_reached"] > 0 and h["next_hop_token_accuracy"] is not None
                and h["next_hop_token_accuracy"]>=MIN_ACCURACY
                for seed_depths in values for d in seed_depths for h in d["per_hop_diagnostics"])
        gates[f"{mode}_all_training_updates"]=all(
            s["initializations"][mode_index]["training"]["changed_parameter_count"]>0 for s in per_seed)
        gates[f"{mode}_train_embedding_basis_full_rank_before_training"]=all(
            s["initializations"][mode_index]["training"]["train_embedding_geometry_before"]["rank"]==len(TRAIN_IDS)
            for s in per_seed)
        gates[f"{mode}_heldout_embedding_rows_frozen"]=all(
            s["initializations"][mode_index]["training"]["heldout_embedding_rows_unchanged"] for s in per_seed)
    gates["all_arms_share_paired_initial_model_per_seed"] = all(
        len({row["training"]["initial_model_sha256"] for row in seed_row["initializations"]}) == 1
        for seed_row in per_seed
    )
    gates["all_arms_share_training_rng_state_per_seed"] = all(
        len({row["training"]["training_rng_state_sha256"] for row in seed_row["initializations"]}) == 1
        for seed_row in per_seed
    )
    gates["address_mass_audit_has_correct_query_coverage"] = all(
        depth_row["mass_audit_examples"] > 0
        for seed_row in per_seed
        for initialization in seed_row["initializations"]
        for split in initialization["splits"]
        for depth_row in split["depths"]
    )
    gates["address_mass_audit_is_finite"] = all(
        math.isfinite(value)
        for seed_row in per_seed
        for initialization in seed_row["initializations"]
        for split in initialization["splits"]
        for depth_row in split["depths"]
        for value in (
            depth_row["mean_gold_record_attention_mass"],
            depth_row["mean_same_rhs_distractor_attention_mass"],
            depth_row["mean_other_rhs_attention_mass"],
            depth_row["mean_total_attention_mass"],
        )
        if value is not None
    )
    gates["address_mass_partitions_sum_to_one"] = all(
        depth_row["max_abs_attention_mass_error"] is not None
        and depth_row["max_abs_attention_mass_error"] <= 1e-5
        for seed_row in per_seed
        for initialization in seed_row["initializations"]
        for split in initialization["splits"]
        for depth_row in split["depths"]
    )
    gates["duplicate_rhs_distractor_scenarios_reported"] = all(
        sum(
            depth_row["same_rhs_distractor_hop_count"]
            for initialization in seed_row["initializations"]
            for split in initialization["splits"]
            for depth_row in split["depths"]
        ) > 0
        for seed_row in per_seed
    )
    result={"schema_version":1,"experiment":"iterative KV unseen-symbol and initialization generalization",
        "scope":"synthetic unique-LHS binding only; no natural-language or conflict-resolution claim",
        "paired_control_note":"Transformer module state and post-construction training RNG are matched across arms; reader initialization is mode-specific and intentionally differs.",
        "train_variable_ids":list(TRAIN_IDS),"eval_seen_variable_ids":list(EVAL_SEEN_IDS),
        "heldout_variable_ids":list(HELDOUT_IDS),
        "constant_ids":list(CONSTANT_IDS),"train_depths":list(TRAIN_DEPTHS),
        "evaluation_depths":list(EVAL_DEPTHS),"steps_per_seed":steps,"minimum_accuracy":MIN_ACCURACY,
        "per_seed":per_seed,"acceptance_gates":gates,
        "failed_acceptance_gates":[k for k,v in gates.items() if not v],
        "provenance":{"python":platform.python_version(),"torch":str(torch.__version__),
            "github_run_id":os.getenv("GITHUB_RUN_ID"),"github_sha":os.getenv("GITHUB_SHA"),
            "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}}
    path=Path(output); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,sort_keys=True),encoding="utf-8")
    print(json.dumps({"failed_acceptance_gates":result["failed_acceptance_gates"],"output":str(path)},indent=2))
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default="artifacts/context_unseen_symbol_kv_binding.json")
    parser.add_argument("--steps",type=int,default=STEPS)
    args=parser.parse_args()
    result=run(args.output,args.steps)
    raise SystemExit(1 if result["failed_acceptance_gates"] else 0)

if __name__=="__main__": main()
