"""Paired ablation: RHS copy loss alone vs RHS copy plus gold-record addressing loss.

Uses the same unseen-symbol setup, initializations, programs, record orders, and
training schedules. Only the addressing-loss weight differs. Synthetic evidence.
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

def gold_record_indices_for_queries(lhs_ids, query_ids):
    """Return the unique record index whose LHS equals each query variable."""
    matches=lhs_ids.eq(query_ids.unsqueeze(1))
    counts=matches.sum(dim=1)
    if not torch.all(counts==1):
        raise ValueError("each query must match exactly one LHS record")
    return matches.to(torch.int64).argmax(dim=1)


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

def train(seed, schedule, init_mode, address_loss_weight=0.0):
    torch.manual_seed(seed)
    model = build_model(seed)
    reader = CopyKVReader(model.config.d_model, init_mode, seed)
    # Capture the exact untrained model/reader state to distinguish a useful
    # identity prior from generalization learned during optimization.
    initial_model_snapshot = copy.deepcopy(model).eval()
    initial_reader_snapshot = copy.deepcopy(reader).eval()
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
    losses=[]; address_losses_seen=[]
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
            logits,weights=reader(q,lhs_emb[ids],rhs[ids],mask[ids])
            hop_losses.append(F.nll_loss(F.log_softmax(logits,dim=-1),targets))
            if address_loss_weight:
                gold_record_idx=gold_record_indices_for_queries(lhs[ids],qids)
                address_loss=F.nll_loss(
                    weights.clamp_min(torch.finfo(weights.dtype).tiny).log(),
                    gold_record_idx)
                address_losses_seen.append(float(address_loss.detach()))
                hop_losses[-1]=hop_losses[-1]+address_loss_weight*address_loss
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
        "train_embedding_geometry_before":train_geometry_before,
        "train_embedding_geometry_after":train_geometry_after,
        "loss_first_20":statistics.mean(losses[:20]),"loss_last_20":statistics.mean(losses[-20:]),
        "address_loss_weight":address_loss_weight,
        "address_loss_mean":statistics.mean(address_losses_seen) if address_losses_seen else None,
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
    return pred, {"query":current,"top1_lhs":records[order][0],
        "top1_weight":float(weights[0,order].item()),"attention_entropy":entropy,
        "record_attention":[float(x) for x in weights[0].tolist()],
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
def _meets_execution_coverage(value):
    return value is not None and value >= MIN_ACCURACY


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


def evaluate(model,reader,programs):
    rows=[]
    for p in programs:
        # Inference API receives only query and records. Oracle path is used
        # afterwards by the evaluator to align the diagnostic trace.
        pred,trace=predict(model,reader,p["query_variable"],p["records"])
        correct_lhs=[]; query_identity=[]; retrieval_given_correct_query=[]; hop_token=[]
        gold_attention_mass=[]; error_types=[]
        for h in range(len(p["path"])):
            expected_query=p["path"][h]
            expected_next=(p["path"][h+1] if h+1<len(p["path"]) else p["target"])
            if h>=len(trace):
                query_identity.append(None)
                retrieval_given_correct_query.append(None)
                correct_lhs.append(None)
                hop_token.append(None)
                gold_attention_mass.append(None)
                error_types.append(_classify_hop_error(executed=False))
                continue
            diag=trace[h]
            query_ok=diag["query"]==expected_query
            retrieval_ok=diag["top1_lhs"]==diag["query"]
            token_ok=diag["predicted_next"]==expected_next
            query_identity.append(query_ok)
            retrieval_given_correct_query.append(retrieval_ok if query_ok else None)
            # Reader LHS accuracy is measured against the actual query it received.
            # Oracle path consistency is reported separately and is not a reader metric.
            correct_lhs.append(retrieval_ok)
            hop_token.append(token_ok)
            if query_ok:
                gold_idx=next(i for i,r in enumerate(p["records"]) if r[0]==expected_query)
                gold_attention_mass.append(diag["record_attention"][gold_idx])
            else:
                # This mass is conditional on the model following the oracle
                # query. A misaligned query is not a valid gold-address trial.
                gold_attention_mass.append(None)
            error_types.append(_classify_hop_error(
                executed=True, query_ok=query_ok,
                record_top1_ok=retrieval_ok, token_ok=token_ok))
        first_error_index=next((i for i,t in enumerate(error_types)
            if t in {"query_propagation_error","token_output_error",
                     "record_retrieval_error_with_wrong_token"}),None)
        if first_error_index is None and pred!=p["target"] and len(trace)<len(p["path"]):
            first_error_index=len(trace)
        first_record_error_index=next((i for i in range(len(p["path"]))
            if i<len(trace) and trace[i]["top1_lhs"] != trace[i]["query"]),None)
        first_error=first_error_index+1 if first_error_index is not None else None
        first_error_type=error_types[first_error_index] if first_error_index is not None else None
        first_record_error=first_record_error_index+1 if first_record_error_index is not None else None
        rows.append({"gold":p["target"],"prediction":pred,"correct":pred==p["target"],
            "order_trace":trace,"per_hop_query_identity":query_identity,
            "per_hop_lhs_hit":correct_lhs,
            "per_hop_retrieval_given_correct_query":retrieval_given_correct_query,
            "per_hop_token_correct":hop_token,
            "per_hop_gold_record_attention_mass":gold_attention_mass,
            "per_hop_error_type":error_types,
            "first_error_hop":first_error,
            "first_error_type":first_error_type,
            "first_record_error_hop":first_record_error})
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
    torch.set_num_threads(1)
    arms={"copy_only":0.0,"copy_plus_address":1.0}
    per_seed=[]
    for seed in SEEDS:
        schedule,sched_hash=build_schedule(seed,steps)
        arm_rows={}
        for arm,weight in arms.items():
            (model,reader),train_ev,(initial_model,initial_reader)=train(
                seed,schedule,"independent_orthogonal",address_loss_weight=weight)
            train_ev["schedule_sha256"]=sched_hash
            split_results={}
            for split,ids in (("seen",EVAL_SEEN_IDS),("unseen",HELDOUT_IDS)):
                depths=[]
                for depth in EVAL_DEPTHS:
                    rng=random.Random(seed*1009+depth+(0 if split=="seen" else 90001))
                    programs=[make_program(rng,depth,ids) for _ in range(EVAL_PROGRAMS_PER_DEPTH)]
                    for p in programs:
                        answer,hops=resolve(p)
                        if answer!=p["target"] or hops!=depth:
                            raise AssertionError("bad oracle sample")
                    expanded=paired_order_programs(programs,seed*13+depth)
                    initial_eval=evaluate(initial_model,initial_reader,expanded)
                    evaluated=evaluate(model,reader,expanded)
                    acc=statistics.mean(x["correct"] for x in evaluated)
                    initial_acc=statistics.mean(x["correct"] for x in initial_eval)
                    invariant=statistics.mean(
                        evaluated[i]["prediction"]==evaluated[i+1]["prediction"]
                        for i in range(0,len(evaluated),2))
                    initial_invariant=statistics.mean(
                        initial_eval[i]["prediction"]==initial_eval[i+1]["prediction"]
                        for i in range(0,len(initial_eval),2))
                    initial_per_hop=[]
                    for hop in range(depth):
                        initial_rows=[x for x in initial_eval
                                      if hop<len(x["per_hop_query_identity"])
                                      and x["per_hop_query_identity"][hop] is not None]
                        initial_cond=[x["per_hop_retrieval_given_correct_query"][hop]
                                      for x in initial_rows
                                      if x["per_hop_retrieval_given_correct_query"][hop] is not None]
                        initial_masses=[x["per_hop_gold_record_attention_mass"][hop]
                                        for x in initial_rows
                                        if x["per_hop_gold_record_attention_mass"][hop] is not None]
                        initial_per_hop.append({
                            "hop":hop+1,
                            "hops_reached":len(initial_rows),
                            "total_examples":len(initial_eval),
                            "hop_execution_rate":len(initial_rows)/max(len(initial_eval),1),
                            "query_path_consistency":(
                                statistics.mean(x["per_hop_query_identity"][hop] for x in initial_rows)
                                if initial_rows else None),
                            "record_lhs_accuracy":(
                                statistics.mean(x["per_hop_lhs_hit"][hop] for x in initial_rows)
                                if initial_rows else None),
                            "retrieval_given_correct_query_accuracy":(
                                statistics.mean(initial_cond) if initial_cond else None),
                            "next_hop_token_accuracy":(
                                statistics.mean(x["per_hop_token_correct"][hop] for x in initial_rows)
                                if initial_rows else None),
                            "gold_record_attention_mass":(
                                statistics.mean(initial_masses) if initial_masses else None),
                            "conditional_retrieval_n":len(initial_cond),
                            "gold_attention_mass_n":len(initial_masses),
                        })
                    per_hop=[]
                    for hop in range(depth):
                        rows=[x for x in evaluated
                              if hop<len(x["per_hop_query_identity"])
                              and x["per_hop_query_identity"][hop] is not None]
                        cond=[x["per_hop_retrieval_given_correct_query"][hop]
                              for x in rows
                              if x["per_hop_retrieval_given_correct_query"][hop] is not None]
                        masses=[x["per_hop_gold_record_attention_mass"][hop]
                                for x in rows
                                if x["per_hop_gold_record_attention_mass"][hop] is not None]
                        per_hop.append({
                            "hop":hop+1,
                            "hops_reached":len(rows),
                            "total_examples":len(evaluated),
                            "hop_execution_rate":len(rows)/max(len(evaluated),1),
                            "query_path_consistency":(
                                statistics.mean(x["per_hop_query_identity"][hop] for x in rows)
                                if rows else None),
                            "record_lhs_accuracy":(
                                statistics.mean(x["per_hop_lhs_hit"][hop] for x in rows)
                                if rows else None),
                            "retrieval_given_correct_query_accuracy":statistics.mean(cond) if cond else None,
                            "next_hop_token_accuracy":(
                                statistics.mean(x["per_hop_token_correct"][hop] for x in rows)
                                if rows else None),
                            "gold_record_attention_mass":statistics.mean(masses) if masses else None,
                            "conditional_retrieval_n":len(cond),
                            "gold_attention_mass_n":len(masses),
                        })
                    depths.append({
                        "depth":depth,"initial_accuracy":initial_acc,
                        "initial_order_invariance":initial_invariant,
                        "initial_per_hop_diagnostics":initial_per_hop,
                        "accuracy":acc,"order_invariance":invariant,
                        "examples":len(programs),"per_hop_diagnostics":per_hop,
                    })
                split_results[split]=depths
            arm_rows[arm]={"training":train_ev,"splits":split_results}
        per_seed.append({"seed":seed,"arms":arm_rows})
    gates={}
    for arm in arms:
        rows=[s["arms"][arm] for s in per_seed]
        for split in ("seen","unseen"):
            values=[r["splits"][split] for r in rows]
            gates[f"{arm}_{split}_accuracy"]=all(
                d["accuracy"]>=MIN_ACCURACY for seed_depths in values for d in seed_depths)
            gates[f"{arm}_{split}_order_invariance"]=all(
                d["order_invariance"]==1.0 for seed_depths in values for d in seed_depths)
            gates[f"{arm}_{split}_per_hop_execution_coverage"]=all(
                _meets_execution_coverage(h["hop_execution_rate"])
                for seed_depths in values for d in seed_depths for h in d["per_hop_diagnostics"])
            gates[f"{arm}_{split}_per_hop_lhs_retrieval"]=all(
                h["hops_reached"] > 0 and h["record_lhs_accuracy"] is not None
                and h["record_lhs_accuracy"]>=MIN_ACCURACY
                for seed_depths in values for d in seed_depths for h in d["per_hop_diagnostics"])
            gates[f"{arm}_{split}_per_hop_next_token"]=all(
                h["hops_reached"] > 0 and h["next_hop_token_accuracy"] is not None
                and h["next_hop_token_accuracy"]>=MIN_ACCURACY
                for seed_depths in values for d in seed_depths for h in d["per_hop_diagnostics"])
            gates[f"{arm}_{split}_per_hop_gold_attention_mass"]=all(
                h["gold_record_attention_mass"] is not None and
                h["gold_record_attention_mass"]>=MIN_ACCURACY
                for seed_depths in values for d in seed_depths for h in d["per_hop_diagnostics"])
        gates[f"{arm}_all_training_updates"]=all(
            r["training"]["changed_parameter_count"]>0 for r in rows)
    gates["paired_training_schedules"]=all(
        s["arms"]["copy_only"]["training"]["schedule_sha256"]==
        s["arms"]["copy_plus_address"]["training"]["schedule_sha256"] for s in per_seed)
    result={
        "schema_version":1,
        "execution_coverage_interpretation":(
            "Per-hop execution coverage is the fraction of traces reaching a hop. "
            "It is correlated with end-to-end accuracy and is not independent evidence; "
            "it prevents unmeasured hops from passing vacuously."
        ),
        "record_lhs_metric_interpretation":(
            "record_lhs_accuracy compares top1_lhs with the actual query received by the reader. "
            "query_path_consistency compares that query with the oracle path and is not an "
            "independent reader-identity metric."
        ),
        "experiment":"paired RHS copy loss vs copy plus gold-record address supervision",
        "scope":"synthetic unseen-symbol unique-LHS binding; objective ablation only",
        "arms":{k:{"address_loss_weight":v} for k,v in arms.items()},
        "train_variable_ids":list(TRAIN_IDS),"eval_seen_variable_ids":list(EVAL_SEEN_IDS),
        "heldout_variable_ids":list(HELDOUT_IDS),"constant_ids":list(CONSTANT_IDS),
        "train_depths":list(TRAIN_DEPTHS),"evaluation_depths":list(EVAL_DEPTHS),
        "steps_per_seed":steps,"minimum_accuracy":MIN_ACCURACY,
        "per_seed":per_seed,"acceptance_gates":gates,
        "failed_acceptance_gates":[k for k,v in gates.items() if not v],
        "provenance":{"python":platform.python_version(),"torch":str(torch.__version__),
            "github_run_id":os.getenv("GITHUB_RUN_ID"),"github_sha":os.getenv("GITHUB_SHA"),
            "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
    }
    path=Path(output); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,sort_keys=True),encoding="utf-8")
    print(json.dumps({"failed_acceptance_gates":result["failed_acceptance_gates"],
                      "output":str(path)},indent=2))
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default="artifacts/context_unseen_symbol_kv_address_ablation.json")
    parser.add_argument("--steps",type=int,default=STEPS)
    args=parser.parse_args()
    result=run(args.output,args.steps)
    raise SystemExit(1 if result["failed_acceptance_gates"] else 0)

if __name__=="__main__": main()
