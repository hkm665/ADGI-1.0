"""Factorized typed-record supervision ablation.

A shared value head is trained on each independently encoded typed record.
Its per-slot distributions are also aligned with the decoder's autoregressive
output distributions. The auxiliary head is training-only; generation remains
the ordinary ADGI Transformer path.
"""
from __future__ import annotations
import argparse, hashlib, json, statistics
from pathlib import Path
import torch
import torch.nn.functional as F
from adgi.native_transformer import NativeTransformerConfig, build_model
from scripts.context_heldout_composition_experiment import (
    SEEDS, HELDOUT_BY_SEED, STEPS, MIN_ACCURACY, PROMPT,
    TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID,
    VALUE_CONTEXT_IDS, OUTPUT_VALUE_IDS, split_factor_combinations, make_training_batch,
)
from scripts.context_lcsi_heldout_composition_experiment import (
    ROLE_SCHEDULE, fingerprint, evaluate_pair, _update_framed_digest, _update_batch_tensor_digest,
)
AUXILIARY_WEIGHT=0.5
CONSISTENCY_WEIGHT=0.2
LEARNING_RATE=0.006

def factorized_record_targets(context_ids, context_types):
    if context_ids.ndim!=2 or context_types.shape!=context_ids.shape:
        raise ValueError("context IDs and types must both be [batch, records]")
    task=context_types.eq(TASK_RECORD_CHANNEL_ID)
    evidence=context_types.eq(EVIDENCE_RECORD_CHANNEL_ID)
    if not torch.all(task.sum(1)==1) or not torch.all(evidence.sum(1)==1):
        raise ValueError("each example must contain exactly one task and one evidence record")
    tp=task.long().argmax(1); ep=evidence.long().argmax(1)
    rows=torch.arange(context_ids.shape[0],device=context_ids.device)
    value_to_class={v:i for i,v in enumerate(VALUE_CONTEXT_IDS)}
    tv=context_ids[rows,tp]; ev=context_ids[rows,ep]
    if any(int(v) not in value_to_class for v in torch.cat((tv,ev)).tolist()):
        raise ValueError("context value outside shared value inventory")
    tt=torch.tensor([value_to_class[int(v)] for v in tv.tolist()],device=context_ids.device)
    et=torch.tensor([value_to_class[int(v)] for v in ev.tolist()],device=context_ids.device)
    return tp,ep,tt,et

def build_experiment_model(seed):
    torch.manual_seed(seed)
    c=NativeTransformerConfig(vocab_size=64,d_model=32,n_layers=1,n_heads=4,n_kv_heads=2,
        d_ff=64,max_seq_len=8,dropout=0.0,context_types=6,tie_embeddings=False,
        enable_lcsi=True,enable_lcsi_role_conditioning=True,
        enable_lcsi_role_output_readout=False)
    m=build_model(c)
    m.factorized_value_head=torch.nn.Linear(c.d_model,len(VALUE_CONTEXT_IDS))
    return m

def train_seed(seed,heldout,*,steps=STEPS,auxiliary_weight=0.0,initial_state_dict=None):
    if steps<=0 or auxiliary_weight<0: raise ValueError("invalid training configuration")
    torch.manual_seed(seed); model=build_experiment_model(seed)
    if initial_state_dict is not None: model.load_state_dict(initial_state_dict,strict=True)
    initial_fp=fingerprint(model)
    initial={n:p.detach().clone() for n,p in model.named_parameters()}
    opt=torch.optim.AdamW(model.parameters(),lr=LEARNING_RATE,weight_decay=0.0)
    osig=opt.state_dict()
    osig={"state":osig["state"],"param_groups":[{k:v for k,v in g.items() if k!="params"} for g in osig["param_groups"]],
          "parameter_names":[n for n,_ in model.named_parameters()]}
    optimizer_sha=hashlib.sha256(json.dumps(osig,sort_keys=True).encode()).hexdigest()
    gen=torch.Generator().manual_seed(seed+1); schedule=hashlib.sha256()
    _update_framed_digest(schedule,{"kind":"factorized_schedule","seed":seed,"heldout":[list(p) for p in heldout],
        "steps":steps,"role_schedule":list(ROLE_SCHEDULE),"learning_rate":LEARNING_RATE,
        "treatment_variable":"factorized_auxiliary_loss_weight"})
    head_grad=False; last_losses={}
    train_pairs,heldout_pairs=split_factor_combinations(heldout)
    for _ in range(steps):
        (x,labels,cids,ctypes),rows,perms=make_training_batch(heldout,gen)
        for n,t in (("input_ids",x),("labels",labels),("context_ids",cids),("context_types",ctypes)):
            _update_batch_tensor_digest(schedule,n,t)
        _update_framed_digest(schedule,{"kind":"batch_order","rows":rows,"permutations":perms})
        opt.zero_grad(set_to_none=True)
        sv,sm=model.encode_cognitive_state_records(cids.unsqueeze(-1),ctypes.unsqueeze(-1),torch.ones_like(cids.unsqueeze(-1)))
        model.train()
        out=model(x,labels=labels,cognitive_state_vectors=sv,cognitive_state_mask=sm,
            cognitive_state_mode="cross_attention",
            cognitive_state_role_ids=torch.tensor([ROLE_SCHEDULE]*x.shape[0],dtype=torch.long))
        loss=out["loss"]
        if auxiliary_weight:
            tp,ep,tt,et=factorized_record_targets(cids,ctypes)
            bi=torch.arange(cids.shape[0])
            tl=model.factorized_value_head(sv[bi,tp]); el=model.factorized_value_head(sv[bi,ep])
            factor_loss=(F.cross_entropy(tl,tt)+F.cross_entropy(el,et))/2
            # Match decoder slot distributions to the corresponding record value.
            cl=out["logits"][:,len(PROMPT)-1,list(OUTPUT_VALUE_IDS)]
            chl=out["logits"][:,len(PROMPT),list(OUTPUT_VALUE_IDS)]
            clp=F.log_softmax(cl,-1); chlp=F.log_softmax(chl,-1)
            tlp=F.log_softmax(tl,-1); elp=F.log_softmax(el,-1)
            cp=clp.exp(); chp=chlp.exp(); tpv=tlp.exp(); epv=elp.exp()
            consistency=(F.kl_div(clp,tpv,reduction="batchmean")+F.kl_div(tlp,cp,reduction="batchmean")
                +F.kl_div(chlp,epv,reduction="batchmean")+F.kl_div(elp,chp,reduction="batchmean"))/4
            loss=loss+auxiliary_weight*factor_loss+auxiliary_weight*CONSISTENCY_WEIGHT*consistency
            last_losses={"language":float(out["loss"].detach()),"factor":float(factor_loss.detach()),
                         "consistency":float(consistency.detach()),"total":float(loss.detach())}
        loss.backward()
        if auxiliary_weight:
            head_grad=head_grad or (model.factorized_value_head.weight.grad is not None
                and torch.count_nonzero(model.factorized_value_head.weight.grad).item()>0)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
    named=dict(model.named_parameters())
    head_changed=any(not torch.equal(initial[n],named[n].detach()) for n in
        ("factorized_value_head.weight","factorized_value_head.bias"))
    model.eval()
    return model,{"seed":seed,"auxiliary_weight":auxiliary_weight,"initial_parameter_fingerprint":initial_fp,
        "optimizer_initial_state_sha256":optimizer_sha,"training_batch_schedule_sha256":schedule.hexdigest(),
        "steps":steps,"parameters_changed":initial_fp!=fingerprint(model),
        "factorized_head_gradient_nonzero":head_grad,"factorized_head_parameters_changed":head_changed,
        "last_step_losses":last_losses,"train_combinations":[list(p) for p in train_pairs],
        "heldout_combinations":[list(p) for p in heldout_pairs]}

def evaluate_pairs(model,pairs):
    probes=[]; order_predictions={}
    for pair in pairs:
        per_order=evaluate_pair(model,pair)
        order_predictions[tuple(pair)]={int(perm):tuple(result["tokens"]) for perm,result in per_order.items()}
        for perm,result in per_order.items():
            probes.append({"pair":list(pair),"permutation":int(perm),
                "content_correct":bool(result["first_correct"]),"channel_correct":bool(result["second_correct"]),
                "joint_correct":bool(result["joint_correct"]),
                "format_correct":bool(result["length_ok"] and result["first_valid"] and result["second_valid"])})
    n=max(len(probes),1)
    return {f"{k}_accuracy":sum(p[f"{k}_correct"] for p in probes)/n
        for k in ("content","channel","joint","format")} | {
            "examples":len(probes),"probes":probes,
            "record_order_invariant":all(v.get(0)==v.get(1) for v in order_predictions.values())}

def acceptance_exit_code(result):
    """Propagate scientific acceptance failures to the process exit status."""
    if not isinstance(result, dict) or not isinstance(result.get("failed_acceptance_gates"), list):
        raise ValueError("experiment result must contain failed_acceptance_gates")
    return 2 if result["failed_acceptance_gates"] else 0


def main(output_path="artifacts/context_factorized_composition_experiment.json",steps=STEPS):
    rows=[]
    for seed,heldout in zip(SEEDS,HELDOUT_BY_SEED):
        template=build_experiment_model(seed)
        state={n:t.detach().clone() for n,t in template.state_dict().items()}
        shared_fp=fingerprint(template); del template
        base,bt=train_seed(seed,heldout,steps=steps,auxiliary_weight=0.0,initial_state_dict=state)
        cand,ct=train_seed(seed,heldout,steps=steps,auxiliary_weight=AUXILIARY_WEIGHT,initial_state_dict=state)
        train_pairs,heldout_pairs=split_factor_combinations(heldout)
        bh=evaluate_pairs(base,heldout_pairs); ch=evaluate_pairs(cand,heldout_pairs); seen=evaluate_pairs(cand,train_pairs)
        rows.append({"seed":seed,"heldout_combinations":[list(p) for p in heldout_pairs],
            "shared_initial_fingerprint":shared_fp,
            "initial_state_identical":bt["initial_parameter_fingerprint"]==shared_fp and ct["initial_parameter_fingerprint"]==shared_fp,
            "training_batches_identical":bt["training_batch_schedule_sha256"]==ct["training_batch_schedule_sha256"],
            "optimizer_initial_states_identical":bt["optimizer_initial_state_sha256"]==ct["optimizer_initial_state_sha256"],
            "baseline":{"training":bt,"heldout":bh},
            "factorized_auxiliary":{"training":ct,"heldout":ch,"seen":seen},
            "paired_joint_accuracy_delta":ch["joint_accuracy"]-bh["joint_accuracy"]})
    cand=[r["factorized_auxiliary"]["heldout"] for r in rows]
    base=[r["baseline"]["heldout"] for r in rows]
    gates={
        "shared_initialization_all_seeds":all(r["initial_state_identical"] for r in rows),
        "identical_training_batches_and_order":all(r["training_batches_identical"] for r in rows),
        "identical_optimizer_initial_states":all(r["optimizer_initial_states_identical"] for r in rows),
        "factorized_head_gradient_and_update_all_seeds":all(r["factorized_auxiliary"]["training"]["factorized_head_gradient_nonzero"]
            and r["factorized_auxiliary"]["training"]["factorized_head_parameters_changed"] for r in rows),
        "heldout_content_min_at_least_threshold":min(x["content_accuracy"] for x in cand)>=MIN_ACCURACY,
        "heldout_channel_min_at_least_threshold":min(x["channel_accuracy"] for x in cand)>=MIN_ACCURACY,
        "heldout_joint_min_at_least_threshold":min(x["joint_accuracy"] for x in cand)>=MIN_ACCURACY,
        "seen_joint_min_at_least_threshold":min(r["factorized_auxiliary"]["seen"]["joint_accuracy"] for r in rows)>=MIN_ACCURACY,
        "all_candidate_outputs_well_formed":all(x["format_accuracy"]==1.0 for x in cand),
        "all_candidate_heldout_record_orders_invariant":all(x["record_order_invariant"] for x in cand),
        "paired_mean_joint_delta_positive":statistics.mean(r["paired_joint_accuracy_delta"] for r in rows)>0}
    failed=[k for k,v in gates.items() if not v]
    result={"schema_version":1,"experiment":"factorized typed-record value supervision and decoder-slot distribution alignment",
        "scope":"synthetic mechanism evidence only; not natural-language or production evidence",
        "seeds":list(SEEDS),"steps_per_arm_per_seed":steps,"acceptance_threshold":MIN_ACCURACY,
        "treatment":{"auxiliary_weight":AUXILIARY_WEIGHT,"consistency_weight_multiplier":CONSISTENCY_WEIGHT,
            "auxiliary_head_used_at_inference":False},
        "per_seed":rows,"aggregate":{
            "baseline_heldout_joint_mean":statistics.mean(x["joint_accuracy"] for x in base),
            "candidate_heldout_joint_mean":statistics.mean(x["joint_accuracy"] for x in cand),
            "candidate_heldout_joint_min":min(x["joint_accuracy"] for x in cand),
            "paired_joint_delta_mean":statistics.mean(r["paired_joint_accuracy_delta"] for r in rows),
            "paired_joint_delta_min":min(r["paired_joint_accuracy_delta"] for r in rows)},
        "acceptance_gates":gates,"failed_acceptance_gates":failed,
        "interpretation":"Accept only if every candidate seed meets every per-seed generalization gate and paired mean joint delta is positive."}
    p=Path(output_path); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(result,indent=2,sort_keys=True),encoding="utf-8")
    print(json.dumps({"failed_acceptance_gates":failed,"aggregate":result["aggregate"],"output":str(p)},indent=2))
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default="artifacts/context_factorized_composition_experiment.json")
    parser.add_argument("--steps",type=int,default=STEPS)
    args=parser.parse_args()
    result=main(args.output,args.steps)
    raise SystemExit(acceptance_exit_code(result))
