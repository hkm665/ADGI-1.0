"""Paired main-only / raw auxiliary / global PCGrad composition ablation.

PCGrad is applied once to the concatenated shared-parameter gradient vector.
The auxiliary-only factorized head retains its unprojected auxiliary gradient.
Synthetic mechanism evidence only; this does not change production training.
"""
from __future__ import annotations
import argparse, hashlib, json, platform, statistics
from pathlib import Path
import torch
import torch.nn.functional as F
from scripts.context_factorized_composition_experiment import (
    AUXILIARY_WEIGHT, CONSISTENCY_WEIGHT, LEARNING_RATE, build_experiment_model,
    evaluate_pairs, factorized_record_targets, fingerprint, train_seed,
)
from scripts.context_heldout_composition_experiment import (
    HELDOUT_BY_SEED, MIN_ACCURACY, PROMPT, OUTPUT_VALUE_IDS, SEEDS,
    make_training_batch, split_factor_combinations,
)
from scripts.context_lcsi_heldout_composition_experiment import (
    ROLE_SCHEDULE, _update_batch_tensor_digest, _update_framed_digest,
)

def _dot(xs, ys):
    terms=[torch.sum(x*y) for x,y in zip(xs,ys) if x is not None and y is not None]
    return sum(terms) if terms else None

def _norm2(xs):
    terms=[torch.sum(x*x) for x in xs if x is not None]
    return sum(terms) if terms else None

def project_global_pcgrad(main_grads, aux_grads):
    """Project auxiliary gradient against the global shared-parameter vector."""
    if len(main_grads)!=len(aux_grads): raise ValueError("gradient lists must have equal lengths")
    dot, main2, aux2 = _dot(main_grads,aux_grads), _norm2(main_grads), _norm2(aux_grads)
    d=float(dot) if dot is not None else 0.0
    m=float(main2) if main2 is not None else 0.0
    a=float(aux2) if aux2 is not None else 0.0
    den=(m*a)**0.5
    cosine=d/den if den>0 else None
    conflict=d<0.0 and m>1e-12
    coefficient=d/m if conflict else 0.0
    combined=[]
    for g,a_g in zip(main_grads,aux_grads):
        if g is None and a_g is None: combined.append(None)
        elif g is None: combined.append(a_g.detach().clone())
        elif a_g is None: combined.append(g.detach().clone())
        else: combined.append(g + (a_g-coefficient*g))
    return combined, conflict, cosine, coefficient

def _optimizer_sha(opt, model):
    state=opt.state_dict()
    payload={"state":state["state"],
      "param_groups":[{k:v for k,v in g.items() if k!="params"} for g in state["param_groups"]],
      "parameter_names":[n for n,_ in model.named_parameters()]}
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()

def _losses(model,batch):
    x,labels,cids,ctypes=batch
    state,mask=model.encode_cognitive_state_records(
      cids.unsqueeze(-1),ctypes.unsqueeze(-1),torch.ones_like(cids.unsqueeze(-1)))
    roles=torch.tensor(ROLE_SCHEDULE,dtype=torch.long).unsqueeze(0).expand(x.shape[0],-1)
    out=model(x,labels=labels,cognitive_state_vectors=state,cognitive_state_mask=mask,
      cognitive_state_mode="cross_attention",cognitive_state_role_ids=roles)
    tp,ep,tt,et=factorized_record_targets(cids,ctypes)
    rows=torch.arange(cids.shape[0],device=cids.device)
    tl=model.factorized_value_head(state[rows,tp]); el=model.factorized_value_head(state[rows,ep])
    factor=(F.cross_entropy(tl,tt)+F.cross_entropy(el,et))/2
    cl=out["logits"][:,len(PROMPT)-1,list(OUTPUT_VALUE_IDS)]
    chl=out["logits"][:,len(PROMPT),list(OUTPUT_VALUE_IDS)]
    clp,chlp=F.log_softmax(cl,-1),F.log_softmax(chl,-1)
    tlp,elp=F.log_softmax(tl,-1),F.log_softmax(el,-1)
    consistency=(F.kl_div(clp,tlp.exp(),reduction="batchmean")
      +F.kl_div(tlp,clp.exp(),reduction="batchmean")
      +F.kl_div(chlp,elp.exp(),reduction="batchmean")
      +F.kl_div(elp,chlp.exp(),reduction="batchmean"))/4
    return out["loss"], AUXILIARY_WEIGHT*factor+AUXILIARY_WEIGHT*CONSISTENCY_WEIGHT*consistency

def train_global_pcgrad(seed,heldout,steps,initial):
    torch.manual_seed(seed); model=build_experiment_model(seed); model.load_state_dict(initial,strict=True)
    initial_fp=fingerprint(model)
    head_initial={n:p.detach().clone() for n,p in model.factorized_value_head.named_parameters()}
    opt=torch.optim.AdamW(model.parameters(),lr=LEARNING_RATE,weight_decay=0.0)
    optimizer_sha=_optimizer_sha(opt,model)
    gen=torch.Generator().manual_seed(seed+1); schedule=hashlib.sha256()
    _update_framed_digest(schedule,{"kind":"factorized_schedule","seed":seed,
      "heldout":[list(p) for p in heldout],"steps":steps,"role_schedule":list(ROLE_SCHEDULE),
      "learning_rate":LEARNING_RATE,"treatment_variable":"factorized_auxiliary_loss_weight"})
    shared=[(n,p) for n,p in model.named_parameters()
      if p.requires_grad and not n.startswith("factorized_value_head.")]
    names=[n for n,_ in shared]; params=[p for _,p in shared]
    head=list(model.factorized_value_head.named_parameters()); head_params=[p for _,p in head]
    conflicts=[]; cosines=[]; coefficients=[]; group_cos={}

    for _ in range(steps):
        batch,rows,perms=make_training_batch(heldout,gen)
        x,labels,cids,ctypes=batch
        for n,t in (("input_ids",x),("labels",labels),("context_ids",cids),("context_types",ctypes)):
            _update_batch_tensor_digest(schedule,n,t)
        _update_framed_digest(schedule,{"kind":"batch_order","rows":rows,"permutations":perms})
        opt.zero_grad(set_to_none=True); model.train()
        main_loss,aux_loss=_losses(model,batch)
        mg=torch.autograd.grad(main_loss,params,retain_graph=True,allow_unused=True)
        ag=torch.autograd.grad(aux_loss,params,retain_graph=True,allow_unused=True)
        hg=torch.autograd.grad(aux_loss,head_params,allow_unused=True)
        combined,conflict,cosine,coef=project_global_pcgrad(mg,ag)
        conflicts.append(conflict)
        if cosine is not None: cosines.append(cosine)
        if conflict: coefficients.append(coef)
        groups={}
        for name,g,a_g in zip(names,mg,ag):
            group=("transformer_layers" if name.startswith("layers.") else
              "token_embedding" if name.startswith("token_embedding.") else
              "lm_head" if name.startswith("lm_head.") else
              "context_type_embedding" if name.startswith("context_type_embedding.") else
              "record_encoder" if name.startswith("cognitive_state_record_") else
              "role_embedding" if name.startswith("cognitive_state_role_embedding.") else name.split(".",1)[0])
            entry=groups.setdefault(group,{"m":[],"a":[]}); entry["m"].append(g); entry["a"].append(a_g)
        for group,v in groups.items():
            d,m,a=_dot(v["m"],v["a"]),_norm2(v["m"]),_norm2(v["a"])
            den=((float(m) if m is not None else 0.0)*(float(a) if a is not None else 0.0))**0.5
            if d is not None and den>0: group_cos.setdefault(group,[]).append(float(d)/den)
        for (_,p),g in zip(shared,combined): p.grad=None if g is None else g.detach().clone()
        for (_,p),g in zip(head,hg): p.grad=None if g is None else g.detach().clone()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()

    model.eval()
    return model,{"initial_parameter_fingerprint":initial_fp,"final_parameter_fingerprint":fingerprint(model),
      "optimizer_initial_state_sha256":optimizer_sha,"training_batch_schedule_sha256":schedule.hexdigest(),
      "pcgrad_conflict_step_count":sum(conflicts),
      "pcgrad_mean_global_preprojection_cosine":statistics.mean(cosines) if cosines else None,
      "pcgrad_min_global_preprojection_cosine":min(cosines) if cosines else None,
      "pcgrad_projection_coefficient_mean":statistics.mean(coefficients) if coefficients else 0.0,
      "preprojection_module_cosine_means":{k:statistics.mean(v) for k,v in sorted(group_cos.items())},
      "factorized_head_parameters_changed":any(not torch.equal(head_initial[n],p.detach()) for n,p in head)}

def run(steps=1200,seeds=SEEDS):
    if steps<=0 or not seeds: raise ValueError("steps and seeds must be positive")
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends,"mkldnn"):
        torch.backends.mkldnn.deterministic=True; torch.backends.mkldnn.enabled=False
    rows=[]
    for seed in seeds:
        if seed not in SEEDS: raise ValueError(f"unregistered seed {seed}")
        heldout=HELDOUT_BY_SEED[SEEDS.index(seed)]
        template=build_experiment_model(seed)
        initial={n:t.detach().clone() for n,t in template.state_dict().items()}
        initial_fp=fingerprint(template); del template
        base,bt=train_seed(seed,heldout,steps=steps,auxiliary_weight=0.0,initial_state_dict=initial)
        raw,rt=train_seed(seed,heldout,steps=steps,auxiliary_weight=AUXILIARY_WEIGHT,initial_state_dict=initial)
        pc,pt=train_global_pcgrad(seed,heldout,steps,initial)
        train_pairs,heldout_pairs=split_factor_combinations(heldout)
        bh,rh,ph=(evaluate_pairs(m,heldout_pairs) for m in (base,raw,pc))
        bs,rs,ps=(evaluate_pairs(m,train_pairs) for m in (base,raw,pc))
        rows.append({"seed":seed,"shared_initial_fingerprint":initial_fp,
          "initialization_identical":all(t["initial_parameter_fingerprint"]==initial_fp for t in (bt,rt,pt)),
          "optimizer_initial_states_identical":bt["optimizer_initial_state_sha256"]==rt["optimizer_initial_state_sha256"]==pt["optimizer_initial_state_sha256"],
          "training_schedules_identical":bt["training_batch_schedule_sha256"]==rt["training_batch_schedule_sha256"]==pt["training_batch_schedule_sha256"],
          "baseline":{"training":bt,"heldout":bh,"seen":bs},
          "raw_auxiliary":{"training":rt,"heldout":rh,"seen":rs},
          "pcgrad":{"training":pt,"heldout":ph,"seen":ps},
          "pcgrad_vs_raw_joint_delta":ph["joint_accuracy"]-rh["joint_accuracy"],
          "pcgrad_vs_baseline_joint_delta":ph["joint_accuracy"]-bh["joint_accuracy"]})
    base=[r["baseline"]["heldout"] for r in rows]; raw=[r["raw_auxiliary"]["heldout"] for r in rows]
    pc=[r["pcgrad"]["heldout"] for r in rows]; d=[r["pcgrad_vs_raw_joint_delta"] for r in rows]
    gates={"initializations_identical":all(r["initialization_identical"] for r in rows),
      "optimizer_states_identical":all(r["optimizer_initial_states_identical"] for r in rows),
      "training_schedules_identical":all(r["training_schedules_identical"] for r in rows),
      "pcgrad_projection_exercised_all_seeds":all(r["pcgrad"]["training"]["pcgrad_conflict_step_count"]>0 for r in rows),
      "auxiliary_head_updated_all_seeds":all(r["pcgrad"]["training"]["factorized_head_parameters_changed"] for r in rows),
      "pcgrad_format_accuracy_one_all_seeds":all(m["format_accuracy"]==1.0 for m in pc),
      "pcgrad_heldout_joint_min_at_least_threshold":min(m["joint_accuracy"] for m in pc)>=MIN_ACCURACY,
      "pcgrad_mean_delta_vs_raw_positive":statistics.mean(d)>0,
      "pcgrad_mean_not_below_main_only":statistics.mean(m["joint_accuracy"] for m in pc)>=statistics.mean(m["joint_accuracy"] for m in base)}
    return {"schema_version":2,"experiment":"main-only vs raw auxiliary vs global PCGrad factorized composition",
      "scope":"synthetic held-out composition mechanism evidence only; not natural-language evidence",
      "runtime":{"python":platform.python_version(),"torch":str(torch.__version__),"platform":platform.platform(),
        "machine":platform.machine(),"processor":platform.processor(),"torch_num_threads":torch.get_num_threads(),
        "deterministic_algorithms":torch.are_deterministic_algorithms_enabled(),
        "mkldnn_enabled":bool(torch.backends.mkldnn.enabled) if hasattr(torch.backends,"mkldnn") else None},
      "treatment":{"auxiliary_weight":AUXILIARY_WEIGHT,"consistency_weight":AUXILIARY_WEIGHT*CONSISTENCY_WEIGHT,
        "projection":"one global projection over all shared parameter tensors per step",
        "auxiliary_head":"auxiliary gradient only; unprojected"},
      "seeds":list(seeds),"steps_per_arm_per_seed":steps,
      "aggregate":{"baseline_heldout_joint_mean":statistics.mean(m["joint_accuracy"] for m in base),
        "raw_auxiliary_heldout_joint_mean":statistics.mean(m["joint_accuracy"] for m in raw),
        "pcgrad_heldout_joint_mean":statistics.mean(m["joint_accuracy"] for m in pc),
        "pcgrad_heldout_joint_min":min(m["joint_accuracy"] for m in pc),
        "pcgrad_vs_raw_joint_delta_mean":statistics.mean(d),
        "pcgrad_vs_baseline_joint_delta_mean":statistics.mean(r["pcgrad_vs_baseline_joint_delta"] for r in rows)},
      "acceptance_gates":gates,"failed_acceptance_gates":[k for k,v in gates.items() if not v],"per_seed":rows}

def main(output,steps):
    result=run(steps=steps); path=Path(output); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,sort_keys=True),encoding="utf-8")
    print(json.dumps({"aggregate":result["aggregate"],"failed_acceptance_gates":result["failed_acceptance_gates"],"output":str(path)},indent=2))
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default="artifacts/context_factorized_global_pcgrad.json")
    parser.add_argument("--steps",type=int,default=1200)
    args=parser.parse_args(); main(args.output,args.steps)
