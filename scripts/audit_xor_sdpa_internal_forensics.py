"""Capture internal RoPE/SDPA tensors and embedding gradients for XOR forensics."""
from __future__ import annotations
import argparse, hashlib, json, os, platform
from pathlib import Path
import torch
from adgi import native_transformer
from scripts import native_transformer_parent_update_ablation_multiseed as base

def tensor_record(value):
    value=value.detach().cpu().contiguous()
    h=hashlib.sha256()
    h.update(str(value.dtype).encode()+b"\\0")
    h.update(json.dumps(list(value.shape),separators=(",",":")).encode()+b"\\0")
    h.update(bytes(value.untyped_storage()))
    flat=value.to(torch.float64).reshape(-1)
    finite=flat[torch.isfinite(flat)]
    stats={"numel":int(flat.numel()),"finite":int(finite.numel())}
    if finite.numel():
        stats.update(min=float(finite.min()),max=float(finite.max()),mean=float(finite.mean()),
                     rms=float(torch.sqrt(torch.mean(finite*finite))),l2=float(torch.linalg.vector_norm(finite)))
    else:
        stats.update(min=None,max=None,mean=None,rms=None,l2=None)
    return {"sha256":h.hexdigest(),"shape":list(value.shape),"dtype":str(value.dtype),"numeric":stats}

def capture_seed(seed):
    torch.manual_seed(seed)
    model,optimizer=base.make_model_and_optimizer()
    batch=base.make_batch(seed*10_000+1,base.BATCH_SIZE)
    initial={"model_sha256":base.state_tree_sha256(model.state_dict()),
             "optimizer_sha256":base.state_tree_sha256(optimizer.state_dict()),
             "rng_sha256":hashlib.sha256(bytes(torch.get_rng_state().tolist())).hexdigest(),
             "batch_sha256":base.batch_summary(batch,1)["batch_sha256"]}
    trace={}
    active={"layer":None,"rope_call":0}
    handles=[]
    def put(name,tensor):
        if isinstance(tensor,torch.Tensor): trace[name]=tensor_record(tensor)
    def embedding_hook(_module,_inputs,output):
        put("embedding.output",output)
        if output.requires_grad:
            def grad_hook(gradient):
                put("embedding.backward",gradient)
                return gradient
            output.register_hook(grad_hook)
    handles.append(model.token_embedding.register_forward_hook(embedding_hook))
    for index,layer in enumerate(model.layers):
        prefix=f"layer_{index:03d}"
        def pre(_module,_inputs,p=prefix):
            active["layer"]=p; active["rope_call"]=0
        def post(_module,_inputs,output):
            active["layer"]=None
        handles.append(layer.attention.register_forward_pre_hook(pre))
        handles.append(layer.attention.register_forward_hook(post))
        def o_pre(_module,inputs,p=prefix):
            if inputs: put(p+".o_proj.input",inputs[0])
        handles.append(layer.attention.o_proj.register_forward_pre_hook(o_pre))
    original_rope=native_transformer._apply_rope
    original_sdpa=native_transformer.F.scaled_dot_product_attention
    def rope_wrapped(x,cos,sin):
        layer=active["layer"]
        if layer is not None:
            role="q" if active["rope_call"]==0 else "k"
            active["rope_call"]+=1
            put(f"{layer}.rope.{role}.input",x)
            put(f"{layer}.rope.{role}.cos",cos)
            put(f"{layer}.rope.{role}.sin",sin)
        result=original_rope(x,cos,sin)
        if layer is not None: put(f"{layer}.rope.{role}.output",result)
        return result
    def sdpa_wrapped(q,k,v,attn_mask=None,dropout_p=0.0,is_causal=False,scale=None,enable_gqa=False):
        layer=active["layer"] or "unknown_layer"
        for name,tensor in (("q",q),("k",k),("v",v),("mask",attn_mask)):
            if tensor is not None: put(f"{layer}.sdpa.{name}",tensor)
        result=original_sdpa(q,k,v,attn_mask=attn_mask,dropout_p=dropout_p,
                             is_causal=is_causal,scale=scale,enable_gqa=enable_gqa)
        put(f"{layer}.sdpa.output",result)
        return result
    model.train(); optimizer.zero_grad(set_to_none=True)
    try:
        native_transformer._apply_rope=rope_wrapped
        native_transformer.F.scaled_dot_product_attention=sdpa_wrapped
        loss=model(**batch)["loss"]
        loss_hex=float(loss.detach()).hex()
        loss.backward()
    finally:
        native_transformer._apply_rope=original_rope
        native_transformer.F.scaled_dot_product_attention=original_sdpa
        for handle in handles: handle.remove()
    return {"seed":seed,"initial":initial,"loss_hex":loss_hex,"trace":trace,
            "trace_order":list(trace),"gradient_sha256":base.state_tree_sha256({n:p.grad for n,p in model.named_parameters() if p.grad is not None})}

def environment():
    cpu=Path("/proc/cpuinfo").read_text(errors="replace").splitlines()
    return {"python":platform.python_version(),"torch":torch.__version__,"platform":platform.platform(),
      "cpu_model":next((x.split(":",1)[1].strip() for x in cpu if x.lower().startswith("model name")),"unknown"),
      "cpu_capability":torch.backends.cpu.get_cpu_capability(),
      "torch_build_config_sha256":hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
      "torch_threads":torch.get_num_threads(),"torch_interop_threads":torch.get_num_interop_threads(),
      "mkldnn_enabled":bool(torch.backends.mkldnn.enabled),
      "runtime_env":{k:os.environ.get(k) for k in ("MKL_CBWR","OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")}}

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True); parser.add_argument("--seeds",type=int,nargs="+",required=True)
    args=parser.parse_args(argv)
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled=False; torch.use_deterministic_algorithms(True)
    rows=[]
    for seed in args.seeds:
        first,second=capture_seed(seed),capture_seed(seed)
        rows.append({"seed":seed,"repeat_1":first,"repeat_2":second,"within_runner_exact":first==second})
    payload={"experiment":"XOR RoPE/SDPA internal tensor and embedding-gradient forensics",
      "seed_ids":args.seeds,"environment":environment(),
      "summary":{"seed_count":len(rows),"within_runner_exact_all":all(x["within_runner_exact"] for x in rows)},
      "per_seed":rows,
      "claim_boundary":"Captures named RoPE and scaled-dot-product-attention inputs/outputs plus embedding-output gradients. It localizes the first unequal recorded tensor only; it does not prove a specific CPU, library, ISA, or kernel cause."}
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\\n",encoding="utf-8")
    print(json.dumps(payload["summary"],sort_keys=True))
    return 0 if payload["summary"]["within_runner_exact_all"] else 1
if __name__=="__main__": raise SystemExit(main())
