"""Within-host and cross-host reproducibility audit for the frozen XOR rollback experiment."""
from __future__ import annotations
import argparse, hashlib, json, os, platform
from pathlib import Path
import torch
from scripts import native_transformer_delayed_update_rollback as base

XOR_MASKS = {4: 1, 5: 3, 6: 7, 7: 15}

def make_xor_batch(seed: int, batch_size: int):
    import random
    rng = random.Random(seed)
    rows, labels = [], []
    for _ in range(batch_size):
        op = rng.choice(tuple(XOR_MASKS))
        value = rng.randrange(16, 32)
        target = 16 + ((value - 16) ^ XOR_MASKS[op])
        rows.append([op, value, target])
        labels.append([-100, -100, target])
    return {"input_ids": torch.tensor(rows, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long)}

base.make_batch = make_xor_batch

def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()

def canonical_sha256(value) -> str:
    return sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())

def rng_sha256() -> str:
    return sha256_bytes(bytes(torch.get_rng_state().tolist()))

def cpu_model_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"

def environment_metadata() -> dict:
    build = torch.__config__.show()
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_model": cpu_model_name(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "torch_build_config_sha256": sha256_bytes(build.encode()),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
    }

def run_once(seed: int) -> dict:
    torch.manual_seed(seed)
    model, optimizer = base.make_model_and_optimizer()
    validation = base.make_batch(seed + 900_000, base.VALIDATION_SIZE)
    checkpoint_updates = {0, 1, 2, 4, 8, 16, 32, 64, 96, 128, 160, 192, 224, 240, 248, 252, base.PARENT_UPDATES}
    trajectory = [{
        "update": 0,
        "model_sha256": base.state_tree_sha256(model.state_dict()),
    }]
    for update in range(1, base.PARENT_UPDATES + 1):
        batch = base.make_batch(seed * 10_000 + update, base.BATCH_SIZE)
        base.apply_training_update(model, optimizer, batch)
        if update in checkpoint_updates:
            trajectory.append({
                "update": update,
                "model_sha256": base.state_tree_sha256(model.state_dict()),
            })
    parent_rng = torch.get_rng_state().clone()
    parent = {
        "model_sha256": base.state_tree_sha256(model.state_dict()),
        "optimizer_sha256": base.state_tree_sha256(optimizer.state_dict()),
        "rng_sha256": sha256_bytes(bytes(parent_rng.tolist())),
    }
    # Both counterfactual arms must fork from the identical parent RNG state.
    no_rollback = base.run_no_rollback(seed, model, optimizer, parent_rng.clone(), validation)
    delayed = base.run_delayed_rollback(seed, model, optimizer, parent_rng.clone(), validation)
    return {
        "seed": seed,
        "parent_checkpoint_update": base.PARENT_UPDATES,
        "parent_fingerprints": parent,
        "parent_model_trajectory": trajectory,
        "no_rollback": no_rollback,
        "delayed_rollback": delayed,
        "final_loss_delta_rollback_minus_keep": delayed["final_validation"]["loss"] - no_rollback["final_validation"]["loss"],
        "final_accuracy_delta_rollback_minus_keep": delayed["final_validation"]["accuracy"] - no_rollback["final_validation"]["accuracy"],
        "same_update_256_batch": delayed["update_256"]["batch_sha256"] == no_rollback["steps"][-1]["batch_sha256"],
        "rollback_exact": delayed["rollback_exact"],
    }

def run_seed_pair(seed: int) -> dict:
    first = run_once(seed)
    second = run_once(seed)
    first_hash, second_hash = canonical_sha256(first), canonical_sha256(second)
    return {
        "seed": seed,
        "repeat_1": first,
        "repeat_2": second,
        "repeat_1_sha256": first_hash,
        "repeat_2_sha256": second_hash,
        "exact": first_hash == second_hash,
        "parent_fingerprints_match": first["parent_fingerprints"] == second["parent_fingerprints"],
        "no_rollback_model_match": first["no_rollback"]["model_state_sha256"] == second["no_rollback"]["model_state_sha256"],
        "rollback_model_match": first["delayed_rollback"]["model_state_sha256"] == second["delayed_rollback"]["model_state_sha256"],
    }

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    parser.add_argument("--seeds",type=int,nargs="+",required=True)
    args=parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled=False
    torch.use_deterministic_algorithms(True)
    rows=[run_seed_pair(seed) for seed in args.seeds]
    payload={
        "experiment":"same-seed XOR rollback reproducibility audit",
        "seed_ids":args.seeds,
        "environment":environment_metadata(),
        "summary":{
            "seed_count":len(rows),
            "within_host_exact_all":all(x["exact"] for x in rows),
            "parent_fingerprints_match_all":all(x["parent_fingerprints_match"] for x in rows),
            "rollback_exact_all":all(x["repeat_1"]["rollback_exact"] and x["repeat_2"]["rollback_exact"] for x in rows),
            "same_update_256_batch_all":all(x["repeat_1"]["same_update_256_batch"] and x["repeat_2"]["same_update_256_batch"] for x in rows),
        },
        "per_seed":rows,
        "claim_boundary":"Diagnostic of repeatability for identical seeds on one runner. Cross-host comparisons must compare artifacts from separate replicas; no rollback policy efficacy claim."
    }
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(payload,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(payload["summary"],indent=2,sort_keys=True))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
