"""Frozen delayed-rollback policy transfer test on a distinct XOR task distribution."""
from __future__ import annotations
import argparse, json, random, time
from pathlib import Path
import torch
from scripts import native_transformer_delayed_update_rollback as base

# Keep the same four operation-token IDs and input/output ranges, but replace
# modular addition/subtraction with independent 4-bit XOR transformations.
XOR_MASKS = {4: 1, 5: 3, 6: 7, 7: 15}

def make_xor_batch(seed: int, batch_size: int):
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

# run_seed/run_no_rollback/run_delayed_rollback resolve make_batch from this
# module's globals, so replace only the data generator; training/rollback code
# remains byte-for-byte reused from the independently audited implementation.
base.make_batch = make_xor_batch

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    results = [base.run_seed(seed) for seed in args.seeds]
    payload = {
        "experiment": "frozen zero-threshold delayed rollback transfer to 4-bit XOR task",
        "task": {
            "definition": "Given an operation token and a value in [16,31], predict 16 + ((value - 16) XOR mask).",
            "operation_tokens": {str(k): "xor_" + str(v) for k, v in XOR_MASKS.items()},
            "distinct_from_calibration_task": "Calibration task used modular addition/subtraction; this task uses bitwise XOR."
        },
        "seeds": results,
        "summary": {
            "seed_count": len(results),
            "rollback_exact_all": all(x["delayed_rollback"]["rollback_exact"] for x in results),
            "same_update_256_batch_all": all(x["same_update_256_batch"] for x in results),
            "mean_final_loss_delta_rollback_minus_keep": sum(x["final_loss_delta_rollback_minus_keep"] for x in results)/len(results),
            "mean_final_accuracy_delta_rollback_minus_keep": sum(x["final_accuracy_delta_rollback_minus_keep"] for x in results)/len(results),
        },
        "elapsed_seconds": time.perf_counter()-started,
        "claim_boundary": "One fresh 16-seed XOR task transfer batch using a frozen threshold; not evidence of broad task or production generalization."
    }
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps(payload["summary"],indent=2,sort_keys=True))
    return 0 if payload["summary"]["rollback_exact_all"] and payload["summary"]["same_update_256_batch_all"] else 1

if __name__=="__main__":
    raise SystemExit(main())
