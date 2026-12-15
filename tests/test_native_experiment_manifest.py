import hashlib
import unittest

from adgi.native_experiment_manifest import (
    BASE_ARMS,
    COMPONENTS,
    seal_run_manifest,
    validate_experiment_matrix,
    validate_run_manifest,
)


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def components_for(experiment_id, ablation=None):
    if experiment_id == "A9":
        enabled = set(COMPONENTS) - {ablation}
    else:
        enabled = set(BASE_ARMS[experiment_id])
    return {name: name in enabled for name in COMPONENTS}


def make_run(experiment_id, seed, ablation=None):
    components = components_for(experiment_id, ablation)
    model_config = {
        "vocab_size": 260,
        "d_model": 64,
        "n_layers": 2,
        "n_heads": 4,
        "n_kv_heads": 2,
        "d_ff": 128,
        "max_seq_len": 128,
        "dropout": 0.0,
        "enable_lcsi": components["lcsi"],
        "ffn_type": "moe" if components["moe"] else "swiglu",
        "moe_num_experts": 4,
        "moe_top_k": 2,
        "moe_aux_loss_coefficient": 0.01,
        "moe_max_routed_tokens": 16384,
    }
    return seal_run_manifest({
        "run_id": f"{experiment_id}-{ablation or 'none'}-{seed}",
        "experiment_id": experiment_id,
        "ablation_component": ablation,
        "seed": seed,
        "base_checkpoint_sha256": digest("frozen-base-checkpoint"),
        "tokenizer_fingerprint": digest("byte-tokenizer-v1"),
        "code_revision": "a" * 40,
        "metrics_version": "native-core-metrics-v1",
        "split_fingerprints": {
            "train": digest("train-split"),
            "validation": digest("validation-split"),
            "sealed_test": digest("sealed-test-split"),
        },
        "optimizer_budget": {
            "max_steps": 100,
            "token_budget": 50000,
            "batch_size": 4,
        },
        "optimizer_config": {
            "name": "AdamW",
            "learning_rate": 0.0003,
            "weight_decay": 0.01,
            "gradient_accumulation_steps": 2,
        },
        "model_config": model_config,
        "components": components,
        "training_corpus_excludes_sealed_test": True,
        "sealed_test_labels_loaded_during_training": False,
        "replay_data_authorized": components["replay"],
    })


def full_matrix():
    rows = []
    for arm in BASE_ARMS:
        rows.extend(make_run(arm, seed) for seed in (17, 29, 43))
    for component in COMPONENTS:
        rows.extend(make_run("A9", seed, component) for seed in (17, 29, 43))
    return rows


class NativeExperimentManifestTests(unittest.TestCase):
    def test_canonical_a0_a9_matrix_accepts_three_matched_seeds(self):
        report = validate_experiment_matrix(full_matrix())
        self.assertEqual(report["run_count"], 42)
        self.assertEqual(report["arm_count"], 14)
        self.assertEqual(report["seed_count"], 3)
        self.assertEqual(report["seeds"], [17, 29, 43])

    def test_matrix_rejects_split_mismatch_between_arms(self):
        rows = full_matrix()
        changed = dict(rows[-1])
        changed["split_fingerprints"] = dict(changed["split_fingerprints"])
        changed["split_fingerprints"]["sealed_test"] = digest("different-sealed-test")
        rows[-1] = seal_run_manifest(changed)
        with self.assertRaisesRegex(ValueError, "share split_fingerprints"):
            validate_experiment_matrix(rows)

    def test_matrix_rejects_missing_seed_for_one_ablation(self):
        rows = full_matrix()
        rows = [
            row for row in rows
            if not (row["experiment_id"] == "A9"
                    and row["ablation_component"] == "replay"
                    and row["seed"] == 43)
        ]
        with self.assertRaisesRegex(ValueError, "same fixed seed set"):
            validate_experiment_matrix(rows)

    def test_matrix_rejects_noncanonical_component_combination(self):
        row = make_run("A7", 17)
        changed = dict(row)
        changed["components"] = dict(changed["components"])
        changed["components"]["lora"] = True
        changed["manifest_sha256"] = None
        with self.assertRaisesRegex(ValueError, "component flags"):
            seal_run_manifest(changed)

    def test_run_rejects_sealed_labels_exposed_to_training(self):
        row = dict(make_run("A0", 17))
        row["sealed_test_labels_loaded_during_training"] = True
        with self.assertRaisesRegex(ValueError, "sealed test labels"):
            seal_run_manifest(row)

    def test_replay_arm_requires_authorized_replay_data(self):
        row = dict(make_run("A5", 17))
        row["replay_data_authorized"] = False
        with self.assertRaisesRegex(ValueError, "authorized"):
            seal_run_manifest(row)

    def test_manifest_digest_detects_post_seal_mutation(self):
        row = make_run("A0", 17)
        changed = dict(row)
        changed["optimizer_budget"] = dict(changed["optimizer_budget"])
        changed["optimizer_budget"]["max_steps"] += 1
        with self.assertRaisesRegex(ValueError, "manifest_sha256"):
            validate_run_manifest(changed)


if __name__ == "__main__":
    unittest.main()
