import copy
import hashlib
import tempfile
import unittest
from pathlib import Path

import torch

from adgi.native_training import (
    _validated_multi_round_metadata,
    load_native_checkpoint,
    save_native_checkpoint,
    train_native_transformer,
)
from adgi.native_transformer import ADGINativeTransformer, NativeTransformerConfig


def _config():
    return NativeTransformerConfig(
        vocab_size=260, d_model=16, n_layers=2, n_heads=4, n_kv_heads=2,
        d_ff=32, max_seq_len=16,
    )


def _round_one():
    return {
        "schema": "adgi-mrke-round-v1",
        "round_id": "round-1",
        "round_index": 1,
        "round_objective": "extract core facts",
        "source_corpus_id": "corpus-main",
        "source_digest": "1" * 64,
        "round_policy_version": "mrke-policy-v1",
        "output_ledger_digest": "a" * 64,
    }


def _round_two(parent_sha):
    return {
        "schema": "adgi-mrke-round-v1",
        "round_id": "round-2",
        "round_index": 2,
        "round_objective": "extract causal relations",
        "source_corpus_id": "corpus-main",
        "source_digest": "2" * 64,
        "round_policy_version": "mrke-policy-v1",
        "parent_round_id": "round-1",
        "prior_extractions_ref": "ledger://round-1",
        "prior_ledger_digest": "a" * 64,
        "parent_checkpoint_sha256": parent_sha,
    }


class MultiRoundCheckpointLineageTests(unittest.TestCase):
    def test_round_metadata_requires_complete_parent_identity(self):
        with self.assertRaisesRegex(ValueError, "later multi-round runs require"):
            _validated_multi_round_metadata({
                "schema": "adgi-mrke-round-v1",
                "round_id": "round-2",
                "round_index": 2,
                "round_objective": "objective",
                "source_corpus_id": "corpus-main",
                "source_digest": "2" * 64,
                "round_policy_version": "mrke-policy-v1",
            })
        self.assertEqual(_validated_multi_round_metadata(None), {"round_aware": False})

    def test_child_round_accepts_only_exact_parent_checkpoint_and_ledger(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "parent.pt"
            parent = ADGINativeTransformer(_config())
            save_native_checkpoint(
                checkpoint,
                parent,
                training_state={"multi_round": _round_one(), "global_step": 7},
            )
            parent_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            child_metadata = _round_two(parent_sha)

            child = ADGINativeTransformer(_config())
            result = load_native_checkpoint(
                checkpoint,
                child,
                expected_multi_round_metadata=child_metadata,
                allow_multi_round_transition=True,
            )
            self.assertEqual(result["training_state"]["multi_round"]["round_id"], "round-1")

    def test_wrong_parent_digest_rejects_before_model_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "parent.pt"
            parent = ADGINativeTransformer(_config())
            save_native_checkpoint(
                checkpoint,
                parent,
                training_state={"multi_round": _round_one(), "global_step": 7},
            )
            child = ADGINativeTransformer(_config())
            optimizer = torch.optim.AdamW(child.parameters(), lr=1e-3)
            child.token_embedding.weight.sum().backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            before_model = {name: value.detach().clone() for name, value in child.state_dict().items()}
            before_optimizer = copy.deepcopy(optimizer.state_dict())
            with self.assertRaisesRegex(ValueError, "parent checkpoint SHA-256"):
                load_native_checkpoint(
                    checkpoint,
                    child,
                    optimizer=optimizer,
                    expected_multi_round_metadata=_round_two("f" * 64),
                    allow_multi_round_transition=True,
                )
            for name, value in child.state_dict().items():
                self.assertTrue(torch.equal(value, before_model[name]), name)
            after_optimizer = optimizer.state_dict()
            self.assertEqual(after_optimizer["param_groups"], before_optimizer["param_groups"])
            self.assertEqual(after_optimizer["state"].keys(), before_optimizer["state"].keys())
            for parameter_id, state in after_optimizer["state"].items():
                for state_name, value in state.items():
                    before_value = before_optimizer["state"][parameter_id][state_name]
                    if isinstance(value, torch.Tensor):
                        self.assertTrue(torch.equal(value, before_value))
                    else:
                        self.assertEqual(value, before_value)

    def test_round_transition_must_advance_one_step_and_match_parent_round(self):
        parent = _validated_multi_round_metadata(_round_one())
        child = _validated_multi_round_metadata(_round_two("b" * 64))
        self.assertEqual(child["round_index"], parent["round_index"] + 1)
        self.assertEqual(child["parent_round_id"], parent["round_id"])

    def test_later_round_training_requires_parent_checkpoint_before_training(self):
        model = ADGINativeTransformer(_config())
        with self.assertRaisesRegex(ValueError, "later MRKE rounds require resuming"):
            train_native_transformer(
                model,
                [],
                multi_round_metadata=_round_two("b" * 64),
            )
        with self.assertRaisesRegex(ValueError, "transition authorization requires"):
            train_native_transformer(
                model,
                [],
                multi_round_metadata=_round_one(),
                allow_multi_round_transition=True,
            )


if __name__ == "__main__":
    unittest.main()
