import tempfile
import unittest
from pathlib import Path
import torch
from adgi.native_inference_checkpoint import read_inference_checkpoint, restore_inference_checkpoint, validate_inference_checkpoint_metadata
from adgi.native_training import save_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model

class NativeInferenceCheckpointTests(unittest.TestCase):
    def make_model(self):
        return build_model(NativeTransformerConfig(vocab_size=260,d_model=32,n_layers=1,n_heads=4,n_kv_heads=2,d_ff=64,max_seq_len=128))
    def assert_rejected_without_mutation(self, mutate, message):
        source=self.make_model()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"model.pt"
            save_native_checkpoint(path,source,training_state={"model_version":"test-v1"},tokenizer_metadata={"tokenizer":"utf8-byte-v1"})
            payload,_=read_inference_checkpoint(path); target=self.make_model()
            before={k:v.clone() for k,v in target.state_dict().items()}; mutate(payload)
            with self.assertRaisesRegex((ValueError,TypeError),message):
                restore_inference_checkpoint(payload,target)
            for key,value in target.state_dict().items(): self.assertTrue(torch.equal(value,before[key]),key)
    def test_reads_digest_and_restores_weights(self):
        source=self.make_model()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"model.pt"; save_native_checkpoint(path,source,training_state={"model_version":"test-v1"},tokenizer_metadata={"tokenizer":"utf8-byte-v1"})
            payload,digest=read_inference_checkpoint(path); target=self.make_model(); metadata=restore_inference_checkpoint(payload,target)
        self.assertEqual(len(digest),64); self.assertEqual(metadata["training_state"]["model_version"],"test-v1")
        for key,value in source.state_dict().items(): self.assertTrue(torch.equal(value,target.state_dict()[key]))
    def test_legacy_checkpoint_without_sparse_lcsi_field_restores_all_layer_model(self):
        source = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=128, enable_lcsi=True,
        ))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy-lcsi.pt"
            save_native_checkpoint(
                path, source, training_state={"model_version": "legacy-lcsi"},
                tokenizer_metadata={"tokenizer": "utf8-byte-v1"},
            )
            payload, _ = read_inference_checkpoint(path)
            payload["model_config"].pop("lcsi_layer_indices")
            target = build_model(NativeTransformerConfig(
                vocab_size=260, d_model=32, n_layers=1, n_heads=4,
                n_kv_heads=2, d_ff=64, max_seq_len=128, enable_lcsi=True,
            ))
            restore_inference_checkpoint(payload, target)
        for key, value in source.state_dict().items():
            self.assertTrue(torch.equal(value, target.state_dict()[key]), key)

    def test_rejects_bad_tensor_shape_before_mutation(self):
        def mutate(p):
            k=next(iter(p["model_state"])); p["model_state"][k]=p["model_state"][k].reshape(-1)[:1]
        self.assert_rejected_without_mutation(mutate,"shape mismatch")
    def test_rejects_non_finite_weights_before_mutation(self):
        def mutate(p):
            k=next(k for k,v in p["model_state"].items() if v.is_floating_point()); p["model_state"][k].view(-1)[0]=float("nan")
        self.assert_rejected_without_mutation(mutate,"non-finite")
    def test_rejects_malformed_training_state_before_mutation(self):
        self.assert_rejected_without_mutation(lambda p:p.update(training_state={"training_config":[]}),"training_config")
    def test_rejects_malformed_tokenizer_metadata_before_mutation(self):
        self.assert_rejected_without_mutation(lambda p:p.update(tokenizer_metadata={"tokenizer":"utf8-byte-bpe-v1","merges":"bad"}),"merges")
    def test_rejects_unsupported_prompt_contract_before_mutation(self):
        self.assert_rejected_without_mutation(lambda p:p.update(tokenizer_metadata={"tokenizer":"utf8-byte-v1","prompt_contract_version":"untrusted-v9"}),"prompt contract")
    def test_metadata_preflight_rejects_cross_attention_without_lcsi(self):
        payload={"schema":"adgi-native-transformer-checkpoint-v1","model_config":{"vocab_size":260,"enable_lcsi":False},"model_state":{},"training_state":{"training_config":{"cognitive_state_mode":"cross_attention"}},"tokenizer_metadata":{"tokenizer":"utf8-byte-v1"}}
        with self.assertRaisesRegex(ValueError,"LCSI-enabled"): validate_inference_checkpoint_metadata(payload)

if __name__=="__main__": unittest.main()
