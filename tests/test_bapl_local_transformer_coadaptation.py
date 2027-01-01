import unittest
import torch
from adgi.native_transformer import NativeTransformerConfig, build_model
from scripts.experiment_bapl_local_transformer_coadaptation import _allowed_names, run_experiment

class LocalTransformerCoadaptationTests(unittest.TestCase):
    def test_trainable_scope_is_exact_and_nested(self):
        model=build_model(NativeTransformerConfig(vocab_size=260,d_model=16,n_layers=2,n_heads=2,n_kv_heads=1,d_ff=32,max_seq_len=64,dropout=0.0,tie_embeddings=True))
        e=_allowed_names(model,"embedding")
        a=_allowed_names(model,"attention")
        f=_allowed_names(model,"ffn")
        j=_allowed_names(model,"joint")
        j010=_allowed_names(model,"joint_ffn_delta_010")
        j025=_allowed_names(model,"joint_ffn_delta_025")
        j050=_allowed_names(model,"joint_ffn_delta_050")
        self.assertEqual(e,{"token_embedding.weight"})
        self.assertEqual(a-e,{f"layers.1.attention.{n}_proj.weight" for n in ("q","k","v","o")})
        self.assertEqual(f-e,{f"layers.1.feed_forward.{n}_proj.weight" for n in ("gate","up","down")})
        self.assertEqual(j,a|f)
        self.assertEqual(j010,j)
        self.assertEqual(j025,j)
        self.assertEqual(j050,j)
        with self.assertRaises(ValueError): _allowed_names(model,"all")

    def test_one_seed_runs_all_arms_with_matching_exposure_and_scope(self):
        result=run_experiment(seed=1729,pretrain_steps=1,adaptation_steps=1,batch_size=2,new_tokens=2,lr=1e-3,device="cpu")
        self.assertEqual(result["schema"],"adgi-bapl-local-transformer-coadaptation-v2")
        arms={a["arm"]:a for a in result["arms"]}
        self.assertEqual(set(arms),{"embedding","attention","ffn","joint","joint_ffn_delta_010","joint_ffn_delta_025","joint_ffn_delta_050"})
        exposure={(a["adaptation_target_positions_total"],a["adaptation_raw_utf8_bytes_total"]) for a in arms.values()}
        self.assertEqual(len(exposure),1)
        for arm in arms.values():
            self.assertTrue(arm["excluded_parameters_bitwise_unchanged"])
            self.assertTrue(arm["old_embedding_prefix_preserved"])
            self.assertTrue(arm["old_embedding_optimizer_moments_preserved"])
            self.assertTrue(arm["new_embedding_moments_zero_at_resize"])
            self.assertEqual(arm["adaptation_steps"],1)
            if arm["arm"].startswith("joint_ffn_delta_"):
                expected={"joint_ffn_delta_010":0.10,"joint_ffn_delta_025":0.25,"joint_ffn_delta_050":0.50}[arm["arm"]]
                self.assertEqual(arm["ffn_parameter_delta_multiplier"],expected)
                self.assertGreater(arm["ffn_unscaled_step_delta_l2_sum"],0)
                self.assertGreater(arm["attention_step_delta_l2_sum"],0)
            else:
                self.assertEqual(arm["ffn_parameter_delta_multiplier"],1.0)
            self.assertEqual(arm["old_vocab_validation_before"]["target_positions"],arm["old_vocab_validation_after"]["target_positions"])
            self.assertGreater(arm["old_vocab_validation_before"]["old_vocab_only_bits_per_byte"],0)
            self.assertGreater(arm["old_vocab_validation_after"]["old_vocab_only_bits_per_byte"],0)
            self.assertTrue(all(arm["module_update_l2"].get(n,0)>0 for n in arm["module_update_l2"]))

if __name__=="__main__": unittest.main()
