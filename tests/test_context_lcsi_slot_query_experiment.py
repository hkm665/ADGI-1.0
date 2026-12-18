import unittest
import torch
from adgi.native_transformer import NativeTransformerConfig, build_model
from scripts.context_lcsi_slot_query_experiment import (
    as_state_records, encode_state, evaluate_pair, fingerprint, parameter_counts, train_seed, PROMPT,
)
from scripts.context_heldout_composition_experiment import HELDOUT_BY_SEED, TASK_RECORD_CHANNEL_ID, EVIDENCE_RECORD_CHANNEL_ID

def tiny_model(role_only_queries=False):
    return build_model(NativeTransformerConfig(
        vocab_size=64,d_model=32,n_layers=1,n_heads=4,n_kv_heads=2,d_ff=64,max_seq_len=8,
        dropout=0.0,context_types=6,tie_embeddings=False,enable_lcsi=True,
        enable_lcsi_role_conditioning=True,enable_lcsi_role_only_queries=role_only_queries,
        enable_lcsi_role_output_readout=False,
    ))

class LCSISlotQueryTests(unittest.TestCase):
    def _capture(self,model,roles):
        captured={}
        def capture_query(module,args):
            captured["query"]=args[0].detach().clone()
        handle=model.layers[0].cognitive_state_cross_q.register_forward_pre_hook(capture_query)
        ids=torch.tensor([[40,41]],dtype=torch.long)
        types=torch.tensor([[TASK_RECORD_CHANNEL_ID,EVIDENCE_RECORD_CHANNEL_ID]],dtype=torch.long)
        vectors,mask=encode_state(model,ids,types)
        tokens=torch.tensor([[1,PROMPT[1],PROMPT[2],20,21]],dtype=torch.long)
        model(tokens,cognitive_state_vectors=vectors,cognitive_state_mask=mask,
              cognitive_state_mode="cross_attention",cognitive_state_role_ids=torch.tensor([roles]))
        handle.remove()
        return captured["query"]

    def test_role_only_flag_requires_role_conditioning(self):
        with self.assertRaises(ValueError):
            NativeTransformerConfig(vocab_size=64,d_model=32,n_layers=1,n_heads=4,n_kv_heads=2,
                d_ff=64,max_seq_len=8,enable_lcsi=True,enable_lcsi_role_only_queries=True).validate()

    def test_role_only_query_uses_slot_embedding_not_decoder_hidden(self):
        model=tiny_model(True)
        with torch.no_grad():
            model.cognitive_state_role_embedding.weight[1].fill_(0.25)
            model.cognitive_state_role_embedding.weight[2].fill_(-0.5)
            model.layers[0].cognitive_state_cross_gate.fill_(0.25)
        roles=[0,0,1,2,0]
        captured=self._capture(model,roles)
        expected=model.cognitive_state_role_embedding(torch.tensor([roles])).detach()
        self.assertTrue(torch.equal(captured[:,2],expected[:,2]))
        self.assertTrue(torch.equal(captured[:,3],expected[:,3]))
        self.assertFalse(torch.equal(captured[:,0],expected[:,0]))
        self.assertFalse(torch.equal(captured[:,1],expected[:,1]))

    def test_default_role_query_still_uses_hidden_plus_role(self):
        model=tiny_model(False)
        with torch.no_grad():
            model.cognitive_state_role_embedding.weight[1].fill_(0.25)
            model.cognitive_state_role_embedding.weight[2].fill_(-0.5)
        captured=self._capture(model,[0,0,1,2,0])
        expected_role=model.cognitive_state_role_embedding(torch.tensor([[0,0,1,2,0]])).detach()
        self.assertFalse(torch.equal(captured,expected_role))
        self.assertEqual(captured.shape,expected_role.shape)

    def test_role_only_mode_requires_role_ids_for_forward_and_generate(self):
        model=tiny_model(True)
        ids=torch.tensor([[40,41]],dtype=torch.long)
        types=torch.tensor([[TASK_RECORD_CHANNEL_ID,EVIDENCE_RECORD_CHANNEL_ID]],dtype=torch.long)
        vectors,mask=encode_state(model,ids,types)
        prompt=torch.tensor([PROMPT],dtype=torch.long)
        with self.assertRaises(ValueError):
            model(prompt,cognitive_state_vectors=vectors,cognitive_state_mask=mask,cognitive_state_mode="cross_attention")
        with self.assertRaises(ValueError):
            model.generate(prompt,max_new_tokens=2,cognitive_state_vectors=vectors,
                cognitive_state_mask=mask,cognitive_state_mode="cross_attention")

    def test_mode_adds_no_parameters_and_preserves_state_dict_layout(self):
        baseline=tiny_model(False); treatment=tiny_model(True)
        self.assertEqual(set(baseline.state_dict()),set(treatment.state_dict()))
        self.assertEqual(parameter_counts(baseline),parameter_counts(treatment))
        treatment.load_state_dict(baseline.state_dict(),strict=True)
        self.assertEqual(fingerprint(baseline),fingerprint(treatment))

    def test_paired_training_shares_initialization_schedule_and_optimizer(self):
        template=tiny_model(True)
        initial={name:value.detach().clone() for name,value in template.state_dict().items()}
        initial_fp=fingerprint(template)
        control,control_train=train_seed(1729,HELDOUT_BY_SEED[0],steps=3,slot_query=False,initial_state_dict=initial)
        treatment,treatment_train=train_seed(1729,HELDOUT_BY_SEED[0],steps=3,slot_query=True,initial_state_dict=initial)
        self.assertEqual(control_train["initial_parameter_fingerprint"],initial_fp)
        self.assertEqual(treatment_train["initial_parameter_fingerprint"],initial_fp)
        self.assertEqual(control_train["training_batch_schedule_sha256"],treatment_train["training_batch_schedule_sha256"])
        self.assertEqual(control_train["optimizer_initial_state_sha256"],treatment_train["optimizer_initial_state_sha256"])
        self.assertIs(control_train["role_only_slot_query_enabled"],False)
        self.assertIs(treatment_train["role_only_slot_query_enabled"],True)
        self.assertEqual(parameter_counts(control),parameter_counts(treatment))
        for training in (control_train,treatment_train):
            self.assertTrue(training["all_four_shared_input_value_rows_pass"])
            self.assertTrue(training["both_type_embedding_rows_pass"])
            self.assertTrue(training["both_output_role_embedding_rows_pass"])
            self.assertTrue(training["all_four_shared_output_rows_pass"])
            self.assertTrue(training["record_encoder_parameters_pass"])
            self.assertTrue(training["cross_attention_parameters_pass"])

    def test_slot_query_generation_contract(self):
        result=evaluate_pair(tiny_model(True),(0,1))
        self.assertEqual(set(result),{"0","1"})
        self.assertTrue(all(len(item["tokens"])==2 and item["length_ok"] for item in result.values()))
        self.assertTrue(all(item["teacher_forced_incremental_consistent"] for item in result.values()))
        self.assertTrue(all(item["manual_incremental_matches_generate"] for item in result.values()))

    def test_typed_records_remain_distinct_and_masked(self):
        model=tiny_model(True)
        ids=torch.tensor([[40,41]],dtype=torch.long)
        types=torch.tensor([[TASK_RECORD_CHANNEL_ID,EVIDENCE_RECORD_CHANNEL_ID]],dtype=torch.long)
        state_ids,state_types,mask=as_state_records(ids,types)
        self.assertEqual(state_ids.shape,(1,2,1)); self.assertEqual(state_types.shape,(1,2,1)); self.assertEqual(mask.shape,(1,2,1))
        vectors,valid=encode_state(model,ids,types)
        self.assertEqual(vectors.shape,(1,2,32)); self.assertTrue(torch.all(valid)); self.assertTrue(torch.all(mask==1))

if __name__=="__main__":
    unittest.main()
