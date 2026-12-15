import unittest

try:
    import torch
except ImportError:
    torch = None

from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model
from adgi.native_semantic_retrieval import (
    NativeSemanticRetrievalHead,
    contrastive_retrieval_loss,
    retrieval_recall_at_k,
    train_semantic_retrieval_epoch,
)


@unittest.skipIf(torch is None, "PyTorch optional dependency not installed")
class NativeSemanticRetrievalHeadTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.tokenizer = ByteTokenizer()
        self.backbone = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=256, dropout=0.0,
        ))

    def batch(self, texts):
        rows = [self.tokenizer.encode(text) for text in texts]
        width = max(map(len, rows))
        ids = torch.zeros((len(rows), width), dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.bool)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = torch.tensor(row)
            mask[i, :len(row)] = True
        return ids, mask

    def test_native_forward_exposes_final_hidden_states_without_changing_logits_contract(self):
        ids, mask = self.batch(["python functions", "database indexes"])
        ordinary = self.backbone(ids, attention_mask=mask)
        exposed = self.backbone(ids, attention_mask=mask, return_hidden_states=True)
        self.assertEqual(ordinary["logits"].shape, exposed["logits"].shape)
        self.assertEqual(exposed["hidden_states"].shape, (2, ids.shape[1], 32))
        self.assertTrue(torch.allclose(ordinary["logits"], exposed["logits"]))

    def test_projection_head_trains_on_native_states_with_in_batch_negatives(self):
        queries, qmask = self.batch(["python function return value", "SQL index query plan", "HTTP request response"])
        docs, dmask = self.batch(["return sends a value to caller", "index speeds database lookup", "HTTP response carries status"])
        backbone_before = {name: value.detach().clone() for name, value in self.backbone.named_parameters()}
        head = NativeSemanticRetrievalHead(self.backbone, projection_dim=16, freeze_backbone=True)
        optimizer = torch.optim.AdamW([p for p in head.parameters() if p.requires_grad], lr=0.01)
        projection_before = head.projection.weight.detach().clone()
        optimizer.zero_grad()
        q = head.encode(queries, attention_mask=qmask)
        d = head.encode(docs, attention_mask=dmask)
        loss = contrastive_retrieval_loss(q, d, temperature=0.2)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(head.projection.weight.grad)
        optimizer.step()
        self.assertFalse(torch.equal(head.projection.weight.detach(), projection_before))
        for name, value in self.backbone.named_parameters():
            self.assertTrue(torch.equal(value.detach(), backbone_before[name]))
        self.assertTrue(torch.allclose(head.encode(queries, attention_mask=qmask).norm(dim=-1), torch.ones(3), atol=1e-5))


    def test_epoch_trainer_runs_optimizer_steps_and_reports_loss(self):
        queries, qmask = self.batch(["python functions", "database indexing"])
        docs, dmask = self.batch(["function returns a value", "index accelerates lookup"])
        head = NativeSemanticRetrievalHead(self.backbone, projection_dim=12, freeze_backbone=True)
        optimizer = torch.optim.AdamW([p for p in head.parameters() if p.requires_grad], lr=0.01)
        before = head.projection.weight.detach().clone()
        report = train_semantic_retrieval_epoch(
            head, optimizer,
            [{"query_input_ids": queries, "query_attention_mask": qmask,
              "positive_input_ids": docs, "positive_attention_mask": dmask}],
            temperature=0.2,
        )
        self.assertEqual(report["steps"], 1)
        self.assertTrue(torch.isfinite(torch.tensor(report["mean_loss"])).item())
        self.assertFalse(torch.equal(before, head.projection.weight.detach()))

    def test_optional_hard_negatives_and_recall_metric(self):
        q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        d = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
        hard = torch.tensor([[[0.0, -1.0]], [[-1.0, 0.0]]])
        loss = contrastive_retrieval_loss(q, d[:2], hard_negative_embeddings=hard)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(retrieval_recall_at_k(q, d, [0, 1], k=1), 1.0)
        self.assertEqual(retrieval_recall_at_k(q, d, [0, 1], k=2), 1.0)

    def test_invalid_masks_and_single_pair_batch_fail_closed(self):
        ids, mask = self.batch(["only"])
        head = NativeSemanticRetrievalHead(self.backbone, projection_dim=8)
        with self.assertRaisesRegex(ValueError, "at least one unmasked"):
            head.encode(ids, attention_mask=torch.zeros_like(mask))
        with self.assertRaisesRegex(ValueError, "at least two"):
            contrastive_retrieval_loss(torch.ones(1, 4), torch.ones(1, 4))


if __name__ == "__main__":
    unittest.main()
