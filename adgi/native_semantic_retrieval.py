"""Trainable semantic retrieval projection over ADGI Native Transformer states.

The lexical BM25 provider remains the deterministic fallback. This module adds an
explicitly trainable dense retriever; it does not claim pretrained semantic quality.
"""
from __future__ import annotations

from typing import Optional

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError:
    torch = nn = F = None


def _require_torch():
    if torch is None:
        raise RuntimeError("PyTorch is required for Native semantic retrieval")


if torch is not None:
    class NativeSemanticRetrievalHead(nn.Module):
        """Mean-pool final Native Transformer states into normalized retrieval vectors."""

        def __init__(self, backbone, projection_dim: int = 128, *, freeze_backbone: bool = True):
            super().__init__()
            if isinstance(projection_dim, bool) or not isinstance(projection_dim, int) or projection_dim <= 0:
                raise ValueError("projection_dim must be a positive integer")
            self.backbone = backbone
            self.config = backbone.config
            self.projection = nn.Linear(backbone.config.d_model, projection_dim, bias=False)
            self.freeze_backbone = bool(freeze_backbone)
            if self.freeze_backbone:
                for parameter in self.backbone.parameters():
                    parameter.requires_grad_(False)

        def encode(self, input_ids, *, attention_mask=None):
            if input_ids.ndim != 2 or input_ids.shape[1] == 0:
                raise ValueError("input_ids must be a non-empty [batch, sequence] tensor")
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
            if attention_mask.shape != input_ids.shape:
                raise ValueError("attention_mask must match input_ids")
            if attention_mask.device != input_ids.device:
                raise ValueError("attention_mask and input_ids must share a device")
            if not torch.all(attention_mask.bool().any(dim=1)):
                raise ValueError("each retrieval sequence must contain at least one unmasked token")
            if self.freeze_backbone:
                with torch.no_grad():
                    hidden = self.backbone(
                        input_ids, attention_mask=attention_mask,
                        return_hidden_states=True,
                    )["hidden_states"]
            else:
                hidden = self.backbone(
                    input_ids, attention_mask=attention_mask,
                    return_hidden_states=True,
                )["hidden_states"]
            weights = attention_mask.to(hidden.dtype).unsqueeze(-1)
            pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
            return F.normalize(self.projection(pooled), p=2, dim=-1)

        def forward(self, input_ids, *, attention_mask=None):
            return self.encode(input_ids, attention_mask=attention_mask)


    def contrastive_retrieval_loss(
        query_embeddings,
        positive_embeddings,
        *,
        hard_negative_embeddings=None,
        temperature: float = 0.07,
    ):
        """InfoNCE with in-batch negatives and optional per-query hard negatives."""
        if query_embeddings.ndim != 2 or positive_embeddings.shape != query_embeddings.shape:
            raise ValueError("query and positive embeddings must have matching [batch, dim] shapes")
        if query_embeddings.shape[0] < 2:
            raise ValueError("at least two query-positive pairs are required for in-batch negatives")
        if not isinstance(temperature, (int, float)) or isinstance(temperature, bool) or not 0 < temperature <= 1:
            raise ValueError("temperature must be in (0, 1]")
        queries = F.normalize(query_embeddings, p=2, dim=-1)
        positives = F.normalize(positive_embeddings, p=2, dim=-1)
        logits = queries @ positives.transpose(0, 1)
        logits = logits / float(temperature)
        if hard_negative_embeddings is not None:
            if hard_negative_embeddings.ndim != 3 or hard_negative_embeddings.shape[0] != queries.shape[0] or hard_negative_embeddings.shape[2] != queries.shape[1]:
                raise ValueError("hard negatives must have shape [batch, negatives, dim]")
            negatives = F.normalize(hard_negative_embeddings, p=2, dim=-1)
            negative_logits = torch.einsum("bd,bnd->bn", queries, negatives) / float(temperature)
            logits = torch.cat((logits, negative_logits), dim=1)
        targets = torch.arange(queries.shape[0], device=queries.device)
        return F.cross_entropy(logits, targets)



    def train_semantic_retrieval_epoch(
        head,
        optimizer,
        batches,
        *,
        temperature: float = 0.07,
        grad_clip_norm: float = 1.0,
    ):
        """Train one epoch from batches of query/positive (and optional hard-negative) token IDs."""
        if not isinstance(grad_clip_norm, (int, float)) or isinstance(grad_clip_norm, bool) or grad_clip_norm <= 0:
            raise ValueError("grad_clip_norm must be positive")
        trainable = [parameter for parameter in head.parameters() if parameter.requires_grad]
        if not trainable:
            raise ValueError("retrieval head has no trainable parameters")
        head.train()
        losses = []
        steps = 0
        for batch in batches:
            required = {"query_input_ids", "query_attention_mask", "positive_input_ids", "positive_attention_mask"}
            if not isinstance(batch, dict) or not required.issubset(batch):
                raise ValueError("each batch must include query and positive token IDs/masks")
            optimizer.zero_grad(set_to_none=True)
            query = head.encode(batch["query_input_ids"], attention_mask=batch["query_attention_mask"])
            positive = head.encode(batch["positive_input_ids"], attention_mask=batch["positive_attention_mask"])
            hard = None
            if batch.get("hard_negative_input_ids") is not None:
                negative_ids = batch["hard_negative_input_ids"]
                negative_mask = batch.get("hard_negative_attention_mask")
                if negative_ids.ndim != 3 or negative_mask is None or negative_mask.shape != negative_ids.shape:
                    raise ValueError("hard-negative IDs and masks must have matching [batch, count, length] shapes")
                batch_size, count, length = negative_ids.shape
                hard = head.encode(
                    negative_ids.reshape(batch_size * count, length),
                    attention_mask=negative_mask.reshape(batch_size * count, length),
                ).reshape(batch_size, count, -1)
            loss = contrastive_retrieval_loss(
                query, positive, hard_negative_embeddings=hard, temperature=temperature,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("semantic retrieval loss became non-finite")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, float(grad_clip_norm))
            optimizer.step()
            losses.append(float(loss.detach().item()))
            steps += 1
        if not losses:
            raise ValueError("semantic retrieval epoch received no batches")
        return {"steps": steps, "mean_loss": sum(losses) / len(losses), "losses": losses}

    @torch.no_grad()
    def retrieval_recall_at_k(query_embeddings, document_embeddings, positive_indices, *, k: int = 5):
        if query_embeddings.ndim != 2 or document_embeddings.ndim != 2:
            raise ValueError("embeddings must be rank-2")
        if query_embeddings.shape[1] != document_embeddings.shape[1]:
            raise ValueError("query and document dimensions must match")
        if len(positive_indices) != query_embeddings.shape[0]:
            raise ValueError("positive_indices must have one entry per query")
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= document_embeddings.shape[0]:
            raise ValueError("k must be within the document collection size")
        scores = F.normalize(query_embeddings, dim=-1) @ F.normalize(document_embeddings, dim=-1).T
        top = scores.topk(k, dim=-1).indices
        expected = torch.as_tensor(positive_indices, device=top.device, dtype=top.dtype).view(-1, 1)
        if torch.any(expected < 0) or torch.any(expected >= document_embeddings.shape[0]):
            raise ValueError("positive document index is out of range")
        return float((top == expected).any(dim=1).float().mean().item())

else:
    class NativeSemanticRetrievalHead:
        def __init__(self, *args, **kwargs):
            _require_torch()

    def contrastive_retrieval_loss(*args, **kwargs):
        _require_torch()

    def retrieval_recall_at_k(*args, **kwargs):
        _require_torch()

    def train_semantic_retrieval_epoch(*args, **kwargs):
        _require_torch()
