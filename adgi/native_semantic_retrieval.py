"""Trainable semantic retrieval projection over ADGI Native Transformer states.

The lexical BM25 provider remains the deterministic fallback. This module adds an
explicitly trainable dense retriever; it does not claim pretrained semantic quality.
"""
from __future__ import annotations

import copy
import hashlib
from dataclasses import replace
import json
from typing import Optional

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import Dataset, DataLoader
except ImportError:
    torch = nn = F = None


def _require_torch():
    if torch is None:
        raise RuntimeError("PyTorch is required for Native semantic retrieval")


if torch is not None:

    class SemanticPairDataset(Dataset):
        def __init__(self, rows, *, tokenizer, max_seq_len):
            self.rows = []
            for query, positive, negatives in rows:
                q = tokenizer.encode(query)[:max_seq_len]
                p = tokenizer.encode(positive)[:max_seq_len]
                if not q or not p:
                    raise ValueError("query and positive document must encode to non-empty sequences")
                neg = [tokenizer.encode(item["text"] if isinstance(item, dict) else item)[:max_seq_len] for item in negatives]
                self.rows.append((q, p, neg))
            if not self.rows:
                raise ValueError("semantic retrieval dataset must not be empty")

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            return self.rows[index]


    def _collate_semantic_pairs(rows):
        def pad(sequences):
            width = max(len(item) for item in sequences)
            ids = torch.zeros((len(sequences), width), dtype=torch.long)
            mask = torch.zeros((len(sequences), width), dtype=torch.bool)
            for i, item in enumerate(sequences):
                ids[i, :len(item)] = torch.tensor(item, dtype=torch.long)
                mask[i, :len(item)] = True
            return ids, mask

        query_ids, query_mask = pad([row[0] for row in rows])
        positive_ids, positive_mask = pad([row[1] for row in rows])
        result = {
            "query_input_ids": query_ids,
            "query_attention_mask": query_mask,
            "positive_input_ids": positive_ids,
            "positive_attention_mask": positive_mask,
        }
        max_negatives = max((len(row[2]) for row in rows), default=0)
        if max_negatives:
            flat = [neg for row in rows for neg in row[2]]
            negative_ids, negative_mask = pad(flat)
            batch_size = len(rows)
            length = negative_ids.shape[1]
            shaped_ids = torch.zeros((batch_size, max_negatives, length), dtype=torch.long)
            shaped_mask = torch.zeros((batch_size, max_negatives, length), dtype=torch.bool)
            offset = 0
            for i, row in enumerate(rows):
                count = len(row[2])
                if count:
                    shaped_ids[i, :count] = negative_ids[offset:offset+count]
                    shaped_mask[i, :count] = negative_mask[offset:offset+count]
                    offset += count
            result["hard_negative_input_ids"] = shaped_ids
            result["hard_negative_attention_mask"] = shaped_mask
        return result


    def build_semantic_retrieval_dataloaders(
        examples, *, tokenizer, batch_size: int, max_seq_len: int,
        validation_fraction: float = 0.1, test_fraction: float = 0.1,
        seed: int = 17, authorize_training: bool = False,
    ):
        """Build reviewed query-positive pairs with family/document leakage-safe splits."""
        if authorize_training is not True:
            raise PermissionError("explicit authorize_training=True is required")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 2:
            raise ValueError("batch_size must be an integer >= 2 for in-batch negatives")
        if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) or max_seq_len < 2:
            raise ValueError("max_seq_len must be an integer >= 2")
        if not 0 < validation_fraction < 1 or not 0 < test_fraction < 1 or validation_fraction + test_fraction >= 1:
            raise ValueError("validation/test fractions must be positive and sum to less than one")
        rows = []
        seen_queries = set()
        seen_positive_documents = set()
        for index, item in enumerate(examples):
            if not isinstance(item, dict):
                raise TypeError(f"example {index} must be an object")
            if item.get("training_approved") is not True:
                raise PermissionError(f"example {index} lacks explicit training approval")
            for key in ("source_ref", "license_ref", "split_family_id", "query", "positive_document", "positive_document_id"):
                if not isinstance(item.get(key), str) or not item[key].strip():
                    raise ValueError(f"example {index} requires non-empty {key}")
            if item.get("license_status") not in {"public_domain", "cc0", "cc_by", "permissive", "proprietary_authorized"}:
                raise PermissionError(f"example {index} has no approved license status")
            if item.get("review_status") != "approved" or item.get("verification_status") != "passed":
                raise PermissionError(f"example {index} is not reviewed and independently verified")
            query_key = hashlib.sha256(" ".join(item["query"].split()).casefold().encode()).hexdigest()
            document_key = hashlib.sha256(" ".join(item["positive_document"].split()).casefold().encode()).hexdigest()
            if query_key in seen_queries:
                raise ValueError(f"example {index} duplicates a normalized query; deduplicate or curate a multi-positive target")
            if item["positive_document_id"] in seen_positive_documents or document_key in seen_positive_documents:
                raise ValueError(f"example {index} duplicates a positive document; multi-positive batches are not yet supported")
            seen_queries.add(query_key)
            seen_positive_documents.add(item["positive_document_id"])
            seen_positive_documents.add(document_key)
            negatives = item.get("hard_negatives", [])
            if not isinstance(negatives, list):
                raise ValueError(f"example {index} hard_negatives must be a list")
            clean_negatives = []
            for negative in negatives:
                if not isinstance(negative, dict) or not isinstance(negative.get("document_id"), str) or not negative["document_id"].strip() or not isinstance(negative.get("text"), str) or not negative["text"].strip():
                    raise ValueError(f"example {index} contains an invalid hard negative")
                if negative["document_id"] == item["positive_document_id"]:
                    raise ValueError(f"example {index} repeats its positive as a hard negative")
                for field in ("source_ref", "license_ref"):
                    if not isinstance(negative.get(field), str) or not negative[field].strip():
                        raise ValueError(f"example {index} hard negative requires {field}")
                if negative.get("license_status") not in {"public_domain", "cc0", "cc_by", "permissive", "proprietary_authorized"}:
                    raise PermissionError(f"example {index} hard negative has no approved license")
                if negative.get("review_status") != "approved" or negative.get("verification_status") != "passed" or negative.get("training_approved") is not True:
                    raise PermissionError(f"example {index} hard negative is not approved and independently verified")
                clean_negatives.append({key: negative[key] for key in ("document_id", "text", "source_ref", "license_status", "license_ref")})
            rows.append((
                item["query"].strip(), item["positive_document"].strip(),
                item["split_family_id"].strip(), item["positive_document_id"].strip(),
                clean_negatives, item["source_ref"], item["license_ref"],
            ))
        if len(rows) < 3:
            raise ValueError("at least three reviewed semantic retrieval pairs are required")
        negative_counts = {len(row[4]) for row in rows}
        if len(negative_counts) > 1:
            raise ValueError("all semantic retrieval examples must provide the same hard-negative count")
        # Union examples sharing a family, normalized query, or positive document.
        parent = list(range(len(rows)))
        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        def union(a, b):
            a, b = find(a), find(b)
            if a != b:
                parent[b] = a
        owners = {}
        for i, row in enumerate(rows):
            keys = [
                "family:" + row[2],
                "query:" + hashlib.sha256(" ".join(row[0].split()).casefold().encode()).hexdigest(),
                "document:" + row[3],
            ]
            for negative in row[4]:
                keys.append("document:" + negative["document_id"])
                keys.append("negative-content:" + hashlib.sha256(" ".join(negative["text"].split()).casefold().encode()).hexdigest())
            for key in keys:
                if key in owners:
                    union(i, owners[key])
                else:
                    owners[key] = i
        groups = {}
        for i in range(len(rows)):
            groups.setdefault(find(i), []).append(i)
        if len(groups) < 3:
            raise ValueError("at least three independent semantic retrieval groups are required")
        ranked = sorted(groups.values(), key=lambda group: hashlib.sha256(
            f"{seed}\\0{min(rows[i][0] for i in group)}".encode()).digest())
        n_test = max(1, round(len(ranked) * test_fraction))
        n_val = max(1, round(len(ranked) * validation_fraction))
        while n_test + n_val >= len(ranked):
            if n_test > n_val and n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
            else:
                raise ValueError("not enough groups for train/validation/sealed-test")
        partitions = {
            "train": [rows[i] for group in ranked[n_test+n_val:] for i in group],
            "validation": [rows[i] for group in ranked[n_test:n_test+n_val] for i in group],
            "test": [rows[i] for group in ranked[:n_test] for i in group],
        }
        if len(partitions["train"]) < 2:
            raise ValueError("training partition needs at least two pairs for in-batch negatives")
        loaders = {}
        generator = torch.Generator().manual_seed(seed)
        for name, partition in partitions.items():
            ds = SemanticPairDataset(
                [(row[0], row[1], row[4]) for row in partition],
                tokenizer=tokenizer, max_seq_len=max_seq_len,
            )
            loaders[name] = DataLoader(
                ds, batch_size=batch_size, shuffle=(name == "train"),
                drop_last=(name == "train" and len(ds) >= batch_size),
                generator=generator if name == "train" else None,
                collate_fn=_collate_semantic_pairs, num_workers=0,
            )
        manifest = {
            "schema": "adgi-native-semantic-retrieval-data-v1",
            "seed": seed,
            "example_count": len(rows),
            "train_count": len(partitions["train"]),
            "validation_count": len(partitions["validation"]),
            "sealed_test_count": len(partitions["test"]),
            "train_family_hashes": sorted(hashlib.sha256(row[2].encode()).hexdigest() for row in partitions["train"]),
            "validation_family_hashes": sorted(hashlib.sha256(row[2].encode()).hexdigest() for row in partitions["validation"]),
            "sealed_test_family_hashes": sorted(hashlib.sha256(row[2].encode()).hexdigest() for row in partitions["test"]),
            "corpus_fingerprint": hashlib.sha256(json.dumps([
                [row[0], row[1], row[2], row[3], row[4], row[5], row[6]] for row in rows
            ], ensure_ascii=False, separators=(",", ":")).encode()).hexdigest(),
            "training_authorized_by_caller": True,
        }
        return loaders["train"], loaders["validation"], loaders["test"], manifest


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
                self.backbone.eval()

        def train(self, mode: bool = True):
            super().train(mode)
            if self.freeze_backbone:
                self.backbone.eval()
            return self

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


    def load_native_semantic_retrieval_checkpoint(
        path,
        head,
        *,
        base_checkpoint_path,
        expected_tokenizer_metadata,
        map_location="cpu",
    ):
        """Load a projection only when its base checkpoint and tokenizer match exactly."""
        _require_torch()
        with open(base_checkpoint_path, "rb") as handle:
            digest = hashlib.sha256(handle.read()).hexdigest()
        payload = torch.load(path, map_location=map_location, weights_only=True)
        if not isinstance(payload, dict) or payload.get("schema") != "adgi-native-semantic-retrieval-checkpoint-v1":
            raise ValueError("unsupported semantic retrieval checkpoint schema")
        if payload.get("base_checkpoint_sha256") != digest:
            raise ValueError("semantic retrieval head was trained against a different base checkpoint")
        if payload.get("model_config") != head.config.to_dict():
            raise ValueError("semantic retrieval head model configuration mismatch")
        if payload.get("tokenizer_metadata") != dict(expected_tokenizer_metadata):
            raise ValueError("semantic retrieval head tokenizer metadata mismatch")
        if payload.get("projection_dim") != head.projection.out_features:
            raise ValueError("semantic retrieval projection dimension mismatch")
        state = payload.get("projection_state_dict")
        if not isinstance(state, dict):
            raise ValueError("semantic retrieval checkpoint has no projection state")
        head.projection.load_state_dict(state, strict=True)
        return {
            "base_checkpoint_sha256": digest,
            "corpus_fingerprint": payload.get("corpus_fingerprint"),
            "split_manifest": payload.get("split_manifest"),
            "sealed_test_metrics": payload.get("sealed_test_metrics"),
        }


    class NativeDenseCorpusRetriever:
        """Dense provider over validated foundation records with per-read ACL rechecks."""

        def __init__(
            self,
            foundation_retriever,
            head,
            tokenizer,
            *,
            base_checkpoint_path,
            retrieval_checkpoint_path,
            expected_tokenizer_metadata,
            max_document_tokens: int | None = None,
        ):
            from .foundation_retrieval import FoundationCorpusRetriever, FoundationRetrievalHit, _timestamp
            if not isinstance(foundation_retriever, FoundationCorpusRetriever):
                raise TypeError("foundation_retriever must validate the training_eligible corpus")
            if max_document_tokens is None:
                max_document_tokens = min(1024, head.config.max_seq_len)
            if isinstance(max_document_tokens, bool) or not isinstance(max_document_tokens, int) or not 1 <= max_document_tokens <= head.config.max_seq_len:
                raise ValueError("max_document_tokens must fit the Native Transformer context window")
            load_native_semantic_retrieval_checkpoint(
                retrieval_checkpoint_path, head,
                base_checkpoint_path=base_checkpoint_path,
                expected_tokenizer_metadata=expected_tokenizer_metadata,
            )
            self.foundation = foundation_retriever
            self.head = head
            self.tokenizer = tokenizer
            self._hit_type = FoundationRetrievalHit
            self._timestamp = _timestamp
            self.head.eval()
            indexed = []
            with torch.no_grad():
                for serialized, _, _ in self.foundation._records:
                    row = json.loads(serialized)
                    document = " ".join(str(row.get(field, "")) for field in (
                        "domain", "topic", "task_type", "scenario", "prompt", "reference_answer"
                    ))
                    ids = tokenizer.encode(document)[:max_document_tokens]
                    if not ids:
                        continue
                    input_ids = torch.tensor([ids], dtype=torch.long, device=next(head.parameters()).device)
                    mask = torch.ones_like(input_ids, dtype=torch.bool)
                    vector = head.encode(input_ids, attention_mask=mask)[0].detach()
                    indexed.append((serialized, vector))
            if not indexed:
                raise ValueError("dense retrieval index contains no valid documents")
            self._indexed = tuple(indexed)

        def __call__(
            self, *, query: str, domain: str, knowledge_kind: str,
            entities: list[str], limit: int, trusted_scope,
            authorization_required: bool,
        ):
            from .native_retrieval import KNOWLEDGE_KINDS
            from .native_evidence import EvidenceRecord
            if authorization_required is not True:
                raise PermissionError("dense retrieval requires authorization")
            if not isinstance(trusted_scope, dict) or not trusted_scope or any(
                not isinstance(key, str) or not key.strip() or not isinstance(value, str) or not value.strip()
                for key, value in trusted_scope.items()
            ):
                raise PermissionError("trusted caller scope is required")
            if not isinstance(query, str) or not query.strip() or len(query) > 2000:
                raise ValueError("query must be non-empty and at most 2000 characters")
            if not isinstance(domain, str) or not domain.strip() or len(domain) > 128:
                raise ValueError("domain must be non-empty and at most 128 characters")
            if not isinstance(knowledge_kind, str) or knowledge_kind not in KNOWLEDGE_KINDS:
                raise ValueError("unsupported knowledge_kind")
            if (not isinstance(entities, list) or len(entities) > 20
                    or any(not isinstance(item, str) or not item.strip() or len(item) > 200 for item in entities)):
                raise ValueError("entities must be a list of at most 20 non-empty strings of at most 200 characters")
            if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 20:
                raise ValueError("limit must be an integer from 1 to 20")
            query_text = " ".join([query, domain, knowledge_kind, *entities])
            ids = self.tokenizer.encode(query_text)[:self.head.config.max_seq_len]
            if not ids:
                return []
            device = next(self.head.parameters()).device
            query_ids = torch.tensor([ids], dtype=torch.long, device=device)
            with torch.no_grad():
                query_vector = self.head.encode(
                    query_ids, attention_mask=torch.ones_like(query_ids, dtype=torch.bool)
                )[0]
            hits = []
            for serialized, document_vector in self._indexed:
                row = json.loads(serialized)
                if self.foundation.authorize(dict(trusted_scope), copy.deepcopy(row)) is not True:
                    continue
                if row["domain"].casefold() != domain.casefold():
                    continue
                score = float(torch.dot(query_vector, document_vector.to(device)).item())
                provenance = row.get("provenance") or {}
                source_ref = provenance.get("source_ref") or provenance.get("source_url")
                if not isinstance(source_ref, str) or not source_ref.strip():
                    source_ref = f"adgi-foundation:{row['id']}:{row.get('content_sha256', 'unhashed')}"
                verification = row["verification"]
                content = (
                    f"Domain: {row['domain']}\\nTopic: {row['topic']}\\nTask type: {row['task_type']}\\n"
                    f"Scenario: {row['scenario']}\\nQuestion: {row['prompt']}\\n"
                    f"Reference answer: {row['reference_answer']}\\n"
                    f"Verification method: {verification.get('method', 'unspecified')}\\n"
                    f"Acceptance: {verification.get('acceptance', 'unspecified')}"
                )
                evidence = EvidenceRecord(
                    record_id=row["id"], content=content, source_ref=source_ref,
                    domain=row["domain"], verification_status="verified",
                    observed_at=self._timestamp(
                        verification.get("verified_at"),
                        row.get("review", {}).get("reviewed_at") if isinstance(row.get("review"), dict) else None,
                        provenance.get("observed_at"),
                    ),
                    version=provenance.get("source_version"),
                    valid_from=row.get("valid_from"), valid_until=row.get("valid_until"),
                    spatial_scope=row.get("spatial_scope"), subject_scope=row.get("subject_scope"),
                )
                hits.append(self._hit_type(evidence, score, row["topic"], row["task_type"]))
            hits.sort(key=lambda hit: (-hit.score, hit.evidence.record_id))
            return hits[:limit]


    class HybridFoundationRetriever:
        """Reciprocal-rank fusion over BM25 and Native dense providers on one corpus."""

        def __init__(self, lexical_retriever, dense_retriever, *, rrf_constant: int = 60):
            from .foundation_retrieval import FoundationCorpusRetriever
            if not isinstance(lexical_retriever, FoundationCorpusRetriever):
                raise TypeError("lexical_retriever must be FoundationCorpusRetriever")
            if not isinstance(dense_retriever, NativeDenseCorpusRetriever):
                raise TypeError("dense_retriever must be NativeDenseCorpusRetriever")
            if dense_retriever.foundation is not lexical_retriever:
                raise ValueError("BM25 and dense providers must share the exact validated corpus/ACL provider")
            if isinstance(rrf_constant, bool) or not isinstance(rrf_constant, int) or rrf_constant < 1:
                raise ValueError("rrf_constant must be a positive integer")
            self.lexical = lexical_retriever
            self.dense = dense_retriever
            self.rrf_constant = rrf_constant

        def __call__(self, **kwargs):
            limit = kwargs.get("limit")
            if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 20:
                raise ValueError("limit must be an integer from 1 to 20")
            lexical_hits = self.lexical(**kwargs)
            dense_hits = self.dense(**kwargs)
            scores = {}
            hit_by_id = {}
            for hits in (lexical_hits, dense_hits):
                for rank, hit in enumerate(hits, 1):
                    record_id = hit.evidence.record_id
                    scores[record_id] = scores.get(record_id, 0.0) + 1.0 / (self.rrf_constant + rank)
                    hit_by_id[record_id] = hit
            ordered = sorted(scores, key=lambda record_id: (-scores[record_id], record_id))
            return [
                replace(hit_by_id[record_id], score=scores[record_id])
                for record_id in ordered[:limit]
            ]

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

    def build_semantic_retrieval_dataloaders(*args, **kwargs):
        _require_torch()

    def load_native_semantic_retrieval_checkpoint(*args, **kwargs):
        _require_torch()

    class NativeDenseCorpusRetriever:
        def __init__(self, *args, **kwargs):
            _require_torch()

    class HybridFoundationRetriever:
        def __init__(self, *args, **kwargs):
            _require_torch()
