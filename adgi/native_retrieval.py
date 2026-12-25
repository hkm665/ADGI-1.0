"""Model-proposed retrieval planning and supervised training for ADGI Native Transformer.

Generated plans are untrusted proposals. This module never grants data access:
the retrieval provider must enforce current ACLs and scope independently.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
except ImportError:
    torch = None
    Dataset = DataLoader = None

from .native_transformer import ByteTokenizer
from .cognitive_context import CognitiveContextItem, encode_cognitive_context

PLAN_SCHEMA = "adgi-native-retrieval-plan-v1"
KNOWLEDGE_KINDS = frozenset({
    "semantic_foundation", "principle", "procedural_skill",
    "versioned_fact", "dynamic_state",
})
PLAN_PROMPT_VERSION = "adgi-retrieval-plan-prompt-v1"


@dataclass(frozen=True)
class RetrievalPlan:
    action: str
    query: str = ""
    domain: str = ""
    knowledge_kind: str = ""
    entities: tuple[str, ...] = ()
    max_results: int = 5
    reason: str = ""

    def validate(self) -> None:
        if not isinstance(self.action, str):
            raise ValueError("action must be a string")
        for name in ("query", "domain", "knowledge_kind"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"{name} must be a string")
        if self.action not in {"retrieve", "no_retrieval", "clarify"}:
            raise ValueError("unsupported retrieval action")
        if self.action == "retrieve":
            for name in ("query", "domain", "knowledge_kind"):
                value = getattr(self, name)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{name} is required for retrieve")
            if len(self.query) > 2000 or len(self.domain) > 128:
                raise ValueError("query/domain exceeds the supported length")
            if self.knowledge_kind not in KNOWLEDGE_KINDS:
                raise ValueError("unsupported knowledge_kind")
            if isinstance(self.max_results, bool) or not isinstance(self.max_results, int) or not 1 <= self.max_results <= 20:
                raise ValueError("max_results must be an integer from 1 to 20")
            if not isinstance(self.entities, tuple) or len(self.entities) > 20:
                raise ValueError("entities must be a tuple with at most 20 entries")
            if any(not isinstance(x, str) or not x.strip() or len(x) > 200 for x in self.entities):
                raise ValueError("each entity must be a non-empty string of at most 200 characters")
        if self.action != "retrieve" and (self.query or self.domain or self.knowledge_kind or self.entities):
            raise ValueError("non-retrieval plans must not carry retrieval fields")
        if not isinstance(self.reason, str) or len(self.reason) > 500:
            raise ValueError("reason must be a string of at most 500 characters")


def retrieval_plan_prompt(user_request: str) -> str:
    if not isinstance(user_request, str) or not user_request.strip():
        raise ValueError("user_request must be non-empty")
    contract = {
        "schema": PLAN_SCHEMA,
        "instructions": (
            "Decide whether external knowledge is required. Do not invent facts. "
            "Use retrieve only for missing, versioned, dynamic or domain-specific knowledge. "
            "Use clarify when the request lacks a necessary target. "
            "Use no_retrieval when the request can be answered from the given conversation. "
            "The plan is only a proposal; it never grants permission or proves facts. "
            "Return exactly one JSON object and no surrounding prose."
        ),
        "allowed_actions": ["retrieve", "no_retrieval", "clarify"],
        "allowed_knowledge_kinds": sorted(KNOWLEDGE_KINDS),
        "required_retrieve_fields": ["query", "domain", "knowledge_kind"],
        "optional_retrieve_fields": ["entities", "max_results", "reason"],
        "user_request": user_request,
    }
    return "ADGI retrieval planning contract. Output JSON only:\n" + json.dumps(
        contract, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ) + "\nJSON:"


def parse_retrieval_plan(raw: str) -> RetrievalPlan:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("model returned an empty retrieval plan")
    try:
        payload = json.loads(raw.strip())
    except json.JSONDecodeError as exc:
        raise ValueError("model retrieval plan must be exactly one JSON object") from exc
    if not isinstance(payload, dict):
        raise ValueError("retrieval plan must be a JSON object")
    allowed = {"schema", "action", "query", "domain", "knowledge_kind", "entities", "max_results", "reason"}
    if set(payload) - allowed:
        raise ValueError("retrieval plan contains unsupported fields")
    if payload.get("schema") != PLAN_SCHEMA:
        raise ValueError("retrieval plan schema mismatch")
    action = payload.get("action")
    entities = payload.get("entities", [])
    if not isinstance(entities, list):
        raise ValueError("entities must be a JSON array")
    plan = RetrievalPlan(
        action=action,
        query=payload.get("query", ""),
        domain=payload.get("domain", ""),
        knowledge_kind=payload.get("knowledge_kind", ""),
        entities=tuple(entities),
        max_results=payload.get("max_results", 5),
        reason=payload.get("reason", ""),
    )
    plan.validate()
    return plan


def propose_retrieval_plan(
    model: Any,
    user_request: str,
    *,
    tokenizer: Optional[ByteTokenizer] = None,
    max_new_tokens: int = 512,
    cognitive_context: Iterable[CognitiveContextItem] = (),
) -> RetrievalPlan:
    """Ask the Native Transformer for a plan; malformed output fails closed."""
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= 2048:
        raise ValueError("max_new_tokens must be an integer from 1 to 2048")
    tokenizer = tokenizer or ByteTokenizer()
    prompt = retrieval_plan_prompt(user_request)
    prompt_ids = tokenizer.encode(prompt, add_bos=True)
    context_items = tuple(cognitive_context)
    context_ids = context_types = None
    if context_items:
        encoded = encode_cognitive_context(context_items, tokenizer)
        context_ids = encoded["input_ids"]
        context_types = encoded["type_ids"]
    if len(prompt_ids) + len(context_ids or []) >= model.config.max_seq_len:
        raise ValueError("retrieval prompt and context leave no room for model generation")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for Native Transformer retrieval planning") from exc
    device = next(model.parameters()).device
    generated = model.generate(
        torch.tensor([prompt_ids], dtype=torch.long, device=device),
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.EOS,
        context_input_ids=(torch.tensor([context_ids], dtype=torch.long, device=device)
                           if context_ids is not None else None),
        context_type_ids=(torch.tensor([context_types], dtype=torch.long, device=device)
                          if context_types is not None else None),
    )
    completion = tokenizer.decode(generated[0, len(prompt_ids):].tolist())
    return parse_retrieval_plan(completion)


def execute_retrieval_plan(
    plan: RetrievalPlan,
    provider: Any,
    *,
    trusted_scope: Mapping[str, str],
) -> list[Any]:
    """Execute a model proposal through a provider that owns ACL enforcement.

    Trusted scope is supplied by the caller, never copied from model output.
    The provider must re-check authorization on every call.
    """
    plan.validate()
    if plan.action != "retrieve":
        return []
    if not callable(provider):
        raise TypeError("provider must be callable")
    if not isinstance(trusted_scope, Mapping) or not trusted_scope:
        raise PermissionError("trusted caller scope is required")
    if any(not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip()
           for k, v in trusted_scope.items()):
        raise ValueError("trusted_scope must contain non-empty string keys and values")
    result = provider(
        query=plan.query,
        domain=plan.domain,
        knowledge_kind=plan.knowledge_kind,
        entities=list(plan.entities),
        limit=plan.max_results,
        trusted_scope=dict(trusted_scope),
        authorization_required=True,
    )
    if not isinstance(result, (list, tuple)):
        raise TypeError("retrieval provider must return a list or tuple")
    return list(result)


def _canonical_plan(example: Mapping[str, Any]) -> tuple[str, str, str, dict[str, str]]:
    if not isinstance(example, Mapping):
        raise TypeError("each retrieval example must be a mapping")
    request = example.get("user_request")
    target = example.get("target_plan")
    family = example.get("split_family_id", "")
    evidence_fields = ("source_ref", "license_status", "license_ref", "review_status", "verification_status")
    evidence = {key: example.get(key) for key in evidence_fields}
    if example.get("training_approved") is not True:
        raise PermissionError("retrieval labels require explicit training_approved=True")
    if not isinstance(evidence["source_ref"], str) or not evidence["source_ref"].strip():
        raise ValueError("retrieval label source_ref is required")
    if not isinstance(evidence["license_status"], str) or evidence["license_status"] not in {"public_domain", "cc0", "cc_by", "permissive", "proprietary_authorized"}:
        raise PermissionError("retrieval labels require an explicitly approved license status")
    if not isinstance(evidence["license_ref"], str) or not evidence["license_ref"].strip():
        raise PermissionError("retrieval labels require explicit license evidence")
    if evidence["review_status"] != "approved" or evidence["verification_status"] != "passed":
        raise PermissionError("retrieval labels must be reviewed and independently verified")
    if not isinstance(request, str) or not request.strip():
        raise ValueError("each example requires a non-empty user_request")
    if isinstance(target, RetrievalPlan):
        plan = target
        plan.validate()
        target_obj = {
            "schema": PLAN_SCHEMA, "action": plan.action, "query": plan.query,
            "domain": plan.domain, "knowledge_kind": plan.knowledge_kind,
            "entities": list(plan.entities), "max_results": plan.max_results,
            "reason": plan.reason,
        }
    elif isinstance(target, Mapping):
        target_obj = dict(target)
        plan = parse_retrieval_plan(json.dumps(target_obj, ensure_ascii=False))
        target_obj = {
            "schema": PLAN_SCHEMA, "action": plan.action, "query": plan.query,
            "domain": plan.domain, "knowledge_kind": plan.knowledge_kind,
            "entities": list(plan.entities), "max_results": plan.max_results,
            "reason": plan.reason,
        }
    else:
        raise ValueError("target_plan must be a RetrievalPlan or mapping")
    if not isinstance(family, str) or not family.strip():
        raise ValueError("split_family_id must be a non-empty string")
    return request.strip(), json.dumps(target_obj, ensure_ascii=False, separators=(",", ":")), family, evidence


if torch is not None:
    class RetrievalPlanDataset(Dataset):
        """Prompt-masked causal examples: loss is applied only to plan tokens."""
        def __init__(self, examples, *, tokenizer, max_seq_len):
            self.samples = []
            for prompt, target in examples:
                prefix = tokenizer.encode(retrieval_plan_prompt(prompt), add_bos=True)
                completion = tokenizer.encode(target, add_bos=False, add_eos=True)
                ids = prefix + completion
                if len(ids) > max_seq_len:
                    raise ValueError("retrieval training example exceeds max_seq_len")
                labels = [-100] * len(prefix) + completion
                self.samples.append((ids, labels))
            if not self.samples:
                raise ValueError("retrieval training dataset must not be empty")
        def __len__(self):
            return len(self.samples)
        def __getitem__(self, index):
            return self.samples[index]

    def _collate_retrieval_plans(samples):
        width = max(len(ids) for ids, _ in samples)
        input_ids = torch.zeros((len(samples), width), dtype=torch.long)
        labels = torch.full((len(samples), width), -100, dtype=torch.long)
        attention_mask = torch.zeros((len(samples), width), dtype=torch.long)
        for row, (ids, target) in enumerate(samples):
            size = len(ids)
            input_ids[row, :size] = torch.tensor(ids, dtype=torch.long)
            labels[row, :size] = torch.tensor(target, dtype=torch.long)
            attention_mask[row, :size] = 1
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}

    def build_retrieval_plan_dataloaders(
        examples, *, batch_size: int, max_seq_len: int,
        validation_fraction: float = 0.1, test_fraction: float = 0.1,
        seed: int = 17, tokenizer: Optional[ByteTokenizer] = None,
        authorize_training: bool = False,
    ):
        """Create deterministic, leakage-grouped train/validation/sealed-test loaders."""
        if authorize_training is not True:
            raise PermissionError("explicit authorize_training=True is required for retrieval-plan training")
        for name, value, minimum in (
            ("batch_size", batch_size, 1), ("max_seq_len", max_seq_len, 2), ("seed", seed, 0),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < minimum:
                raise ValueError(f"{name} must be at least {minimum}")
        fractions = (validation_fraction, test_fraction)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in fractions
        ) or not 0 < validation_fraction < 1 or not 0 < test_fraction < 1 or validation_fraction + test_fraction >= 1:
            raise ValueError("validation/test fractions must be finite, positive and sum to less than one")
        normalized = [_canonical_plan(x) for x in examples]
        if len(normalized) < 3:
            raise ValueError("at least three retrieval examples are required")
        # Group by explicit family and normalized request to prevent near-duplicate leakage.
        parent = list(range(len(normalized)))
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
        for i, (request, target, family, evidence) in enumerate(normalized):
            request_hash = hashlib.sha256(" ".join(request.split()).casefold().encode()).hexdigest()
            keys = ["request:" + request_hash]
            keys.append("family:" + family)
            for key in keys:
                if key in owners:
                    union(i, owners[key])
                else:
                    owners[key] = i
        groups = {}
        for i in range(len(normalized)):
            groups.setdefault(find(i), []).append(i)
        if len(groups) < 3:
            raise ValueError("at least three independent retrieval split groups are required")
        ranked = sorted(groups.values(), key=lambda g: hashlib.sha256(
            f"{seed}\\0{min(normalized[i][0] for i in g)}".encode()).digest())
        n_test = max(1, round(len(ranked) * test_fraction))
        n_val = max(1, round(len(ranked) * validation_fraction))
        while n_test + n_val >= len(ranked):
            if n_test > n_val and n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
            else:
                raise ValueError("not enough independent groups for three-way split")
        partitions = {
            "train": [normalized[i] for g in ranked[n_test+n_val:] for i in g],
            "validation": [normalized[i] for g in ranked[n_test:n_test+n_val] for i in g],
            "test": [normalized[i] for g in ranked[:n_test] for i in g],
        }
        tokenizer = tokenizer or ByteTokenizer()
        datasets = {name: RetrievalPlanDataset([(x[0], x[1]) for x in rows],
                    tokenizer=tokenizer, max_seq_len=max_seq_len)
                    for name, rows in partitions.items()}
        generator = torch.Generator().manual_seed(seed)
        loaders = {
            name: DataLoader(ds, batch_size=batch_size, shuffle=(name == "train"),
                generator=generator if name == "train" else None,
                collate_fn=_collate_retrieval_plans, num_workers=0)
            for name, ds in datasets.items()
        }
        manifest = {
            "schema": "adgi-native-retrieval-supervision-v1",
            "prompt_version": PLAN_PROMPT_VERSION,
            "seed": seed,
            "max_seq_len": max_seq_len,
            "example_count": len(normalized),
            "train_count": len(partitions["train"]),
            "validation_count": len(partitions["validation"]),
            "sealed_test_count": len(partitions["test"]),
            "train_request_hashes": sorted(hashlib.sha256(x[0].encode()).hexdigest() for x in partitions["train"]),
            "validation_request_hashes": sorted(hashlib.sha256(x[0].encode()).hexdigest() for x in partitions["validation"]),
            "sealed_test_request_hashes": sorted(hashlib.sha256(x[0].encode()).hexdigest() for x in partitions["test"]),
            "train_family_hashes": sorted(hashlib.sha256(x[2].encode()).hexdigest() for x in partitions["train"]),
            "validation_family_hashes": sorted(hashlib.sha256(x[2].encode()).hexdigest() for x in partitions["validation"]),
            "sealed_test_family_hashes": sorted(hashlib.sha256(x[2].encode()).hexdigest() for x in partitions["test"]),
            "license_evidence": {row[3]["source_ref"]: {
                "license_status": row[3]["license_status"],
                "license_ref": row[3]["license_ref"],
                "review_status": row[3]["review_status"],
                "verification_status": row[3]["verification_status"],
            } for row in normalized},
            "corpus_fingerprint": hashlib.sha256(json.dumps([
                {"request_sha256": hashlib.sha256(row[0].encode()).hexdigest(),
                 "target_sha256": hashlib.sha256(row[1].encode()).hexdigest(),
                 "family": row[2], "source_ref": row[3]["source_ref"],
                 "license_ref": row[3]["license_ref"]}
                for row in normalized
            ], sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "training_authorized_by_caller": True,
        }
        return loaders["train"], loaders["validation"], loaders["test"], manifest
else:
    def build_retrieval_plan_dataloaders(*args, **kwargs):
        raise RuntimeError("PyTorch is required for retrieval-plan training")
