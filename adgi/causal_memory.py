"""Causal, temporal and budget-aware memory runtime for ADGI.

The SQLite implementation is a standard-library reference runtime. It is deliberately
separate from CognitiveStateStore: the latter remains the evidence/claim ledger, while
this module manages reusable memory entities, typed relations, retrieval and cache.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping


ENTITY_TYPES = {"FACT", "RULE", "DECISION", "EVENT", "PLAN", "TASK_STATE",
                "HYPOTHESIS", "EVIDENCE", "CORRECTION"}
STATUSES = {"PENDING", "VERIFYING", "ACTIVE", "CONFLICTED", "SUPERSEDED",
            "ARCHIVED", "FROZEN"}
DECAY_CLASSES = {"STABLE", "SLOW", "MEDIUM", "FAST", "EVENT", "INVALIDATED"}
EDGE_TYPES = {"CAUSES", "ENABLES", "BLOCKS", "PRECEDES", "SUPPORTS",
              "CONTRADICTS", "DERIVED_FROM", "SUPERSEDES", "PART_OF", "REQUIRES"}
EDGE_TYPE_PRIORITY = {
    "CONTRADICTS": 1.00, "CAUSES": 0.98, "REQUIRES": 0.95,
    "BLOCKS": 0.92, "SUPPORTS": 0.90, "ENABLES": 0.88,
    "DERIVED_FROM": 0.82, "SUPERSEDES": 0.80, "PRECEDES": 0.70,
    "PART_OF": 0.60,
}
EPISTEMIC = {"VERIFIED", "SUPPORTED", "HYPOTHESIS", "OBSERVED", "DECLARED"}
_DECAY_SECONDS = {"STABLE": None, "SLOW": 90 * 86400, "MEDIUM": 14 * 86400,
                  "FAST": 3600, "EVENT": None, "INVALIDATED": 0}


class CausalMemoryError(ValueError):
    """Invalid memory contract or operation."""


class MemoryNotCurrentError(CausalMemoryError):
    """An exact-version record is no longer eligible for current retrieval."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def model_visible_memory_item(item: Mapping[str, Any]) -> dict[str, Any]:
    """Return the strict allowlisted projection that may enter model context.

    The caller must first perform current ACL, exact-version, temporal and
    evidence checks. This function only minimizes disclosure; it never grants
    access or changes the canonical stored record.
    """
    if not isinstance(item, Mapping):
        raise CausalMemoryError("memory projection requires a mapping")
    allowed = (
        "memory_id", "version", "entity_type", "content", "source_refs",
        "valid_from", "valid_to", "recorded_at", "decay_class", "importance",
        "causal_value", "reliability", "reuse_utility", "confidence", "status",
        "priority", "query_relevance", "semantic_relevance", "freshness",
    )
    projected = {key: item[key] for key in allowed if key in item}
    # Preserve only a recognized epistemic label as an explicitly unverified
    # claim. Never expose the metadata mapping itself or treat this claim as
    # evidence-validator output.
    metadata = item.get("metadata")
    claim = metadata.get("epistemic_status") if isinstance(metadata, Mapping) else None
    if isinstance(claim, str) and claim.strip().upper() in EPISTEMIC:
        projected["epistemic_status_claim"] = claim.strip().upper()
        projected["epistemic_status_claim_source"] = "unverified_memory_metadata"
    relations = item.get("causal_relations", [])
    if isinstance(relations, list):
        safe_relations = []
        relation_fields = (
            "edge_type", "epistemic_status", "confidence", "evidence_refs",
            "valid_from", "valid_to",
        )
        for relation in relations:
            if not isinstance(relation, Mapping):
                continue
            safe = {key: relation[key] for key in relation_fields if key in relation}
            for endpoint in ("source", "target"):
                value = relation.get(endpoint)
                if isinstance(value, Mapping):
                    safe[endpoint] = {
                        key: value[key] for key in ("memory_id", "version") if key in value
                    }
            safe_relations.append(safe)
        projected["causal_relations"] = safe_relations
    return projected


def _tokens(text: str) -> set[str]:
    return {x.casefold() for x in re.findall(r"[\w\u3400-\u9fff]+", text) if x}


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise CausalMemoryError("timestamps must include an explicit UTC offset")
    return parsed


def _time_lt(left: str, right: str) -> bool:
    return _parse_time(left) < _parse_time(right)


def _time_gt(left: str, right: str) -> bool:
    return _parse_time(left) > _parse_time(right)


@dataclass(frozen=True)
class MemoryRecord:
    tenant_id: str
    domain_id: str
    idempotency_key: str
    entity_type: str
    content: str
    source_refs: tuple[str, ...] = ()
    source_hash: str = ""
    valid_from: str | None = None
    valid_to: str | None = None
    decay_class: str = "MEDIUM"
    importance: float = 0.5
    causal_value: float = 0.0
    reliability: float = 0.5
    reuse_utility: float = 0.0
    confidence: float = 0.5
    status: str = "ACTIVE"
    allowed_subjects: tuple[str, ...] = ("*",)
    allowed_purposes: tuple[str, ...] = ("*",)
    sensitivity: str = "INTERNAL"
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MemoryHandle:
    memory_id: str
    version: int


@dataclass
class RetrievalResult:
    items: list[dict[str, Any]]
    handles: list[MemoryHandle]
    tokens_used: int
    candidate_count: int
    cache_hits: int
    omitted_due_to_budget: int
    token_count_mode: str = "utf8_bytes_upper_bound"


class CausalMemoryRuntime:
    """Versioned SQLite memory with evidence-gated graph and ACL-aware caches.

    Mutation methods are trusted-internal primitives, not caller authentication
    boundaries. A host service must authorize the actor and scope before invoking
    write/link/correct/feedback/mark_conflict/archive; provider output must never
    call these methods directly.
    """

    def __init__(self, path: str | Path = ":memory:", *, cache_capacity: int = 512,
                 cache_byte_capacity: int = 8 * 1024 * 1024,
                 graph_cache_capacity: int = 256, acl_checker=None,
                 evidence_validator=None, token_counter=None,
                 semantic_retriever=None):
        for name, value in (("cache_capacity", cache_capacity),
                            ("cache_byte_capacity", cache_byte_capacity),
                            ("graph_cache_capacity", graph_cache_capacity)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise CausalMemoryError(f"{name} must be a non-negative integer")
        self.path = str(path)
        self.cache_capacity = cache_capacity
        self.cache_byte_capacity = cache_byte_capacity
        self.graph_cache_capacity = graph_cache_capacity
        self.acl_checker = acl_checker
        self.evidence_validator = evidence_validator
        self.token_counter = token_counter
        self.semantic_retriever = semantic_retriever
        self._cache: OrderedDict[tuple, dict[str, Any]] = OrderedDict()
        self._cache_meta: dict[tuple, dict[str, Any]] = {}
        self._cache_bytes = 0
        self._graph_cache: OrderedDict[tuple, list[dict[str, Any]]] = OrderedDict()
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys=ON")
        if self.path != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._db.close()
            self._cache.clear()
            self._cache_meta.clear()
            self._cache_bytes = 0
            self._graph_cache.clear()

    def _init_schema(self) -> None:
        self._db.executescript("""
        CREATE TABLE IF NOT EXISTS memories (
          memory_id TEXT NOT NULL, tenant_id TEXT NOT NULL, domain_id TEXT NOT NULL,
          idempotency_key TEXT NOT NULL, version INTEGER NOT NULL, entity_type TEXT NOT NULL,
          content TEXT NOT NULL, source_refs TEXT NOT NULL, source_hash TEXT NOT NULL,
          valid_from TEXT, valid_to TEXT, recorded_at TEXT NOT NULL,
          decay_class TEXT NOT NULL, importance REAL NOT NULL, causal_value REAL NOT NULL,
          reliability REAL NOT NULL, reuse_utility REAL NOT NULL, confidence REAL NOT NULL,
          status TEXT NOT NULL, allowed_subjects TEXT NOT NULL, allowed_purposes TEXT NOT NULL,
          sensitivity TEXT NOT NULL, metadata TEXT NOT NULL,
          PRIMARY KEY(memory_id, version),
          UNIQUE(tenant_id, domain_id, idempotency_key, version)
        );
        CREATE INDEX IF NOT EXISTS idx_mem_key ON memories(tenant_id,domain_id,idempotency_key,version);
        CREATE INDEX IF NOT EXISTS idx_mem_status ON memories(tenant_id,domain_id,status,entity_type);
        CREATE TABLE IF NOT EXISTS edges (
          edge_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, domain_id TEXT NOT NULL,
          source_id TEXT NOT NULL, source_version INTEGER NOT NULL,
          target_id TEXT NOT NULL, target_version INTEGER NOT NULL,
          edge_type TEXT NOT NULL, epistemic_status TEXT NOT NULL,
          confidence REAL NOT NULL, evidence_refs TEXT NOT NULL, scope TEXT NOT NULL,
          valid_from TEXT, valid_to TEXT, created_at TEXT NOT NULL,
          FOREIGN KEY(source_id,source_version) REFERENCES memories(memory_id,version),
          FOREIGN KEY(target_id,target_version) REFERENCES memories(memory_id,version)
        );
        CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(tenant_id,domain_id,source_id,edge_type);
        CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(tenant_id,domain_id,target_id,edge_type);
        CREATE TABLE IF NOT EXISTS graph_revisions (
          tenant_id TEXT NOT NULL, domain_id TEXT NOT NULL, revision INTEGER NOT NULL,
          PRIMARY KEY(tenant_id, domain_id)
        );
        CREATE TABLE IF NOT EXISTS feedback (
          feedback_id TEXT PRIMARY KEY, memory_id TEXT NOT NULL, version INTEGER NOT NULL,
          outcome TEXT NOT NULL, usefulness REAL NOT NULL, evidence_ref TEXT, created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS audit (
          event_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, domain_id TEXT NOT NULL,
          action TEXT NOT NULL, memory_id TEXT, detail TEXT NOT NULL, created_at TEXT NOT NULL
        );
        """)
        self._db.commit()

    @staticmethod
    def _validate_record(record: MemoryRecord) -> None:
        if not isinstance(record, MemoryRecord):
            raise CausalMemoryError("record must be a MemoryRecord")
        for name in ("tenant_id", "domain_id", "idempotency_key", "content"):
            if not isinstance(getattr(record, name), str) or not getattr(record, name).strip():
                raise CausalMemoryError(f"{name} must be a non-empty string")
        if record.entity_type not in ENTITY_TYPES:
            raise CausalMemoryError("unsupported entity_type")
        if record.status not in STATUSES or record.decay_class not in DECAY_CLASSES:
            raise CausalMemoryError("unsupported status or decay_class")
        for name in ("importance", "causal_value", "reliability", "reuse_utility", "confidence"):
            value = getattr(record, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise CausalMemoryError(f"{name} must be finite and in [0,1]")
        if record.valid_from and record.valid_to and _time_gt(record.valid_from, record.valid_to):
            raise CausalMemoryError("valid_from must not be later than valid_to")
        if not record.allowed_subjects or not record.allowed_purposes:
            raise CausalMemoryError("ACL subject and purpose sets must be non-empty")

    def _audit(self, tenant: str, domain: str, action: str,
               memory_id: str | None, detail: Mapping[str, Any]) -> None:
        self._db.execute("INSERT INTO audit VALUES(?,?,?,?,?,?,?)",
                         (str(uuid.uuid4()), tenant, domain, action, memory_id, _json(detail), _now()))

    def _write_record(self, record: MemoryRecord, *, extra_audit=None) -> MemoryHandle:
        self._validate_record(record)
        with self._lock:
            try:
                row = self._db.execute(
                    "SELECT memory_id,version FROM memories WHERE tenant_id=? AND domain_id=? AND idempotency_key=? ORDER BY version DESC LIMIT 1",
                    (record.tenant_id, record.domain_id, record.idempotency_key)).fetchone()
                source_hash = record.source_hash or hashlib.sha256(record.content.encode("utf-8")).hexdigest()
                if row:
                    current = self._db.execute(
                        "SELECT * FROM memories WHERE memory_id=? AND version=?",
                        (row["memory_id"], row["version"]),
                    ).fetchone()
                    same_payload = (
                        current["entity_type"] == record.entity_type
                        and current["content"] == record.content
                        and current["source_refs"] == _json(record.source_refs)
                        and current["source_hash"] == source_hash
                        and current["valid_from"] == record.valid_from
                        and current["valid_to"] == record.valid_to
                        and current["decay_class"] == record.decay_class
                        and current["importance"] == float(record.importance)
                        and current["causal_value"] == float(record.causal_value)
                        and current["reliability"] == float(record.reliability)
                        # reuse_utility is derived from feedback, not part of the
                        # canonical write payload; retries must preserve that signal.
                        and current["confidence"] == float(record.confidence)
                        and current["status"] == record.status
                        and current["allowed_subjects"] == _json(record.allowed_subjects)
                        and current["allowed_purposes"] == _json(record.allowed_purposes)
                        and current["sensitivity"] == record.sensitivity
                        and current["metadata"] == _json(dict(record.metadata))
                    )
                    if same_payload:
                        return MemoryHandle(row["memory_id"], int(row["version"]))
                now = _now()
                memory_id = row["memory_id"] if row else str(uuid.uuid4())
                version = int(row["version"]) + 1 if row else 1
                if row:
                    self._db.execute("UPDATE memories SET status='SUPERSEDED' WHERE memory_id=? AND version=?",
                                     (memory_id, row["version"]))
                values = (memory_id, record.tenant_id, record.domain_id, record.idempotency_key,
                          version, record.entity_type, record.content, _json(record.source_refs),
                          source_hash, record.valid_from, record.valid_to, now, record.decay_class,
                          float(record.importance), float(record.causal_value), float(record.reliability),
                          float(record.reuse_utility), float(record.confidence), record.status,
                          _json(record.allowed_subjects), _json(record.allowed_purposes),
                          record.sensitivity, _json(dict(record.metadata)))
                self._db.execute("INSERT INTO memories VALUES(" + ",".join("?" for _ in values) + ")", values)
                self._audit(record.tenant_id, record.domain_id, "memory_write", memory_id,
                            {"version": version, "entity_type": record.entity_type})
                if extra_audit:
                    self._audit(record.tenant_id, record.domain_id, extra_audit["action"],
                                memory_id, extra_audit["detail"])
                self._db.commit()
            except Exception:
                self._db.rollback()
                raise
            self._invalidate(memory_id)
            return MemoryHandle(memory_id, version)

    def write(self, record: MemoryRecord) -> MemoryHandle:
        return self._write_record(record)

    def _invalidate(self, memory_id: str) -> None:
        for key in list(self._cache):
            if key[0] == memory_id:
                self._cache.pop(key, None)
                meta = self._cache_meta.pop(key, None)
                if meta is not None:
                    self._cache_bytes = max(0, self._cache_bytes - int(meta["size"]))

    def link(self, source: MemoryHandle, target: MemoryHandle, edge_type: str,
             *, tenant_id: str, domain_id: str, evidence_refs: Iterable[str] = (),
             epistemic_status: str = "HYPOTHESIS", confidence: float = 0.5,
             scope: Mapping[str, str] | None = None,
             valid_from: str | None = None, valid_to: str | None = None) -> str:
        evidence_refs = tuple(evidence_refs)
        if edge_type not in EDGE_TYPES or epistemic_status not in EPISTEMIC:
            raise CausalMemoryError("unsupported edge_type or epistemic_status")
        if not 0 <= confidence <= 1 or not math.isfinite(confidence):
            raise CausalMemoryError("edge confidence must be in [0,1]")
        if epistemic_status in {"VERIFIED", "SUPPORTED"}:
            if not evidence_refs or self.evidence_validator is None:
                raise CausalMemoryError("VERIFIED/SUPPORTED edges require a configured evidence validator")
            if not self.evidence_validator(evidence_refs, tenant_id, domain_id):
                raise CausalMemoryError("edge evidence failed validation")
        if edge_type == "CAUSES" and epistemic_status not in {"VERIFIED", "SUPPORTED"}:
            raise CausalMemoryError("CAUSES must be evidence-validated before it is represented as causal")
        if valid_from and valid_to and _time_gt(valid_from, valid_to):
            raise CausalMemoryError("edge valid_from must not be later than valid_to")
        with self._lock:
            try:
                for handle in (source, target):
                    row = self._db.execute(
                        "SELECT 1 FROM memories WHERE memory_id=? AND version=? AND tenant_id=? AND domain_id=?",
                        (handle.memory_id, handle.version, tenant_id, domain_id)).fetchone()
                    if not row:
                        raise CausalMemoryError("edge endpoints must exist in the same tenant/domain")
                edge_id = str(uuid.uuid4())
                self._db.execute("INSERT INTO edges VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (edge_id, tenant_id, domain_id, source.memory_id, source.version,
                     target.memory_id, target.version, edge_type, epistemic_status,
                     confidence, _json(evidence_refs), _json(dict(scope or {})),
                     valid_from, valid_to, _now()))
                self._audit(tenant_id, domain_id, "memory_link", source.memory_id,
                            {"target_id": target.memory_id, "edge_type": edge_type,
                             "epistemic_status": epistemic_status})
                self._db.execute(
                    "INSERT INTO graph_revisions(tenant_id,domain_id,revision) VALUES(?,?,1) "
                    "ON CONFLICT(tenant_id,domain_id) DO UPDATE SET revision=revision+1",
                    (tenant_id, domain_id),
                )
                self._db.commit()
            except Exception:
                self._db.rollback()
                raise
            self._cache.clear()
            self._cache_meta.clear()
            self._cache_bytes = 0
            self._graph_cache.clear()
            return edge_id

    def _row_payload(self, row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        for key in ("source_refs", "allowed_subjects", "allowed_purposes", "metadata"):
            item[key] = json.loads(item[key])
        return item

    @staticmethod
    def _authorized(item: Mapping[str, Any], subject: str, purpose: str,
                    tenant_id: str, domain_id: str) -> bool:
        return (item["tenant_id"] == tenant_id and item["domain_id"] == domain_id
                and ("*" in item["allowed_subjects"] or subject in item["allowed_subjects"])
                and ("*" in item["allowed_purposes"] or purpose in item["allowed_purposes"]))

    @staticmethod
    def _cache_value_density(item: Mapping[str, Any], size: int) -> float:
        """Provisional utility-per-byte score; calibrate against held-out reuse traces."""
        score = (
            0.25 * float(item.get("importance", 0.0))
            + 0.25 * float(item.get("causal_value", 0.0))
            + 0.20 * float(item.get("reliability", 0.0))
            + 0.15 * float(item.get("confidence", 0.0))
            + 0.15 * float(item.get("reuse_utility", 0.0))
        )
        return max(0.0, score) / max(1, size)

    @staticmethod
    def _effective_cache_density(meta: Mapping[str, Any], now: str) -> float:
        age = max(0.0, (
            _parse_time(now) - _parse_time(str(meta["last_hit_at"]))
        ).total_seconds())
        effective_reuse = float(meta["reuse_score"]) * math.exp(
            -age / 86400.0
        )
        return float(meta["base_density"]) * (1.0 + math.log1p(effective_reuse))

    def _admit_hot_payload(self, key: tuple, item: dict[str, Any]) -> None:
        if not self.cache_capacity or not self.cache_byte_capacity or key in self._cache:
            return
        size = len(_json(item).encode("utf-8"))
        if size > self.cache_byte_capacity:
            return
        density = self._cache_value_density(item, size)
        now = _now()
        # Plan all required evictions before mutating the cache. If the candidate
        # cannot beat every victim needed to satisfy both limits, leave the current
        # cache untouched instead of evicting a low-density item and then aborting.
        victim_order = sorted(
            self._cache,
            key=lambda cached_key: self._effective_cache_density(
                self._cache_meta[cached_key], now),
        )
        planned_victims: list[tuple] = []
        remaining_count = len(self._cache)
        remaining_bytes = self._cache_bytes
        for victim in victim_order:
            if (remaining_count < self.cache_capacity
                and remaining_bytes + size <= self.cache_byte_capacity):
                break
            victim_density = self._effective_cache_density(self._cache_meta[victim], now)
            if density <= victim_density:
                return
            planned_victims.append(victim)
            remaining_count -= 1
            remaining_bytes -= int(self._cache_meta[victim]["size"])
        if (remaining_count >= self.cache_capacity
            or remaining_bytes + size > self.cache_byte_capacity):
            return
        for victim in planned_victims:
            self._cache.pop(victim, None)
            meta = self._cache_meta.pop(victim, None)
            if meta is not None:
                self._cache_bytes = max(0, self._cache_bytes - int(meta["size"]))
        self._cache[key] = dict(item)
        self._cache_meta[key] = {
            "size": size, "base_density": density, "density": density,
            "reuse_score": 0.0, "last_hit_at": now, "hits": 0,
        }
        self._cache_bytes += size

    def get(self, handle: MemoryHandle, *, subject: str, purpose: str,
            tenant_id: str, domain_id: str, policy_version: str = "1",
            target_time: str | None = None, current_only: bool = False) -> dict[str, Any]:
        """Read an exact version; optionally require it to remain currently retrievable.

        Historical exact-version reads remain available by default. Retrieval and
        materialization paths set current_only=True so lifecycle/valid-time changes
        committed by another Runtime instance cannot be bypassed by a warm cache.
        The current canonical row always supplies the returned payload; cache entries
        are performance hints only, never authoritative record snapshots.
        """
        if not all((subject, purpose, tenant_id, domain_id, policy_version)):
            raise CausalMemoryError("subject, purpose, tenant, domain and policy_version are required")
        if not isinstance(current_only, bool):
            raise CausalMemoryError("current_only must be a boolean")
        if target_time is not None:
            _parse_time(target_time)
        effective_time = target_time or _now()
        with self._lock:
            row = self._db.execute("SELECT * FROM memories WHERE memory_id=? AND version=? AND tenant_id=? AND domain_id=?",
                                   (handle.memory_id, handle.version, tenant_id, domain_id)).fetchone()
            if row is None:
                raise KeyError(handle.memory_id)
            # Always evaluate current canonical row state at the caller's explicit
            # target time. Cached payloads are never authoritative for lifecycle,
            # validity windows, decay or authorization.
            item = self._row_payload(row)
            # Recheck the current ACL before returning any temporal/lifecycle
            # diagnostic, so unauthorized callers cannot infer record state.
            if (not self._authorized(item, subject, purpose, tenant_id, domain_id)
                or (self.acl_checker is not None and not self.acl_checker(item, subject, purpose))):
                self._audit(tenant_id, domain_id, "memory_read_denied", handle.memory_id, {"subject": subject, "purpose": purpose})
                self._db.commit()
                raise PermissionError("memory read denied by current ACL")
            if (current_only or target_time is not None) and self._freshness(item, effective_time) <= 0:
                self._audit(tenant_id, domain_id, "memory_read_not_valid", handle.memory_id,
                            {"version": handle.version, "target_time": effective_time,
                             "status": item["status"], "valid_from": item["valid_from"],
                             "valid_to": item["valid_to"], "recorded_at": item["recorded_at"]})
                self._db.commit()
                raise MemoryNotCurrentError("memory is no longer current or not valid at the requested as_of time")
            key = (handle.memory_id, handle.version, subject, tenant_id, domain_id, purpose, policy_version)
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                meta = self._cache_meta.get(key)
                if meta is not None:
                    age = max(0.0, (
                        _parse_time(effective_time) - _parse_time(str(meta["last_hit_at"]))
                    ).total_seconds())
                    meta["reuse_score"] = (
                        float(meta.get("reuse_score", 0.0)) * math.exp(-age / 86400.0)
                        + 1.0
                    )
                    meta["last_hit_at"] = effective_time
                    meta["hits"] = int(meta.get("hits", 0)) + 1
                    meta["density"] = float(meta["base_density"]) * (
                        1.0 + math.log1p(float(meta["reuse_score"]))
                    )
                self._audit(tenant_id, domain_id, "memory_read", handle.memory_id,
                            {"version": handle.version, "cache_hit": True})
                self._db.commit()
                return item
            self._admit_hot_payload(key, item)
            self._audit(tenant_id, domain_id, "memory_read", handle.memory_id, {"version": handle.version})
            self._db.commit()
            return item

    @property
    def token_count_mode(self) -> str:
        """Expose exactness of the configured model-visible projection counter."""
        return (
            "utf8_bytes_upper_bound"
            if self.token_counter is None
            else "injected_projection_token_counter"
        )

    def _count_tokens(self, payload: Mapping[str, Any]) -> int:
        serialized = _json(payload)
        if self.token_counter is not None:
            count = self.token_counter(serialized)
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise CausalMemoryError("token_counter must return a non-negative integer")
            return count
        # A byte-level tokenizer cannot emit more tokens than UTF-8 bytes.
        # Count the complete serialized envelope, not only unique lexical terms.
        return max(1, len(serialized.encode("utf-8")))

    def _count_model_tokens(self, items: Iterable[Mapping[str, Any]]) -> int:
        """Count the allowlisted memory projection with a conservative fallback.

        An injected tokenizer receives the serialized projection envelope. Without
        one, UTF-8 byte length is used as a conservative upper-bound proxy (assuming
        a serving tokenizer emits no more than one token per source byte). It is
        intentionally over-conservative for multilingual text; it is not provider
        tokenizer parity and must be calibrated before being described as exact.
        """
        projected = [model_visible_memory_item(item) for item in items]
        if not projected:
            return 0
        envelope = {"items": projected}
        if self.token_counter is not None:
            return self._count_tokens(envelope)
        return max(1, len(_json(envelope).encode("utf-8")))

    @staticmethod
    def _freshness(item: Mapping[str, Any], target_time: str) -> float:
        decay = item["decay_class"]
        if decay == "INVALIDATED" or item["status"] in {"SUPERSEDED", "ARCHIVED", "FROZEN"}:
            return 0.0
        if item["valid_from"] and _time_lt(target_time, item["valid_from"]):
            return 0.0
        if item["valid_to"] and _time_gt(target_time, item["valid_to"]):
            return 0.0
        # Historical retrieval must not expose records that did not yet exist
        # at the requested target time, including STABLE/EVENT records.
        if _time_gt(item["recorded_at"], target_time):
            return 0.0
        ttl = _DECAY_SECONDS[decay]
        if ttl is None:
            return 1.0
        age = max(0.0, (_parse_time(target_time) -
                        _parse_time(item["recorded_at"])).total_seconds())
        return math.exp(-age / ttl)

    def _edges_for(self, handles: set[tuple[str, int]], tenant: str, domain: str) -> list[dict[str, Any]]:
        """Return edges touching exact version-pinned handles, never entity IDs alone."""
        if not handles:
            return []
        revision_row = self._db.execute(
            "SELECT revision FROM graph_revisions WHERE tenant_id=? AND domain_id=?",
            (tenant, domain),
        ).fetchone()
        graph_revision = int(revision_row["revision"]) if revision_row else 0
        # The revision is read from the shared database on every lookup, so a
        # different Runtime instance/process cannot leave this cache permanently stale.
        key = (tenant, domain, graph_revision, tuple(sorted(handles)))
        cached = self._graph_cache.get(key)
        if cached is not None:
            self._graph_cache.move_to_end(key)
            return [dict(edge) for edge in cached]
        result = []
        values = sorted(handles)
        # Keep each query comfortably below SQLite's bind-variable limit.
        for offset in range(0, len(values), 200):
            chunk = values[offset:offset + 200]
            clauses = []
            params: list[Any] = [tenant, domain]
            for memory_id, version in chunk:
                clauses.append("(source_id=? AND source_version=?)")
                params.extend((memory_id, version))
                clauses.append("(target_id=? AND target_version=?)")
                params.extend((memory_id, version))
            rows = self._db.execute(
                "SELECT * FROM edges WHERE tenant_id=? AND domain_id=? AND (" +
                " OR ".join(clauses) + ")", params).fetchall()
            result.extend(dict(row) for row in rows)
        deduped = {edge["edge_id"]: edge for edge in result}
        result = list(deduped.values())
        if self.graph_cache_capacity:
            self._graph_cache[key] = [dict(edge) for edge in result]
            while len(self._graph_cache) > self.graph_cache_capacity:
                self._graph_cache.popitem(last=False)
        return result

    def search(self, query: str, *, subject: str, purpose: str, tenant_id: str,
               domain_id: str, token_budget: int, target_time: str | None = None,
               entity_types: Iterable[str] | None = None, max_hops: int = 1,
               max_fanout: int = 8, policy_version: str = "1") -> RetrievalResult:
        if not isinstance(query, str) or not query.strip():
            raise CausalMemoryError("query must be non-empty")
        if (isinstance(token_budget, bool) or not isinstance(token_budget, int)
            or token_budget < 0 or isinstance(max_hops, bool)
            or not isinstance(max_hops, int) or max_hops < 0
            or isinstance(max_fanout, bool) or not isinstance(max_fanout, int)
            or max_fanout < 1):
            raise CausalMemoryError("invalid retrieval budget or graph bounds")
        # Hard ceilings prevent caller-supplied graph settings from multiplying
        # database reads, semantic candidates and relation materialization without bound.
        if max_hops > 8 or max_fanout > 64:
            raise CausalMemoryError("graph bounds exceed the configured safety ceiling")
        if not all((subject, purpose, tenant_id, domain_id, policy_version)):
            raise CausalMemoryError("subject, purpose, tenant, domain and policy_version are required")
        target_time = target_time or _now()
        qtokens = _tokens(query)
        type_filter = set(entity_types or ())
        if type_filter - ENTITY_TYPES:
            raise CausalMemoryError("unsupported entity type filter")
        semantic_scores: dict[tuple[str, int], float] = {}
        if self.semantic_retriever is not None:
            candidate_limit = min(256, max(32, max_fanout * max(1, max_hops)))
            try:
                proposed = iter(self.semantic_retriever(
                    query, tenant_id, domain_id, candidate_limit))
            except Exception as exc:
                raise CausalMemoryError("semantic_retriever must return an iterable") from exc
            for candidate_index, candidate in enumerate(proposed):
                if candidate_index >= candidate_limit:
                    raise CausalMemoryError("semantic_retriever exceeded the candidate limit")
                if not isinstance(candidate, (tuple, list)) or len(candidate) != 3:
                    raise CausalMemoryError("semantic_retriever must return (memory_id, version, score) triples")
                memory_id, version, score = candidate
                if (not isinstance(memory_id, str) or not memory_id
                    or isinstance(version, bool) or not isinstance(version, int) or version < 1
                    or isinstance(score, bool) or not isinstance(score, (int, float))
                    or not math.isfinite(score) or not 0 <= score <= 1):
                    raise CausalMemoryError("semantic retrieval candidate is malformed")
                key = (memory_id, version)
                semantic_scores[key] = max(float(score), semantic_scores.get(key, 0.0))
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM memories WHERE tenant_id=? AND domain_id=? AND status IN ('ACTIVE','CONFLICTED','VERIFYING') ORDER BY version DESC",
                (tenant_id, domain_id)).fetchall()
            candidates = []
            for raw in rows:
                item = self._row_payload(raw)
                if (not self._authorized(item, subject, purpose, tenant_id, domain_id)
                    or (self.acl_checker is not None and not self.acl_checker(item, subject, purpose))):
                    continue
                if type_filter and item["entity_type"] not in type_filter:
                    continue
                freshness = self._freshness(item, target_time)
                if freshness <= 0:
                    continue
                terms = _tokens(item["content"] + " " + " ".join(item["metadata"].keys()))
                lexical_relevance = len(qtokens & terms) / max(1, len(qtokens))
                lexical_relevance = max(
                    lexical_relevance,
                    1.0 if query.casefold() in item["content"].casefold() else 0.0,
                )
                semantic_relevance = semantic_scores.get(
                    (item["memory_id"], int(item["version"])), 0.0)
                relevance = max(lexical_relevance, semantic_relevance)
                if relevance <= 0:
                    continue
                conflict_penalty = 0.2 if item["status"] == "CONFLICTED" else 0.0
                score_components = {
                    "importance": 0.18 * item["importance"],
                    "causal_value": 0.18 * item["causal_value"],
                    "freshness": 0.14 * freshness,
                    "reliability": 0.17 * item["reliability"],
                    "confidence": 0.10 * item["confidence"],
                    "reuse_utility": 0.08 * item["reuse_utility"],
                    "query_relevance": 0.15 * relevance,
                    "conflict_penalty": -conflict_penalty,
                }
                score = sum(score_components.values())
                item.update({"freshness": freshness, "query_relevance": relevance,
                             "semantic_relevance": semantic_relevance,
                             "score_components": score_components, "priority": score})
                candidates.append(item)
            candidates.sort(key=lambda x: (x["priority"], x["recorded_at"]), reverse=True)
            # Version is part of node identity. Never collapse two pinned versions
            # of the same logical memory into one selected result.
            selected: dict[tuple[str, int], dict[str, Any]] = {
                (x["memory_id"], int(x["version"])): x for x in candidates
            }
            expanded_edges: list[dict[str, Any]] = []
            frontier = set(selected)
            for _ in range(max_hops):
                if not frontier:
                    break
                edges = self._edges_for(frontier, tenant_id, domain_id)
                next_candidates: dict[tuple[str, int], float] = {}
                for edge in edges:
                    if edge["epistemic_status"] not in {"VERIFIED", "SUPPORTED", "OBSERVED", "DECLARED"}:
                        continue
                    if edge["epistemic_status"] in {"VERIFIED", "SUPPORTED"}:
                        refs = tuple(json.loads(edge["evidence_refs"]))
                        if (self.evidence_validator is None
                            or not self.evidence_validator(refs, tenant_id, domain_id)):
                            continue
                    if edge["valid_from"] and _time_lt(target_time, edge["valid_from"]):
                        continue
                    if edge["valid_to"] and _time_gt(target_time, edge["valid_to"]):
                        continue
                    endpoints = ((edge["source_id"], int(edge["source_version"])),
                                 (edge["target_id"], int(edge["target_version"])))
                    if not any(endpoint in frontier for endpoint in endpoints):
                        continue
                    edge_visible = True
                    for mid, version in endpoints:
                        endpoint_row = self._db.execute(
                            "SELECT * FROM memories WHERE memory_id=? AND version=? AND tenant_id=? AND domain_id=?",
                            (mid, version, tenant_id, domain_id)).fetchone()
                        if endpoint_row is None:
                            edge_visible = False
                            break
                        endpoint_item = self._row_payload(endpoint_row)
                        if ((not self._authorized(endpoint_item, subject, purpose, tenant_id, domain_id))
                            or (self.acl_checker is not None and not self.acl_checker(endpoint_item, subject, purpose))
                            or self._freshness(endpoint_item, target_time) <= 0):
                            edge_visible = False
                            break
                    if not edge_visible:
                        continue
                    expanded_edges.append(edge)
                    # Fanout candidates are ranked by edge evidence strength,
                    # not UUID/identifier order. Multiple paths retain the strongest
                    # admissible edge score for each exact version-pinned node.
                    status_weight = {"VERIFIED": 1.0, "SUPPORTED": 0.9,
                                     "OBSERVED": 0.75, "DECLARED": 0.6}
                    edge_strength = (
                        float(edge["confidence"])
                        * status_weight[edge["epistemic_status"]]
                        * EDGE_TYPE_PRIORITY[edge["edge_type"]]
                    )
                    for endpoint in endpoints:
                        if endpoint not in selected:
                            next_candidates[endpoint] = max(
                                next_candidates.get(endpoint, 0.0), edge_strength)
                ranked_candidates = []
                for (mid, version), edge_strength in next_candidates.items():
                    pinned = self._db.execute(
                        "SELECT * FROM memories WHERE memory_id=? AND version=? AND tenant_id=? AND domain_id=?",
                        (mid, version, tenant_id, domain_id)).fetchone()
                    if pinned is None:
                        continue
                    item = self._row_payload(pinned)
                    freshness = self._freshness(item, target_time)
                    if (not self._authorized(item, subject, purpose, tenant_id, domain_id)
                        or (self.acl_checker is not None and not self.acl_checker(item, subject, purpose))
                        or freshness <= 0):
                        continue
                    # Graph-only relevance is zero; rank by intrinsic value,
                    # reliability, temporal validity and edge evidence.
                    graph_score_components = {
                        "importance": 0.25 * item["importance"],
                        "causal_value": 0.22 * item["causal_value"],
                        "reliability": 0.17 * item["reliability"],
                        "confidence": 0.12 * item["confidence"],
                        "edge_strength": 0.24 * edge_strength,
                    }
                    graph_score_before_freshness = sum(graph_score_components.values())
                    node_score = graph_score_before_freshness * freshness
                    graph_score_components["freshness_multiplier"] = freshness
                    item.update({"freshness": freshness, "query_relevance": 0.0,
                                 "semantic_relevance": 0.0,
                                 "score_components": graph_score_components,
                                 "priority": node_score, "graph_edge_strength": edge_strength})
                    ranked_candidates.append((node_score, item["recorded_at"], mid, version, item))
                ranked_candidates.sort(key=lambda row: (row[0], row[1], row[2], row[3]), reverse=True)
                frontier = set()
                for _, _, mid, version, item in ranked_candidates[:max_fanout]:
                    selected[(mid, version)] = item
                    frontier.add((mid, version))
            # Select records against the aggregate envelope before attaching edges.
            # A relation is only materialized when both exact version-pinned endpoints
            # survive record selection AND the relation itself fits the same budget.
            ordered = sorted(selected.values(), key=lambda x: (x["priority"], x["recorded_at"]), reverse=True)
            output, handles, used, omitted, hits = [], [], 0, 0, 0
            payload_by_handle = {}
            for item in ordered:
                handle = MemoryHandle(item["memory_id"], int(item["version"]))
                cache_key = (handle.memory_id, handle.version, subject, tenant_id, domain_id, purpose, policy_version)
                was_cached = cache_key in self._cache
                try:
                    payload = self.get(handle, subject=subject, purpose=purpose, tenant_id=tenant_id,
                                       domain_id=domain_id, policy_version=policy_version,
                                       target_time=target_time, current_only=True)
                except MemoryNotCurrentError:
                    omitted += 1
                    continue
                hits += int(was_cached)
                payload.update({"priority": item["priority"], "freshness": item["freshness"],
                                "query_relevance": item["query_relevance"],
                                "semantic_relevance": item.get("semantic_relevance", 0.0),
                                "score_components": dict(item.get("score_components", {})),
                                "causal_relations": []})
                estimate = self._count_model_tokens([*output, payload])
                if estimate > token_budget:
                    omitted += 1
                    continue
                output.append(payload)
                handles.append(handle)
                payload_by_handle[(handle.memory_id, handle.version)] = payload
                used = estimate

            # Add only fully materialized edges. If edge metadata would exceed the
            # caller's aggregate token budget, roll back that edge on both endpoints.
            edge_status_weight = {"VERIFIED": 1.0, "SUPPORTED": 0.9,
                                  "OBSERVED": 0.75, "DECLARED": 0.6,
                                  "HYPOTHESIS": 0.4}
            # The same edge can be rediscovered from opposite endpoints on
            # successive hops (especially in cycles). Deduplicate by immutable
            # edge identity before budget packing so it is materialized once.
            unique_edges = {edge["edge_id"]: edge for edge in expanded_edges}
            ranked_edges = sorted(
                unique_edges.values(),
                key=lambda edge: (
                    float(edge["confidence"]) * edge_status_weight[edge["epistemic_status"]]
                    * EDGE_TYPE_PRIORITY[edge["edge_type"]],
                    float(edge["confidence"]),
                    edge["edge_id"],
                ),
                reverse=True,
            )
            for edge in ranked_edges:
                source = (edge["source_id"], int(edge["source_version"]))
                target = (edge["target_id"], int(edge["target_version"]))
                if source not in payload_by_handle or target not in payload_by_handle:
                    continue
                relation = {
                    "edge_type": edge["edge_type"],
                    "epistemic_status": edge["epistemic_status"],
                    "confidence": edge["confidence"],
                    "evidence_refs": json.loads(edge["evidence_refs"]),
                    "source": {"memory_id": edge["source_id"], "version": edge["source_version"]},
                    "target": {"memory_id": edge["target_id"], "version": edge["target_version"]},
                }
                left = payload_by_handle[source]
                right = payload_by_handle[target]
                left["causal_relations"].append(relation)
                right["causal_relations"].append(relation)
                estimate = self._count_model_tokens(output)
                if estimate > token_budget:
                    left["causal_relations"].pop()
                    right["causal_relations"].pop()
                else:
                    used = estimate

            # A graph-expanded node without a retained relation is not useful
            # causal context: its connecting edge may have been rejected by the
            # same token budget. Keep direct lexical matches, but remove orphaned
            # graph-only nodes and keep the handle list positionally aligned.
            retained_output = []
            retained_handles = []
            for payload, handle in zip(output, handles):
                is_graph_only = float(payload.get("query_relevance", 0.0)) <= 0.0
                if is_graph_only and not payload.get("causal_relations"):
                    omitted += 1
                    continue
                retained_output.append(payload)
                retained_handles.append(handle)
            if len(retained_output) != len(output):
                output = retained_output
                handles = retained_handles
                used = self._count_model_tokens(output)
            return RetrievalResult(
                output, handles, used, len(candidates), hits, omitted,
                token_count_mode=self.token_count_mode,
            )

    def correct(self, handle: MemoryHandle, replacement: MemoryRecord,
                *, authority: str, evidence_refs: Iterable[str]) -> MemoryHandle:
        evidence_refs = tuple(evidence_refs)
        if not isinstance(authority, str) or not authority.strip() or not evidence_refs:
            raise CausalMemoryError("correction requires authority and evidence references")
        self._validate_record(replacement)
        with self._lock:
            row = self._db.execute("SELECT * FROM memories WHERE memory_id=? AND version=?",
                                   (handle.memory_id, handle.version)).fetchone()
            if row is None:
                raise KeyError(handle.memory_id)
            old = self._row_payload(row)
            if (replacement.tenant_id, replacement.domain_id, replacement.idempotency_key) != (
                    old["tenant_id"], old["domain_id"], old["idempotency_key"]):
                raise CausalMemoryError("correction must retain tenant/domain/idempotency identity")
            merged_meta = dict(replacement.metadata)
            merged_meta["correction_of"] = {"memory_id": handle.memory_id, "version": handle.version}
            merged_meta["correction_authority"] = authority
            merged_meta["correction_evidence_refs"] = list(evidence_refs)
            updated = MemoryRecord(**{**asdict(replacement), "metadata": merged_meta})
            return self._write_record(
                updated,
                extra_audit={"action": "memory_correct",
                             "detail": {"old_version": handle.version, "authority": authority}},
            )

    def feedback(self, handle: MemoryHandle, outcome: str, usefulness: float,
                 evidence_ref: str | None = None) -> None:
        if not outcome.strip() or isinstance(usefulness, bool) or not math.isfinite(usefulness) or not 0 <= usefulness <= 1:
            raise CausalMemoryError("outcome must be non-empty and usefulness in [0,1]")
        with self._lock:
            row = self._db.execute("SELECT tenant_id,domain_id FROM memories WHERE memory_id=? AND version=?",
                                   (handle.memory_id, handle.version)).fetchone()
            if not row:
                raise KeyError(handle.memory_id)
            try:
                self._db.execute("INSERT INTO feedback VALUES(?,?,?,?,?,?,?)",
                                 (str(uuid.uuid4()), handle.memory_id, handle.version, outcome,
                                  usefulness, evidence_ref, _now()))
                # Feedback changes reuse utility only; never confidence/reliability.
                # Utility is version-scoped: corrected factual content must not
                # inherit feedback from a superseded version.
                agg = self._db.execute(
                    "SELECT AVG(usefulness),COUNT(*) FROM feedback WHERE memory_id=? AND version=?",
                    (handle.memory_id, handle.version)).fetchone()
                self._db.execute("UPDATE memories SET reuse_utility=? WHERE memory_id=? AND version=?",
                                 (float(agg[0]), handle.memory_id, handle.version))
                self._audit(row["tenant_id"], row["domain_id"], "memory_feedback", handle.memory_id,
                            {"outcome": outcome, "usefulness": usefulness})
                self._db.commit()
            except Exception:
                self._db.rollback()
                raise
            self._invalidate(handle.memory_id)

    def mark_conflict(self, handles, *, tenant_id, domain_id, conflict_type, evidence_refs):
        handles, evidence_refs = tuple(handles), tuple(evidence_refs)
        if len(handles) < 2 or not conflict_type or not evidence_refs:
            raise CausalMemoryError("conflict marking requires 2+ handles, type and evidence")
        with self._lock:
            # Validate and mutate the complete set in one rollback-safe transaction.
            try:
                for handle in handles:
                    row = self._db.execute(
                        "SELECT status FROM memories WHERE memory_id=? AND version=? AND tenant_id=? AND domain_id=?",
                        (handle.memory_id, handle.version, tenant_id, domain_id)).fetchone()
                    if row is None or row["status"] in {"ARCHIVED", "FROZEN"}:
                        raise KeyError(handle.memory_id)
                for handle in handles:
                    self._db.execute(
                        "UPDATE memories SET status='CONFLICTED' WHERE memory_id=? AND version=? AND tenant_id=? AND domain_id=?",
                        (handle.memory_id, handle.version, tenant_id, domain_id))
                self._audit(tenant_id, domain_id, "memory_conflict_mark", None,
                            {"handles": [asdict(h) for h in handles], "conflict_type": conflict_type,
                             "evidence_refs": evidence_refs})
                self._db.commit()
            except Exception:
                self._db.rollback()
                raise
            for handle in handles:
                self._invalidate(handle.memory_id)

    def archive(self, handle, *, tenant_id, domain_id, reason):
        if not reason:
            raise CausalMemoryError("archive reason is required")
        with self._lock:
            try:
                cur = self._db.execute(
                    "UPDATE memories SET status='ARCHIVED' WHERE memory_id=? AND version=? AND tenant_id=? AND domain_id=? AND status!='FROZEN'",
                    (handle.memory_id, handle.version, tenant_id, domain_id))
                if cur.rowcount != 1:
                    raise KeyError(handle.memory_id)
                self._audit(tenant_id, domain_id, "memory_archive", handle.memory_id,
                            {"version": handle.version, "reason": reason})
                self._db.commit()
            except Exception:
                self._db.rollback()
                raise
            self._invalidate(handle.memory_id)

    def materialize(self, handles, *, token_budget, subject, purpose, tenant_id,
                    domain_id, policy_version="1", target_time: str | None = None):
        handles = tuple(handles)
        if (isinstance(token_budget, bool) or not isinstance(token_budget, int)
            or token_budget < 0):
            raise CausalMemoryError("token_budget must be a non-negative integer")
        target_time = target_time or _now()
        _parse_time(target_time)
        output, accepted, used, omitted, hits = [], [], 0, 0, 0
        for handle in handles:
            key = (handle.memory_id, handle.version, subject, tenant_id,
                   domain_id, purpose, policy_version)
            was_cached = key in self._cache
            try:
                item = self.get(handle, subject=subject, purpose=purpose, tenant_id=tenant_id,
                                domain_id=domain_id, policy_version=policy_version,
                                target_time=target_time, current_only=True)
            except MemoryNotCurrentError:
                omitted += 1
                continue
            hits += int(was_cached)
            # Count the aggregate payload shape returned to the caller.
            candidate_output = [*output, item]
            estimate = self._count_model_tokens(candidate_output)
            if estimate > token_budget:
                omitted += 1
                continue
            output.append(item)
            accepted.append(handle)
            used = estimate
        return RetrievalResult(
            output, accepted, used, len(handles), hits, omitted,
            token_count_mode=self.token_count_mode,
        )

    def export_training_records(self, *, subject, purpose, tenant_id, domain_id):
        """Export only explicitly approved active records with source lineage."""
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM memories WHERE tenant_id=? AND domain_id=? AND status='ACTIVE'",
                (tenant_id, domain_id)).fetchall()
            # Build conservative connected components across all causal edges,
            # including non-exported intermediates, so related approved records
            # cannot leak across training/validation/test partitions.
            parent: dict[str, str] = {}
            def find(value: str) -> str:
                parent.setdefault(value, value)
                while parent[value] != value:
                    parent[value] = parent[parent[value]]
                    value = parent[value]
                return value
            def union(left: str, right: str) -> None:
                root_left, root_right = find(left), find(right)
                if root_left != root_right:
                    parent[max(root_left, root_right)] = min(root_left, root_right)
            for edge in self._db.execute(
                "SELECT source_id,target_id FROM edges WHERE tenant_id=? AND domain_id=?",
                (tenant_id, domain_id)).fetchall():
                union(edge["source_id"], edge["target_id"])
            eligible_ids = {row["memory_id"] for row in rows}
            components: dict[str, list[str]] = {}
            for memory_id in eligible_ids:
                components.setdefault(find(memory_id), []).append(memory_id)
            group_ids = {
                memory_id: "causal:" + hashlib.sha256(
                    _json(sorted(components[find(memory_id)])).encode("utf-8")
                ).hexdigest()[:20]
                for memory_id in eligible_ids
            }
            result = []
            for row in rows:
                item = self._row_payload(row)
                if not self._authorized(item, subject, purpose, tenant_id, domain_id):
                    continue
                if self.acl_checker is not None and not self.acl_checker(item, subject, purpose):
                    continue
                if item["metadata"].get("approved_for_training") is not True:
                    continue
                if not item["metadata"].get("training_approval_ref"):
                    continue
                if not item["source_refs"] or not item["source_hash"]:
                    continue
                result.append({k: item[k] for k in (
                    "memory_id", "version", "content", "source_refs", "source_hash",
                    "recorded_at", "valid_from", "valid_to")})
                result[-1]["synthetic"] = bool(item["metadata"].get("synthetic", False))
                result[-1]["approval_ref"] = item["metadata"].get("training_approval_ref")
                result[-1]["causal_group_id"] = group_ids[item["memory_id"]]
            return result

    def audit_events(self, *, tenant_id: str, domain_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM audit WHERE tenant_id=? AND domain_id=? ORDER BY created_at",
                                    (tenant_id, domain_id)).fetchall()
            return [{**dict(row), "detail": json.loads(row["detail"])} for row in rows]

    def stats(self, *, tenant_id: str, domain_id: str) -> dict[str, int]:
        with self._lock:
            rows = self._db.execute("SELECT status,COUNT(*) n FROM memories WHERE tenant_id=? AND domain_id=? GROUP BY status",
                                    (tenant_id, domain_id)).fetchall()
            result = {status: 0 for status in STATUSES}
            result.update({row["status"]: row["n"] for row in rows})
            result["edges"] = self._db.execute("SELECT COUNT(*) FROM edges WHERE tenant_id=? AND domain_id=?",
                                               (tenant_id, domain_id)).fetchone()[0]
            result["cache_entries"] = len(self._cache)
            result["hot_cache_entries"] = len(self._cache)
            result["hot_cache_bytes"] = self._cache_bytes
            result["hot_cache_byte_capacity"] = self.cache_byte_capacity
            result["causal_cache_entries"] = len(self._graph_cache)
            return result
