"""Multi-round knowledge extraction contracts for ADGI."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib, json, math
from typing import Any, Iterable, Mapping, Sequence

ROUND_SCHEMA = "adgi-mrke-round-v1"
LEDGER_SCHEMA = "adgi-mrke-ledger-v1"
LEDGER_KINDS = frozenset({"FACT","ENTITY","RELATION","CAUSAL_EDGE","RULE","METHOD","CORRECTION","SUPPLEMENT","COUNTEREVIDENCE","UNCERTAINTY"})
LEDGER_STATES = frozenset({"CANDIDATE","VALIDATED","CONFLICTED","SUPERSEDED","RETRACTED"})
EVIDENCE_STATUSES = frozenset({"VERIFIED","SUPPORTED","OBSERVED","DECLARED","HYPOTHESIS","UNASSESSED"})


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _digest(value: Any, name: str) -> str:
    value = _text(value, name).lower()
    if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{name} must be a SHA-256 hex digest")
    return value


@dataclass(frozen=True)
class ExtractionRound:
    round_id: str
    round_index: int
    round_objective: str
    source_corpus_id: str
    source_digest: str
    round_policy_version: str = "mrke-default-v1"
    parent_round_id: str | None = None
    prior_extractions_ref: str | None = None
    prior_ledger_digest: str | None = None
    strategy: str = "progressive"
    parent_checkpoint_sha256: str | None = None

    def validate(self) -> None:
        _text(self.round_id, "round_id")
        if isinstance(self.round_index, bool) or not isinstance(self.round_index, int) or self.round_index < 1:
            raise ValueError("round_index must be a positive integer")
        _text(self.round_objective, "round_objective")
        _text(self.source_corpus_id, "source_corpus_id")
        _digest(self.source_digest, "source_digest")
        _text(self.round_policy_version, "round_policy_version")
        _text(self.strategy, "strategy")
        if self.parent_round_id is not None:
            _text(self.parent_round_id, "parent_round_id")
            if self.parent_round_id == self.round_id:
                raise ValueError("a round cannot be its own parent")
        if self.prior_extractions_ref is not None:
            _text(self.prior_extractions_ref, "prior_extractions_ref")
        if self.prior_ledger_digest is not None:
            _digest(self.prior_ledger_digest, "prior_ledger_digest")
        if self.parent_checkpoint_sha256 is not None:
            _digest(self.parent_checkpoint_sha256, "parent_checkpoint_sha256")
        if self.round_index > 1 and (
            self.parent_round_id is None
            or self.prior_extractions_ref is None
            or self.prior_ledger_digest is None
            or self.parent_checkpoint_sha256 is None
        ):
            raise ValueError(
                "later rounds require parent_round_id, prior_extractions_ref, prior_ledger_digest and parent_checkpoint_sha256"
            )

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {"schema": ROUND_SCHEMA, **asdict(self)}


@dataclass(frozen=True)
class ExtractionLedgerEntry:
    entry_id: str
    kind: str
    proposition: str
    state: str
    source_refs: tuple[str, ...]
    round_id: str
    evidence_status: str = "UNASSESSED"
    confidence: float | None = None
    valid_from: str | None = None
    valid_until: str | None = None
    supersedes: tuple[str, ...] = ()
    derived_from: tuple[str, ...] = ()
    validation_ref: str | None = None

    def validate(self) -> None:
        _text(self.entry_id, "entry_id")
        if self.kind not in LEDGER_KINDS:
            raise ValueError(f"unsupported ledger kind: {self.kind}")
        _text(self.proposition, "proposition")
        if self.state not in LEDGER_STATES:
            raise ValueError(f"unsupported ledger state: {self.state}")
        if not self.source_refs or any(not isinstance(x, str) or not x.strip() for x in self.source_refs):
            raise ValueError("each entry requires source_refs")
        _text(self.round_id, "round_id")
        if self.evidence_status not in EVIDENCE_STATUSES:
            raise ValueError(f"unsupported evidence_status: {self.evidence_status}")
        if self.validation_ref is not None:
            _text(self.validation_ref, "validation_ref")
        if self.state == "VALIDATED":
            if self.evidence_status != "VERIFIED" or self.validation_ref is None:
                raise ValueError("VALIDATED entries require VERIFIED evidence_status and validation_ref")
        elif self.evidence_status == "VERIFIED" and self.validation_ref is None:
            raise ValueError("VERIFIED evidence_status requires validation_ref")
        if self.confidence is not None:
            if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)) or not math.isfinite(float(self.confidence)) or not 0 <= self.confidence <= 1:
                raise ValueError("confidence must be finite and in [0, 1]")
        if self.kind in {"CORRECTION", "COUNTEREVIDENCE"} and not self.supersedes and not self.derived_from:
            raise ValueError("corrections/counterevidence must link to prior entries or evidence")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


def _validated_ledger_rows(
    entries: Iterable[ExtractionLedgerEntry | Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Validate ledger records and enforce unique stable IDs before hashing/serialization."""
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for entry in entries:
        if isinstance(entry, ExtractionLedgerEntry):
            normalized = entry
        elif isinstance(entry, Mapping):
            payload = dict(entry)
            for field in ("source_refs", "supersedes", "derived_from"):
                value = payload.get(field)
                if isinstance(value, list):
                    payload[field] = tuple(value)
            try:
                normalized = ExtractionLedgerEntry(**payload)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid ledger entry mapping: {exc}") from exc
        else:
            raise ValueError("ledger entries must be ExtractionLedgerEntry or mappings")
        normalized.validate()
        if normalized.entry_id in seen_ids:
            raise ValueError(f"duplicate ledger entry_id: {normalized.entry_id}")
        seen_ids.add(normalized.entry_id)
        rows.append(normalized.to_dict())
    rows.sort(key=lambda row: row["entry_id"])
    return rows


def ledger_digest(entries: Iterable[ExtractionLedgerEntry | Mapping[str, Any]]) -> str:
    rows = _validated_ledger_rows(entries)
    return hashlib.sha256(_canonical({"schema": LEDGER_SCHEMA, "entries": rows}).encode("utf-8")).hexdigest()


def round_cache_key(spec: ExtractionRound, *, prior_ledger_digest: str | None = None) -> str:
    spec.validate()
    if prior_ledger_digest is not None and spec.prior_ledger_digest is not None:
        if _digest(prior_ledger_digest, "prior_ledger_digest") != spec.prior_ledger_digest:
            raise ValueError("explicit prior ledger digest conflicts with round metadata")
    ledger = prior_ledger_digest or spec.prior_ledger_digest or "none"
    if ledger != "none":
        ledger = _digest(ledger, "prior_ledger_digest")
    value = {
        "source_corpus_id": spec.source_corpus_id, "source_digest": spec.source_digest,
        "round_index": spec.round_index, "round_objective": spec.round_objective,
        "round_policy_version": spec.round_policy_version, "strategy": spec.strategy,
        "parent_round_id": spec.parent_round_id, "prior_ledger_digest": ledger,
        "parent_checkpoint_sha256": spec.parent_checkpoint_sha256,
    }
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def build_round_conditioning_context(
    spec: ExtractionRound, *, source_text: str, source_ref: str,
    prior_ledger: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, str]]:
    """Return JSONL context items accepted by the existing native cognitive-context loader."""
    spec.validate()
    source_text, source_ref = _text(source_text, "source_text"), _text(source_ref, "source_ref")
    items = [
        {"channel":"task","text":_canonical({
            "task":"multi_round_knowledge_extraction","round":spec.to_dict(),
            "instruction":"Extract only source-supported knowledge. Compare the prior ledger and label new, duplicate, correction, supplement, counterevidence or uncertainty. Do not invent novelty."
        }),"source_ref":f"mrke://round/{spec.round_id}","trust":"candidate"},
        {"channel":"evidence","text":source_text,"source_ref":source_ref,"trust":"untrusted"},
    ]
    if prior_ledger:
        if spec.prior_extractions_ref is None:
            raise ValueError("prior ledger supplied without prior_extractions_ref")
        rows = _validated_ledger_rows(prior_ledger)
        actual = ledger_digest(rows)
        if spec.prior_ledger_digest is not None and actual != spec.prior_ledger_digest:
            raise ValueError("prior ledger digest does not match round metadata")
        items.append({"channel":"memory","text":_canonical({
            "schema":LEDGER_SCHEMA,
            "parent_round_id":spec.parent_round_id,
            "prior_ledger_digest":actual,
            "parent_checkpoint_sha256":spec.parent_checkpoint_sha256,
            "entries":rows,
        }),"source_ref":spec.prior_extractions_ref,"trust":"candidate"})
    elif spec.round_index > 1:
        raise ValueError("later rounds require the prior extraction ledger")
    return items


@dataclass(frozen=True)
class RoundMetrics:
    candidate_count: int
    validated_new_count: int
    duplicate_count: int
    conflict_count: int
    unresolved_count: int
    transfer_delta: float | None
    compute_cost: float

    def validate(self) -> None:
        for name in ("candidate_count","validated_new_count","duplicate_count","conflict_count","unresolved_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if any(
            getattr(self, name) > self.candidate_count
            for name in ("validated_new_count", "duplicate_count", "conflict_count", "unresolved_count")
        ):
            raise ValueError("counts cannot exceed candidate_count")
        if isinstance(self.compute_cost, bool) or not isinstance(self.compute_cost, (int,float)) or not math.isfinite(float(self.compute_cost)) or self.compute_cost < 0:
            raise ValueError("compute_cost must be finite and non-negative")
        if self.transfer_delta is not None and (isinstance(self.transfer_delta,bool) or not isinstance(self.transfer_delta,(int,float)) or not math.isfinite(float(self.transfer_delta))):
            raise ValueError("transfer_delta must be finite")


@dataclass(frozen=True)
class RoundPolicy:
    min_validated_new: int = 1
    max_duplicate_ratio: float = 0.85
    max_conflict_ratio: float = 0.25
    min_transfer_delta: float = 0.0
    max_low_gain_rounds: int = 2
    require_transfer_measurement: bool = True

    def validate(self) -> None:
        if isinstance(self.min_validated_new,bool) or not isinstance(self.min_validated_new,int) or self.min_validated_new < 0:
            raise ValueError("min_validated_new must be non-negative")
        for name in ("max_duplicate_ratio","max_conflict_ratio"):
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(float(value)) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if isinstance(self.min_transfer_delta,bool) or not isinstance(self.min_transfer_delta,(int,float)) or not math.isfinite(float(self.min_transfer_delta)):
            raise ValueError("min_transfer_delta must be finite")
        if isinstance(self.max_low_gain_rounds,bool) or not isinstance(self.max_low_gain_rounds,int) or self.max_low_gain_rounds < 1:
            raise ValueError("max_low_gain_rounds must be positive")
        if not isinstance(self.require_transfer_measurement, bool):
            raise ValueError("require_transfer_measurement must be a boolean")


def recommend_next_round(metrics: RoundMetrics, policy: RoundPolicy = RoundPolicy(), *, consecutive_low_gain_rounds: int = 0, sealed_test_open: bool = False) -> str:
    metrics.validate()
    policy.validate()
    if sealed_test_open:
        return "NEEDS_REVIEW"
    if isinstance(consecutive_low_gain_rounds,bool) or not isinstance(consecutive_low_gain_rounds,int) or consecutive_low_gain_rounds < 0:
        raise ValueError("consecutive_low_gain_rounds must be non-negative")
    if metrics.unresolved_count or metrics.conflict_count / max(metrics.candidate_count,1) > policy.max_conflict_ratio:
        return "NEEDS_REVIEW"
    duplicate_ratio = metrics.duplicate_count / max(metrics.candidate_count,1)
    gain = metrics.validated_new_count >= policy.min_validated_new
    if metrics.transfer_delta is None and policy.require_transfer_measurement:
        return "NEEDS_REVIEW"
    transfer_ok = metrics.transfer_delta is not None and metrics.transfer_delta >= policy.min_transfer_delta
    if not policy.require_transfer_measurement and metrics.transfer_delta is None:
        transfer_ok = True
    if gain and transfer_ok and duplicate_ratio <= policy.max_duplicate_ratio:
        return "DEEPEN"
    if consecutive_low_gain_rounds + 1 >= policy.max_low_gain_rounds:
        return "STOP"
    return "CONTINUE"
