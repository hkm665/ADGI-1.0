"""Conservative routing of atomic knowledge into ADGI learning/storage channels.

This module does not perform semantic atomization, source authentication, retrieval,
or model training. It validates explicit metadata and produces auditable decisions.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Optional


class KnowledgeKind(str, Enum):
    PRINCIPLE = "principle"
    PROCEDURAL_SKILL = "procedural_skill"
    SEMANTIC_FOUNDATION = "semantic_foundation"
    VERSIONED_FACT = "versioned_fact"
    DYNAMIC_STATE = "dynamic_state"
    TASK_CONTEXT = "task_context"


class KnowledgeDestination(str, Enum):
    PARAMETER_CANDIDATE = "parameter_candidate"
    VERSIONED_STORE = "versioned_store"
    DYNAMIC_STORE = "dynamic_store"
    WORKING_MEMORY = "working_memory"
    QUARANTINE = "quarantine"


@dataclass(frozen=True)
class KnowledgeAtom:
    atom_id: str
    content: str
    knowledge_kind: str
    source_ref: str
    confidence: float
    verification_status: str
    domain: str
    generalizability: float = 0.0
    update_frequency: str = "medium"
    privacy_class: str = "public"
    human_reviewed: bool = False
    internal_training_approved: bool = False
    version: Optional[str] = None
    valid_from: Optional[str] = None
    valid_until: Optional[str] = None
    spatial_scope: Optional[str] = None
    subject_scope: Optional[str] = None
    split_family_id: Optional[str] = None
    license_status: str = "unknown"
    license_ref: Optional[str] = None

    def validate(self) -> None:
        for name in ("atom_id", "content", "knowledge_kind", "source_ref",
                     "verification_status", "domain"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)) or not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be finite and in [0, 1]")
        if isinstance(self.generalizability, bool) or not isinstance(self.generalizability, (int, float)) or not math.isfinite(self.generalizability) or not 0.0 <= self.generalizability <= 1.0:
            raise ValueError("generalizability must be finite and in [0, 1]")
        if self.knowledge_kind not in {item.value for item in KnowledgeKind}:
            raise ValueError("unsupported knowledge_kind")
        if self.verification_status not in {
            "unverified", "candidate", "corroborated", "verified", "contradicted"
        }:
            raise ValueError("unsupported verification_status")
        if self.update_frequency not in {"low", "medium", "high"}:
            raise ValueError("update_frequency must be low, medium, or high")
        if self.privacy_class not in {"public", "internal", "restricted", "secret"}:
            raise ValueError("unsupported privacy_class")
        if self.license_status not in {"unknown", "public_domain", "cc0", "cc_by", "permissive", "proprietary_authorized"}:
            raise ValueError("unsupported license_status")
        if not isinstance(self.human_reviewed, bool) or not isinstance(self.internal_training_approved, bool):
            raise ValueError("review and internal-training approval flags must be booleans")
        for name in ("version", "valid_from", "valid_until", "spatial_scope",
                     "subject_scope", "split_family_id", "license_ref"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be null or a non-empty string")


@dataclass(frozen=True)
class RoutingDecision:
    atom_id: str
    destination: str
    policy_version: str
    eligible_for_parameter_learning: bool
    reasons: tuple[str, ...]


POLICY_VERSION = "selective-knowledge-routing-v1"
PARAMETER_CONFIDENCE_MIN = 0.95
PARAMETER_GENERALIZABILITY_MIN = 0.80


def route_knowledge_atom(atom: KnowledgeAtom) -> RoutingDecision:
    """Apply a deterministic, fail-closed routing policy to one atomic record."""
    atom.validate()
    reasons: list[str] = []

    if atom.verification_status == "contradicted":
        destination = KnowledgeDestination.QUARANTINE
        reasons.append("claim_is_contradicted")
    elif atom.privacy_class in {"restricted", "secret"}:
        destination = KnowledgeDestination.QUARANTINE
        reasons.append("privacy_class_requires_separate_approved_policy")
    elif atom.knowledge_kind == KnowledgeKind.TASK_CONTEXT.value:
        destination = KnowledgeDestination.WORKING_MEMORY
        reasons.append("task_or_session_scoped_information")
    elif (
        atom.knowledge_kind == KnowledgeKind.DYNAMIC_STATE.value
        or atom.update_frequency == "high"
    ):
        destination = KnowledgeDestination.DYNAMIC_STORE
        reasons.append("time_or_environment_sensitive_information")
    elif (
        atom.knowledge_kind == KnowledgeKind.VERSIONED_FACT.value
        or atom.version is not None
        or atom.valid_from is not None
        or atom.valid_until is not None
        or atom.spatial_scope is not None
        or atom.subject_scope is not None
    ):
        destination = KnowledgeDestination.VERSIONED_STORE
        reasons.append("version_or_scope_bounded_information")
    elif atom.knowledge_kind in {
        KnowledgeKind.PRINCIPLE.value, KnowledgeKind.PROCEDURAL_SKILL.value,
        KnowledgeKind.SEMANTIC_FOUNDATION.value
    }:
        gates = {
            "source_provenance_present": bool(atom.source_ref.strip()),
            "independently_verified": atom.verification_status == "verified",
            "confidence_at_least_threshold": atom.confidence >= PARAMETER_CONFIDENCE_MIN,
            "generalizable": atom.generalizability >= PARAMETER_GENERALIZABILITY_MIN,
            "human_reviewed": atom.human_reviewed,
            "low_update_frequency": atom.update_frequency == "low",
            "no_validity_expiry": atom.valid_until is None,
            "no_spatial_or_subject_scope": atom.spatial_scope is None and atom.subject_scope is None,
        }
        failed = [name for name, passed in gates.items() if not passed]
        privacy_approved = atom.privacy_class == "public" or (
            atom.privacy_class == "internal" and atom.internal_training_approved
        )
        if not failed and privacy_approved:
            destination = KnowledgeDestination.PARAMETER_CANDIDATE
            reasons.append("all_parameter_learning_gates_passed")
        else:
            destination = KnowledgeDestination.QUARANTINE
            reasons.extend(f"parameter_gate_failed:{name}" for name in failed)
            if atom.privacy_class == "internal" and not atom.internal_training_approved:
                reasons.append("internal_data_requires_explicit_training_policy")
    else:
        destination = KnowledgeDestination.QUARANTINE
        reasons.append("no_safe_destination_rule")

    return RoutingDecision(
        atom_id=atom.atom_id,
        destination=destination.value,
        policy_version=POLICY_VERSION,
        eligible_for_parameter_learning=destination == KnowledgeDestination.PARAMETER_CANDIDATE,
        reasons=tuple(reasons),
    )


def build_parameter_candidate_manifest(atoms: Iterable[KnowledgeAtom]) -> dict:
    """Create a deterministic, content-addressed manifest of eligible atoms only.

    The manifest is a dataset preparation artifact, not authorization to train.
    """
    seen: set[str] = set()
    eligible: list[dict] = []
    quarantined_or_routed: list[dict] = []
    for atom in atoms:
        atom.validate()
        if atom.atom_id in seen:
            raise ValueError(f"duplicate atom_id: {atom.atom_id}")
        seen.add(atom.atom_id)
        decision = route_knowledge_atom(atom)
        if decision.eligible_for_parameter_learning:
            eligible.append({
                "atom_id": atom.atom_id,
                "content": atom.content,
                "source_ref": atom.source_ref,
                "domain": atom.domain,
                "split_family_id": atom.split_family_id or atom.atom_id,
                "content_sha256": hashlib.sha256(atom.content.encode("utf-8")).hexdigest(),
                "license_status": atom.license_status,
                "license_ref": atom.license_ref,
            })
        else:
            quarantined_or_routed.append({
                "atom_id": atom.atom_id,
                "destination": decision.destination,
                "reasons": list(decision.reasons),
            })
    eligible.sort(key=lambda item: item["atom_id"])
    quarantined_or_routed.sort(key=lambda item: item["atom_id"])
    canonical = json.dumps(eligible, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {
        "schema": "adgi-parameter-candidate-manifest-v1",
        "policy_version": POLICY_VERSION,
        "eligible_count": len(eligible),
        "eligible_atoms": eligible,
        "other_routes": quarantined_or_routed,
        "manifest_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "training_authorized": False,
        "note": "Curated candidates only; source/license, privacy, deduplication, split, and holdout gates remain mandatory.",
    }
