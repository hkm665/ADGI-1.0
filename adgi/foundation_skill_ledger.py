"""Versioned, fail-closed ledger for bounded non-parametric FoundationSkills.

This is a skill-artifact lifecycle, not neural-network training. Skills are
declarative and may only reference registered operators; no arbitrary code is
loaded or executed from an artifact.
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "foundation-skill-ledger.v1"
LIFECYCLE = {"synthesized", "eligible", "promoted", "deprecated", "revoked"}
ALLOWED_OPERATORS = {
    "identity", "require_fields", "enum_check", "range_check",
    "json_type_check", "reject_unknown_fields",
}
ALLOWED_ORACLE_KINDS = {"python3_exec", "python_compile", "sqlite3_exec", "sqlite3_readonly",
                        "json_schema", "json_parse", "shell_exec", "human_expert"}


class SkillLedgerError(ValueError):
    """Raised when a skill artifact or lifecycle transition is unsafe."""


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _artifact_digest(artifact: dict[str, Any]) -> str:
    immutable = {key: artifact.get(key) for key in
                 ("version", "parent_version", "skill", "created_at", "state", "evidence")}
    return _digest(immutable)


def _refresh_artifact_hash(artifact: dict[str, Any]) -> None:
    artifact["artifact_sha256"] = _artifact_digest(artifact)


def ledger_digest(ledger: dict[str, Any]) -> str:
    """Canonical digest for an external custodian to anchor outside this ledger."""
    _validate_ledger(ledger)
    return _digest(ledger)


def create_ledger_anchor(ledger: dict[str, Any], *, anchor_id: str,
                         custodian_id: str, key: str | bytes) -> dict[str, Any]:
    """Create an HMAC anchor; keep the key and anchor outside the repository."""
    _require_text(anchor_id, "anchor_id")
    _require_text(custodian_id, "custodian_id")
    secret = key.encode("utf-8") if isinstance(key, str) else key
    if not isinstance(secret, bytes) or len(secret) < 32:
        raise SkillLedgerError("anchor key must contain at least 32 bytes")
    payload = {"schema_version": "foundation-skill-ledger-anchor.v1",
               "anchor_id": anchor_id, "custodian_id": custodian_id,
               "ledger_revision": ledger["ledger_revision"],
               "ledger_sha256": ledger_digest(ledger),
               "algorithm": "HMAC-SHA256"}
    payload["signature"] = hmac.new(secret, _canonical(payload).encode("utf-8"),
                                   hashlib.sha256).hexdigest()
    return payload


def verify_ledger_anchor(ledger: dict[str, Any], anchor: dict[str, Any],
                         *, key: str | bytes) -> bool:
    if not isinstance(anchor, dict):
        raise SkillLedgerError("external ledger anchor must be an object")
    required = ("anchor_id", "custodian_id", "ledger_revision", "ledger_sha256",
                "algorithm", "signature")
    for field in required:
        if field not in anchor:
            raise SkillLedgerError(f"external ledger anchor missing {field}")
    if anchor.get("schema_version") != "foundation-skill-ledger-anchor.v1" or anchor.get("algorithm") != "HMAC-SHA256":
        raise SkillLedgerError("unsupported external ledger anchor")
    secret = key.encode("utf-8") if isinstance(key, str) else key
    if not isinstance(secret, bytes) or len(secret) < 32:
        raise SkillLedgerError("anchor key must contain at least 32 bytes")
    payload = {field: anchor[field] for field in
               ("schema_version", "anchor_id", "custodian_id", "ledger_revision",
                "ledger_sha256", "algorithm")}
    expected = hmac.new(secret, _canonical(payload).encode("utf-8"),
                        hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, str(anchor["signature"])):
        raise SkillLedgerError("external ledger anchor signature mismatch")
    if anchor["ledger_revision"] != ledger["ledger_revision"] or anchor["ledger_sha256"] != ledger_digest(ledger):
        raise SkillLedgerError("external ledger anchor does not match ledger contents")
    return True


def _event_digest(event: dict[str, Any]) -> str:
    payload = {key: value for key, value in event.items() if key != "event_sha256"}
    return _digest(payload)


def _evidence_digest(evidence: dict[str, Any]) -> str:
    return _digest(evidence)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _require_sha256(value: Any, field: str) -> str:
    if (not isinstance(value, str) or len(value) != 64
            or any(ch not in "0123456789abcdef" for ch in value.lower())):
        raise SkillLedgerError(f"{field} must be a SHA-256 hex digest")
    return value


def _require_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SkillLedgerError(f"{field} must be a non-empty string")
    return value.strip()


def validate_skill(skill: dict[str, Any]) -> dict[str, Any]:
    """Validate a declarative skill contract without executing its content."""
    if not isinstance(skill, dict):
        raise SkillLedgerError("skill must be an object")
    required = ("skill_id", "task_family", "description", "input_schema",
                "output_schema", "operators", "preconditions", "failure_boundaries",
                "provenance")
    for field in required:
        if field not in skill:
            raise SkillLedgerError(f"missing skill field: {field}")
    for field in ("skill_id", "task_family", "description"):
        _require_text(skill[field], field)
    for field in ("input_schema", "output_schema"):
        if not isinstance(skill[field], dict) or not skill[field]:
            raise SkillLedgerError(f"{field} must be a non-empty object")
    provenance = skill["provenance"]
    if not isinstance(provenance, dict):
        raise SkillLedgerError("provenance must be an object")
    for field in ("dataset_id", "dataset_version", "code_version",
                  "dependency_version", "validator_version", "generator_id"):
        _require_text(provenance.get(field), f"provenance.{field}")
    if provenance.get("source_partition") != "synthesis_input":
        raise SkillLedgerError("FoundationSkill rule synthesis may consume SYNTHESIS_INPUT examples only")
    record_ids = provenance.get("source_example_ids")
    record_hashes = provenance.get("source_example_hashes")
    if not isinstance(record_ids, list) or not record_ids or any(not isinstance(x, str) or not x.strip() for x in record_ids):
        raise SkillLedgerError("provenance.source_example_ids must be a non-empty string array")
    if len(record_ids) != len(set(record_ids)):
        raise SkillLedgerError("provenance.source_example_ids must be unique")
    if not isinstance(record_hashes, list) or len(record_hashes) != len(record_ids):
        raise SkillLedgerError("source_example_hashes must align one-to-one with source_example_ids")
    if any(not isinstance(x, str) or len(x) != 64 or any(ch not in "0123456789abcdef" for ch in x.lower()) for x in record_hashes):
        raise SkillLedgerError("source_example_hashes must contain SHA-256 hex digests")
    if len(record_hashes) != len(set(record_hashes)):
        raise SkillLedgerError("duplicate source example hashes are not allowed")
    for field in ("operators", "preconditions", "failure_boundaries"):
        if not isinstance(skill[field], list) or not skill[field]:
            raise SkillLedgerError(f"{field} must be a non-empty list")
    for field in ("preconditions", "failure_boundaries"):
        if any(not isinstance(item, str) or not item.strip() for item in skill[field]):
            raise SkillLedgerError(f"{field} must contain only non-empty strings")
    for index, operator in enumerate(skill["operators"]):
        if not isinstance(operator, dict):
            raise SkillLedgerError(f"operators[{index}] must be an object")
        name = _require_text(operator.get("name"), f"operators[{index}].name")
        if name not in ALLOWED_OPERATORS:
            raise SkillLedgerError(f"unregistered operator: {name}")
        config = operator.get("config", {})
        if not isinstance(config, dict):
            raise SkillLedgerError(f"operators[{index}].config must be an object")
        if name == "require_fields":
            fields = config.get("fields")
            if not isinstance(fields, list) or not fields or any(not isinstance(x, str) or not x for x in fields):
                raise SkillLedgerError("require_fields requires a non-empty string fields array")
        elif name == "enum_check":
            if not isinstance(config.get("field"), str) or not config["field"] or not isinstance(config.get("values"), list) or not config["values"]:
                raise SkillLedgerError("enum_check requires field and non-empty values")
        elif name == "range_check":
            if not isinstance(config.get("field"), str) or not config["field"]:
                raise SkillLedgerError("range_check requires a non-empty field")
            bounds = [config[key] for key in ("minimum", "maximum") if key in config]
            if not bounds or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in bounds):
                raise SkillLedgerError("range_check requires finite numeric bounds")
            if any(not math.isfinite(float(x)) for x in bounds):
                raise SkillLedgerError("range_check bounds must be finite")
            if "minimum" in config and "maximum" in config and config["minimum"] > config["maximum"]:
                raise SkillLedgerError("range_check minimum exceeds maximum")
        elif name == "json_type_check":
            if not isinstance(config.get("field"), str) or not config["field"] or config.get("type") not in {"object", "array", "string", "boolean", "integer", "number", "null"}:
                raise SkillLedgerError("json_type_check requires a supported field and type")
        elif name == "reject_unknown_fields":
            fields = config.get("allowed_fields")
            if not isinstance(fields, list) or any(not isinstance(x, str) or not x for x in fields):
                raise SkillLedgerError("reject_unknown_fields requires allowed_fields string array")
    return {"valid": True, "skill_id": skill["skill_id"],
            "operator_count": len(skill["operators"]),
            "operator_names": [item["name"] for item in skill["operators"]]}


def _empty_ledger() -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "ledger_revision": 0,
            "active": {}, "skills": {}, "events": []}


def _validate_validation_evidence(evidence: dict[str, Any], skill_id: str, version: str) -> None:
    for field in ("validation_run_id", "validation_split", "oracle_id", "oracle_kind",
                  "generator_id", "reviewer_id", "reviewer_domain", "review_evidence_ref",
                  "evidence_ref", "negative_case_evidence_ref"):
        _require_text(evidence.get(field), f"{skill_id}@{version}.{field}")
    _require_sha256(evidence.get("validation_report_sha256"),
                    f"{skill_id}@{version}.validation_report_sha256")
    _require_sha256(evidence.get("validation_dataset_sha256"),
                    f"{skill_id}@{version}.validation_dataset_sha256")
    if evidence.get("validation_split") != "validation":
        raise SkillLedgerError(f"validation split mismatch: {skill_id}@{version}")
    count, passed = evidence.get("validation_record_count"), evidence.get("validation_pass_count")
    if (isinstance(count, bool) or not isinstance(count, int) or count < 1
            or isinstance(passed, bool) or not isinstance(passed, int) or passed != count):
        raise SkillLedgerError(f"validation pass counts invalid: {skill_id}@{version}")
    if evidence.get("license_status") not in {"approved_reuse", "not_applicable"}:
        raise SkillLedgerError(f"license gate missing: {skill_id}@{version}")
    if evidence.get("content_review_status") != "expert_approved":
        raise SkillLedgerError(f"expert review gate missing: {skill_id}@{version}")
    if evidence.get("verification_status") != "passed" or evidence.get("negative_case_passed") is not True:
        raise SkillLedgerError(f"machine/negative-case gate missing: {skill_id}@{version}")
    if evidence.get("oracle_kind") not in ALLOWED_ORACLE_KINDS:
        raise SkillLedgerError(f"oracle kind invalid: {skill_id}@{version}")
    identities = (evidence.get("generator_id"), evidence.get("oracle_id"), evidence.get("reviewer_id"))
    if len(set(identities)) != 3:
        raise SkillLedgerError(f"generator/oracle/reviewer identities are not distinct: {skill_id}@{version}")


def _validate_ledger(ledger: Any) -> dict[str, Any]:
    if not isinstance(ledger, dict) or ledger.get("schema_version") != SCHEMA_VERSION:
        raise SkillLedgerError("unsupported or missing ledger schema_version")
    if not isinstance(ledger.get("skills"), dict) or not isinstance(ledger.get("active"), dict):
        raise SkillLedgerError("ledger skills and active must be objects")
    if not isinstance(ledger.get("events"), list) or not isinstance(ledger.get("ledger_revision"), int):
        raise SkillLedgerError("ledger events/revision malformed")
    if ledger["ledger_revision"] < 0 or ledger["ledger_revision"] != len(ledger["events"]):
        raise SkillLedgerError("ledger_revision must equal the number of audit events")
    for expected_revision, event in enumerate(ledger["events"], start=1):
        if not isinstance(event, dict) or event.get("revision") != expected_revision:
            raise SkillLedgerError("audit event revisions must be contiguous and ordered")
        for field in ("at", "action", "skill_id", "version"):
            _require_text(event.get(field), f"events[{expected_revision}].{field}")
        if not isinstance(event.get("evidence", {}), dict):
            raise SkillLedgerError(f"events[{expected_revision}].evidence must be an object")
        expected_previous = ledger["events"][expected_revision - 2]["event_sha256"] if expected_revision > 1 else "GENESIS"
        if event.get("previous_event_sha256") != expected_previous:
            raise SkillLedgerError(f"events[{expected_revision}] previous hash mismatch")
        if event.get("event_sha256") != _event_digest(event):
            raise SkillLedgerError(f"events[{expected_revision}] hash mismatch")
    events_by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for event in ledger["events"]:
        events_by_key.setdefault((event["skill_id"], event["version"], event["action"]), []).append(event)
    promoted = {}
    for skill_id, versions in ledger["skills"].items():
        if not isinstance(versions, dict):
            raise SkillLedgerError(f"invalid version map for {skill_id}")
        parsed_versions = []
        for version, artifact in versions.items():
            if not isinstance(artifact, dict) or artifact.get("version") != version:
                raise SkillLedgerError(f"invalid artifact {skill_id}@{version}")
            body = artifact.get("skill")
            validate_skill(body)
            if body.get("skill_id") != skill_id:
                raise SkillLedgerError(f"skill_id/key mismatch: {skill_id}@{version}")
            if artifact.get("artifact_sha256") != _artifact_digest(artifact):
                raise SkillLedgerError(f"artifact hash mismatch: {skill_id}@{version}")
            if artifact.get("state") not in LIFECYCLE:
                raise SkillLedgerError(f"invalid lifecycle state: {skill_id}@{version}")
            evidence = artifact.get("evidence")
            if not isinstance(evidence, dict) or artifact.get("evidence_sha256") != _evidence_digest(evidence):
                raise SkillLedgerError(f"evidence hash mismatch: {skill_id}@{version}")
            if not version.startswith("v") or not version[1:].isdigit():
                raise SkillLedgerError(f"invalid version label: {skill_id}@{version}")
            parsed_versions.append(int(version[1:]))
            parent = artifact.get("parent_version")
            if parent is not None and (parent not in versions or parent == version):
                raise SkillLedgerError(f"invalid parent version: {skill_id}@{version}")
            state = artifact["state"]
            candidate_events = events_by_key.get((skill_id, version, "candidate_added"), [])
            if len(candidate_events) != 1:
                raise SkillLedgerError(f"candidate event missing or duplicated: {skill_id}@{version}")
            validation_events = events_by_key.get((skill_id, version, "validation_passed_eligible"), [])
            if state in {"eligible", "promoted", "deprecated", "revoked"}:
                if len(validation_events) != 1:
                    raise SkillLedgerError(f"validation event missing or duplicated: {skill_id}@{version}")
                base_evidence = dict(evidence)
                promotion_evidence = base_evidence.pop("promotion", None)
                _validate_validation_evidence(base_evidence, skill_id, version)
                if validation_events[0].get("evidence") != base_evidence:
                    raise SkillLedgerError(f"artifact/event validation evidence mismatch: {skill_id}@{version}")
            elif validation_events:
                raise SkillLedgerError(f"synthesized skill has a validation event: {skill_id}@{version}")
            if state == "promoted":
                if skill_id in promoted:
                    raise SkillLedgerError(f"multiple promoted versions for skill: {skill_id}")
                if not isinstance(promotion_evidence, dict):
                    raise SkillLedgerError(f"promoted skill lacks promotion evidence: {skill_id}@{version}")
                action = promotion_evidence.get("action")
                if action not in {"promoted", "rollback"}:
                    raise SkillLedgerError(f"invalid promotion action: {skill_id}@{version}")
                promotion_events = events_by_key.get((skill_id, version, action), [])
                if not promotion_events:
                    raise SkillLedgerError(f"promotion event missing: {skill_id}@{version}")
                latest = promotion_events[-1]
                expected_promotion = {"action": action,
                                      "approver": latest["evidence"].get("approver"),
                                      "approval_ref": latest["evidence"].get("approval_ref"),
                                      "at": latest["at"]}
                if promotion_evidence != expected_promotion:
                    raise SkillLedgerError(f"promotion evidence/event mismatch: {skill_id}@{version}")
                if skill_id in promoted:
                    raise SkillLedgerError(f"multiple promoted versions for skill: {skill_id}")
                promoted[skill_id] = version
            elif state == "revoked":
                if not events_by_key.get((skill_id, version, "revoked")):
                    raise SkillLedgerError(f"revocation event missing: {skill_id}@{version}")
            elif state == "deprecated":
                if not (events_by_key.get((skill_id, version, "promoted")) or
                        events_by_key.get((skill_id, version, "rollback"))):
                    raise SkillLedgerError(f"deprecated skill was never promoted: {skill_id}@{version}")
        if len(parsed_versions) != len(set(parsed_versions)):
            raise SkillLedgerError(f"duplicate numeric versions for skill: {skill_id}")
    if set(ledger["active"]) != set(promoted):
        raise SkillLedgerError("active pointers and promoted skill versions must match exactly")
    for skill_id, version in ledger["active"].items():
        if promoted.get(skill_id) != version:
            raise SkillLedgerError(f"active pointer mismatch: {skill_id}@{version}")
    return ledger


def load_ledger(path: str | Path, *, anchor: dict[str, Any] | None = None,
                anchor_key: str | bytes | None = None,
                require_anchor: bool = False) -> dict[str, Any]:
    target = Path(path)
    if not target.exists():
        ledger = _empty_ledger()
    else:
        try:
            ledger = _validate_ledger(json.loads(target.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as exc:
            raise SkillLedgerError(f"cannot load ledger: {exc}") from exc
    if require_anchor and anchor is None:
        raise SkillLedgerError("external custodian anchor is required")
    if anchor is not None:
        if anchor_key is None:
            raise SkillLedgerError("anchor_key is required to verify external ledger anchor")
        verify_ledger_anchor(ledger, anchor, key=anchor_key)
    return ledger


def save_ledger(path: str | Path, ledger: dict[str, Any]) -> None:
    """Atomically persist a validated ledger; never write partial JSON."""
    _validate_ledger(ledger)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp",
                                     dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(ledger, ensure_ascii=False, sort_keys=True,
                                    indent=2, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _event(ledger: dict[str, Any], action: str, skill_id: str,
           version: str, evidence: dict[str, Any] | None = None,
           *, at: str | None = None) -> None:
    previous_hash = ledger["events"][-1]["event_sha256"] if ledger["events"] else "GENESIS"
    event = {"revision": ledger["ledger_revision"] + 1,
             "at": at or _now(), "action": action, "skill_id": skill_id,
             "version": version, "evidence": copy.deepcopy(evidence) if evidence else {},
             "previous_event_sha256": previous_hash}
    event["event_sha256"] = _event_digest(event)
    ledger["ledger_revision"] += 1
    ledger["events"].append(event)


def add_candidate(ledger: dict[str, Any], skill: dict[str, Any], *,
                 parent_version: str | None = None) -> dict[str, Any]:
    _validate_ledger(ledger)
    validate_skill(skill)
    skill_id = skill["skill_id"]
    versions = ledger["skills"].get(skill_id, {})
    if any(_digest(item.get("skill")) == _digest(skill) for item in versions.values()):
        raise SkillLedgerError("identical skill artifact already exists")
    if parent_version is not None and parent_version not in versions:
        raise SkillLedgerError("parent_version does not exist")
    version_numbers = [int(name[1:]) for name in versions
                       if isinstance(name, str) and name.startswith("v") and name[1:].isdigit()]
    version = f"v{max(version_numbers, default=0) + 1}"
    artifact = {"version": version, "parent_version": parent_version,
                "skill": skill, "state": "synthesized", "created_at": _now(),
                "artifact_sha256": None,
                "evidence": {"content_review_status": "pending",
                             "verification_status": "not_run",
                             "license_status": "unknown"},
                "evidence_sha256": None}
    _refresh_artifact_hash(artifact)
    artifact["evidence_sha256"] = _evidence_digest(artifact["evidence"])
    ledger["skills"].setdefault(skill_id, {})[version] = artifact
    _event(ledger, "candidate_added", skill_id, version)
    return artifact


def record_validation(ledger: dict[str, Any], skill_id: str, version: str, *,
                      license_status: str, content_review_status: str,
                      verification_status: str, oracle_id: str | None,
                      evidence_ref: str | None, oracle_kind: str,
                      generator_id: str, negative_case_passed: bool,
                      negative_case_evidence_ref: str, reviewer_id: str,
                      reviewer_domain: str, review_evidence_ref: str,
                      validation_run_id: str, validation_report_sha256: str,
                      validation_dataset_sha256: str, validation_split: str,
                      validation_record_count: int, validation_pass_count: int) -> dict[str, Any]:
    _validate_ledger(ledger)
    artifact = ledger["skills"].get(skill_id, {}).get(version)
    if not artifact:
        raise SkillLedgerError("skill version not found")
    if artifact["state"] != "synthesized":
        raise SkillLedgerError("validation is not allowed in current state")
    if license_status not in {"approved_reuse", "not_applicable"}:
        raise SkillLedgerError("license gate not passed")
    if content_review_status not in {"expert_approved"}:
        raise SkillLedgerError("expert content review gate not passed")
    if verification_status != "passed":
        raise SkillLedgerError("independent verification gate not passed")
    _require_text(oracle_id, "oracle_id")
    _require_text(evidence_ref, "evidence_ref")
    _require_text(generator_id, "generator_id")
    _require_text(reviewer_id, "reviewer_id")
    _require_text(reviewer_domain, "reviewer_domain")
    _require_text(review_evidence_ref, "review_evidence_ref")
    _require_text(validation_run_id, "validation_run_id")
    _require_sha256(validation_report_sha256, "validation_report_sha256")
    _require_sha256(validation_dataset_sha256, "validation_dataset_sha256")
    if validation_split != "validation":
        raise SkillLedgerError("skill validation evidence must identify the VALIDATION split")
    if (isinstance(validation_record_count, bool) or not isinstance(validation_record_count, int)
            or validation_record_count < 1):
        raise SkillLedgerError("validation_record_count must be a positive integer")
    if (isinstance(validation_pass_count, bool) or not isinstance(validation_pass_count, int)
            or validation_pass_count != validation_record_count):
        raise SkillLedgerError("verification passed requires every validation record to pass")
    declared_generator = artifact["skill"]["provenance"]["generator_id"]
    if generator_id != declared_generator:
        raise SkillLedgerError("generator_id must match immutable skill provenance")
    if oracle_kind not in ALLOWED_ORACLE_KINDS:
        raise SkillLedgerError("oracle_kind is not an approved independent oracle type")
    if generator_id == oracle_id or generator_id == reviewer_id or oracle_id == reviewer_id:
        raise SkillLedgerError("generator, oracle, and reviewer identities must be distinct")
    if negative_case_passed is not True:
        raise SkillLedgerError("a negative-case oracle test must pass before eligibility")
    _require_text(negative_case_evidence_ref, "negative_case_evidence_ref")
    evidence = {"license_status": license_status,
                "content_review_status": content_review_status,
                "verification_status": verification_status,
                "oracle_id": oracle_id, "oracle_kind": oracle_kind,
                "generator_id": generator_id, "evidence_ref": evidence_ref,
                "reviewer_id": reviewer_id, "reviewer_domain": reviewer_domain,
                "review_evidence_ref": review_evidence_ref,
                "negative_case_passed": True,
                "negative_case_evidence_ref": negative_case_evidence_ref,
                "validation_run_id": validation_run_id,
                "validation_report_sha256": validation_report_sha256,
                "validation_dataset_sha256": validation_dataset_sha256,
                "validation_split": validation_split,
                "validation_record_count": validation_record_count,
                "validation_pass_count": validation_pass_count,
                "validated_at": _now()}
    artifact["evidence"] = copy.deepcopy(evidence)
    artifact["evidence_sha256"] = _evidence_digest(artifact["evidence"])
    artifact["state"] = "eligible"
    _refresh_artifact_hash(artifact)
    _event(ledger, "validation_passed_eligible", skill_id, version, evidence)
    return artifact


def promote_skill(ledger: dict[str, Any], skill_id: str, version: str, *,
                  approver: str, approval_ref: str) -> dict[str, Any]:
    _validate_ledger(ledger)
    artifact = ledger["skills"].get(skill_id, {}).get(version)
    if not artifact or artifact["state"] != "eligible":
        raise SkillLedgerError("only an eligible version may be promoted")
    _require_text(approver, "approver")
    _require_text(approval_ref, "approval_ref")
    previous = ledger["active"].get(skill_id)
    if previous:
        ledger["skills"][skill_id][previous]["state"] = "deprecated"
        _refresh_artifact_hash(ledger["skills"][skill_id][previous])
    artifact["state"] = "promoted"
    promotion_at = _now()
    artifact["evidence"]["promotion"] = {
        "action": "promoted", "approver": approver,
        "approval_ref": approval_ref, "at": promotion_at}
    artifact["evidence_sha256"] = _evidence_digest(artifact["evidence"])
    _refresh_artifact_hash(artifact)
    ledger["active"][skill_id] = version
    _event(ledger, "promoted", skill_id, version,
           {"previous_version": previous, "approver": approver,
            "approval_ref": approval_ref}, at=promotion_at)
    return artifact


def load_active_skill(ledger: dict[str, Any], skill_id: str) -> dict[str, Any]:
    """Return only the currently promoted, hash-verified declarative artifact."""
    _validate_ledger(ledger)
    version = ledger["active"].get(skill_id)
    if version is None:
        raise SkillLedgerError(f"no promoted active skill: {skill_id}")
    artifact = ledger["skills"][skill_id][version]
    return {"skill": artifact["skill"], "version": version,
            "artifact_sha256": artifact["artifact_sha256"],
            "evidence": artifact["evidence"]}


def rollback_skill(ledger: dict[str, Any], skill_id: str, *,
                   target_version: str, approver: str,
                   approval_ref: str) -> dict[str, Any]:
    _validate_ledger(ledger)
    target = ledger["skills"].get(skill_id, {}).get(target_version)
    if not target or target["state"] not in {"deprecated", "promoted"}:
        raise SkillLedgerError("rollback target must be a previously promoted version")
    _require_text(approver, "approver")
    _require_text(approval_ref, "approval_ref")
    current = ledger["active"].get(skill_id)
    if current == target_version:
        raise SkillLedgerError("rollback_to_active_version")
    if current:
        ledger["skills"][skill_id][current]["state"] = "deprecated"
        _refresh_artifact_hash(ledger["skills"][skill_id][current])
    target["state"] = "promoted"
    promotion_at = _now()
    target["evidence"]["promotion"] = {
        "action": "rollback", "approver": approver,
        "approval_ref": approval_ref, "at": promotion_at}
    target["evidence_sha256"] = _evidence_digest(target["evidence"])
    _refresh_artifact_hash(target)
    ledger["active"][skill_id] = target_version
    _event(ledger, "rollback", skill_id, target_version,
           {"previous_version": current, "approver": approver,
            "approval_ref": approval_ref}, at=promotion_at)
    return target


def revoke_skill(ledger: dict[str, Any], skill_id: str, version: str, *,
                 approver: str, reason: str, approval_ref: str) -> dict[str, Any]:
    """Revoke a candidate or deployed skill and remove its active pointer atomically."""
    _validate_ledger(ledger)
    artifact = ledger.get("skills", {}).get(skill_id, {}).get(version)
    if artifact is None:
        raise SkillLedgerError("skill version not found")
    if artifact["state"] == "revoked":
        raise SkillLedgerError("skill version is already revoked")
    _require_text(approver, "approver")
    _require_text(reason, "reason")
    _require_text(approval_ref, "approval_ref")
    if ledger["active"].get(skill_id) == version:
        del ledger["active"][skill_id]
    artifact["state"] = "revoked"
    _refresh_artifact_hash(artifact)
    _event(ledger, "revoked", skill_id, version,
           {"approver": approver, "reason": reason, "approval_ref": approval_ref})
    return artifact
