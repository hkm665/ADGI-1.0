"""Plan-bound, bounded, advisory expert execution.

The executor uses the existing orchestration plan and reconciliation contract.
Optional ledger-reference resolution is provenance-only; no capability is invoked
and no external state is mutated.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .expert_evidence_runtime import CognitiveEvidenceResolver
from .expert_orchestration import (
    ExpertOrchestrationError, reconcile_expert_results,
)
from .expert_worker_runtime import (
    EXPERT_DESCRIPTORS, ExpertInvocationRequest, ExpertWorkerContractError,
    invoke_expert_candidate,
)

EXECUTION_SCHEMA = "adgi-expert-execution-report-v1"
MAX_EXECUTION_CONTEXT_BYTES = 48_000
MAX_EXECUTION_WORKERS = 8
MAX_ATTEMPTS_PER_WORK_ITEM = 1


class ExpertExecutionError(ValueError):
    """Raised when an execution request violates the plan-bound contract."""


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise ExpertExecutionError("execution data must be finite UTF-8 JSON") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def validate_orchestration_plan(plan: Mapping[str, Any]) -> dict[str, Any]:
    """Independently validate plan digest, item contract, and DAG before invocation."""
    if not isinstance(plan, Mapping):
        raise ExpertExecutionError("orchestration plan must be an object")
    snapshot = json.loads(_canonical(dict(plan)).decode("utf-8"))
    supplied = snapshot.pop("plan_digest", None)
    if not isinstance(supplied, str) or _digest(snapshot) != supplied:
        raise ExpertExecutionError("orchestration plan digest mismatch")
    if snapshot.get("schema") != "adgi-expert-orchestration-plan-v1":
        raise ExpertExecutionError("unsupported orchestration plan schema")
    if snapshot.get("execution_mode") != "proposal_only_no_expert_invocation":
        raise ExpertExecutionError("plan execution mode is not proposal-only")
    if snapshot.get("executable") is not False or snapshot.get("dispatch_authority") != "none":
        raise ExpertExecutionError("plan contains execution authority")
    if snapshot.get("world_state_mutated") is not False or snapshot.get("human_review_required") is not True:
        raise ExpertExecutionError("plan safety state is invalid")
    for field in ("task_candidate_digest", "routing_proposal_digest"):
        value = snapshot.get(field)
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ExpertExecutionError(f"{field} must be a SHA-256 digest")
    items = snapshot.get("work_items")
    if not isinstance(items, list) or not 1 <= len(items) <= 12:
        raise ExpertExecutionError("plan work_items must contain 1..12 entries")
    ids: set[str] = set()
    normalized = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ExpertExecutionError(f"work_items[{index}] must be an object")
        item_id, expert_id, version = item.get("work_item_id"), item.get("expert_id"), item.get("expert_version")
        if not all(isinstance(v, str) and v.strip() for v in (item_id, expert_id, version)):
            raise ExpertExecutionError(f"work_items[{index}] has invalid identity")
        if item_id in ids:
            raise ExpertExecutionError("plan contains duplicate work_item_id")
        descriptor = EXPERT_DESCRIPTORS.get(expert_id)
        if descriptor is None or descriptor.version != version:
            raise ExpertExecutionError("plan contains unknown expert or stale version")
        objective = item.get("objective")
        try:
            objective_size = len(objective.encode("utf-8")) if isinstance(objective, str) else 0
        except UnicodeEncodeError as exc:
            raise ExpertExecutionError(f"work_items[{index}].objective is invalid UTF-8") from exc
        if not isinstance(objective, str) or not objective.strip() or objective_size > 8000:
            raise ExpertExecutionError(f"work_items[{index}].objective is invalid")
        for field in ("depends_on", "required_evidence", "expected_outputs"):
            values = item.get(field)
            if not isinstance(values, list) or any(not isinstance(v, str) or not v.strip() for v in values):
                raise ExpertExecutionError(f"work_items[{index}].{field} must be a string list")
            if len(values) != len(set(values)):
                raise ExpertExecutionError(f"work_items[{index}].{field} contains duplicates")
            maximum_count = 12 if field == "depends_on" else 64
            maximum_bytes = 128 if field == "depends_on" else 512
            if len(values) > maximum_count or any(len(value.encode("utf-8")) > maximum_bytes for value in values):
                raise ExpertExecutionError(f"work_items[{index}].{field} exceeds count or item-size limits")
        ids.add(item_id)
        normalized.append(item)
    by_id = {item["work_item_id"]: item for item in normalized}
    for item in normalized:
        if set(item["depends_on"]) - ids or item["work_item_id"] in item["depends_on"]:
            raise ExpertExecutionError("plan contains unknown or self dependencies")
    completed: set[str] = set()
    waves = []
    remaining = set(ids)
    while remaining:
        wave = sorted(item_id for item_id in remaining
                      if set(by_id[item_id]["depends_on"]) <= completed)
        if not wave:
            raise ExpertExecutionError("plan dependency graph contains a cycle")
        waves.append(wave)
        completed.update(wave)
        remaining.difference_update(wave)
    if snapshot.get("execution_waves") != waves:
        raise ExpertExecutionError("plan execution_waves do not match dependency graph")
    if snapshot.get("max_parallel_items") != max(map(len, waves)):
        raise ExpertExecutionError("plan max_parallel_items is inconsistent")
    snapshot["plan_digest"] = supplied
    # Reuse the authoritative reconciler's plan checks as a second structural gate.
    try:
        reconcile_expert_results(snapshot, [])
    except ExpertOrchestrationError as exc:
        raise ExpertExecutionError(f"orchestration plan failed canonical validation: {exc}") from exc
    return snapshot


def create_plan_bound_request(
    plan: Mapping[str, Any], work_item_id: str, *, run_id: str, task_id: str,
    attempt_id: str, context: Mapping[str, Any] | None = None,
    dependency_artifacts: Mapping[str, Any] | None = None,
) -> ExpertInvocationRequest:
    """Derive all expert/work-item fields from a freshly validated plan."""
    verified = validate_orchestration_plan(plan)
    item = next((x for x in verified["work_items"] if x["work_item_id"] == work_item_id), None)
    if item is None:
        raise ExpertExecutionError("work_item_id is not present in the validated plan")
    if (context is not None and not isinstance(context, Mapping)) or (
            dependency_artifacts is not None and not isinstance(dependency_artifacts, Mapping)):
        raise ExpertExecutionError("context and dependency_artifacts must be objects")
    caller_context = {} if context is None else dict(context)
    if "_adgi_execution_provenance" in caller_context:
        raise ExpertExecutionError("context uses a reserved provenance key")
    provenance = {
        "plan_digest": verified["plan_digest"],
        "task_candidate_digest": verified["task_candidate_digest"],
        "routing_proposal_digest": verified["routing_proposal_digest"],
        "work_item_id": item["work_item_id"],
        "required_evidence": list(item["required_evidence"]),
        "expected_outputs": list(item["expected_outputs"]),
        "depends_on": list(item["depends_on"]),
    }
    bound_context = {**caller_context, "_adgi_execution_provenance": provenance}
    if len(_canonical(bound_context)) > MAX_EXECUTION_CONTEXT_BYTES:
        raise ExpertExecutionError("bound context exceeds execution size limit")
    constraints = [
        "Advisory only. Do not execute tools, dispatch capabilities, or claim external actions.",
        *[f"Required evidence: {x}" for x in item["required_evidence"]],
        *[f"Expected output field: {x}" for x in item["expected_outputs"]],
    ]
    return ExpertInvocationRequest.create(
        run_id=run_id, task_id=task_id, work_item_id=item["work_item_id"],
        attempt_id=attempt_id, expert_id=item["expert_id"],
        expert_version=item["expert_version"], objective=item["objective"],
        constraints=constraints, context=bound_context,
        dependency_artifacts={} if dependency_artifacts is None else dependency_artifacts,
    )


def adapt_worker_result_to_reconciliation(
    plan: Mapping[str, Any], request: ExpertInvocationRequest,
    worker_result: Mapping[str, Any], *,
    evidence_resolver: CognitiveEvidenceResolver | None = None,
) -> dict[str, Any]:
    """Convert only a matching successful worker envelope into a reconciler row."""
    verified = validate_orchestration_plan(plan)
    if not isinstance(worker_result, Mapping):
        raise ExpertExecutionError("worker result must be an object")
    if evidence_resolver is not None and not isinstance(evidence_resolver, CognitiveEvidenceResolver):
        raise ExpertExecutionError("evidence_resolver must be a CognitiveEvidenceResolver")
    if worker_result.get("schema") != "adgi-expert-worker-result-v1":
        raise ExpertExecutionError("unsupported worker result schema")
    provenance = request.context.get("_adgi_execution_provenance")
    if not isinstance(provenance, Mapping):
        raise ExpertExecutionError("request has no plan-bound provenance")
    if provenance.get("plan_digest") != verified["plan_digest"]:
        raise ExpertExecutionError("request belongs to a different orchestration plan")
    if (worker_result.get("plan_digest") != verified["plan_digest"]
            or worker_result.get("task_candidate_digest") != verified["task_candidate_digest"]
            or worker_result.get("request_digest") != request.request_digest
            or worker_result.get("run_id") != request.run_id
            or worker_result.get("task_id") != request.task_id
            or worker_result.get("work_item_id") != request.work_item_id
            or worker_result.get("attempt_id") != request.attempt_id
            or worker_result.get("expert_id") != request.expert_id
            or worker_result.get("expert_version") != request.expert_version):
        raise ExpertExecutionError("worker result provenance does not match request and plan")
    if worker_result.get("status") != "succeeded":
        raise ExpertExecutionError("non-success worker attempts cannot become reconciliation results")
    if worker_result.get("executable") is not False or worker_result.get("dispatch_authority") != "none" or worker_result.get("world_state_mutated") is not False:
        raise ExpertExecutionError("worker result contains invalid execution authority state")
    item = next(x for x in verified["work_items"] if x["work_item_id"] == request.work_item_id)
    output = worker_result.get("output")
    if not isinstance(output, Mapping):
        raise ExpertExecutionError("worker output must be an object")
    claims = output.get("claims")
    if not isinstance(claims, list):
        raise ExpertExecutionError("worker output claims must be a list")
    expected = set(item["expected_outputs"])
    missing = expected - set(output)
    if missing:
        raise ExpertExecutionError("worker output is missing expected fields: " + ", ".join(sorted(missing)))
    normalized_claims = []
    evidence_resolution: dict[str, list[dict[str, Any]]] = {}
    for index, claim in enumerate(claims):
        if not isinstance(claim, Mapping) or set(claim) != {"claim_id", "value", "evidence_refs"}:
            raise ExpertExecutionError(f"claim {index} must contain exactly claim_id, value, evidence_refs")
        claim_id, refs = claim["claim_id"], claim["evidence_refs"]
        if not isinstance(claim_id, str) or not claim_id.strip() or len(claim_id) > 128:
            raise ExpertExecutionError(f"claim {index} has invalid claim_id")
        if not isinstance(refs, list) or any(not isinstance(ref, str) or not ref.strip() or len(ref) > 512 for ref in refs):
            raise ExpertExecutionError(f"claim {claim_id} has invalid evidence_refs")
        _canonical(claim["value"])
        safe_refs = list(refs)
        if evidence_resolver is not None:
            resolutions = evidence_resolver.resolve_many(safe_refs)
            evidence_resolution[claim_id] = [result.to_dict() for result in resolutions]
            # Conservative all-or-nothing admission: one unresolved reference
            # makes this claim unsupported by the canonical reconciler.
            if not safe_refs or any(result.status != "resolved" for result in resolutions):
                safe_refs = []
        normalized_claims.append({
            "claim_id": claim_id, "value": claim["value"],
            "evidence_refs": safe_refs,
        })
    return {
        "work_item_id": request.work_item_id,
        "expert_id": request.expert_id,
        "expert_version": request.expert_version,
        "task_candidate_digest": verified["task_candidate_digest"],
        "claims": normalized_claims,
        "evidence_resolution": evidence_resolution,
    }


@dataclass(frozen=True)
class _Attempt:
    event_id: str
    run_id: str
    task_id: str
    work_item_id: str
    attempt_id: str
    attempt_no: int
    idempotency_key: str
    expert_id: str
    expert_version: str
    status: str
    request_digest: str
    result_digest: str | None
    started_at: float
    finished_at: float
    error_code: str | None


class InMemoryAttemptLedger:
    """Append-only in-process ledger with process-local idempotency reservations."""
    def __init__(self) -> None:
        self._events: list[_Attempt] = []
        self._reservations: dict[str, str] = {}
        self._lock = threading.Lock()

    def reserve(self, idempotency_key: str, logical_request_digest: str) -> str:
        with self._lock:
            previous = self._reservations.get(idempotency_key)
            if previous is None:
                self._reservations[idempotency_key] = logical_request_digest
                return "reserved"
            return "duplicate" if previous == logical_request_digest else "conflict"

    def append(self, event: _Attempt) -> None:
        with self._lock:
            self._events.append(event)

    def snapshot(self) -> tuple[_Attempt, ...]:
        with self._lock:
            return tuple(self._events)

    def reservations_snapshot(self) -> tuple[dict[str, str], ...]:
        with self._lock:
            return tuple(
                {"idempotency_key": key, "logical_request_digest": digest}
                for key, digest in sorted(self._reservations.items())
            )


class SQLiteAttemptLedger:
    """Durable append-only attempt ledger with a fail-closed idempotency registry.

    A logical work item can be reserved only once per run/plan identity. Duplicate
    submissions are rejected, including after process restart. Automatic retries
    are deliberately not enabled; a new run identity is required for a new attempt.
    """
    def __init__(self, path: str | Path) -> None:
        if str(path).strip() in {"", ":memory:"}:
            raise ExpertExecutionError("SQLiteAttemptLedger requires a persistent file path")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection, connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS idempotency_registry (
                    idempotency_key TEXT PRIMARY KEY,
                    logical_request_digest TEXT NOT NULL,
                    reserved_at REAL NOT NULL
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS attempt_events (
                    event_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    work_item_id TEXT NOT NULL,
                    attempt_id TEXT NOT NULL UNIQUE,
                    attempt_no INTEGER NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    expert_id TEXT NOT NULL,
                    expert_version TEXT NOT NULL,
                    status TEXT NOT NULL,
                    request_digest TEXT NOT NULL,
                    result_digest TEXT,
                    started_at REAL NOT NULL,
                    finished_at REAL NOT NULL,
                    error_code TEXT,
                    FOREIGN KEY (idempotency_key)
                        REFERENCES idempotency_registry(idempotency_key)
                )
            """)
            connection.execute("""
                CREATE TRIGGER IF NOT EXISTS idempotency_registry_no_update
                BEFORE UPDATE ON idempotency_registry
                BEGIN SELECT RAISE(ABORT, 'idempotency reservations are immutable'); END
            """)
            connection.execute("""
                CREATE TRIGGER IF NOT EXISTS idempotency_registry_no_delete
                BEFORE DELETE ON idempotency_registry
                BEGIN SELECT RAISE(ABORT, 'idempotency reservations are immutable'); END
            """)
            connection.execute("""
                CREATE TRIGGER IF NOT EXISTS attempt_events_no_update
                BEFORE UPDATE ON attempt_events
                BEGIN SELECT RAISE(ABORT, 'attempt ledger is append-only'); END
            """)
            connection.execute("""
                CREATE TRIGGER IF NOT EXISTS attempt_events_no_delete
                BEFORE DELETE ON attempt_events
                BEGIN SELECT RAISE(ABORT, 'attempt ledger is append-only'); END
            """)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.path), timeout=30)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def reserve(self, idempotency_key: str, logical_request_digest: str) -> str:
        with closing(self._connect()) as connection, connection:
            cursor = connection.execute(
                "INSERT OR IGNORE INTO idempotency_registry "
                "(idempotency_key, logical_request_digest, reserved_at) VALUES (?, ?, ?)",
                (idempotency_key, logical_request_digest, time.time()),
            )
            if cursor.rowcount == 1:
                return "reserved"
            row = connection.execute(
                "SELECT logical_request_digest FROM idempotency_registry WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if row is None:
                return "conflict"
            return "duplicate" if row[0] == logical_request_digest else "conflict"

    def append(self, event: _Attempt) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute("""
                INSERT INTO attempt_events (
                    event_id, run_id, task_id, work_item_id, attempt_id, attempt_no,
                    idempotency_key, expert_id, expert_version, status, request_digest,
                    result_digest, started_at, finished_at, error_code
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                event.event_id, event.run_id, event.task_id, event.work_item_id,
                event.attempt_id, event.attempt_no, event.idempotency_key,
                event.expert_id, event.expert_version, event.status,
                event.request_digest, event.result_digest, event.started_at,
                event.finished_at, event.error_code,
            ))

    def snapshot(self) -> tuple[_Attempt, ...]:
        with closing(self._connect()) as connection:
            rows = connection.execute("""
                SELECT event_id, run_id, task_id, work_item_id, attempt_id,
                       attempt_no, idempotency_key, expert_id, expert_version,
                       status, request_digest, result_digest, started_at,
                       finished_at, error_code
                FROM attempt_events ORDER BY rowid
            """).fetchall()
        return tuple(_Attempt(*row) for row in rows)

    def reservations_snapshot(self) -> tuple[dict[str, Any], ...]:
        with closing(self._connect()) as connection:
            rows = connection.execute("""
                SELECT idempotency_key, logical_request_digest, reserved_at
                FROM idempotency_registry ORDER BY reserved_at, idempotency_key
            """).fetchall()
        return tuple({
            "idempotency_key": row[0],
            "logical_request_digest": row[1],
            "reserved_at": row[2],
        } for row in rows)


def execute_expert_plan(
    plan: Mapping[str, Any], providers: Mapping[str, Any], *,
    run_id: str, task_id: str, context: Mapping[str, Any] | None = None,
    max_workers: int = 4, timeout_seconds: float = 30.0,
    ledger: InMemoryAttemptLedger | SQLiteAttemptLedger | None = None,
    evidence_resolver: CognitiveEvidenceResolver | None = None,
) -> dict[str, Any]:
    """Execute bounded DAG batches with persistent-capable idempotency and reconciliation."""
    verified = validate_orchestration_plan(plan)
    if type(max_workers) is not int or not 1 <= max_workers <= MAX_EXECUTION_WORKERS:
        raise ExpertExecutionError("max_workers must be within platform bounds")
    if (isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not 0 < timeout_seconds <= 300):
        raise ExpertExecutionError("timeout_seconds must be in (0, 300]")
    if not isinstance(providers, Mapping):
        raise ExpertExecutionError("providers must map expert IDs to providers")
    if evidence_resolver is not None and not isinstance(evidence_resolver, CognitiveEvidenceResolver):
        raise ExpertExecutionError("evidence_resolver must be a CognitiveEvidenceResolver")
    event_ledger = ledger if ledger is not None else InMemoryAttemptLedger()
    if not isinstance(event_ledger, (InMemoryAttemptLedger, SQLiteAttemptLedger)):
        raise ExpertExecutionError("ledger must be an InMemoryAttemptLedger or SQLiteAttemptLedger")

    item_map = {x["work_item_id"]: x for x in verified["work_items"]}
    raw_results: dict[str, dict[str, Any]] = {}
    adapted: dict[str, dict[str, Any]] = {}
    attempts: list[dict[str, Any]] = []
    blocked: set[str] = set()
    dependency_claims: dict[str, dict[str, Any]] = {}
    evidence_resolutions: dict[str, dict[str, list[dict[str, Any]]]] = {}

    def idempotency_key_for(request: ExpertInvocationRequest) -> str:
        return _digest({
            "run_id": run_id, "task_id": task_id,
            "work_item_id": request.work_item_id,
            "plan_digest": verified["plan_digest"],
            "expert_id": request.expert_id,
            "expert_version": request.expert_version,
        })

    def logical_request_digest(request: ExpertInvocationRequest) -> str:
        body = request.to_dict()
        body.pop("attempt_id", None)
        body.pop("request_digest", None)
        return _digest(body)

    def record_attempt(
        request: ExpertInvocationRequest, idempotency_key: str, status: str,
        started_at: float, finished_at: float, error_code: str | None = None,
        result: Mapping[str, Any] | None = None, attempt_no: int = 1,
    ) -> None:
        result_digest = _digest(dict(result)) if result is not None else None
        event_ledger.append(_Attempt(
            event_id=str(uuid.uuid4()), run_id=run_id, task_id=task_id,
            work_item_id=request.work_item_id, attempt_id=request.attempt_id,
            attempt_no=attempt_no, idempotency_key=idempotency_key,
            expert_id=request.expert_id, expert_version=request.expert_version,
            status=status, request_digest=request.request_digest,
            result_digest=result_digest, started_at=started_at,
            finished_at=finished_at, error_code=error_code,
        ))

    for wave in verified["execution_waves"]:
        runnable = []
        for item_id in wave:
            item = item_map[item_id]
            if any(dep not in adapted for dep in item["depends_on"]):
                blocked.add(item_id)
                continue
            dep_package = {dep: dependency_claims.get(dep, {}) for dep in item["depends_on"]}
            request = create_plan_bound_request(
                verified, item_id, run_id=run_id, task_id=task_id,
                attempt_id=str(uuid.uuid4()), context=context,
                dependency_artifacts=dep_package,
            )
            idempotency_key = idempotency_key_for(request)
            reservation = event_ledger.reserve(
                idempotency_key, logical_request_digest(request),
            )
            if reservation != "reserved":
                status = (
                    "duplicate_submission_rejected"
                    if reservation == "duplicate" else "idempotency_conflict"
                )
                now = time.monotonic()
                attempts.append({
                    "work_item_id": item_id, "attempt_id": request.attempt_id,
                    "status": status, "request_digest": request.request_digest,
                    "idempotency_key": idempotency_key,
                })
                record_attempt(
                    request, idempotency_key, status, now, now,
                    status, attempt_no=0,
                )
                blocked.add(item_id)
                continue

            provider = providers.get(item["expert_id"])
            if provider is None:
                now = time.monotonic()
                attempts.append({
                    "work_item_id": item_id, "attempt_id": request.attempt_id,
                    "status": "provider_unavailable", "request_digest": request.request_digest,
                    "idempotency_key": idempotency_key,
                })
                record_attempt(
                    request, idempotency_key, "provider_unavailable",
                    now, now, "provider_unavailable",
                )
                blocked.add(item_id)
                continue
            runnable.append((item, request, provider, idempotency_key))

        # Chunk the wave itself: ThreadPoolExecutor's internal queue is otherwise
        # unbounded even when max_workers limits active threads.
        for offset in range(0, len(runnable), max_workers):
            batch = runnable[offset:offset + max_workers]
            pool = ThreadPoolExecutor(max_workers=len(batch))
            futures = {}
            started = {}
            for item, request, provider, idempotency_key in batch:
                future = pool.submit(invoke_expert_candidate, provider, request)
                futures[future] = (item, request, idempotency_key)
                started[future] = time.monotonic()

            deadline = time.monotonic() + float(timeout_seconds)
            pending = set(futures)
            while pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                done, pending = wait(pending, timeout=remaining, return_when=FIRST_COMPLETED)
                if not done:
                    break
                for future in done:
                    item, request, idempotency_key = futures[future]
                    finished = time.monotonic()
                    worker_result = None
                    try:
                        worker_result = future.result()
                        if worker_result.get("status") != "succeeded":
                            status = worker_result.get("status", "provider_failed")
                            error = status
                            attempts.append({
                                "work_item_id": item["work_item_id"],
                                "attempt_id": request.attempt_id,
                                "status": status, "request_digest": request.request_digest,
                                "idempotency_key": idempotency_key,
                            })
                        else:
                            worker_result.update({
                                "plan_digest": verified["plan_digest"],
                                "task_candidate_digest": verified["task_candidate_digest"],
                            })
                            row = adapt_worker_result_to_reconciliation(
                                verified, request, worker_result,
                                evidence_resolver=evidence_resolver,
                            )
                            raw_results[item["work_item_id"]] = worker_result
                            adapted[item["work_item_id"]] = row
                            attempts.append({
                                "work_item_id": item["work_item_id"],
                                "attempt_id": request.attempt_id,
                                "status": "succeeded",
                                "request_digest": request.request_digest,
                                "result_digest": _digest(worker_result),
                                "idempotency_key": idempotency_key,
                            })
                            evidence_resolutions[item["work_item_id"]] = row["evidence_resolution"]
                            dep_claims = [
                                claim for claim in row["claims"] if claim.get("evidence_refs")
                            ]
                            dependency_claims[item["work_item_id"]] = {
                                "claims": dep_claims,
                                "source_status": (
                                    "candidate_only_ledger_reference_resolved_not_fact_verified"
                                    if evidence_resolver is not None
                                    else "candidate_only_unresolved_evidence"
                                ),
                            }
                            status, error = "succeeded", None
                    except Exception as exc:
                        status, error = "invalid_output", type(exc).__name__
                        attempts.append({
                            "work_item_id": item["work_item_id"],
                            "attempt_id": request.attempt_id,
                            "status": status, "error_code": error,
                            "request_digest": request.request_digest,
                            "idempotency_key": idempotency_key,
                        })
                    record_attempt(
                        request, idempotency_key, status, started[future], finished,
                        error, worker_result if status == "succeeded" else None,
                    )

            for future in pending:
                item, request, idempotency_key = futures[future]
                future.cancel()
                finished = time.monotonic()
                attempts.append({
                    "work_item_id": item["work_item_id"],
                    "attempt_id": request.attempt_id,
                    "status": "timed_out", "request_digest": request.request_digest,
                    "idempotency_key": idempotency_key,
                })
                record_attempt(
                    request, idempotency_key, "timed_out",
                    started[future], finished, "timeout",
                )
            pool.shutdown(wait=False, cancel_futures=True)

    reconciler_rows = [adapted[key] for key in sorted(adapted)]
    reconciliation = reconcile_expert_results(verified, reconciler_rows)
    blocked.update(set(item_map) - set(adapted) - {x["work_item_id"] for x in attempts})
    all_resolutions = [
        resolution
        for by_claim in evidence_resolutions.values()
        for resolutions in by_claim.values()
        for resolution in resolutions
    ]
    has_evidence_references = bool(all_resolutions)
    evidence_complete = (
        evidence_resolver is not None and has_evidence_references
        and all(resolution.get("status") == "resolved" for resolution in all_resolutions)
    )
    return {
        "schema": EXECUTION_SCHEMA,
        "plan_digest": verified["plan_digest"],
        "status": "completed" if reconciliation["status"] == "complete" else "partial_or_blocked",
        "attempts": attempts,
        "blocked_work_items": sorted(blocked),
        "worker_results": raw_results,
        "reconciliation": reconciliation,
        "evidence_resolutions": evidence_resolutions,
        "evidence_resolution_mode": (
            "cognitive_ledger_record_integrity_only"
            if evidence_resolver is not None else "not_configured"
        ),
        "evidence_reference_resolution_complete": evidence_complete,
        "evidence_refs_are_unresolved": not evidence_complete,
        "evidence_facts_verified": False,
        "idempotency_reservations": list(event_ledger.reservations_snapshot()),
        "attempt_ledger": [
            {
                "event_id": event.event_id, "run_id": event.run_id,
                "task_id": event.task_id, "work_item_id": event.work_item_id,
                "attempt_id": event.attempt_id, "attempt_no": event.attempt_no,
                "idempotency_key": event.idempotency_key,
                "expert_id": event.expert_id, "expert_version": event.expert_version,
                "status": event.status, "request_digest": event.request_digest,
                "result_digest": event.result_digest, "started_at": event.started_at,
                "finished_at": event.finished_at, "error_code": event.error_code,
            } for event in event_ledger.snapshot()
        ],
        "human_review_required": True,
        "durable_ledger": isinstance(event_ledger, SQLiteAttemptLedger),
        "idempotency_enforced": True,
        "ledger_type": "sqlite" if isinstance(event_ledger, SQLiteAttemptLedger) else "in_memory",
        "executable": False, "capability_id": None,
        "dispatch_authority": "none", "world_state_mutated": False,
    }
