"""Real-tool, side-effect-bounded foundation oracles for JSON, Python syntax and SQLite.

Python tasks are compiled but never executed. SQLite cases build an ephemeral in-memory
database, then run one read-only SELECT under an authorizer and VM-step/row budgets.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import sqlite3
import time
from typing import Any


class FoundationOracleError(ValueError):
    """Raised when an oracle case violates its bounded execution contract."""


def _canonical_hash(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise FoundationOracleError(f"duplicate JSON object key: {key}")
        result[key] = value
    return result


def run_json_parse_oracle(case: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(case, dict) or not isinstance(case.get("text"), str):
        raise FoundationOracleError("JSON parse case requires text")
    text = case["text"]
    if len(text.encode("utf-8")) > 1_000_000:
        raise FoundationOracleError("JSON input exceeds 1 MB")
    started = time.monotonic()
    try:
        value = json.loads(
            text, object_pairs_hook=_strict_object,
            parse_constant=lambda token: (_ for _ in ()).throw(
                FoundationOracleError(f"non-standard JSON constant: {token}")))
        parse_status, error = "parsed", None
    except (json.JSONDecodeError, FoundationOracleError, UnicodeError) as exc:
        value, parse_status, error = None, "rejected", f"{type(exc).__name__}: {exc}"
    matched = None
    if "expected_value" in case:
        matched = parse_status == "parsed" and value == case["expected_value"]
    elif "expected_status" in case:
        matched = parse_status == case["expected_status"]
    return {"oracle": "python-stdlib-json-strict-v1", "oracle_kind": "json_parse", "status": parse_status,
            "value": value, "error": error, "matched": matched,
            "input_sha256": _canonical_hash({"text": text}),
            "latency_ms": max(0, int((time.monotonic() - started) * 1000))}


def run_python_compile_oracle(case: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(case, dict) or not isinstance(case.get("source"), str):
        raise FoundationOracleError("Python compile case requires source")
    source = case["source"]
    if len(source.encode("utf-8")) > 1_000_000:
        raise FoundationOracleError("Python source exceeds 1 MB")
    started = time.monotonic()
    try:
        tree = ast.parse(source, filename="<adgi-task>", mode="exec")
        compile(tree, "<adgi-task>", "exec", dont_inherit=True)
        status, error = "compiled", None
    except (SyntaxError, ValueError, TypeError, MemoryError) as exc:
        status, error = "rejected", f"{type(exc).__name__}: {exc}"
    expected = case.get("expected_status")
    return {"oracle": "python-ast-compile-v1", "oracle_kind": "python_compile", "status": status,
            "error": error, "matched": status == expected if expected else None,
            "input_sha256": _canonical_hash({"source": source}),
            "execution": "NOT_EXECUTED",
            "latency_ms": max(0, int((time.monotonic() - started) * 1000))}


def _quote_identifier(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value or len(value) > 128:
        raise FoundationOracleError(f"{field} must be a non-empty SQL identifier of at most 128 characters")
    return '"' + value.replace('"', '""') + '"'


def run_sqlite_query_oracle(case: dict[str, Any], *,
                            max_vm_steps: int = 100_000,
                            max_rows: int = 1_000) -> dict[str, Any]:
    if not isinstance(case, dict) or not isinstance(case.get("tables"), list):
        raise FoundationOracleError("SQLite case requires a tables array")
    query = case.get("query")
    if not isinstance(query, str) or not query.strip() or len(query) > 10_000:
        raise FoundationOracleError("SQLite case requires one non-empty query under 10,000 characters")
    if isinstance(max_vm_steps, bool) or not isinstance(max_vm_steps, int) or max_vm_steps < 1:
        raise FoundationOracleError("max_vm_steps must be a positive integer")
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 1:
        raise FoundationOracleError("max_rows must be a positive integer")
    started = time.monotonic()
    connection = sqlite3.connect(":memory:")
    table_names: set[str] = set()
    try:
        for table_index, table in enumerate(case["tables"]):
            if not isinstance(table, dict):
                raise FoundationOracleError(f"tables[{table_index}] must be an object")
            table_name = table.get("name")
            quoted_table = _quote_identifier(table_name, f"tables[{table_index}].name")
            if table_name in table_names:
                raise FoundationOracleError(f"duplicate table name: {table_name}")
            table_names.add(table_name)
            columns = table.get("columns")
            if not isinstance(columns, list) or not columns:
                raise FoundationOracleError(f"table {table_name} requires columns")
            column_names: list[str] = []
            definitions: list[str] = []
            for column_index, column in enumerate(columns):
                if not isinstance(column, dict):
                    raise FoundationOracleError(f"{table_name}.columns[{column_index}] must be an object")
                name = column.get("name")
                quoted_name = _quote_identifier(name, f"{table_name}.columns[{column_index}].name")
                if name in column_names:
                    raise FoundationOracleError(f"duplicate column {name} in {table_name}")
                column_names.append(name)
                sql_type = column.get("type", "TEXT")
                if sql_type not in {"INTEGER", "REAL", "TEXT", "BLOB", "NUMERIC"}:
                    raise FoundationOracleError(f"unsupported SQLite column type: {sql_type}")
                definition = f"{quoted_name} {sql_type}"
                if column.get("primary_key") is True:
                    definition += " PRIMARY KEY"
                definitions.append(definition)
            connection.execute(f"CREATE TABLE {quoted_table} ({', '.join(definitions)})")
            rows = table.get("rows", [])
            if not isinstance(rows, list):
                raise FoundationOracleError(f"{table_name}.rows must be an array")
            placeholders = ",".join("?" for _ in column_names)
            insert = f"INSERT INTO {quoted_table} ({', '.join(_quote_identifier(n, 'column') for n in column_names)}) VALUES ({placeholders})"
            for row_index, row in enumerate(rows):
                if not isinstance(row, dict) or set(row) - set(column_names):
                    raise FoundationOracleError(f"{table_name}.rows[{row_index}] has invalid columns")
                connection.execute(insert, [row.get(name) for name in column_names])

        connection.execute("PRAGMA query_only=ON")
        allowed_actions = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
        recursive_action = getattr(sqlite3, "SQLITE_RECURSIVE", None)
        if recursive_action is not None:
            allowed_actions.add(recursive_action)
        allowed_functions = {"count", "sum", "avg", "min", "max", "abs", "coalesce",
                             "ifnull", "nullif", "lower", "upper", "length", "substr",
                             "round", "typeof", "trim", "ltrim", "rtrim"}
        denied: list[str] = []

        def authorizer(action: int, arg1: str | None, arg2: str | None,
                       database: str | None, trigger: str | None) -> int:
            if action not in allowed_actions:
                denied.append(f"sqlite_action_{action}")
                return sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_READ and arg1 not in table_names:
                denied.append(f"read_denied:{arg1}")
                return sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() not in allowed_functions:
                denied.append(f"function_denied:{arg2}")
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        connection.set_authorizer(authorizer)
        steps = {"count": 0}

        def progress() -> int:
            steps["count"] += 1_000
            return 1 if steps["count"] > max_vm_steps else 0

        connection.set_progress_handler(progress, 1_000)
        cursor = connection.execute(query)
        rows = cursor.fetchmany(max_rows + 1)
        if len(rows) > max_rows:
            raise FoundationOracleError("SQLite result exceeded max_rows budget")
        columns = [item[0] for item in (cursor.description or [])]
        actual_rows = [list(row) for row in rows]
        expected_rows = case.get("expected_rows")
        matched = None
        if expected_rows is not None:
            if not isinstance(expected_rows, list):
                raise FoundationOracleError("expected_rows must be an array")
            matched = actual_rows == expected_rows
        return {"oracle": "sqlite3-readonly-memory-v1", "oracle_kind": "sqlite3_readonly", "status": "executed",
                "columns": columns, "rows": actual_rows, "row_count": len(actual_rows),
                "matched": matched, "vm_steps_upper_bound": steps["count"],
                "sqlite_version": sqlite3.sqlite_version,
                "input_sha256": _canonical_hash(case),
                "query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
                "latency_ms": max(0, int((time.monotonic() - started) * 1000)),
                "side_effects": "EPHEMERAL_IN_MEMORY_ONLY"}
    except sqlite3.Error as exc:
        return {"oracle": "sqlite3-readonly-memory-v1", "oracle_kind": "sqlite3_readonly", "status": "rejected",
                "error": f"{type(exc).__name__}: {exc}",
                "denied_actions": denied if "denied" in locals() else [],
                "input_sha256": _canonical_hash(case),
                "sqlite_version": sqlite3.sqlite_version,
                "side_effects": "EPHEMERAL_IN_MEMORY_ONLY"}
    finally:
        connection.close()


def run_foundation_oracle(kind: str, case: dict[str, Any], **budgets: Any) -> dict[str, Any]:
    if kind == "json_parse":
        return run_json_parse_oracle(case)
    if kind == "python_compile":
        return run_python_compile_oracle(case)
    if kind == "sqlite_query":
        return run_sqlite_query_oracle(case, **budgets)
    raise FoundationOracleError(f"unsupported foundation oracle kind: {kind}")
