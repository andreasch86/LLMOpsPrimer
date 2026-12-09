"""Programmatic verifiers for synthetic data distillation, structured outputs, and SQL."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|ATTACH|DETACH|PRAGMA|REPLACE|VACUUM|CREATE)\b",
    re.IGNORECASE,
)


@dataclass
class VerificationResult:
    """Structured outcome from a deterministic verification stage."""

    passed: bool
    stage: str
    errors: list[str] = field(default_factory=list)
    parsed_payload: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


def extract_json_payload(raw_text: str) -> tuple[Any | None, str | None]:
    """Extract and parse a JSON object/array from raw model text (supports fenced blocks)."""
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()

    try:
        return json.loads(text), None
    except json.JSONDecodeError:
        # Fallback: locate outermost braces
        first_brace = text.find("{")
        last_brace = text.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            try:
                return json.loads(text[first_brace : last_brace + 1]), None
            except json.JSONDecodeError as exc:
                return None, f"JSONDecodeError: {exc}"
        return None, "No valid JSON object found in model output"


def verify_json_schema(raw_text: str, schema: dict[str, Any]) -> VerificationResult:
    """Validate model output against a strict JSON Schema (Draft 2020-12 / Draft 7)."""
    import jsonschema

    payload, parse_err = extract_json_payload(raw_text)
    if parse_err is not None:
        return VerificationResult(passed=False, stage="json_parse", errors=[parse_err])

    validator = jsonschema.Draft7Validator(schema)
    errs = [f"{list(e.path)}: {e.message}" for e in validator.iter_errors(payload)]
    if errs:
        return VerificationResult(
            passed=False, stage="json_schema", errors=errs, parsed_payload=payload
        )

    return VerificationResult(passed=True, stage="json_schema", parsed_payload=payload)


def verify_sql_execution(
    sql_query: str,
    setup_ddl_and_seed: str,
    expected_rows: list[tuple[Any, ...]] | None = None,
    require_non_empty: bool = True,
    order_sensitive: bool = False,
) -> VerificationResult:
    """Execute candidate SQL in an isolated in-memory SQLite DB with safety checks."""
    cleaned = sql_query.strip()
    fence = re.search(r"```(?:sql)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    cleaned = cleaned.rstrip(";")

    if not cleaned:
        return VerificationResult(passed=False, stage="sql_safety", errors=["Empty SQL query"])

    if ";" in cleaned:
        return VerificationResult(
            passed=False,
            stage="sql_safety",
            errors=["Multiple SQL statements detected; only single SELECT allowed"],
        )

    if FORBIDDEN_SQL_PATTERN.search(cleaned):
        return VerificationResult(
            passed=False,
            stage="sql_safety",
            errors=["Forbidden write/DDL keyword detected in read-only SQL query"],
        )

    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        return VerificationResult(
            passed=False,
            stage="sql_safety",
            errors=["Query must begin with SELECT or WITH"],
        )

    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(setup_ddl_and_seed)
        # Switch connection to query_only pragma to enforce read-only execution at engine level
        conn.execute("PRAGMA query_only = ON;")
        cur = conn.execute(cleaned)
        rows = cur.fetchall()
        columns = [desc[0] for desc in (cur.description or [])]
    except sqlite3.Error as exc:
        return VerificationResult(
            passed=False,
            stage="sql_exec",
            errors=[f"SQLite execution error: {exc}"],
            metadata={"cleaned_sql": cleaned},
        )
    finally:
        conn.close()

    if require_non_empty and len(rows) == 0:
        return VerificationResult(
            passed=False,
            stage="sql_non_empty",
            errors=["Query executed without error but returned 0 rows"],
            metadata={"cleaned_sql": cleaned, "columns": columns},
        )

    if expected_rows is not None:
        actual_cmp = rows if order_sensitive else sorted(rows, key=str)
        expected_cmp = expected_rows if order_sensitive else sorted(expected_rows, key=str)
        if actual_cmp != expected_cmp:
            return VerificationResult(
                passed=False,
                stage="sql_exact_match",
                errors=[
                    f"Result mismatch. Expected {expected_cmp[:5]}, got {actual_cmp[:5]}"
                ],
                parsed_payload=rows,
                metadata={"cleaned_sql": cleaned, "columns": columns},
            )

    return VerificationResult(
        passed=True,
        stage="sql_exec",
        parsed_payload=rows,
        metadata={"cleaned_sql": cleaned, "columns": columns, "row_count": len(rows)},
    )


def verify_reasoning_trace(
    reasoning: str,
    final_answer: str,
    min_reasoning_chars: int = 40,
    max_reasoning_chars: int = 4000,
) -> VerificationResult:
    """Sanity-check teacher CoT traces for degenerate repetition, truncation, or emptiness."""
    errors: list[str] = []
    r = reasoning.strip()
    if len(r) < min_reasoning_chars:
        errors.append(f"Reasoning too short ({len(r)} < {min_reasoning_chars} chars)")
    if len(r) > max_reasoning_chars:
        errors.append(f"Reasoning too long ({len(r)} > {max_reasoning_chars} chars)")
    if not final_answer.strip():
        errors.append("Final answer is empty")

    # Detect degenerate repetition loops (a common failure mode in local/quantised teacher models)
    words = r.lower().split()
    if len(words) >= 24:
        trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        unique_ratio = len(set(trigrams)) / len(trigrams)
        if unique_ratio < 0.55:
            errors.append(f"Degenerate repetition detected (trigram uniqueness={unique_ratio:.2f})")

    return VerificationResult(
        passed=len(errors) == 0,
        stage="cot_hygiene",
        errors=errors,
        metadata={"reasoning_chars": len(r), "word_count": len(words)},
    )


def deduplicate_records(
    records: list[dict[str, Any]],
    key_fn: Callable[[dict[str, Any]], str],
    jaccard_threshold: float = 0.85,
) -> tuple[list[dict[str, Any]], int]:
    """Remove exact hash duplicates and near-duplicate texts via character 5-gram Jaccard."""
    seen_hashes: set[str] = set()
    kept_shingles: list[set[str]] = []
    kept: list[dict[str, Any]] = []
    dropped = 0

    for rec in records:
        text = " ".join(key_fn(rec).lower().split())
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            dropped += 1
            continue

        shingles = {text[i : i + 5] for i in range(max(1, len(text) - 4))}
        is_near_dup = False
        for existing in kept_shingles:
            inter = len(shingles & existing)
            union = len(shingles | existing)
            if union > 0 and (inter / union) >= jaccard_threshold:
                is_near_dup = True
                break

        if is_near_dup:
            dropped += 1
            continue

        seen_hashes.add(digest)
        kept_shingles.append(shingles)
        kept.append(rec)

    return kept, dropped
