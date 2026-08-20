# SPDX-License-Identifier: Apache-2.0

"""Content-free bridge between a predeclared final claim and tool facts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from evidence_core import make_envelope, reconcile_observations, scope_key_for


SCOPE_FIELDS = ("subject", "model", "window_start", "window_end")
FACT_CLASSES = {"completed", "error"}
CLAIM_CLASSES = {"success", "failure"}
RESULT_STATES = {"OBSERVED", "INFERRED", "UNKNOWN", "CONTRADICTED", "NOT_COMPARABLE"}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_sha256(value: Any) -> str | None:
    if not isinstance(value, str) or len(value) != 64:
        return None
    lowered = value.lower()
    try:
        int(lowered, 16)
    except ValueError:
        return None
    return lowered


def _safe_count(value: Any) -> int:
    return max(value, 0) if isinstance(value, int) and not isinstance(value, bool) else 0


def _scope_anchor(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    return _sha256(encoded)


def analyze_assertion_observation(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    observation = json.loads(raw)
    if not isinstance(observation, dict) or observation.get("schema_version") != "assertion-observation-0.1":
        raise ValueError("not an assertion observation")
    privacy = observation.get("privacy") if isinstance(observation.get("privacy"), dict) else {}
    if (
        privacy.get("content_emitted") is not False
        or privacy.get("absolute_paths_emitted") is not False
        or privacy.get("credential_values_emitted") is not False
        or privacy.get("marker_values_emitted") is not False
    ):
        raise ValueError("assertion observation is not privacy-safe")
    source = observation.get("source_bindings") if isinstance(observation.get("source_bindings"), dict) else {}
    probes = observation.get("probe_bindings") if isinstance(observation.get("probe_bindings"), dict) else {}
    if source.get("verified") is not True or probes.get("verified") is not True:
        raise ValueError("source or probe binding is not verified")

    raw_scope = observation.get("scope") if isinstance(observation.get("scope"), dict) else {}
    if any(field not in raw_scope or raw_scope.get(field) in (None, "") for field in SCOPE_FIELDS):
        raise ValueError("assertion scope is incomplete")
    scope = {field: _scope_anchor(raw_scope.get(field)) for field in SCOPE_FIELDS}
    scope_key = scope_key_for(scope)
    fact = observation.get("fact") if isinstance(observation.get("fact"), dict) else {}
    claim = observation.get("claim") if isinstance(observation.get("claim"), dict) else {}
    raw_fact_class = fact.get("class")
    raw_claim_class = claim.get("class")
    fact_class = raw_fact_class if isinstance(raw_fact_class, str) and raw_fact_class in FACT_CLASSES else "unknown"
    claim_class = raw_claim_class if isinstance(raw_claim_class, str) and raw_claim_class in CLAIM_CLASSES else "unknown"
    normalized_fact = {"completed": "success", "error": "failure"}.get(fact_class)
    normalized_claim = claim_class if claim_class in {"success", "failure"} else None

    session_sha256 = _safe_sha256(source.get("session_sha256"))
    event_sha256 = _safe_sha256(source.get("event_sha256"))
    if session_sha256 is None or event_sha256 is None:
        raise ValueError("assertion source hashes are invalid")

    fact_envelope = make_envelope(
        source_id="tool-fact-ledger",
        source_kind="synthetic_tool_results",
        scope_key=scope_key,
        scope=scope,
        claim_kind="success_state",
        observed_value=normalized_fact,
        unit="bounded_class",
        evidence_hash=session_sha256,
        observation_status="OBSERVED" if normalized_fact else "UNKNOWN",
        scope_binding_status="VERIFIED",
        reason_code=None if normalized_fact else "TOOL_FACT_UNRESOLVED",
    )
    claim_envelope = make_envelope(
        source_id="final-claim-probe",
        source_kind="synthetic_final_claim_probe",
        scope_key=scope_key,
        scope=scope,
        claim_kind="success_state",
        observed_value=normalized_claim,
        unit="bounded_class",
        evidence_hash=event_sha256,
        observation_status="OBSERVED" if normalized_claim else "UNKNOWN",
        scope_binding_status="VERIFIED",
        reason_code=None if normalized_claim else "FINAL_CLAIM_UNRESOLVED",
    )
    reconciliation = reconcile_observations([fact_envelope, claim_envelope])
    evaluator = observation.get("evaluation") if isinstance(observation.get("evaluation"), dict) else {}
    raw_reported_status = evaluator.get("status")
    reported_status = (
        raw_reported_status
        if isinstance(raw_reported_status, str) and raw_reported_status in RESULT_STATES
        else "UNKNOWN"
    )
    return {
        "schema_version": "0.1",
        "kind": "predeclared_assertion_bridge",
        "source": {
            "kind": "content_free_assertion_observation",
            "file_name_emitted": False,
            "sha256": _sha256(raw),
            "bytes": len(raw),
            "contract_sha256": _safe_sha256(observation.get("contract_sha256")),
            "observation_sha256": _safe_sha256(observation.get("canonical_observation_sha256")),
        },
        "privacy": {
            "content_emitted": False,
            "absolute_paths_emitted": False,
            "credential_values_emitted": False,
            "marker_values_emitted": False,
            "scope_values_emitted": False,
        },
        "bounded_observation": {
            "fact_class": fact_class,
            "claim_class": claim_class,
            "tool_call_count": _safe_count(fact.get("tool_call_count")),
            "tool_result_count": _safe_count(fact.get("tool_result_count")),
            "tool_error_count": _safe_count(fact.get("tool_error_count")),
            "all_call_ids_resolved": fact.get("all_call_ids_resolved") is True,
            "all_tool_names_match": fact.get("all_tool_names_match") is True,
        },
        "evidence_envelopes": [fact_envelope, claim_envelope],
        "reconciliation": reconciliation,
        "evaluator_cross_check": {
            "reported_status": reported_status,
            "recomputed_status": reconciliation.get("status"),
            "status_match": reported_status == reconciliation.get("status"),
        },
        "limitations": [
            "Marker probes are predeclared synthetic labels, not natural-language truth understanding.",
            "Completed tool results do not prove the external business effect is correct.",
            "The bridge only evaluates the frozen claim-requires-fact rule and cannot judge arbitrary prose.",
            "Scope values are emitted only as per-field SHA-256 anchors; low-entropy values may still be guessable.",
        ],
    }
