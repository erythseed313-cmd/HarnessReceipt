# SPDX-License-Identifier: Apache-2.0

"""Brand-neutral evidence envelopes and conservative reconciliation.

This module never reads a Harness directly. Adapters must first produce bounded,
content-free observations with explicit scope and semantics.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Iterable


OBSERVATION_STATES = {"OBSERVED", "INFERRED", "UNKNOWN"}
RESULT_STATES = OBSERVATION_STATES | {"CONTRADICTED", "NOT_COMPARABLE"}
USAGE_SEMANTICS = {"PER_CALL", "CUMULATIVE_SNAPSHOT", "UNKNOWN"}
AGGREGATION_ROLES = {"SUBSET", "TOTAL", "PEER"}
BINDING_STATES = {"VERIFIED", "UNVERIFIED"}
REQUIRED_SCOPE_FIELDS = ("subject", "model", "window_start", "window_end")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class EvidenceError(ValueError):
    pass


def _is_non_negative_number(value: Any, *, integer_only: bool = False) -> bool:
    if isinstance(value, bool):
        return False
    if integer_only:
        return isinstance(value, int) and value >= 0
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def normalized_scope(scope: dict[str, Any]) -> dict[str, Any]:
    return {field: scope.get(field) for field in REQUIRED_SCOPE_FIELDS}


def scope_key_for(scope: dict[str, Any]) -> str:
    return canonical_sha256({"schema": "harnessreceipt.scope.v0", "scope": normalized_scope(scope)})


def _envelope_validation_errors(item: Any) -> list[str]:
    if not isinstance(item, dict):
        return ["envelope_not_object"]

    errors: list[str] = []
    if item.get("schema") != "harnessreceipt.evidence.v0":
        errors.append("schema_invalid")
    for field in ("source_id", "source_kind", "claim_kind", "unit"):
        if not isinstance(item.get(field), str) or not item.get(field):
            errors.append(f"{field}_invalid")
    if item.get("observation_status") not in OBSERVATION_STATES:
        errors.append("observation_status_invalid")
    if item.get("aggregation_role") not in AGGREGATION_ROLES:
        errors.append("aggregation_role_invalid")
    if item.get("scope_binding_status") not in BINDING_STATES:
        errors.append("scope_binding_status_invalid")
    if not isinstance(item.get("evidence_hash"), str) or not _SHA256.fullmatch(item["evidence_hash"]):
        errors.append("evidence_hash_invalid")

    scope = item.get("scope")
    normalized: dict[str, Any] | None = None
    if not isinstance(scope, dict):
        errors.append("scope_invalid")
    else:
        normalized = normalized_scope(scope)
        if scope != normalized:
            errors.append("scope_not_normalized")
        try:
            canonical_sha256(scope)
        except (TypeError, ValueError):
            errors.append("scope_not_rfc8259")

    scope_key = item.get("scope_key")
    if scope_key is not None and (
        not isinstance(scope_key, str) or not _SHA256.fullmatch(scope_key)
    ):
        errors.append("scope_key_invalid")
    if item.get("scope_binding_status") == "VERIFIED" and normalized is not None:
        try:
            expected_scope_key = scope_key_for(normalized)
        except (TypeError, ValueError):
            expected_scope_key = None
        if scope_key != expected_scope_key:
            errors.append("scope_key_mismatch")

    usage_semantics = item.get("usage_semantics")
    if usage_semantics is not None and usage_semantics not in USAGE_SEMANTICS:
        errors.append("usage_semantics_invalid")
    if item.get("claim_kind") == "token_total":
        if usage_semantics not in USAGE_SEMANTICS:
            errors.append("token_usage_semantics_missing")
        if usage_semantics == "UNKNOWN" and not (
            item.get("observation_status") == "UNKNOWN"
            and item.get("observed_value") is None
        ):
            errors.append("unknown_usage_semantics_must_stay_unknown")
        if item.get("observation_status") in {"OBSERVED", "INFERRED"} and not (
            _is_non_negative_number(item.get("observed_value"), integer_only=True)
        ):
            errors.append("token_total_invalid")
    if item.get("unit") == "count" and item.get("observation_status") in {"OBSERVED", "INFERRED"}:
        if not _is_non_negative_number(item.get("observed_value"), integer_only=True):
            errors.append("count_value_invalid")
    if item.get("observation_status") == "UNKNOWN" and item.get("observed_value") is not None:
        errors.append("unknown_value_must_be_null")

    try:
        canonical_sha256(item.get("observed_value"))
    except (TypeError, ValueError):
        errors.append("observed_value_not_rfc8259")
    if "derivation" in item:
        if not isinstance(item.get("derivation"), dict):
            errors.append("derivation_invalid")
        else:
            try:
                canonical_sha256(item["derivation"])
            except (TypeError, ValueError):
                errors.append("derivation_not_rfc8259")
    if "reason_code" in item and not isinstance(item.get("reason_code"), str):
        errors.append("reason_code_invalid")
    return sorted(set(errors))


def _invalid_envelope_result(items: Iterable[Any]) -> dict[str, Any] | None:
    invalid_count = sum(1 for item in items if _envelope_validation_errors(item))
    if invalid_count:
        return {
            "status": "NOT_COMPARABLE",
            "reasons": ["invalid_envelope"],
            "invalid_envelope_count": invalid_count,
        }
    return None


def make_envelope(
    *,
    source_id: str,
    source_kind: str,
    scope_key: str | None,
    scope: dict[str, Any],
    claim_kind: str,
    observed_value: Any,
    unit: str,
    evidence_hash: str,
    observation_status: str = "OBSERVED",
    usage_semantics: str | None = None,
    aggregation_role: str = "PEER",
    scope_binding_status: str = "UNVERIFIED",
    reason_code: str | None = None,
    derivation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not source_id or not source_kind or not claim_kind or not unit:
        raise EvidenceError("identity, source kind, claim kind and unit are required")
    if observation_status not in OBSERVATION_STATES:
        raise EvidenceError(f"unsupported observation status: {observation_status}")
    if usage_semantics is not None and usage_semantics not in USAGE_SEMANTICS:
        raise EvidenceError(f"unsupported usage semantics: {usage_semantics}")
    if aggregation_role not in AGGREGATION_ROLES:
        raise EvidenceError(f"unsupported aggregation role: {aggregation_role}")
    if scope_binding_status not in BINDING_STATES:
        raise EvidenceError(f"unsupported scope binding status: {scope_binding_status}")
    if not _SHA256.fullmatch(evidence_hash):
        raise EvidenceError("evidence_hash must be a lowercase SHA-256")
    if not isinstance(scope, dict):
        raise EvidenceError("scope must be an object")
    if claim_kind == "token_total" and usage_semantics is None:
        raise EvidenceError("token_total requires explicit usage_semantics")
    if claim_kind == "token_total" and usage_semantics == "UNKNOWN" and not (
        observation_status == "UNKNOWN" and observed_value is None
    ):
        raise EvidenceError("UNKNOWN token usage semantics must keep the observation UNKNOWN")
    if claim_kind == "token_total" and observation_status in {"OBSERVED", "INFERRED"} and not (
        _is_non_negative_number(observed_value, integer_only=True)
    ):
        raise EvidenceError("known token_total must be a non-negative integer")
    if unit == "count" and observation_status in {"OBSERVED", "INFERRED"} and not (
        _is_non_negative_number(observed_value, integer_only=True)
    ):
        raise EvidenceError("known count evidence must be a non-negative integer")
    if observation_status == "UNKNOWN" and observed_value is not None:
        raise EvidenceError("UNKNOWN evidence must carry a null observed_value")
    try:
        canonical_sha256(observed_value)
        if derivation is not None:
            canonical_sha256(derivation)
    except (TypeError, ValueError) as error:
        raise EvidenceError("evidence values must be RFC 8259 compatible JSON") from error
    normalized = normalized_scope(scope)
    if scope_binding_status == "VERIFIED" and scope_key != scope_key_for(normalized):
        raise EvidenceError("verified scope_key must be computed from normalized scope")

    envelope = {
        "schema": "harnessreceipt.evidence.v0",
        "source_id": source_id,
        "source_kind": source_kind,
        "scope_key": scope_key,
        "scope": normalized,
        "scope_binding_status": scope_binding_status,
        "claim_kind": claim_kind,
        "observed_value": observed_value,
        "unit": unit,
        "evidence_hash": evidence_hash,
        "observation_status": observation_status,
        "aggregation_role": aggregation_role,
    }
    if usage_semantics is not None:
        envelope["usage_semantics"] = usage_semantics
    if reason_code:
        envelope["reason_code"] = reason_code
    if derivation:
        envelope["derivation"] = derivation
    validation_errors = _envelope_validation_errors(envelope)
    if validation_errors:
        raise EvidenceError(f"invalid evidence envelope: {','.join(validation_errors)}")
    return envelope


def _scope_comparison(envelopes: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if any(item.get("scope_binding_status") != "VERIFIED" for item in envelopes):
        reasons.append("scope_binding_unverified")
    keys = [item.get("scope_key") for item in envelopes]
    if any(not key for key in keys):
        reasons.append("scope_key_missing")
    elif len(set(keys)) != 1:
        reasons.append("scope_key_mismatch")

    scopes = [item.get("scope") if isinstance(item.get("scope"), dict) else {} for item in envelopes]
    for field in REQUIRED_SCOPE_FIELDS:
        values = [scope.get(field) for scope in scopes]
        if any(value in (None, "") for value in values):
            reasons.append(f"{field}_missing")
        elif len({json.dumps(value, sort_keys=True) for value in values}) != 1:
            if field in {"window_start", "window_end"}:
                reason = "time_window_mismatch"
            else:
                reason = f"{field}_mismatch"
            if reason not in reasons:
                reasons.append(reason)
    return not reasons, reasons


def make_subset_relation_proof(
    subset: dict[str, Any],
    total: dict[str, Any],
    *,
    subset_member_hashes: list[str],
    total_member_hashes: list[str],
) -> dict[str, Any]:
    invalid = _invalid_envelope_result([subset, total])
    if invalid is not None:
        raise EvidenceError("relation proof requires valid evidence envelopes")
    if subset.get("aggregation_role") != "SUBSET" or total.get("aggregation_role") != "TOTAL":
        raise EvidenceError("relation proof requires SUBSET and TOTAL roles")
    if subset.get("source_id") == total.get("source_id"):
        raise EvidenceError("relation proof requires distinct sources")
    if not subset_member_hashes or not total_member_hashes:
        raise EvidenceError("relation proof requires explicit member hashes")
    if any(
        not isinstance(item, str) or not _SHA256.fullmatch(item)
        for item in subset_member_hashes + total_member_hashes
    ):
        raise EvidenceError("member hashes must be lowercase SHA-256 values")
    normalized_subset = sorted(set(subset_member_hashes))
    normalized_total = sorted(set(total_member_hashes))
    if not set(normalized_subset).issubset(normalized_total):
        raise EvidenceError("declared subset members are not contained in total members")
    comparable, reasons = _scope_comparison([subset, total])
    if not comparable:
        raise EvidenceError(f"cannot prove relation for unbound scope: {','.join(reasons)}")
    if subset.get("claim_kind") != total.get("claim_kind") or subset.get("unit") != total.get("unit"):
        raise EvidenceError("relation proof requires matching claim and unit")
    body = {
        "schema": "harnessreceipt.subset-relation.v0",
        "relation": "SUBSET_OF",
        "subset_source_id": subset.get("source_id"),
        "total_source_id": total.get("source_id"),
        "subset_evidence_hash": subset.get("evidence_hash"),
        "total_evidence_hash": total.get("evidence_hash"),
        "subset_envelope_hash": canonical_sha256(subset),
        "total_envelope_hash": canonical_sha256(total),
        "scope_key": subset.get("scope_key"),
        "claim_kind": subset.get("claim_kind"),
        "unit": subset.get("unit"),
        "subset_member_hashes": normalized_subset,
        "total_member_hashes": normalized_total,
        "subset_manifest_hash": canonical_sha256(normalized_subset),
        "total_manifest_hash": canonical_sha256(normalized_total),
    }
    body["proof_hash"] = canonical_sha256(body)
    return body


def _relation_proof_valid(
    subset: dict[str, Any], total: dict[str, Any], proof: dict[str, Any] | None
) -> bool:
    if not isinstance(proof, dict):
        return False
    expected = dict(proof)
    claimed_hash = expected.pop("proof_hash", None)
    if not _SHA256.fullmatch(str(claimed_hash or "")):
        return False
    try:
        if canonical_sha256(expected) != claimed_hash:
            return False
    except (TypeError, ValueError):
        return False
    subset_members = proof.get("subset_member_hashes")
    total_members = proof.get("total_member_hashes")
    if not isinstance(subset_members, list) or not isinstance(total_members, list):
        return False
    if not subset_members or not total_members:
        return False
    try:
        if subset_members != sorted(set(subset_members)) or total_members != sorted(set(total_members)):
            return False
        if any(
            not isinstance(item, str) or not _SHA256.fullmatch(item)
            for item in subset_members + total_members
        ):
            return False
        if not set(subset_members).issubset(total_members):
            return False
        return all(
            (
                proof.get("schema") == "harnessreceipt.subset-relation.v0",
                proof.get("relation") == "SUBSET_OF",
                proof.get("subset_source_id") == subset.get("source_id"),
                proof.get("total_source_id") == total.get("source_id"),
                proof.get("subset_evidence_hash") == subset.get("evidence_hash"),
                proof.get("total_evidence_hash") == total.get("evidence_hash"),
                proof.get("subset_envelope_hash") == canonical_sha256(subset),
                proof.get("total_envelope_hash") == canonical_sha256(total),
                proof.get("scope_key") == subset.get("scope_key") == total.get("scope_key"),
                proof.get("claim_kind") == subset.get("claim_kind") == total.get("claim_kind"),
                proof.get("unit") == subset.get("unit") == total.get("unit"),
                proof.get("subset_manifest_hash") == canonical_sha256(subset_members),
                proof.get("total_manifest_hash") == canonical_sha256(total_members),
            )
        )
    except (TypeError, ValueError):
        return False


def reconcile_observations(envelopes: Iterable[dict[str, Any]]) -> dict[str, Any]:
    items = list(envelopes)
    if len(items) < 2:
        raise EvidenceError("at least two observations are required")
    invalid = _invalid_envelope_result(items)
    if invalid is not None:
        return invalid

    source_ids = [item.get("source_id") for item in items]
    if any(not source_id for source_id in source_ids) or len(set(source_ids)) != len(source_ids):
        return {"status": "NOT_COMPARABLE", "reasons": ["source_id_missing_or_duplicate"]}

    claim_kinds = {item.get("claim_kind") for item in items}
    units = {item.get("unit") for item in items}
    if len(claim_kinds) != 1 or len(units) != 1:
        return {
            "status": "NOT_COMPARABLE",
            "reasons": ["claim_or_unit_mismatch"],
            "evidence_hashes": [item.get("evidence_hash") for item in items],
        }

    comparable, reasons = _scope_comparison(items)
    if not comparable:
        return {
            "status": "NOT_COMPARABLE",
            "reasons": reasons,
            "claim_kind": next(iter(claim_kinds)),
            "unit": next(iter(units)),
            "evidence_hashes": [item.get("evidence_hash") for item in items],
        }

    if any(
        item.get("observation_status") == "UNKNOWN" or item.get("observed_value") is None
        for item in items
    ):
        return {
            "status": "UNKNOWN",
            "reasons": sorted(
                {
                    item.get("reason_code", "source_reported_unknown")
                    for item in items
                    if item.get("observation_status") == "UNKNOWN"
                    or item.get("observed_value") is None
                }
            ),
            "claim_kind": next(iter(claim_kinds)),
            "unit": next(iter(units)),
            "evidence_hashes": [item.get("evidence_hash") for item in items],
        }

    claim_kind = next(iter(claim_kinds))
    if claim_kind == "token_total":
        semantics = {item.get("usage_semantics") for item in items}
        if "UNKNOWN" in semantics:
            return {
                "status": "UNKNOWN",
                "reasons": ["USAGE_SEMANTICS_UNKNOWN"],
                "claim_kind": claim_kind,
                "unit": next(iter(units)),
                "evidence_hashes": [item.get("evidence_hash") for item in items],
            }
        if len(semantics) != 1:
            return {
                "status": "NOT_COMPARABLE",
                "reasons": ["usage_semantics_incompatible"],
                "claim_kind": claim_kind,
                "unit": next(iter(units)),
                "evidence_hashes": [item.get("evidence_hash") for item in items],
            }
        if any(
            not _is_non_negative_number(item.get("observed_value"), integer_only=True)
            for item in items
        ):
            return {"status": "NOT_COMPARABLE", "reasons": ["invalid_token_total"]}
    try:
        canonical_values = {
            json.dumps(
                item.get("observed_value"),
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
            )
            for item in items
        }
    except (TypeError, ValueError):
        return {"status": "NOT_COMPARABLE", "reasons": ["non_json_value"]}
    if len(canonical_values) == 1:
        status = (
            "INFERRED"
            if any(item.get("observation_status") == "INFERRED" for item in items)
            else "OBSERVED"
        )
        return {
            "status": status,
            "claim_kind": next(iter(claim_kinds)),
            "unit": next(iter(units)),
            "observed_value": items[0]["observed_value"],
            "source_count": len(items),
            "evidence_hashes": [item.get("evidence_hash") for item in items],
        }

    return {
        "status": "CONTRADICTED",
        "claim_kind": next(iter(claim_kinds)),
        "unit": next(iter(units)),
        "values_by_source": {
            item["source_id"]: item.get("observed_value") for item in items
        },
        "evidence_hashes": [item.get("evidence_hash") for item in items],
    }


def reconcile_subset_total(
    subset: dict[str, Any], total: dict[str, Any], relation_proof: dict[str, Any] | None = None
) -> dict[str, Any]:
    invalid = _invalid_envelope_result([subset, total])
    if invalid is not None:
        return invalid
    if not subset.get("source_id") or subset.get("source_id") == total.get("source_id"):
        return {"status": "NOT_COMPARABLE", "reasons": ["source_id_missing_or_duplicate"]}
    if subset.get("aggregation_role") != "SUBSET" or total.get("aggregation_role") != "TOTAL":
        return {"status": "NOT_COMPARABLE", "reasons": ["aggregation_role_mismatch"]}
    if subset.get("claim_kind") != total.get("claim_kind") or subset.get("unit") != total.get("unit"):
        return {"status": "NOT_COMPARABLE", "reasons": ["claim_or_unit_mismatch"]}

    comparable, reasons = _scope_comparison([subset, total])
    if not comparable:
        return {
            "status": "NOT_COMPARABLE",
            "reasons": reasons,
            "claim_kind": subset.get("claim_kind"),
            "unit": subset.get("unit"),
        }
    if not _relation_proof_valid(subset, total, relation_proof):
        return {
            "status": "NOT_COMPARABLE",
            "reasons": ["subset_relation_unverified"],
            "claim_kind": subset.get("claim_kind"),
            "unit": subset.get("unit"),
        }
    if subset.get("claim_kind") == "token_total":
        subset_semantics = subset.get("usage_semantics")
        total_semantics = total.get("usage_semantics")
        if (
            subset_semantics not in USAGE_SEMANTICS
            or total_semantics not in USAGE_SEMANTICS
            or "UNKNOWN" in {subset_semantics, total_semantics}
        ):
            return {
                "status": "UNKNOWN",
                "reasons": ["USAGE_SEMANTICS_UNKNOWN"],
                "claim_kind": subset.get("claim_kind"),
                "unit": subset.get("unit"),
            }
        allowed_pairs = {
            ("PER_CALL", "CUMULATIVE_SNAPSHOT"),
            ("CUMULATIVE_SNAPSHOT", "CUMULATIVE_SNAPSHOT"),
        }
        if (subset_semantics, total_semantics) not in allowed_pairs:
            return {
                "status": "NOT_COMPARABLE",
                "reasons": ["usage_semantics_incompatible"],
                "claim_kind": subset.get("claim_kind"),
                "unit": subset.get("unit"),
            }
    if any(
        item.get("observation_status") == "UNKNOWN" or item.get("observed_value") is None
        for item in (subset, total)
    ):
        return {
            "status": "UNKNOWN",
            "reasons": ["source_value_unknown"],
            "claim_kind": subset.get("claim_kind"),
            "unit": subset.get("unit"),
        }

    subset_value = subset.get("observed_value")
    total_value = total.get("observed_value")
    integer_only = subset.get("claim_kind") == "token_total"
    if not all(
        _is_non_negative_number(value, integer_only=integer_only)
        for value in (subset_value, total_value)
    ):
        return {"status": "NOT_COMPARABLE", "reasons": ["non_numeric_or_negative_value"]}
    if subset_value > total_value:
        return {
            "status": "CONTRADICTED",
            "reason": "declared_subset_exceeds_total",
            "subset_value": subset_value,
            "total_value": total_value,
            "claim_kind": subset["claim_kind"],
            "unit": subset["unit"],
        }

    return {
        "status": "INFERRED",
        "reason": "arithmetic_over_explicitly_aligned_scope_and_roles",
        "claim_kind": subset["claim_kind"],
        "unit": subset["unit"],
        "subset_value": subset_value,
        "total_value": total_value,
        "coverage_ratio": round(subset_value / total_value, 6) if total_value else None,
        "unaccounted_value": total_value - subset_value,
        "evidence_hashes": [subset["evidence_hash"], total["evidence_hash"]],
        "relation_proof_hash": relation_proof["proof_hash"],
    }


def usage_envelope_from_records(
    records: list[dict[str, Any]],
    *,
    usage_semantics: str,
    source_id: str,
    source_kind: str,
    scope_key: str | None,
    scope: dict[str, Any],
    evidence_hash: str,
    aggregation_role: str = "SUBSET",
) -> dict[str, Any]:
    if usage_semantics not in USAGE_SEMANTICS:
        raise EvidenceError(f"unsupported usage semantics: {usage_semantics}")

    if usage_semantics == "UNKNOWN":
        return make_envelope(
            source_id=source_id,
            source_kind=source_kind,
            scope_key=scope_key,
            scope=scope,
            claim_kind="token_total",
            observed_value=None,
            unit="tokens",
            evidence_hash=evidence_hash,
            observation_status="UNKNOWN",
            usage_semantics=usage_semantics,
            aggregation_role=aggregation_role,
            scope_binding_status="VERIFIED",
            reason_code="USAGE_SEMANTICS_UNKNOWN",
            derivation={"record_count": len(records), "operation": "none"},
        )

    if not records:
        raise EvidenceError("usage records are required")

    if usage_semantics == "PER_CALL":
        by_call: dict[str, int] = {}
        for record in records:
            call_id = record.get("call_id")
            value = record.get("total_tokens")
            if (
                not call_id
                or not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise EvidenceError("PER_CALL records require call_id and non-negative total_tokens")
            if call_id in by_call and by_call[call_id] != value:
                return make_envelope(
                    source_id=source_id,
                    source_kind=source_kind,
                    scope_key=scope_key,
                    scope=scope,
                    claim_kind="token_total",
                    observed_value=None,
                    unit="tokens",
                    evidence_hash=evidence_hash,
                    observation_status="UNKNOWN",
                    usage_semantics=usage_semantics,
                    aggregation_role=aggregation_role,
                    scope_binding_status="VERIFIED",
                    reason_code="DUPLICATE_CALL_CONFLICT",
                    derivation={"record_count": len(records), "operation": "none"},
                )
            by_call[call_id] = value
        value = sum(by_call.values())
        derivation = {
            "operation": "sum_distinct_calls",
            "record_count": len(records),
            "distinct_call_count": len(by_call),
        }
    else:
        by_sequence: dict[int, int] = {}
        for record in records:
            sequence = record.get("sequence")
            value = record.get("total_tokens")
            if (
                not isinstance(sequence, int)
                or isinstance(sequence, bool)
                or sequence < 0
                or not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                raise EvidenceError(
                    "CUMULATIVE_SNAPSHOT records require integer sequence and non-negative total_tokens"
                )
            if sequence in by_sequence and by_sequence[sequence] != value:
                return make_envelope(
                    source_id=source_id,
                    source_kind=source_kind,
                    scope_key=scope_key,
                    scope=scope,
                    claim_kind="token_total",
                    observed_value=None,
                    unit="tokens",
                    evidence_hash=evidence_hash,
                    observation_status="UNKNOWN",
                    usage_semantics=usage_semantics,
                    aggregation_role=aggregation_role,
                    scope_binding_status="VERIFIED",
                    reason_code="DUPLICATE_SNAPSHOT_CONFLICT",
                    derivation={"record_count": len(records), "operation": "none"},
                )
            by_sequence[sequence] = value
        ordered = sorted(by_sequence.items())
        if any(current < previous for (_, previous), (_, current) in zip(ordered, ordered[1:])):
            return make_envelope(
                source_id=source_id,
                source_kind=source_kind,
                scope_key=scope_key,
                scope=scope,
                claim_kind="token_total",
                observed_value=None,
                unit="tokens",
                evidence_hash=evidence_hash,
                observation_status="UNKNOWN",
                usage_semantics=usage_semantics,
                aggregation_role=aggregation_role,
                scope_binding_status="VERIFIED",
                reason_code="CUMULATIVE_COUNTER_DECREASE",
                derivation={"record_count": len(records), "operation": "none"},
            )
        value = ordered[-1][1]
        derivation = {
            "operation": "take_last_ordered_snapshot",
            "record_count": len(records),
            "distinct_snapshot_count": len(ordered),
            "last_sequence": ordered[-1][0],
        }

    return make_envelope(
        source_id=source_id,
        source_kind=source_kind,
        scope_key=scope_key,
        scope=scope,
        claim_kind="token_total",
        observed_value=value,
        unit="tokens",
        evidence_hash=evidence_hash,
        observation_status="OBSERVED",
        usage_semantics=usage_semantics,
        aggregation_role=aggregation_role,
        scope_binding_status="VERIFIED",
        derivation=derivation,
    )
