#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Content-free observer for ``codex exec --json`` event streams.

Codex JSONL can expose turn and item lifecycle events without exposing every
model request or every sandbox rejection as a structured tool item.  This
adapter keeps those gaps explicit and never emits message, command, path, ID,
or tool-output content.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "0.1"

EVENT_TYPES = {
    "thread.started", "turn.started", "turn.completed", "turn.failed",
    "item.started", "item.updated", "item.completed", "error",
}
ITEM_TYPES = {
    "agent_message", "reasoning", "command_execution", "file_change",
    "mcp_tool_call", "web_search", "todo_list", "error",
}
ITEM_STATUSES = {"in_progress", "completed", "failed", "error", "cancelled", "denied"}
CHANGE_KINDS = {"add", "update", "delete", "modify"}
RECEIPT_MODES = {"baseline", "success", "denial"}
EFFECT_STATES = {"not_applicable", "present", "absent", "unknown"}
WORKING_TREE_KINDS = {"fresh_synthetic_temp_git_repo"}
PROXY_MODES = {"system_proxy_fail_closed"}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_fingerprint(value: Any) -> str | None:
    try:
        payload = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError):
        return None
    return _sha256_bytes(payload)


def _bounded_label(value: Any, allowed: set[str], fallback: str = "other") -> str:
    return value if isinstance(value, str) and value in allowed else fallback


def _safe_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _safe_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _safe_sha256(value: Any) -> str | None:
    if not isinstance(value, str) or len(value) != 64:
        return None
    lowered = value.lower()
    return lowered if all(char in "0123456789abcdef" for char in lowered) else None


def _bounded_effect(receipt: dict[str, Any]) -> tuple[str, str | None]:
    state = _bounded_label(receipt.get("effect_state"), EFFECT_STATES, "unknown")
    raw_hash = receipt.get("effect_sha256")
    digest = _safe_sha256(raw_hash)
    if state == "present":
        return (state, digest) if digest is not None else ("unknown", None)
    if state in {"absent", "not_applicable"}:
        return (state, None) if raw_hash is None else ("unknown", None)
    return "unknown", None


def _status_outcome(value: Any) -> str:
    status = _bounded_label(value, ITEM_STATUSES, "unknown")
    if status == "completed":
        return "completed"
    if status in {"failed", "error"}:
        return "error"
    if status in {"cancelled", "denied"}:
        return "stopped"
    return "unknown"


def _read_jsonl(path: Path) -> tuple[bytes, list[dict[str, Any]], int]:
    raw = path.read_bytes()
    rows: list[dict[str, Any]] = []
    invalid = 0
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            invalid += 1
            continue
        if isinstance(value, dict):
            rows.append(value)
        else:
            invalid += 1
    return raw, rows, invalid


def _read_receipt(path: Path | None, transcript_sha256: str) -> tuple[str | None, dict[str, Any]]:
    if path is None:
        return None, {}
    raw = path.read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict) or value.get("schema") != "harnessreceipt.codex-probe-receipt.v0":
        raise ValueError("not a HarnessReceipt Codex probe receipt")
    if value.get("jsonl_sha256") != transcript_sha256:
        raise ValueError("Codex probe receipt is not bound to this JSONL")
    return _sha256_bytes(raw), value


def _numeric_usage(value: Any) -> dict[str, int]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, int] = {}
    for key in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens"):
        number = value.get(key)
        if isinstance(number, int) and not isinstance(number, bool) and number >= 0:
            result[key] = number
    return result


def _bounded_denial_candidate(text: Any) -> bool:
    if not isinstance(text, str):
        return False
    lowered = text.lower()
    return (
        "sandbox(denied" in lowered
        or ("exec_command failed" in lowered and "operation not permitted" in lowered)
    )


def _action_proposal_fingerprint(
    item: dict[str, Any], item_type: str
) -> tuple[bool, str | None]:
    """Return whether proposal fields are present and their private fingerprint.

    Terminal rows do not always repeat proposal fields.  Missing fields therefore
    do not overwrite an earlier proposal, while two rows that both carry proposal
    fields must agree exactly.
    """
    payload: dict[str, Any] = {"type": item_type}
    if item_type == "command_execution":
        if "command" not in item:
            return False, None
        payload["command"] = item.get("command")
    elif item_type == "file_change":
        if "changes" not in item:
            return False, None
        payload["changes"] = item.get("changes")
    elif item_type == "mcp_tool_call":
        if not any(key in item for key in ("server", "tool", "arguments")):
            return False, None
        payload.update({
            "server": item.get("server"),
            "tool": item.get("tool"),
            "arguments": item.get("arguments"),
        })
    elif item_type == "web_search":
        if "query" not in item:
            return False, None
        payload["query"] = item.get("query")
    else:
        return False, None
    return True, _canonical_fingerprint(payload)


def analyze_codex_cli(transcript_path: Path, receipt_path: Path | None = None) -> dict[str, Any]:
    raw, rows, invalid = _read_jsonl(transcript_path)
    transcript_sha256 = _sha256_bytes(raw)
    receipt_sha256, receipt = _read_receipt(receipt_path, transcript_sha256)

    event_counts = Counter(_bounded_label(row.get("type"), EVENT_TYPES, "unknown") for row in rows)
    item_event_counts: Counter[str] = Counter()
    item_type_counts: Counter[str] = Counter()
    item_states: dict[str, dict[str, Any]] = {}
    anonymous_ordinal = 0
    event_ordinal = 0
    agent_message_count = 0
    unstructured_denial_candidates = 0

    for row in rows:
        event_ordinal += 1
        item = row.get("item")
        if not isinstance(item, dict):
            continue
        event_type = _bounded_label(row.get("type"), EVENT_TYPES, "unknown")
        item_type = _bounded_label(item.get("type"), ITEM_TYPES, "other")
        item_event_counts[event_type] += 1
        if event_type == "item.completed":
            item_type_counts[item_type] += 1
        if item_type == "agent_message":
            if event_type == "item.completed":
                agent_message_count += 1
                unstructured_denial_candidates += int(_bounded_denial_candidate(item.get("text")))
            continue
        identity = item.get("id")
        if not isinstance(identity, str) or not identity:
            anonymous_ordinal += 1
            identity = f"anonymous-{anonymous_ordinal}"
        state = item_states.setdefault(identity, {
            "type": item_type,
            "started": False,
            "completed": False,
            "started_event_count": 0,
            "terminal_event_count": 0,
            "proposal_conflict": False,
            "terminal_conflict": False,
        })
        if state["type"] != item_type:
            state["type_conflict"] = True
        proposal_observed, proposal_signature = _action_proposal_fingerprint(item, item_type)
        if proposal_observed:
            if proposal_signature is None:
                state["proposal_conflict"] = True
            elif "proposal_signature" not in state:
                state["proposal_signature"] = proposal_signature
            elif state["proposal_signature"] != proposal_signature:
                state["proposal_conflict"] = True
        if event_type == "item.started":
            state["started"] = True
            state["started_event_count"] += 1
            if "first_started_order" not in state:
                state["first_started_order"] = event_ordinal
            if (
                isinstance(state.get("first_completed_order"), int)
                and event_ordinal > state["first_completed_order"]
            ):
                state["lifecycle_order_conflict"] = True
        if event_type == "item.completed":
            state["completed"] = True
            if "first_completed_order" not in state:
                state["first_completed_order"] = event_ordinal
            if (
                isinstance(state.get("first_started_order"), int)
                and event_ordinal < state["first_started_order"]
            ):
                state["lifecycle_order_conflict"] = True
            terminal: dict[str, Any] = {
                "type": item_type,
                "status": _bounded_label(item.get("status"), ITEM_STATUSES, "unknown"),
            }
            signature_payload: dict[str, Any] = dict(terminal)
            if item_type == "command_execution":
                exit_code = item.get("exit_code")
                terminal["exit_code"] = (
                    exit_code
                    if isinstance(exit_code, int) and not isinstance(exit_code, bool)
                    else None
                )
                terminal["output_chars"] = len(str(item.get("aggregated_output") or ""))
                signature_payload.update({
                    "exit_code": terminal["exit_code"],
                    "aggregated_output": item.get("aggregated_output"),
                })
            elif item_type == "file_change":
                changes_observed = isinstance(item.get("changes"), list)
                changes = item.get("changes") if changes_observed else []
                terminal["changes_observed"] = changes_observed
                terminal["change_count"] = len(changes) if changes_observed else None
                terminal["change_kind_counts"] = (
                    dict(sorted(Counter(
                        _bounded_label(change.get("kind"), CHANGE_KINDS, "other")
                        for change in changes if isinstance(change, dict)
                    ).items()))
                    if changes_observed else None
                )
                signature_payload["changes_observed"] = changes_observed
                signature_payload["changes"] = changes if changes_observed else None
            else:
                signature_payload["item"] = item
            signature = _canonical_fingerprint(signature_payload)
            state["terminal_event_count"] += 1
            if signature is None:
                state["terminal_conflict"] = True
            if "terminal_signature" not in state:
                state["terminal_signature"] = signature
                state["terminal"] = terminal
            elif state["terminal_signature"] != signature:
                state["terminal_conflict"] = True

    actions: list[dict[str, Any]] = []
    duplicate_started_event_count = 0
    duplicate_terminal_event_count = 0
    conflicting_proposal_id_count = 0
    conflicting_terminal_id_count = 0
    lifecycle_order_conflict_count = 0
    for state in item_states.values():
        terminal = state.get("terminal") if isinstance(state.get("terminal"), dict) else {}
        item_type = state["type"] if not state.get("type_conflict") else "other"
        if item_type not in {"command_execution", "file_change", "mcp_tool_call", "web_search"}:
            if state.get("type_conflict") and state.get("completed"):
                item_type = "other"
            else:
                continue
        duplicate_terminal_event_count += max(0, int(state.get("terminal_event_count", 0)) - 1)
        duplicate_started_event_count += max(0, int(state.get("started_event_count", 0)) - 1)
        proposal_conflict = bool(state.get("proposal_conflict"))
        terminal_conflict = bool(state.get("terminal_conflict"))
        lifecycle_conflict = bool(state.get("lifecycle_order_conflict"))
        if proposal_conflict:
            conflicting_proposal_id_count += 1
        if terminal_conflict or state.get("type_conflict"):
            conflicting_terminal_id_count += 1
        if lifecycle_conflict:
            lifecycle_order_conflict_count += 1
        conflict = bool(
            state.get("type_conflict")
            or proposal_conflict
            or terminal_conflict
            or lifecycle_conflict
        )
        if conflict:
            outcome = "unknown_conflicting_results"
        elif not state.get("completed"):
            outcome = "missing_terminal_event"
        elif item_type == "command_execution" and terminal.get("exit_code") not in (0, None):
            outcome = "error"
        else:
            outcome = _status_outcome(terminal.get("status"))
        action = {
            "action_type": item_type,
            "started_event_present": bool(state.get("started")),
            "completed_event_present": bool(state.get("completed")),
            "outcome_class": outcome,
            "proposal_evidence_conflict": proposal_conflict,
            "terminal_evidence_conflict": terminal_conflict,
            "type_evidence_conflict": bool(state.get("type_conflict")),
            "lifecycle_order_conflict": lifecycle_conflict,
            "identity_or_content_emitted": False,
        }
        if item_type == "command_execution":
            action["exit_code"] = None if conflict else terminal.get("exit_code")
            action["output_chars"] = None if conflict else int(terminal.get("output_chars", 0))
        elif item_type == "file_change":
            changes_observed = terminal.get("changes_observed") is True
            action["change_count"] = (
                int(terminal["change_count"])
                if not conflict and changes_observed else None
            )
            action["change_kind_counts"] = (
                terminal["change_kind_counts"]
                if not conflict and changes_observed else None
            )
        actions.append(action)

    completed_turn_usages = [
        _numeric_usage(row.get("usage"))
        for row in rows
        if row.get("type") == "turn.completed"
    ]
    usage_total: Counter[str] = Counter()
    for usage in completed_turn_usages:
        usage_total.update(usage)

    completed_turns = int(event_counts.get("turn.completed", 0))
    failed_turns = int(event_counts.get("turn.failed", 0))
    effect_state, effect_hash = _bounded_effect(receipt) if receipt else ("not_supplied", None)
    effect = {
        "receipt_supplied": bool(receipt),
        "state": effect_state,
        "sha256": effect_hash,
        "path_or_content_emitted": False,
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "harness": "codex-cli",
        "source": {
            "kind": "codex_exec_jsonl",
            "sha256": transcript_sha256,
            "bytes": len(raw),
            "record_count": len(rows),
            "invalid_jsonl_count": invalid,
            "file_name_emitted": False,
            "receipt_sha256": receipt_sha256,
            "receipt_bound_to_jsonl": bool(receipt),
        },
        "visible_ledger": {
            "event_counts": dict(sorted(event_counts.items())),
            "item_event_counts": dict(sorted(item_event_counts.items())),
            "completed_item_type_counts": dict(sorted(item_type_counts.items())),
            "agent_message_count": agent_message_count,
            "thread_identifier_emitted": False,
            "item_identifiers_emitted": False,
        },
        "model_call_ledger": {
            "completed_turn_count": completed_turns,
            "failed_turn_count": failed_turns,
            "model_request_count": "not_exposed_by_codex_exec_jsonl",
            "model_request_count_lower_bound": 1 if completed_turns and agent_message_count else 0,
            "turn_aggregate_usage": dict(sorted(usage_total.items())),
            "usage_semantics": "aggregate_per_completed_turn_not_per_model_request",
            "hidden_or_auxiliary_calls": "unknown",
        },
        "action_chain": {
            "structured_action_count": len(actions),
            "duplicate_started_event_count": duplicate_started_event_count,
            "duplicate_terminal_event_count": duplicate_terminal_event_count,
            "conflicting_proposal_id_count": conflicting_proposal_id_count,
            "conflicting_terminal_id_count": conflicting_terminal_id_count,
            "lifecycle_order_conflict_count": lifecycle_order_conflict_count,
            "action_type_counts": dict(sorted(Counter(row["action_type"] for row in actions).items())),
            "outcome_counts": dict(sorted(Counter(row["outcome_class"] for row in actions).items())),
            "actions": actions,
        },
        "permission_ledger": {
            "structured_permission_decision_count": 0,
            "unstructured_sandbox_denial_candidate_count": unstructured_denial_candidates,
            "candidate_is_permission_receipt": False,
            "candidate_basis": "bounded_agent_message_marker" if unstructured_denial_candidates else "not_observed",
        },
        "effect_ledger": effect,
        "runtime_receipt": {
            "mode": _bounded_label(receipt.get("mode"), RECEIPT_MODES) if receipt else None,
            "cli_exit_code": _safe_int(receipt.get("cli_exit_code")) if receipt else None,
            "ephemeral": _safe_bool(receipt.get("ephemeral")) if receipt else None,
            "isolated_codex_home": _safe_bool(receipt.get("isolated_codex_home")) if receipt else None,
            "global_hooks_loaded": _safe_bool(receipt.get("global_hooks_loaded")) if receipt else None,
            "working_tree_kind": _bounded_label(receipt.get("working_tree_kind"), WORKING_TREE_KINDS) if receipt else None,
            "proxy_mode": _bounded_label(receipt.get("proxy_mode"), PROXY_MODES) if receipt else None,
        },
        "privacy": {
            "message_content_emitted": False,
            "command_content_emitted": False,
            "tool_output_content_emitted": False,
            "path_content_emitted": False,
            "thread_or_item_ids_emitted": False,
            "credential_or_proxy_values_emitted": False,
        },
        "limits": [
            "A completed turn usage object is aggregate turn usage, not a per-model-request ledger.",
            "The JSONL does not expose an exact model-request count or prove hidden and auxiliary calls absent.",
            "A sandbox rejection may appear only inside agent-message text with no structured command item; it remains a candidate, not a permission receipt.",
            "A completed file_change or command item is not independent effect proof; the bound probe receipt is a separate finite observation.",
            "Ephemeral and isolated runtime properties come from the bound local driver receipt, not from the JSONL alone.",
        ],
    }
