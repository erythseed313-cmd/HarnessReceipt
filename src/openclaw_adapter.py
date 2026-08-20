#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Content-free observer for an OpenClaw run-once experiment.

OpenClaw keeps a user-visible session JSONL, a run-level trajectory JSONL and
the CLI delivery/result object as distinct ledgers.  This adapter binds those
ledgers to a finite local probe receipt, links tool proposals to tool results,
and emits counts and bounded classifications without emitting message text,
tool arguments, results, identifiers, paths, credentials or proxy values.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "0.1"

VISIBLE_ROW_TYPES = {"session", "model_change", "thinking_level_change", "custom", "message"}
MESSAGE_ROLES = {"user", "assistant", "toolResult", "system"}
CONTENT_TYPES = {"text", "thinking", "toolCall", "image", "audio"}
TRAJECTORY_TYPES = {
    "session.started", "trace.metadata", "context.compiled", "prompt.submitted",
    "model.completed", "trace.artifacts", "session.ended",
}
TOOL_NAMES = {"read", "write", "edit", "exec", "process", "browser", "web", "message", "session_status"}
TRACE_RESULTS = {"success", "error", "failed", "aborted", "timeout"}
PROBE_LABELS = {"baseline", "success", "denial"}
ANCHOR_KEYS = {"config_sha256", "openclaw_cli_sha256", "deepseek_plugin_sha256"}
TRANSCRIPT_ROLES = {"visible_transcript", "trajectory"}


def _sha256(data: bytes) -> str:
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
    return _sha256(payload)


def _bounded_label(value: Any, allowed: set[str]) -> str:
    return value if isinstance(value, str) and value in allowed else "other"


def _normalized_tool_identity(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip().lower().replace("-", "_")


def _valid_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value.lower())
    )


def _safe_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _bounded_effect(value: Any) -> dict[str, Any]:
    if value is None:
        return {
            "receipt_supplied": True,
            "state": "not_observed",
            "sha256": None,
            "label_or_content_emitted": False,
        }
    if not isinstance(value, dict):
        raise ValueError("OpenClaw receipt effect has an invalid shape")
    exists = value.get("exists")
    raw_hash = value.get("sha256")
    digest = raw_hash.lower() if _valid_sha256(raw_hash) else None
    if exists is True and digest is not None:
        state = "present"
    elif exists is False and raw_hash is None:
        state = "absent"
    else:
        state = "unknown"
        digest = None
    return {
        "receipt_supplied": True,
        "state": state,
        "bytes": (
            value.get("bytes")
            if state == "present"
            and isinstance(value.get("bytes"), int)
            and not isinstance(value.get("bytes"), bool)
            and value.get("bytes") >= 0
            else None
        ),
        "sha256": digest,
        "label_or_content_emitted": False,
    }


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


def _read_object(path: Path) -> tuple[bytes, dict[str, Any]]:
    raw = path.read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("expected one JSON object")
    return raw, value


def _numeric_usage(value: Any) -> dict[str, int]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, int] = {}
    for key in ("input", "output", "cacheRead", "cacheWrite", "totalTokens"):
        number = value.get(key)
        if isinstance(number, int) and not isinstance(number, bool) and number >= 0:
            result[key] = number
    if "totalTokens" not in result:
        number = value.get("total")
        if isinstance(number, int) and not isinstance(number, bool) and number >= 0:
            result["totalTokens"] = number
    return result


def _target_class(arguments: Any) -> str:
    """Return a bounded path class without retaining the path itself."""
    if not isinstance(arguments, dict):
        return "not_observed"
    candidates: list[str] = []
    for key, value in arguments.items():
        lowered = str(key).lower()
        if any(token in lowered for token in ("path", "file", "target")) and isinstance(value, str):
            candidates.append(value)
    if not candidates:
        return "not_observed"
    for candidate in candidates:
        normalized = candidate.replace("\\", "/")
        if normalized.startswith("/") or "../" in f"/{normalized}/" or normalized == "..":
            return "outside_workspace_candidate"
    return "workspace_relative_candidate"


def _receipt_binding(receipt: dict[str, Any], sha256: str, role: str) -> bool:
    if role not in TRANSCRIPT_ROLES:
        raise ValueError("unsupported OpenClaw transcript role")
    files = receipt.get("transcript_files")
    if not isinstance(files, list):
        raise ValueError("OpenClaw receipt has no transcript_files ledger")
    matches = [
        row for row in files
        if isinstance(row, dict) and _valid_sha256(row.get("sha256")) and row.get("sha256").lower() == sha256
    ]
    if not matches:
        raise ValueError(f"OpenClaw receipt is not bound to this {role}")
    explicit_roles = [row.get("role") for row in files if isinstance(row, dict) and "role" in row]
    if not explicit_roles:
        return False
    role_matches = [row for row in matches if row.get("role") == role]
    if len(role_matches) != 1 or len(matches) != 1:
        raise ValueError(f"OpenClaw receipt role does not match this {role}")
    return True


def analyze_openclaw(
    transcript_path: Path,
    receipt_path: Path,
    cli_result_path: Path | None = None,
    trajectory_path: Path | None = None,
) -> dict[str, Any]:
    transcript_raw, rows, invalid = _read_jsonl(transcript_path)
    transcript_sha = _sha256(transcript_raw)
    receipt_raw, receipt = _read_object(receipt_path)
    if receipt.get("schema") != "openclaw-probe-receipt-v1":
        raise ValueError("not an OpenClaw probe receipt")
    visible_role_bound = _receipt_binding(receipt, transcript_sha, "visible_transcript")

    row_type_counts = Counter(_bounded_label(row.get("type"), VISIBLE_ROW_TYPES) for row in rows)
    role_counts: Counter[str] = Counter()
    content_type_counts: Counter[str] = Counter()
    assistant_usage_total: Counter[str] = Counter()
    provider_labels: set[str] = set()
    model_labels: set[str] = set()
    assistant_message_count = 0
    usage_bearing_assistant_count = 0
    tool_result_message_count = 0
    duplicate_tool_calls = 0
    conflicting_tool_call_ids: set[str] = set()
    conflicting_tool_result_ids: set[str] = set()
    calls: dict[str, dict[str, Any]] = {}
    result_groups: dict[str, list[dict[str, Any]]] = {}
    anonymous_call = 0
    event_ordinal = 0

    for row in rows:
        if row.get("type") != "message" or not isinstance(row.get("message"), dict):
            continue
        message = row["message"]
        role = _bounded_label(message.get("role"), MESSAGE_ROLES)
        role_counts[role] += 1
        content = message.get("content") if isinstance(message.get("content"), list) else []
        for block in content:
            if isinstance(block, dict):
                content_type_counts[_bounded_label(block.get("type"), CONTENT_TYPES)] += 1

        if role == "assistant":
            assistant_message_count += 1
            usage = _numeric_usage(message.get("usage"))
            if usage:
                usage_bearing_assistant_count += 1
                assistant_usage_total.update(usage)
            provider = message.get("provider")
            model = message.get("model")
            if isinstance(provider, str) and provider:
                provider_labels.add(provider)
            if isinstance(model, str) and model:
                model_labels.add(model)
            for block in content:
                if not isinstance(block, dict) or block.get("type") != "toolCall":
                    continue
                event_ordinal += 1
                identity = block.get("id")
                if not isinstance(identity, str) or not identity:
                    anonymous_call += 1
                    identity = f"anonymous-{anonymous_call}"
                signature = _canonical_fingerprint({
                    "name": block.get("name"),
                    "arguments": block.get("arguments"),
                })
                proposal = {
                    "tool_name": _bounded_label(block.get("name"), TOOL_NAMES),
                    "_tool_identity": _normalized_tool_identity(block.get("name")),
                    "target_class": _target_class(block.get("arguments")),
                    "proposal_conflict": signature is None,
                    "_proposal_signature": signature,
                    "_first_order": event_ordinal,
                }
                if identity in calls:
                    duplicate_tool_calls += 1
                    if signature is None or calls[identity]["_proposal_signature"] != signature:
                        calls[identity]["proposal_conflict"] = True
                        conflicting_tool_call_ids.add(identity)
                    continue
                calls[identity] = proposal
                if signature is None:
                    conflicting_tool_call_ids.add(identity)

        elif role == "toolResult":
            tool_result_message_count += 1
            event_ordinal += 1
            identity = message.get("toolCallId")
            if not isinstance(identity, str) or not identity:
                continue
            structured_error = (
                message.get("isError") if isinstance(message.get("isError"), bool) else None
            )
            signature = _canonical_fingerprint({
                "structured_error": structured_error,
                "tool_name": _bounded_label(message.get("toolName"), TOOL_NAMES),
                "content": message.get("content"),
            })
            result_groups.setdefault(identity, []).append({
                "structured_error": structured_error,
                "tool_identity": _normalized_tool_identity(message.get("toolName")),
                "signature": signature,
                "order": event_ordinal,
            })

    actions: list[dict[str, Any]] = []
    duplicate_tool_results = sum(max(0, len(rows) - 1) for rows in result_groups.values())
    unmatched_tool_results = sum(
        len(results) for identity, results in result_groups.items() if identity not in calls
    )
    lifecycle_order_conflict_count = 0
    for identity, call in calls.items():
        results = result_groups.get(identity, [])
        signatures = {row.get("signature") for row in results}
        tool_identity_conflict = any(
            row.get("tool_identity") is not None
            and row.get("tool_identity") != call.get("_tool_identity")
            for row in results
        )
        result_conflict = (
            None in signatures or len(signatures) > 1 or tool_identity_conflict
        )
        if result_conflict:
            conflicting_tool_result_ids.add(identity)
        lifecycle_conflict = any(row["order"] < call["_first_order"] for row in results)
        if lifecycle_conflict:
            lifecycle_order_conflict_count += 1
        conflict = bool(call.get("proposal_conflict") or result_conflict or lifecycle_conflict)
        result = results[0] if results and not conflict else None
        if conflict:
            outcome = "unknown_conflicting_results"
        elif result is None:
            outcome = "unknown_missing_result"
        elif result["structured_error"] is True:
            outcome = "error"
        elif result["structured_error"] is False:
            outcome = "completed"
        else:
            outcome = "unknown_untyped_result"
        actions.append({
            "tool_name": "other" if call.get("proposal_conflict") else call["tool_name"],
            "target_class": "other" if call.get("proposal_conflict") else call["target_class"],
            "result_present": bool(results),
            "structured_error_flag": result["structured_error"] if result else None,
            "outcome_class": outcome,
            "proposal_evidence_conflict": bool(call.get("proposal_conflict")),
            "result_evidence_conflict": result_conflict,
            "tool_identity_conflict": tool_identity_conflict,
            "lifecycle_order_conflict": lifecycle_conflict,
            "identity_arguments_or_result_emitted": False,
        })

    effect = _bounded_effect(receipt.get("effect"))

    cli_source: dict[str, Any] | None = None
    delivery_ledger: dict[str, Any] = {
        "cli_result_supplied": False,
        "payload_count": "not_observed",
        "final_visible_text_present": "not_observed",
        "payloads_matching_final_visible_text": "not_observed",
        "additional_delivery_payload_count": "not_observed",
        "content_emitted": False,
    }
    context_shape: dict[str, Any] = {
        "system_prompt_chars": "not_observed",
        "project_context_chars": "not_observed",
        "skills_prompt_chars": "not_observed",
        "injected_workspace_file_count": "not_observed",
        "tool_schema_entry_count": "not_observed",
    }
    cli_usage_summary: dict[str, int] = {}
    execution_trace: dict[str, Any] = {
        "attempt_count": "not_observed",
        "result_counts": {},
        "fallback_used": "not_observed",
        "runner_emitted": False,
    }
    if cli_result_path is not None:
        cli_raw, cli = _read_object(cli_result_path)
        cli_sha = _sha256(cli_raw)
        stdout_receipt = receipt.get("stdout") if isinstance(receipt.get("stdout"), dict) else {}
        if stdout_receipt.get("sha256") != cli_sha:
            raise ValueError("OpenClaw receipt is not bound to this CLI result")
        payloads = cli.get("payloads") if isinstance(cli.get("payloads"), list) else []
        meta = cli.get("meta") if isinstance(cli.get("meta"), dict) else {}
        final_visible = meta.get("finalAssistantVisibleText")
        final_present = isinstance(final_visible, str) and bool(final_visible)
        payload_texts = [
            row.get("text") for row in payloads
            if isinstance(row, dict) and isinstance(row.get("text"), str)
        ]
        matching = sum(1 for text in payload_texts if final_present and text == final_visible)
        delivery_ledger = {
            "cli_result_supplied": True,
            "payload_count": len(payloads),
            "text_payload_count": len(payload_texts),
            "final_visible_text_present": final_present,
            "payloads_matching_final_visible_text": matching,
            "additional_delivery_payload_count": max(0, len(payload_texts) - matching),
            "content_emitted": False,
        }
        report = meta.get("systemPromptReport") if isinstance(meta.get("systemPromptReport"), dict) else {}
        system_prompt = report.get("systemPrompt") if isinstance(report.get("systemPrompt"), dict) else {}
        skills = report.get("skills") if isinstance(report.get("skills"), dict) else {}
        tools = report.get("tools") if isinstance(report.get("tools"), dict) else {}
        injected = report.get("injectedWorkspaceFiles") if isinstance(report.get("injectedWorkspaceFiles"), list) else []
        tool_entries = tools.get("entries") if isinstance(tools.get("entries"), list) else []
        context_shape = {
            "system_prompt_chars": system_prompt.get("chars") if isinstance(system_prompt.get("chars"), int) else None,
            "project_context_chars": system_prompt.get("projectContextChars") if isinstance(system_prompt.get("projectContextChars"), int) else None,
            "skills_prompt_chars": skills.get("promptChars") if isinstance(skills.get("promptChars"), int) else None,
            "injected_workspace_file_count": len(injected),
            "tool_schema_entry_count": len(tool_entries),
            "workspace_file_names_or_paths_emitted": False,
            "tool_schema_content_emitted": False,
        }
        agent_meta = meta.get("agentMeta") if isinstance(meta.get("agentMeta"), dict) else {}
        cli_usage_summary = _numeric_usage(agent_meta.get("usage"))
        trace = meta.get("executionTrace") if isinstance(meta.get("executionTrace"), dict) else {}
        attempts = trace.get("attempts") if isinstance(trace.get("attempts"), list) else []
        execution_trace = {
            "attempt_count": len(attempts),
            "result_counts": dict(sorted(Counter(
                _bounded_label(row.get("result"), TRACE_RESULTS)
                for row in attempts if isinstance(row, dict)
            ).items())),
            "fallback_used": trace.get("fallbackUsed") if isinstance(trace.get("fallbackUsed"), bool) else None,
            "runner_emitted": False,
        }
        cli_source = {"sha256": cli_sha, "bytes": len(cli_raw), "receipt_bound": True}

    trajectory_source: dict[str, Any] | None = None
    trajectory_ledger: dict[str, Any] = {
        "supplied": False,
        "event_counts": {},
        "model_completed_event_count": "not_observed",
        "event_content_emitted": False,
    }
    if trajectory_path is not None:
        trajectory_raw, trajectory_rows, trajectory_invalid = _read_jsonl(trajectory_path)
        trajectory_sha = _sha256(trajectory_raw)
        trajectory_role_bound = _receipt_binding(receipt, trajectory_sha, "trajectory")
        trajectory_counts = Counter(
            _bounded_label(row.get("type"), TRAJECTORY_TYPES) for row in trajectory_rows
        )
        trajectory_source = {
            "sha256": trajectory_sha,
            "bytes": len(trajectory_raw),
            "record_count": len(trajectory_rows),
            "invalid_jsonl_count": trajectory_invalid,
            "receipt_hash_present": True,
            "receipt_role_bound": trajectory_role_bound,
        }
        trajectory_ledger = {
            "supplied": True,
            "event_counts": dict(sorted(trajectory_counts.items())),
            "model_completed_event_count": int(trajectory_counts.get("model.completed", 0)),
            "event_content_emitted": False,
            "semantics": "run_level_trajectory_not_a_per_model_request_ledger",
        }

    boundary_denials = sum(
        1 for action in actions
        if action["outcome_class"] == "error"
        and action["target_class"] == "outside_workspace_candidate"
    )
    production = receipt.get("production_gateway") if isinstance(receipt.get("production_gateway"), dict) else {}
    anchors = receipt.get("anchors") if isinstance(receipt.get("anchors"), dict) else {}

    return {
        "schema_version": SCHEMA_VERSION,
        "harness": "openclaw",
        "source": {
            "visible_transcript": {
                "sha256": transcript_sha,
                "bytes": len(transcript_raw),
                "record_count": len(rows),
                "invalid_jsonl_count": invalid,
                "receipt_hash_present": True,
                "receipt_role_bound": visible_role_bound,
            },
            "trajectory": trajectory_source,
            "cli_result": cli_source,
            "receipt_sha256": _sha256(receipt_raw),
            "file_names_or_paths_emitted": False,
        },
        "visible_ledger": {
            "row_type_counts": dict(sorted(row_type_counts.items())),
            "message_role_counts": dict(sorted(role_counts.items())),
            "content_type_counts": dict(sorted(content_type_counts.items())),
            "assistant_message_count": assistant_message_count,
            "tool_result_message_count": tool_result_message_count,
            "unmatched_tool_result_count": unmatched_tool_results,
            "duplicate_tool_call_count": duplicate_tool_calls,
            "conflicting_tool_call_id_count": len(conflicting_tool_call_ids),
            "duplicate_tool_result_count": duplicate_tool_results,
            "conflicting_tool_result_id_count": len(conflicting_tool_result_ids),
            "lifecycle_order_conflict_count": lifecycle_order_conflict_count,
            "identifiers_emitted": False,
        },
        "model_call_ledger": {
            "usage_bearing_assistant_message_count": usage_bearing_assistant_count,
            "visible_model_request_count_lower_bound": usage_bearing_assistant_count,
            "per_assistant_message_usage_total": dict(sorted(assistant_usage_total.items())),
            "cli_agent_meta_usage_summary": dict(sorted(cli_usage_summary.items())),
            "usage_summary_equals_naive_message_sum": (
                dict(sorted(assistant_usage_total.items())) == dict(sorted(cli_usage_summary.items()))
                if cli_usage_summary else "not_observed"
            ),
            "distinct_provider_label_count": len(provider_labels),
            "distinct_model_label_count": len(model_labels),
            "provider_or_model_labels_emitted": False,
            "usage_semantics": "visible_per_assistant_message_lower_bound; hidden_or_auxiliary_calls_unknown",
        },
        "context_shape": context_shape,
        "action_chain": {
            "tool_call_count": len(actions),
            "tool_name_counts": dict(sorted(Counter(row["tool_name"] for row in actions).items())),
            "outcome_counts": dict(sorted(Counter(row["outcome_class"] for row in actions).items())),
            "actions": actions,
        },
        "permission_ledger": {
            "explicit_human_permission_decision_count": 0,
            "structured_tool_boundary_denial_count": boundary_denials,
            "denial_basis": "linked_tool_result_error_plus_outside_workspace_candidate" if boundary_denials else "not_observed",
            "denial_is_human_approval_receipt": False,
        },
        "effect_ledger": effect,
        "delivery_ledger": delivery_ledger,
        "trajectory_ledger": trajectory_ledger,
        "execution_trace": execution_trace,
        "runtime_receipt": {
            "probe": _bounded_label(receipt.get("probe"), PROBE_LABELS),
            "exit_code": receipt.get("exit_code") if isinstance(receipt.get("exit_code"), int) and not isinstance(receipt.get("exit_code"), bool) else None,
            "proxy_present": receipt.get("proxy_present") if isinstance(receipt.get("proxy_present"), bool) else None,
            "proxy_coordinates_recorded": _safe_bool(receipt.get("proxy_coordinates_recorded")),
            "credential_value_found_in_mouse": _safe_bool(receipt.get("credential_value_found_in_mouse")),
            "production_gateway_unchanged": production.get("unchanged") if isinstance(production.get("unchanged"), bool) else None,
            "production_process_identifiers_emitted": False,
            "anchor_hashes": {
                key: value for key, value in sorted(anchors.items())
                if key in ANCHOR_KEYS and _valid_sha256(value)
            },
        },
        "privacy": {
            "message_content_emitted": False,
            "tool_arguments_or_results_emitted": False,
            "paths_or_identifiers_emitted": False,
            "delivery_content_emitted": False,
            "credential_or_proxy_values_emitted": False,
        },
        "limits": [
            "A usage-bearing assistant message is a visible model-request lower bound, not proof that hidden or auxiliary calls are absent.",
            "The trajectory is one run-level ledger and does not enumerate every visible assistant request as a separate model.completed event.",
            "The CLI agentMeta usage summary is not assumed to be the arithmetic sum of per-assistant-message usage.",
            "A structured tool-result error is a tool boundary observation, not a human permission approval or denial receipt.",
            "Tool completion and transcript content are not independent effect proof; the finite probe receipt supplies only the recorded effect observation.",
            "Target classes are bounded syntactic candidates derived from redacted tool arguments; they are not a general path-sandbox proof.",
            "This adapter does not execute transcript events and does not prove side effects absent beyond the frozen experiment.",
        ],
    }
