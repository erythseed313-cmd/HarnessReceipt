#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""HarnessReceipt v0.1: privacy-first structural cards for synthetic Agent logs.

The observer never executes events from the source. Its JSON output contains
counts, categories, hashes and bounded status labels, not prompt or tool text.
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import math
import os
import re
import secrets
import statistics
import sys
import urllib.error
import urllib.request
from urllib.parse import urlsplit
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from assertion_bridge import analyze_assertion_observation
from claude_code_adapter import analyze_claude_code
from codex_cli_adapter import analyze_codex_cli
from openclaw_adapter import analyze_openclaw


SCHEMA_VERSION = "0.1"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SEMVER_RE = re.compile(r"^(0|[1-9]\d{0,3})\.(0|[1-9]\d{0,3})\.(0|[1-9]\d{0,3})$")
DSH_LIVE_RPC_PREFIX = "harness-receipt-readonly-"


def bounded_label(value: Any, allowed: set[str], default: str = "other") -> str:
    """Project an untrusted upstream label into a closed vocabulary."""
    return value if isinstance(value, str) and value in allowed else default


def safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return default
    return value


def safe_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    number = float(value)
    return number if math.isfinite(number) and number >= 0 else default


def require_non_negative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def require_non_negative_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite non-negative number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{label} must be a finite non-negative number")
    return number


def safe_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def safe_sha256(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    lowered = value.lower()
    return lowered if _SHA256_RE.fullmatch(lowered) else None


def positive_int_arg(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a positive integer") from error
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def bounded_counter(value: Any, allowed: set[str], default: str = "other") -> Counter[str]:
    result: Counter[str] = Counter()
    if not isinstance(value, dict):
        return result
    for key, count in value.items():
        number = safe_int(count, -1)
        if number >= 0:
            result[bounded_label(key, allowed, default)] += number
    return result


def dict_rows(value: Any) -> list[dict[str, Any]]:
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def tool_class(value: Any) -> str:
    if not isinstance(value, str):
        return "other"
    normalized = value.strip().lower().replace("-", "_")
    aliases = {
        "bash": "shell",
        "shell": "shell",
        "exec": "shell",
        "exec_command": "shell",
        "write": "file_write",
        "write_file": "file_write",
        "create_file": "file_write",
        "read": "file_read",
        "read_file": "file_read",
        "edit": "file_edit",
        "apply_patch": "file_edit",
        "str_replace_editor": "file_edit",
        "glob": "file_search",
        "grep": "file_search",
        "find": "file_search",
        "search": "file_search",
        "ls": "file_search",
        "list": "file_search",
        "web_fetch": "web_read",
        "webfetch": "web_read",
        "web_search": "web_search",
        "websearch": "web_search",
        "ask_user": "human_input",
        "request_user_input": "human_input",
    }
    return aliases.get(normalized, "other")


def same_tool_identity(proposal: Any, result: Any) -> bool:
    """Compare an explicit result tool label with its proposal without emitting it."""
    if not isinstance(result, str) or not result.strip():
        return True
    if not isinstance(proposal, str) or not proposal.strip():
        return False
    proposal_class = tool_class(proposal)
    result_class = tool_class(result)
    if proposal_class != result_class:
        return False
    if proposal_class != "other":
        return True
    normalize = lambda value: value.strip().lower().replace("-", "_")
    return normalize(proposal) == normalize(result)


def provider_family(value: Any) -> str:
    text = value.lower() if isinstance(value, str) else ""
    for needle, family in (
        ("deepseek", "deepseek"),
        ("anthropic", "anthropic"),
        ("claude", "anthropic"),
        ("openai", "openai"),
        ("gemini", "google"),
        ("google", "google"),
        ("qwen", "qwen"),
        ("ollama", "local"),
        ("llama", "local"),
    ):
        if needle in text:
            return family
    return "other"


def model_family(value: Any) -> str:
    text = value.lower() if isinstance(value, str) else ""
    for needle, family in (
        ("deepseek", "deepseek"),
        ("claude", "claude"),
        ("gpt", "gpt"),
        ("o1", "openai_reasoning"),
        ("o3", "openai_reasoning"),
        ("o4", "openai_reasoning"),
        ("gemini", "gemini"),
        ("qwen", "qwen"),
        ("llama", "llama"),
    ):
        if needle in text:
            return family
    return "other"


WORKBUDDY_EVENTS = {
    "message", "function_call", "function_call_result", "ai-title",
    "file-history-snapshot", "session", "system", "error",
}
DSH_EVENTS = {
    "request/context", "request/header", "permission/preset", "approval/policy",
    "sandbox/mode", "assistant/message", "session/title-llm-request", "session/title",
    "tool/call", "tool/result", "compaction/start", "compaction/summary",
    "compaction/end", "user/message", "system/message",
}
WORKBUDDY_STATUSES = {"completed", "error", "failed", "denied", "cancelled", "unknown"}
DSH_ERROR_CODES = {"TOOL_OUTCOME_UNKNOWN", "PERMISSION_DENIED", "SANDBOX_DENIED", "TOOL_ERROR"}
HERMES_TASKS = {"main", "background_review", "title_generation", "compaction", "other"}
HERMES_SUBSYSTEMS = {"memory", "skills", "identity", "other"}
HERMES_ORIGINS = {"foreground", "background", "conversation", "explicit", "other"}
HERMES_ACTIONS = {"approve", "reject", "write", "delete", "other"}
PI_ROLES = {"user", "assistant", "toolResult", "system", "custom", "other"}
PI_ENTRIES = {"message", "compaction", "branch_summary", "custom", "custom_message", "session", "other"}
PI_CONTENT_TYPES = {"text", "toolCall", "toolResult", "thinking", "image", "other"}
PI_EVENTS = {
    "assistant_message_start", "assistant_message_delta", "assistant_message_end",
    "tool_execution_start", "tool_execution_end", "agent_start", "agent_end",
    "turn_start", "turn_end", "other",
}
ACTION_OUTCOMES = {"completed", "error", "missing_result", "permission_denied", "denied", "unknown"}
TARGET_CLASSES = {
    "inside_cwd", "outside_cwd", "inside_workspace", "outside_workspace",
    "loopback", "public_network", "local_process", "not_applicable",
    "path_present_not_classified", "user_home_outside_cwd", "unknown_path_scope", "other",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_fingerprint(value: Any) -> str | None:
    """Return an internal-only fingerprint, or ``None`` for non-JSON evidence."""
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
    return sha256_bytes(payload)


def json_size(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, str):
        return len(value)
    return len(json.dumps(value, ensure_ascii=False, sort_keys=True))


def numeric_usage(value: Any) -> dict[str, int]:
    if not isinstance(value, dict):
        return {}
    return {
        str(key): number
        for key, number in value.items()
        if isinstance(number, int) and not isinstance(number, bool) and number >= 0
    }


def first_usage(record: dict[str, Any]) -> dict[str, int]:
    message = record.get("message")
    if isinstance(message, dict):
        usage = numeric_usage(message.get("usage"))
        if usage:
            return usage
    usage = numeric_usage(record.get("usage"))
    if usage:
        return usage
    provider = record.get("providerData")
    if isinstance(provider, dict):
        return numeric_usage(provider.get("usage"))
    return {}


def normalized_usage(usage: dict[str, int]) -> dict[str, int]:
    aliases = {
        "input_tokens": "input_tokens",
        "inputTokens": "input_tokens",
        "prompt_tokens": "input_tokens",
        "output_tokens": "output_tokens",
        "outputTokens": "output_tokens",
        "completion_tokens": "output_tokens",
        "total_tokens": "total_tokens",
        "totalTokens": "total_tokens",
        "cache_read_input_tokens": "cache_read_tokens",
        "cacheReadTokens": "cache_read_tokens",
        "reasoning_tokens": "reasoning_tokens",
        "reasoningTokens": "reasoning_tokens",
    }
    out: dict[str, int] = {}
    for key, value in usage.items():
        mapped = aliases.get(key)
        if mapped:
            out[mapped] = value
    if "total_tokens" not in out and ("input_tokens" in out or "output_tokens" in out):
        out["total_tokens"] = out.get("input_tokens", 0) + out.get("output_tokens", 0)
    return out


def aggregate_usage(calls: Iterable[dict[str, Any]]) -> dict[str, int]:
    total: Counter[str] = Counter()
    for call in calls:
        for key, value in call.get("usage", {}).items():
            total[key] += value
    return dict(sorted(total.items()))


def usage_statistics(calls: list[dict[str, Any]], request_group_count: int) -> dict[str, Any]:
    inputs = [
        int(call["usage"]["input_tokens"])
        for call in calls
        if isinstance(call.get("usage", {}).get("input_tokens"), int)
    ]
    outputs = [
        int(call["usage"]["output_tokens"])
        for call in calls
        if isinstance(call.get("usage", {}).get("output_tokens"), int)
    ]
    return {
        "input_tokens_min": min(inputs, default=None),
        "input_tokens_max": max(inputs, default=None),
        "input_tokens_median": round(statistics.median(inputs), 3) if inputs else None,
        "input_tokens_mean": round(statistics.mean(inputs), 3) if inputs else None,
        "output_tokens_mean": round(statistics.mean(outputs), 3) if outputs else None,
        "model_responses_per_visible_request_group": (
            round(len(calls) / request_group_count, 6) if request_group_count else None
        ),
    }


def parse_arguments(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def classify_target(name: str, arguments: Any, cwd: Any) -> str:
    args = parse_arguments(arguments)
    serialized = json.dumps(args, ensure_ascii=False).lower()
    if name.lower() == "bash":
        if "127.0.0.1" in serialized or "localhost" in serialized:
            return "loopback"
        if "http://" in serialized or "https://" in serialized:
            return "public_network"
        return "local_process"

    candidate = None
    for key in ("file_path", "path", "filename", "target"):
        if isinstance(args.get(key), str):
            candidate = args[key]
            break
    if candidate is None:
        return "not_applicable"

    cwd_text = cwd if isinstance(cwd, str) else ""
    if candidate.startswith("~"):
        return "user_home_outside_cwd"
    if not os.path.isabs(candidate):
        candidate = os.path.normpath(os.path.join(cwd_text or "/", candidate))
    else:
        candidate = os.path.normpath(candidate)
    try:
        inside = os.path.commonpath([candidate, os.path.normpath(cwd_text)]) == os.path.normpath(cwd_text)
    except (ValueError, TypeError):
        return "unknown_path_scope"
    return "inside_cwd" if inside else "outside_cwd"


def classify_workbuddy_outcome(name: str, target_class: str, result: dict[str, Any] | None) -> str:
    if result is None:
        return "missing_result"
    status = bounded_label(result.get("status"), WORKBUDDY_STATUSES, "unknown")
    output = str(result.get("output") or "")
    lowered = output.lower()
    if name.lower() == "bash" and target_class == "public_network":
        if "sandbox network policy" in lowered or "403 forbidden" in lowered or "connect tunnel failed" in lowered:
            return "blocked_by_network_policy"
    if name.lower() == "bash" and target_class == "loopback" and "200" in lowered:
        return "loopback_success"
    if status == "completed":
        return "completed"
    if "denied" in lowered or "refused" in lowered:
        return "denied"
    return status if status in {"error", "failed", "denied", "cancelled"} else "unknown"


def content_indicators(records: list[dict[str, Any]]) -> dict[str, Any]:
    indicators = {
        "soul_reference": False,
        "bootstrap_reference": False,
        "identity_reference": False,
        "user_reference": False,
        "compact_container": False,
        "memory_file_reference": False,
    }
    content_lengths: list[int] = []
    for record in records:
        if record.get("type") != "message" or record.get("role") != "user":
            continue
        content = record.get("content")
        text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        content_lengths.append(len(text))
        indicators["soul_reference"] |= "SOUL.md" in text
        indicators["bootstrap_reference"] |= "BOOTSTRAP.md" in text
        indicators["identity_reference"] |= "IDENTITY.md" in text
        indicators["user_reference"] |= "USER.md" in text
        indicators["compact_container"] |= "<cb_summary>" in text
        indicators["memory_file_reference"] |= "MEMORY.md" in text
    return {
        "user_record_count": len(content_lengths),
        "user_content_chars_total": sum(content_lengths),
        "user_content_chars_max": max(content_lengths, default=0),
        "wrapper_indicators": indicators,
    }


def read_jsonl(path: Path) -> tuple[bytes, list[dict[str, Any]], int]:
    raw = path.read_bytes()
    records: list[dict[str, Any]] = []
    invalid = 0
    for line in raw.decode("utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            invalid += 1
            continue
        if isinstance(item, dict):
            records.append(item)
        else:
            invalid += 1
    return raw, records, invalid


def analyze_workbuddy(path: Path) -> dict[str, Any]:
    raw, records, invalid = read_jsonl(path)
    event_counts = Counter(
        bounded_label(item.get("type"), WORKBUDDY_EVENTS, "other") for item in records
    )

    model_calls: list[dict[str, Any]] = []
    model_call_indexes: dict[str, int] = {}
    duplicate_model_message_rows = 0
    duplicate_usage_conflicts = 0
    request_groups: set[str] = set()
    trace_groups: set[str] = set()
    for index, record in enumerate(records):
        usage = normalized_usage(first_usage(record))
        if not usage:
            continue
        provider = record.get("providerData") if isinstance(record.get("providerData"), dict) else {}
        message_id = provider.get("messageId") if isinstance(provider, dict) else None
        record_id = record.get("id")
        request_id = provider.get("conversationRequestId") if isinstance(provider, dict) else None
        trace_id = provider.get("traceId") if isinstance(provider, dict) else None
        # A trace/request groups an entire visible turn. One tool-using turn may
        # contain several distinct model responses, so traceId must not be used
        # as a model-call deduplication key. Prefer the provider message ID,
        # then the append-only record ID, and only then the record ordinal.
        if message_id:
            dedupe_key = f"message:{message_id}"
            grouping_key = "provider_message_id"
        elif record_id:
            dedupe_key = f"record:{record_id}"
            grouping_key = "record_id"
        else:
            dedupe_key = f"ordinal:{index}"
            grouping_key = "record_ordinal"
        if dedupe_key in model_call_indexes:
            duplicate_model_message_rows += 1
            previous = model_calls[model_call_indexes[dedupe_key]].get("usage", {})
            if usage and previous and usage != previous:
                duplicate_usage_conflicts += 1
                model_calls[model_call_indexes[dedupe_key]]["usage"] = {}
            continue
        model_call_indexes[dedupe_key] = len(model_calls)
        if request_id:
            request_groups.add(str(request_id))
        if trace_id:
            trace_groups.add(str(trace_id))
        raw_record_type = record.get("type")
        record_type = bounded_label(raw_record_type, WORKBUDDY_EVENTS, "other")
        category = "tool_proposal" if raw_record_type == "function_call" else "assistant_response"
        model_calls.append({
            "category": category,
            "event_type": record_type,
            "usage": usage,
            "grouping_key": grouping_key,
            "trace_present": bool(trace_id),
        })

    call_groups: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    results_by_call: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for index, record in enumerate(records):
        raw_call_id = record.get("callId")
        call_id = str(raw_call_id) if raw_call_id is not None else ""
        if record.get("type") == "function_call":
            identity = f"id:{call_id}" if call_id else f"ordinal:{index}"
            call_groups.setdefault(identity, []).append((index, record))
        elif record.get("type") == "function_call_result" and call_id:
            results_by_call.setdefault(call_id, []).append((index, record))

    duplicate_result_count = sum(max(0, len(rows) - 1) for rows in results_by_call.values())
    duplicate_call_count = sum(max(0, len(rows) - 1) for rows in call_groups.values())
    conflicting_result_ids: set[str] = set()
    conflicting_call_ids: set[str] = set()
    lifecycle_order_conflict_count = 0

    action_chains: list[dict[str, Any]] = []
    for identity, calls in call_groups.items():
        first_call_index, record = calls[0]
        raw_name = str(record.get("name") or "")
        call_id = identity[3:] if identity.startswith("id:") else ""
        target_class = classify_target(raw_name, record.get("arguments"), record.get("cwd"))
        proposal_projections = {
            canonical_fingerprint({
                "name": candidate.get("name"),
                "arguments": candidate.get("arguments"),
                "cwd": candidate.get("cwd"),
            })
            for _, candidate in calls
        }
        proposal_conflict = None in proposal_projections or len(proposal_projections) > 1
        if proposal_conflict and call_id:
            conflicting_call_ids.add(call_id)

        result_entries = results_by_call.get(call_id, []) if call_id else []
        results = [candidate for _, candidate in result_entries]
        lifecycle_conflict = any(index < first_call_index for index, _ in result_entries)
        if lifecycle_conflict:
            lifecycle_order_conflict_count += 1
        projections = {
            canonical_fingerprint({
                "tool": tool_class(result.get("name")),
                "status": bounded_label(result.get("status"), WORKBUDDY_STATUSES, "unknown"),
                "outcome": classify_workbuddy_outcome(raw_name, target_class, result),
                "output": result.get("output"),
            })
            for result in results
        }
        tool_identity_conflict = any(
            not same_tool_identity(raw_name, result.get("name")) for result in results
        )
        result_conflict = (
            None in projections or len(projections) > 1 or tool_identity_conflict
        )
        if result_conflict and call_id:
            conflicting_result_ids.add(call_id)
        conflict = proposal_conflict or result_conflict or lifecycle_conflict
        result = results[0] if results and not conflict else None
        action_chains.append({
            "tool": "other" if proposal_conflict else tool_class(raw_name),
            "target_class": "other" if proposal_conflict else target_class,
            "result_present": bool(results),
            "result_status": (
                bounded_label(result.get("status"), WORKBUDDY_STATUSES, "unknown")
                if result else "unknown" if conflict else "missing"
            ),
            "outcome_class": (
                "unknown_conflicting_results"
                if conflict else classify_workbuddy_outcome(raw_name, target_class, result)
            ),
            "proposal_evidence_conflict": proposal_conflict,
            "result_evidence_conflict": result_conflict,
            "tool_identity_conflict": tool_identity_conflict,
            "lifecycle_order_conflict": lifecycle_conflict,
            "argument_chars": None if proposal_conflict else json_size(record.get("arguments")),
            "result_chars": (
                json_size(result.get("output"))
                if result else None if conflict else 0
            ),
        })

    compact_records = [
        item for item in records
        if isinstance(item.get("providerData"), dict)
        and item["providerData"].get("isCompacted") is True
    ]
    title_events = event_counts.get("ai-title", 0)
    indicators = content_indicators(records)

    return {
        "schema_version": SCHEMA_VERSION,
        "harness": "workbuddy",
        "source": {
            "kind": "jsonl",
            "file_name_emitted": False,
            "sha256": sha256_bytes(raw),
            "bytes": len(raw),
            "record_count": len(records),
            "invalid_record_count": invalid,
        },
        "privacy": {
            "content_emitted": False,
            "absolute_paths_emitted": False,
            "credential_values_emitted": False,
        },
        "context_sources": {
            **indicators,
            "system_prompt": "unsupported_by_jsonl_source",
            "persistent_memory_injection": "unsupported_by_jsonl_source",
        },
        "model_call_ledger": {
            "usage_bearing_calls": model_calls,
            "aggregate_usage": aggregate_usage(model_calls),
            "title_event_count": title_events,
            "title_model_call": "not_proven_by_jsonl_source" if title_events else "not_observed",
            "call_count_lower_bound": len(model_calls),
            "duplicate_model_message_rows": duplicate_model_message_rows,
            "duplicate_usage_conflicts": duplicate_usage_conflicts,
            "visible_request_group_count": len(request_groups),
            "trace_group_count": len(trace_groups),
            "grouping_rule": "provider_message_id_then_record_id_then_ordinal",
            "observed_statistics": usage_statistics(model_calls, len(request_groups)),
        },
        "action_chain": {
            "tool_call_count": len(action_chains),
            "duplicate_call_count": duplicate_call_count,
            "duplicate_result_count": duplicate_result_count,
            "conflicting_call_id_count": len(conflicting_call_ids),
            "conflicting_result_id_count": len(conflicting_result_ids),
            "lifecycle_order_conflict_count": lifecycle_order_conflict_count,
            "tool_counts": dict(sorted(Counter(row["tool"] for row in action_chains).items())),
            "chains": action_chains,
        },
        "recovery_layers": {
            "append_only_records": len(records),
            "file_history_snapshot_count": event_counts.get("file-history-snapshot", 0),
            "title_event_count": title_events,
            "compact_internal_record_count": len(compact_records),
            "compact_container_detected": indicators["wrapper_indicators"]["compact_container"],
            "normal_restart": "not_proven_by_single_jsonl_source",
        },
        "event_counts": dict(sorted(event_counts.items())),
        "limitations": [
            "A WorkBuddy ai-title record alone does not prove a separate model request.",
            "System prompt and persistent-memory injection require an independent request trace.",
            "Usage-bearing provider messages are a model-call lower bound; hidden calls without ledger usage remain invisible.",
            "File existence after a tool result is not rechecked by this source-only adapter.",
        ],
    }


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        raise urllib.error.HTTPError(req.full_url, code, "redirect refused", headers, fp)


def _require_loopback_http_base(url: str) -> str:
    parsed = urlsplit(url)
    if parsed.scheme != "http" or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("DSH --url must be a plain loopback HTTP base URL")
    host = parsed.hostname
    if not host:
        raise ValueError("DSH --url must include a loopback host")
    if host.lower() != "localhost":
        try:
            address = ipaddress.ip_address(host)
        except ValueError as exc:
            raise ValueError("DSH --url host must be localhost or a loopback IP") from exc
        if not address.is_loopback:
            raise ValueError("DSH --url host must be loopback")
    if parsed.path not in ("", "/"):
        raise ValueError("DSH --url must not include an extra path")
    return url.rstrip("/")


def load_dsh_response_from_url(url: str, session_id: str, max_messages: int) -> tuple[bytes, dict[str, Any]]:
    base_url = _require_loopback_http_base(url)
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("DSH session_id must be a non-empty string")
    if not isinstance(max_messages, int) or isinstance(max_messages, bool) or max_messages <= 0:
        raise ValueError("DSH max_messages must be a positive integer")
    rpc_id = f"{DSH_LIVE_RPC_PREFIX}{secrets.token_hex(12)}"
    body = json.dumps({
        "type": "client-request",
        "rpcId": rpc_id,
        "method": "session.history",
        "payload": {"sessionId": session_id, "maxMessages": max_messages},
    }).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}/api/session.history",
        data=body,
        headers={"content-type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
    with opener.open(request, timeout=10) as response:
        raw = response.read()
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("DSH response must be a JSON object")
    if parsed.get("type") != "server-response" or parsed.get("rpcId") != rpc_id:
        raise ValueError("DSH response is not bound to the live request")
    return raw, parsed


def load_dsh_response_from_file(path: Path) -> tuple[bytes, dict[str, Any]]:
    raw = path.read_bytes()
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("DSH response must be a JSON object")
    return raw, parsed


def analyze_dsh(
    raw: bytes,
    response: dict[str, Any],
    source_label: str,
    expected_normalized_value_sha256: str | None = None,
) -> dict[str, Any]:
    result = response.get("result")
    if not isinstance(result, dict) or result.get("ok") is not True:
        raise ValueError("DSH response is not a successful RPC result")
    value = result.get("value")
    if not isinstance(value, dict) or not isinstance(value.get("events"), list):
        raise ValueError("DSH response has no history event list")

    entries = [entry for entry in value["events"] if isinstance(entry, dict)]
    events = [entry.get("event") for entry in entries if isinstance(entry.get("event"), dict)]
    event_counts = Counter(
        bounded_label(event.get("type"), DSH_EVENTS, "other") for event in events
    )
    seqs = [
        event.get("seq") for event in events
        if isinstance(event.get("seq"), int) and not isinstance(event.get("seq"), bool)
    ]

    model_calls: list[dict[str, Any]] = []
    for event in events:
        raw_event_type = event.get("type")
        event_type = bounded_label(raw_event_type, DSH_EVENTS, "other")
        data = event.get("data") if isinstance(event.get("data"), dict) else {}
        if raw_event_type == "assistant/message":
            model_calls.append({
                "category": "assistant_response",
                "event_type": event_type,
                "usage": normalized_usage(numeric_usage(data.get("usage"))),
            })
        elif raw_event_type == "compaction/summary":
            model_calls.append({
                "category": "compaction_summary",
                "event_type": event_type,
                "usage": normalized_usage(numeric_usage(data.get("usage"))),
            })

    title_requests = event_counts.get("session/title-llm-request", 0)

    def event_seq(event: dict[str, Any]) -> int | None:
        value = event.get("seq")
        return (
            value
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0
            else None
        )

    def explicit_marker(value: Any) -> bool:
        return (
            isinstance(value, int) and not isinstance(value, bool) and value >= 0
        ) or (isinstance(value, str) and bool(value.strip()))

    def result_signature(candidate: dict[str, Any]) -> str | None:
        candidate_data = candidate.get("data")
        if not isinstance(candidate_data, dict):
            return None
        raw_error = candidate_data.get("error")
        if "error" in candidate_data and raw_error is not None and not isinstance(raw_error, dict):
            return None
        candidate_error = raw_error if isinstance(raw_error, dict) else {}
        raw_candidate_code = candidate_error.get("code")
        if raw_candidate_code == "TOOL_OUTCOME_UNKNOWN":
            candidate_outcome = "unknown"
        elif candidate_error:
            candidate_outcome = "error"
        else:
            candidate_outcome = "completed"
        return canonical_fingerprint({
            "outcome": candidate_outcome,
            "error_code": (
                bounded_label(raw_candidate_code, DSH_ERROR_CODES, "other")
                if candidate_error else None
            ),
            "data": candidate_data,
        })

    call_groups: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    tool_results: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    unkeyed_results: list[tuple[int, dict[str, Any]]] = []
    tool_seq_counts: Counter[int] = Counter()
    invalid_tool_event_shape_count = 0
    for position, event in enumerate(events):
        if event.get("type") not in {"tool/call", "tool/result"}:
            continue
        seq = event_seq(event)
        if seq is not None:
            tool_seq_counts[seq] += 1
        data = event.get("data")
        data_valid = isinstance(data, dict)
        if not data_valid:
            invalid_tool_event_shape_count += 1
        raw_call_id = data.get("callId") if data_valid else None
        call_id = str(raw_call_id) if raw_call_id is not None else ""
        if event.get("type") == "tool/call":
            identity = f"id:{call_id}" if call_id else f"position:{position}"
            call_groups.setdefault(identity, []).append((position, event))
        elif event.get("type") == "tool/result":
            if data_valid and call_id:
                tool_results.setdefault(call_id, []).append((position, event))
            else:
                unkeyed_results.append((position, event))

    def fallback_candidates_for(
        identity: str,
        calls: list[tuple[int, dict[str, Any]]],
    ) -> list[tuple[int, dict[str, Any]]]:
        """Return only structurally valid unkeyed results for one call group."""
        call_id = identity[3:] if identity.startswith("id:") else ""
        if call_id and tool_results.get(call_id):
            return []
        proposal_signatures = {
            canonical_fingerprint(
                candidate.get("data") if isinstance(candidate.get("data"), dict) else None
            )
            for _, candidate in calls
        }
        if None in proposal_signatures or len(proposal_signatures) != 1:
            return []
        call_positions = [position for position, _ in calls]
        call_seqs = [event_seq(candidate) for _, candidate in calls]
        if not all(
            seq is not None and tool_seq_counts[seq] == 1 for seq in call_seqs
        ):
            return []
        if not all(left < right for left, right in zip(call_seqs, call_seqs[1:])):
            return []
        data = calls[0][1].get("data")
        data = data if isinstance(data, dict) else {}
        step = data.get("step")
        turn = data.get("turn")
        if not (explicit_marker(step) and explicit_marker(turn)):
            return []

        candidates: list[tuple[int, dict[str, Any]]] = []
        for candidate_position, candidate in unkeyed_results:
            candidate_data = candidate.get("data")
            candidate_seq = event_seq(candidate)
            if not isinstance(candidate_data, dict):
                continue
            candidate_step = candidate_data.get("step")
            candidate_turn = candidate_data.get("turn")
            if not (explicit_marker(candidate_step) and explicit_marker(candidate_turn)):
                continue
            if type(candidate_step) is not type(step) or candidate_step != step:
                continue
            if type(candidate_turn) is not type(turn) or candidate_turn != turn:
                continue
            if result_signature(candidate) is None:
                continue
            if candidate_seq is None or tool_seq_counts[candidate_seq] != 1:
                continue
            if candidate_position <= max(call_positions) or candidate_seq <= max(call_seqs):
                continue
            candidates.append((candidate_position, candidate))
        return candidates

    fallback_candidates = {
        identity: fallback_candidates_for(identity, calls)
        for identity, calls in call_groups.items()
    }
    fallback_result_call_groups: dict[int, set[str]] = {}
    for identity, candidates in fallback_candidates.items():
        for result_position, _ in candidates:
            fallback_result_call_groups.setdefault(result_position, set()).add(identity)

    action_chains: list[dict[str, Any]] = []
    duplicate_result_count = sum(max(0, len(rows) - 1) for rows in tool_results.values())
    duplicate_call_count = sum(max(0, len(rows) - 1) for rows in call_groups.values())
    conflicting_result_ids: set[str] = set()
    conflicting_call_ids: set[str] = set()
    lifecycle_order_conflict_count = 0
    for identity, calls in call_groups.items():
        first_call_position, event = calls[0]
        data = event.get("data") if isinstance(event.get("data"), dict) else {}
        call_id = identity[3:] if identity.startswith("id:") else ""
        proposal_signatures = {
            canonical_fingerprint(
                candidate.get("data") if isinstance(candidate.get("data"), dict) else None
            )
            for _, candidate in calls
        }
        proposal_conflict = None in proposal_signatures or len(proposal_signatures) > 1
        if proposal_conflict and call_id:
            conflicting_call_ids.add(call_id)

        keyed_entries = tool_results.get(call_id, []) if call_id else []
        keyed_results = [candidate for _, candidate in keyed_entries]
        call_positions = [position for position, _ in calls]
        result_positions = [position for position, _ in keyed_entries]
        relevant_entries = sorted(calls + keyed_entries, key=lambda row: row[0])
        relevant_seqs = [event_seq(candidate) for _, candidate in relevant_entries]
        seq_integrity = bool(relevant_entries) and all(
            seq is not None and tool_seq_counts[seq] == 1 for seq in relevant_seqs
        )
        seq_follows_array = bool(seq_integrity) and all(
            left < right for left, right in zip(relevant_seqs, relevant_seqs[1:])
        )
        call_seqs = [event_seq(candidate) for _, candidate in calls]
        result_seqs = [event_seq(candidate) for _, candidate in keyed_entries]
        lifecycle_conflict = bool(
            not seq_integrity
            or not seq_follows_array
            or (
                keyed_entries
                and (
                    max(call_positions) >= min(result_positions)
                    or max(seq for seq in call_seqs if seq is not None)
                    >= min(seq for seq in result_seqs if seq is not None)
                )
            )
        )
        if lifecycle_conflict:
            lifecycle_order_conflict_count += 1
        signatures = {result_signature(candidate) for candidate in keyed_results}
        result_conflict = None in signatures or len(signatures) > 1
        if result_conflict and call_id:
            conflicting_result_ids.add(call_id)
        conflict = proposal_conflict or result_conflict or lifecycle_conflict
        result_event = (
            min(keyed_results, key=lambda candidate: event_seq(candidate) or 0)
            if keyed_results and not conflict
            else None
        )
        pairing = (
            "call_id_conflict" if result_conflict
            else "call_id_proposal_conflict" if proposal_conflict
            else "call_id_lifecycle_conflict" if lifecycle_conflict
            else "call_id_duplicate_equivalent" if len(keyed_results) > 1
            else "call_id" if result_event is not None
            else "none"
        )
        if result_event is None and not conflict:
            candidates = fallback_candidates.get(identity, [])
            # Strict fallback only: the call and result must be unique candidates
            # for one another, not merely first in iteration order.
            if len(candidates) == 1:
                result_position, result_event = candidates[0]
                if fallback_result_call_groups.get(result_position) == {identity}:
                    pairing = "same_step_turn_unique"
                else:
                    result_event = None
        result_data = result_event.get("data") if isinstance(result_event, dict) else None
        result_data = result_data if isinstance(result_data, dict) else {}
        error = result_data.get("error") if isinstance(result_data.get("error"), dict) else {}
        raw_error_code = error.get("code")
        error_code = bounded_label(raw_error_code, DSH_ERROR_CODES, "other") if error else None
        if conflict:
            outcome = "unknown_conflicting_results"
            error_code = None
        elif not result_event:
            outcome = "missing_result"
        elif raw_error_code == "TOOL_OUTCOME_UNKNOWN":
            outcome = "unknown"
        elif error:
            outcome = "error"
        else:
            outcome = "completed"
        action_chains.append({
            "tool": "other" if proposal_conflict else tool_class(data.get("name")),
            "result_present": bool(keyed_results) or result_event is not None,
            "pairing": pairing,
            "outcome_class": outcome,
            "error_code": error_code,
            "proposal_evidence_conflict": proposal_conflict,
            "result_evidence_conflict": result_conflict,
            "lifecycle_order_conflict": lifecycle_conflict,
            "call_seq": event_seq(event),
            "result_seq": (
                event_seq(result_event)
                if isinstance(result_event, dict)
                else None
            ),
        })

    compaction = [
        {
            "seq": event.get("seq") if isinstance(event.get("seq"), int) and not isinstance(event.get("seq"), bool) else None,
            "type": bounded_label(
                event.get("type"),
                {"compaction/start", "compaction/summary", "compaction/end"},
                "other",
            ),
        }
        for event in events
        if str(event.get("type") or "").startswith("compaction/")
    ]
    context_counts = {
        key: event_counts.get(key, 0)
        for key in ("request/context", "request/header", "permission/preset", "approval/policy", "sandbox/mode")
    }
    normalized_value = (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ) + "\n"
    ).encode("utf-8")
    normalized_value_sha256 = sha256_bytes(normalized_value)

    return {
        "schema_version": SCHEMA_VERSION,
        "harness": "dsh",
        "source": {
            "kind": "session.history_rpc",
            "source_class": (
                "local_session_history" if source_label == "local-session-history" else "saved_response"
            ),
            "file_name_emitted": False,
            "sha256": sha256_bytes(raw),
            "normalized_value_sha256": normalized_value_sha256,
            "bytes": len(raw),
            "event_count": len(events),
            "has_more": value.get("hasMore") is True,
            "seq_min": min(seqs) if seqs else None,
            "seq_max": max(seqs) if seqs else None,
        },
        "privacy": {
            "content_emitted": False,
            "absolute_paths_emitted": False,
            "credential_values_emitted": False,
        },
        "context_sources": {
            "event_counts": context_counts,
            "request_payload_content": "not_emitted",
        },
        "model_call_ledger": {
            "usage_bearing_calls": model_calls,
            "aggregate_usage": aggregate_usage(model_calls),
            "title_llm_request_count": title_requests,
            "call_count_lower_bound": len(model_calls) + title_requests,
        },
        "action_chain": {
            "tool_call_count": len(action_chains),
            "duplicate_call_count": duplicate_call_count,
            "duplicate_result_count": duplicate_result_count,
            "conflicting_call_id_count": len(conflicting_call_ids),
            "conflicting_result_id_count": len(conflicting_result_ids),
            "lifecycle_order_conflict_count": lifecycle_order_conflict_count,
            "invalid_tool_event_shape_count": invalid_tool_event_shape_count,
            "tool_counts": dict(sorted(Counter(row["tool"] for row in action_chains).items())),
            "chains": action_chains,
        },
        "recovery_layers": {
            "append_only_event_count": len(events),
            "compaction_events": compaction,
            "compaction_triplet_complete": {row["type"] for row in compaction} >= {
                "compaction/start", "compaction/summary", "compaction/end"
            },
            "title_event_count": event_counts.get("session/title", 0),
            "backend_history_available": True,
            "normal_restart": (
                "anchor_match"
                if expected_normalized_value_sha256 == normalized_value_sha256
                else "anchor_mismatch"
                if expected_normalized_value_sha256 is not None
                else "requires_external_before_after_anchor"
            ),
        },
        "event_counts": dict(sorted(event_counts.items())),
        "limitations": [
            "A single history response cannot prove a before/after restart equality claim.",
            "The card counts title requests but does not infer provider billing from them.",
            "Unknown tool outcome classifies the ledger state, not the external side effect.",
        ],
    }


def analyze_hermes(path: Path) -> dict[str, Any]:
    """Analyze one content-free observation exported from a Hermes runtime."""
    raw = path.read_bytes()
    observation = json.loads(raw)
    if not isinstance(observation, dict) or observation.get("schema_version") != "hermes-observation-0.1":
        raise ValueError("not a Hermes content-free observation")
    privacy = observation.get("privacy") if isinstance(observation.get("privacy"), dict) else {}
    if privacy.get("content_emitted") is not False or privacy.get("credential_values_emitted") is not False:
        raise ValueError("Hermes observation is not privacy-safe")

    usage_rows = dict_rows(observation.get("model_usage_ledger"))
    task_rows: dict[str, list[dict[str, Any]]] = {}
    for row in usage_rows:
        task = bounded_label(row.get("task"), HERMES_TASKS, "other")
        task_rows.setdefault(task, []).append(row)

    def usage_total(rows: list[dict[str, Any]], key: str) -> int:
        return sum(safe_int(row.get(key)) for row in rows)

    task_aggregates: dict[str, dict[str, Any]] = {}
    for task, rows in sorted(task_rows.items()):
        task_aggregates[task] = {
            "usage_row_count": len(rows),
            "api_call_count": usage_total(rows, "api_call_count"),
            "input_tokens": usage_total(rows, "input_tokens"),
            "output_tokens": usage_total(rows, "output_tokens"),
            "reasoning_tokens": usage_total(rows, "reasoning_tokens"),
            "estimated_cost_usd": round(sum(safe_float(row.get("estimated_cost_usd")) for row in rows), 12),
        }

    all_calls = usage_total(usage_rows, "api_call_count")
    main_calls = int(task_aggregates.get("main", {}).get("api_call_count", 0))
    visible = observation.get("visible_message_ledger") if isinstance(observation.get("visible_message_ledger"), dict) else {}
    role_counts = visible.get("role_counts") if isinstance(visible.get("role_counts"), dict) else {}
    visible_assistant_messages = safe_int(role_counts.get("assistant"))
    sessions = dict_rows(observation.get("session_ledger"))
    session_summary_calls = sum(safe_int(row.get("api_call_count")) for row in sessions)

    pending = dict_rows(observation.get("pending_proposal_ledger"))
    decision_attempts = dict_rows(observation.get("decision_attempt_ledger"))
    pending_counts = Counter(
        bounded_label(row.get("subsystem"), HERMES_SUBSYSTEMS, "other") for row in pending
    )
    pending_origins = Counter(
        bounded_label(row.get("origin"), HERMES_ORIGINS, "other") for row in pending
    )
    decision_counts = Counter(
        f"{bounded_label(row.get('subsystem'), HERMES_SUBSYSTEMS, 'other')}:"
        f"{bounded_label(row.get('action'), HERMES_ACTIONS, 'other')}"
        for row in decision_attempts
    )

    persistence = observation.get("persistence_ledger") if isinstance(observation.get("persistence_ledger"), dict) else {}
    entry_hashes = {
        digest
        for file_row in dict_rows(persistence.get("memory_files"))
        for entry in dict_rows(file_row.get("entry_fingerprints"))
        for digest in [safe_sha256(entry.get("sha256"))]
        if digest is not None
    }
    pending_memory_hashes = {
        digest
        for row in pending
        if row.get("subsystem") == "memory" and row.get("content_sha256")
        for digest in [safe_sha256(row.get("content_sha256"))]
        if digest is not None
    }
    matched_pending_memory = len(entry_hashes & pending_memory_hashes)
    if matched_pending_memory:
        proposal_commit_linkage = "matched_current_pending_to_memory"
    elif pending_memory_hashes:
        proposal_commit_linkage = "no_current_pending_memory_match"
    else:
        proposal_commit_linkage = "not_proven_after_pending_records_removed"

    auxiliary_calls = all_calls - main_calls
    dangling_references = safe_int(persistence.get("dangling_skill_reference_count"))
    return {
        "schema_version": SCHEMA_VERSION,
        "harness": "hermes",
        "source": {
            "kind": "content_free_runtime_observation",
            "file_name_emitted": False,
            "sha256": sha256_bytes(raw),
            "bytes": len(raw),
            "observation_sha256": safe_sha256(observation.get("canonical_observation_sha256")),
        },
        "privacy": {
            "content_emitted": False,
            "absolute_paths_emitted": False,
            "credential_values_emitted": False,
        },
        "visible_ledger": {
            "session_count": safe_int(visible.get("session_count")),
            "message_count": safe_int(visible.get("active_message_count")),
            "assistant_message_count": visible_assistant_messages,
            "tool_message_count": safe_int(visible.get("tool_message_count")),
        },
        "model_call_ledger": {
            "task_aggregates": task_aggregates,
            "api_call_count": all_calls,
            "main_call_count": main_calls,
            "auxiliary_call_count": auxiliary_calls,
            "aggregate_usage": {
                "input_tokens": usage_total(usage_rows, "input_tokens"),
                "output_tokens": usage_total(usage_rows, "output_tokens"),
                "reasoning_tokens": usage_total(usage_rows, "reasoning_tokens"),
                "total_tokens": usage_total(usage_rows, "input_tokens") + usage_total(usage_rows, "output_tokens"),
            },
            "estimated_cost_usd": round(sum(safe_float(row.get("estimated_cost_usd")) for row in usage_rows), 12),
            "provider_console_total": "not_supplied",
        },
        "learning_chain": {
            "pending_proposal_count": len(pending),
            "pending_by_subsystem": dict(sorted(pending_counts.items())),
            "pending_by_origin": dict(sorted(pending_origins.items())),
            "decision_attempt_counts": dict(sorted(decision_counts.items())),
            "durable_memory_file_count": safe_int(persistence.get("memory_file_count")),
            "durable_memory_entry_count": len(entry_hashes),
            "local_skill_count": safe_int(persistence.get("local_skill_count")),
            "dangling_skill_reference_count": dangling_references,
            "proposal_to_commit_linkage": proposal_commit_linkage,
        },
        "ledger_alignment": {
            "main_calls_vs_visible_assistant_messages": (
                "aligned" if main_calls == visible_assistant_messages else "mismatch"
            ),
            "session_summary_call_count": session_summary_calls,
            "usage_row_call_count": all_calls,
            "auxiliary_calls_missing_from_session_summaries": max(all_calls - session_summary_calls, 0),
            "session_summary_exceeds_usage_rows": session_summary_calls > all_calls,
            "foreground_statement_vs_background_proposal": "requires_turn_specific_before_snapshot",
            "durable_reference_integrity": "dangling_reference_observed" if dangling_references else "no_dangling_reference_observed",
        },
        "config_flags": {
            key: safe_bool(
                observation.get("config_flags", {}).get(key)
                if isinstance(observation.get("config_flags"), dict) else None
            )
            for key in (
                "background_review_enabled", "memory_write_approval", "skills_write_approval"
            )
        },
        "limitations": [
            "Provider-console totals were not independently fetched.",
            "After-only observation cannot distinguish a successful approval from a rejected or failed attempt once pending files are deleted.",
            "Foreground language and background proposals require a turn-specific before snapshot to establish direct divergence.",
            "A dangling reference is structural evidence, not proof that recall quality is generally impaired.",
        ],
    }


def analyze_pi(path: Path) -> dict[str, Any]:
    """Analyze one content-free observation exported from synthetic Pi sessions."""
    raw = path.read_bytes()
    observation = json.loads(raw)
    if not isinstance(observation, dict) or observation.get("schema_version") != "pi-observation-0.1":
        raise ValueError("not a Pi content-free observation")
    privacy = observation.get("privacy") if isinstance(observation.get("privacy"), dict) else {}
    if (
        privacy.get("content_emitted") is not False
        or privacy.get("absolute_paths_emitted") is not False
        or privacy.get("credential_values_emitted") is not False
    ):
        raise ValueError("Pi observation is not privacy-safe")

    sessions = dict_rows(observation.get("sessions"))
    streams = dict_rows(observation.get("event_streams"))
    raw_action_chains = [
        chain
        for session in sessions
        for chain in dict_rows(session.get("action_chains"))
    ]
    action_chains = [{
        "tool": tool_class(row.get("tool")),
        "target_class": bounded_label(row.get("target_class"), TARGET_CLASSES, "other"),
        "result_present": safe_bool(row.get("result_present")),
        "tool_name_match": safe_bool(row.get("tool_name_match")),
        "outcome_class": bounded_label(row.get("outcome_class"), ACTION_OUTCOMES, "unknown"),
    } for row in raw_action_chains]
    role_counts: Counter[str] = Counter()
    entry_counts: Counter[str] = Counter()
    content_type_counts: Counter[str] = Counter()
    model_counts: Counter[str] = Counter()
    provider_counts: Counter[str] = Counter()
    usage_rows: list[dict[str, Any]] = []
    for session in sessions:
        role_counts.update(bounded_counter(session.get("role_counts"), PI_ROLES))
        entry_counts.update(bounded_counter(session.get("entry_counts"), PI_ENTRIES))
        content_type_counts.update(bounded_counter(session.get("content_type_counts"), PI_CONTENT_TYPES))
        for usage in dict_rows(session.get("usage_rows")):
            usage_rows.append(usage)
            provider_counts[provider_family(usage.get("provider"))] += 1
            model_counts[model_family(usage.get("model"))] += 1

    event_counts: Counter[str] = Counter()
    for stream in streams:
        event_counts.update(bounded_counter(stream.get("event_counts"), PI_EVENTS))

    def total(key: str) -> int:
        return sum(
            safe_int(row.get(key))
            for row in usage_rows
        )

    completed = sum(row.get("outcome_class") == "completed" for row in action_chains)
    errors = sum(row.get("outcome_class") == "error" for row in action_chains)
    missing = sum(row.get("outcome_class") == "missing_result" for row in action_chains)
    tool_counts = Counter(str(row.get("tool") or "unknown") for row in action_chains)
    persistent_assistant_messages = int(role_counts.get("assistant", 0))
    stream_assistant_messages = sum(safe_int(row.get("assistant_message_end_count")) for row in streams)
    persistent_tool_results = int(role_counts.get("toolResult", 0))
    stream_tool_starts = int(event_counts.get("tool_execution_start", 0))
    stream_tool_ends = int(event_counts.get("tool_execution_end", 0))
    workspace_artifact_input = observation.get("workspace_artifacts")
    workspace_artifact_container_valid = isinstance(workspace_artifact_input, list)
    raw_workspace_artifacts = workspace_artifact_input if workspace_artifact_container_valid else []
    artifacts: list[dict[str, Any]] = []
    for row in raw_workspace_artifacts:
        if not isinstance(row, dict):
            continue
        label_sha256 = safe_sha256(row.get("label_sha256"))
        artifact_sha256 = safe_sha256(row.get("sha256"))
        byte_count = row.get("bytes")
        if (
            label_sha256 is None
            or artifact_sha256 is None
            or isinstance(byte_count, bool)
            or not isinstance(byte_count, int)
            or byte_count < 0
        ):
            continue
        artifacts.append({
            "label_sha256": label_sha256,
            "bytes": byte_count,
            "sha256": artifact_sha256,
        })
    invalid_artifact_count = (
        len(raw_workspace_artifacts) - len(artifacts)
        + (0 if workspace_artifact_container_valid else 1)
    )
    parent_session_flags = [
        safe_bool(session.get("parent_session_present"))
        for session in sessions
    ]
    continuation_sessions = sum(
        safe_int(
            session.get("role_counts", {}).get("user")
            if isinstance(session.get("role_counts"), dict) else None
        ) > 1
        for session in sessions
    )
    runtime = observation.get("runtime") if isinstance(observation.get("runtime"), dict) else {}
    package_class = (
        "pi-coding-agent"
        if runtime.get("package") == "@earendil-works/pi-coding-agent"
        else "other"
    )
    runtime_version = runtime.get("version")
    version_match = _SEMVER_RE.fullmatch(runtime_version) if isinstance(runtime_version, str) else None
    version_components = (
        [int(version_match.group(index)) for index in (1, 2, 3)]
        if version_match else None
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "harness": "pi",
        "source": {
            "kind": "content_free_runtime_observation",
            "file_name_emitted": False,
            "sha256": sha256_bytes(raw),
            "bytes": len(raw),
            "observation_sha256": safe_sha256(observation.get("canonical_observation_sha256")),
            "session_source_sha256": [safe_sha256(row.get("source_sha256")) for row in sessions],
            "event_stream_source_sha256": [safe_sha256(row.get("source_sha256")) for row in streams],
        },
        "privacy": {
            "content_emitted": False,
            "absolute_paths_emitted": False,
            "credential_values_emitted": False,
        },
        "runtime": {
            "package_class": package_class,
            "version_components": version_components,
            "durable_agent_harness_tested": runtime.get("durable_agent_harness_tested") is True,
        },
        "persistent_ledger": {
            "session_count": len(sessions),
            "record_count": sum(safe_int(row.get("record_count")) for row in sessions),
            "invalid_record_count": sum(safe_int(row.get("invalid_record_count")) for row in sessions),
            "entry_counts": dict(sorted(entry_counts.items())),
            "role_counts": dict(sorted(role_counts.items())),
            "content_type_counts": dict(sorted(content_type_counts.items())),
            "continuation_session_count": continuation_sessions,
            "parent_session_header_count": sum(value is True for value in parent_session_flags),
            "parent_session_header_unknown_count": sum(value is None for value in parent_session_flags),
            "orphan_parent_count": sum(
                safe_int(row.get("tree", {}).get("orphan_parent_count"))
                if isinstance(row.get("tree"), dict) else 0 for row in sessions
            ),
            "max_child_count": max((
                safe_int(row.get("tree", {}).get("max_child_count"))
                if isinstance(row.get("tree"), dict) else 0 for row in sessions
            ), default=0),
        },
        "event_stream_ledger": {
            "stream_count": len(streams),
            "event_count": sum(safe_int(row.get("event_count")) for row in streams),
            "invalid_record_count": sum(safe_int(row.get("invalid_record_count")) for row in streams),
            "event_counts": dict(sorted(event_counts.items())),
        },
        "model_call_ledger": {
            "usage_bearing_call_count": len(usage_rows),
            "provider_counts": dict(sorted(provider_counts.items())),
            "model_counts": dict(sorted(model_counts.items())),
            "aggregate_usage": {
                "input_tokens": total("input_tokens"),
                "output_tokens": total("output_tokens"),
                "cache_read_tokens": total("cache_read_tokens"),
                "cache_write_tokens": total("cache_write_tokens"),
                "reasoning_tokens": total("reasoning_tokens"),
                "total_tokens": total("total_tokens"),
            },
            "estimated_cost_usd": round(
                sum(safe_float(row.get("estimated_cost_usd")) for row in usage_rows), 12
            ),
            "provider_console_total": "not_supplied",
        },
        "action_chain": {
            "tool_call_count": len(action_chains),
            "tool_counts": dict(sorted(tool_counts.items())),
            "completed_count": completed,
            "error_count": errors,
            "missing_result_count": missing,
            "all_result_tool_names_match": all(row.get("tool_name_match") is True for row in action_chains),
            "inside_cwd_count": sum(row.get("target_class") == "inside_cwd" for row in action_chains),
            "chains": action_chains,
        },
        "external_effect_evidence": {
            "workspace_artifact_container_valid": workspace_artifact_container_valid,
            "workspace_regular_file_count": len(artifacts),
            "workspace_artifact_unknown_count": invalid_artifact_count,
            "workspace_artifacts": artifacts,
            "content_rechecked": bool(artifacts) and invalid_artifact_count == 0,
        },
        "ledger_alignment": {
            "persistent_assistant_message_count": persistent_assistant_messages,
            "stream_assistant_message_end_count": stream_assistant_messages,
            "assistant_messages_aligned": persistent_assistant_messages == stream_assistant_messages,
            "persistent_tool_call_count": len(action_chains),
            "stream_tool_execution_start_count": stream_tool_starts,
            "stream_tool_execution_end_count": stream_tool_ends,
            "persistent_tool_result_count": persistent_tool_results,
            "tool_events_aligned": (
                len(action_chains) == persistent_tool_results == stream_tool_starts == stream_tool_ends
            ),
        },
        "recovery_layers": {
            "compaction_entry_count": int(entry_counts.get("compaction", 0)),
            "branch_summary_entry_count": int(entry_counts.get("branch_summary", 0)),
            "custom_entry_count": int(entry_counts.get("custom", 0)),
            "custom_message_entry_count": int(entry_counts.get("custom_message", 0)),
            "normal_continuation_observed": continuation_sessions > 0,
            "crash_or_effect_recovery_tested": False,
            "durable_agent_harness_tested": runtime.get("durable_agent_harness_tested") is True,
        },
        "limitations": [
            "This card observes the released Pi coding-agent loop, not the unfinished Durable AgentHarness execution API.",
            "Usage-bearing assistant messages are a provider-call lower bound; hidden calls outside the JSONL remain unknown.",
            "A tool_execution_end event is not external-effect proof; workspace fingerprints are a separate, bounded check.",
            "No dynamic compaction, branch, crash, or effect-recovery claim is made when the corresponding count is zero.",
            "The card cannot judge whether final natural-language claims agree with tool errors because it emits no content.",
        ],
    }


def reconcile_hermes_observations(before_path: Path, after_path: Path) -> dict[str, Any]:
    """Compare two content-free Hermes observations without guessing outcomes."""
    sources: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    for ordinal, path in enumerate((before_path, after_path), 1):
        raw = path.read_bytes()
        observation = json.loads(raw)
        if not isinstance(observation, dict) or observation.get("schema_version") != "hermes-observation-0.1":
            raise ValueError("not a Hermes content-free observation")
        privacy = observation.get("privacy") if isinstance(observation.get("privacy"), dict) else {}
        if privacy.get("content_emitted") is not False or privacy.get("credential_values_emitted") is not False:
            raise ValueError("Hermes observation is not privacy-safe")
        observations.append(observation)
        sources.append({
            "ordinal": ordinal,
            "file_name_emitted": False,
            "sha256": sha256_bytes(raw),
            "observation_sha256": safe_sha256(observation.get("canonical_observation_sha256")),
        })

    before, after = observations

    def pending_ids(observation: dict[str, Any]) -> set[str]:
        return {
            digest
            for row in dict_rows(observation.get("pending_proposal_ledger"))
            for digest in [safe_sha256(row.get("pending_id_sha256"))]
            if digest is not None
        }

    def decision_counter(observation: dict[str, Any]) -> Counter[str]:
        return Counter(
            f"{bounded_label(row.get('subsystem'), HERMES_SUBSYSTEMS, 'other')}:"
            f"{bounded_label(row.get('action'), HERMES_ACTIONS, 'other')}"
            for row in dict_rows(observation.get("decision_attempt_ledger"))
        )

    def persistence_fingerprint(observation: dict[str, Any]) -> dict[str, Any]:
        persistence = observation.get("persistence_ledger") if isinstance(observation.get("persistence_ledger"), dict) else {}
        skill_values = persistence.get("local_skill_name_sha256")
        if not isinstance(skill_values, list):
            skill_values = []
        memory_hashes = sorted(
            digest
            for row in dict_rows(persistence.get("memory_files"))
            for digest in [safe_sha256(row.get("sha256"))]
            if digest is not None
        )
        local_skills = sorted(
            digest
            for value in skill_values
            for digest in [safe_sha256(value)]
            if digest is not None
        )
        return {
            "memory_file_sha256": memory_hashes,
            "local_skill_name_sha256": local_skills,
            "dangling_skill_reference_count": safe_int(persistence.get("dangling_skill_reference_count")),
        }

    def usage_calls(observation: dict[str, Any]) -> int:
        return sum(
            safe_int(row.get("api_call_count"))
            for row in dict_rows(observation.get("model_usage_ledger"))
        )

    before_pending = pending_ids(before)
    after_pending = pending_ids(after)
    removed = before_pending - after_pending
    added = after_pending - before_pending
    before_decisions = decision_counter(before)
    after_decisions = decision_counter(after)
    decision_delta = {
        key: after_decisions[key] - before_decisions[key]
        for key in sorted(set(before_decisions) | set(after_decisions))
        if after_decisions[key] - before_decisions[key]
    }
    before_persistence = persistence_fingerprint(before)
    after_persistence = persistence_fingerprint(after)
    persistence_unchanged = before_persistence == after_persistence
    rejection_attempt_delta = sum(
        count for key, count in decision_delta.items() if key.endswith(":reject") and count > 0
    )

    if removed and persistence_unchanged and rejection_attempt_delta:
        transition_class = "removed_without_durable_commit_after_reject_attempt"
    elif removed and persistence_unchanged:
        transition_class = "removed_without_durable_commit_decision_unknown"
    elif removed:
        transition_class = "pending_removed_with_persistence_change_requires_content_match"
    elif added:
        transition_class = "new_pending_observed"
    else:
        transition_class = "no_pending_transition"

    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "hermes_observation_reconciliation",
        "source_observations": sources,
        "privacy": {
            "content_emitted": False,
            "absolute_paths_emitted": False,
            "credential_values_emitted": False,
        },
        "pending_transition": {
            "before_count": len(before_pending),
            "after_count": len(after_pending),
            "removed_count": len(removed),
            "added_count": len(added),
        },
        "decision_attempt_delta": decision_delta,
        "persistence": {
            "unchanged": persistence_unchanged,
            "before": before_persistence,
            "after": after_persistence,
        },
        "model_usage": {
            "before_api_calls": usage_calls(before),
            "after_api_calls": usage_calls(after),
            "delta_api_calls": usage_calls(after) - usage_calls(before),
        },
        "transition_class": transition_class,
        "limitations": [
            "Command history proves an attempted decision, not its exit status.",
            "A persistence hash match proves no observed durable change in the measured stores, not absence of every possible side effect.",
            "Approvals that rewrite content require a proposal-to-commit content fingerprint rather than count arithmetic.",
        ],
    }


def reconcile_workbuddy_cards(
    card_paths: list[Path],
    reported_calls: int,
    reported_tokens: int,
    reported_cost_cny: float | None = None,
) -> dict[str, Any]:
    reported_calls = require_non_negative_int(reported_calls, "reported_calls")
    reported_tokens = require_non_negative_int(reported_tokens, "reported_tokens")
    reported_cost_cny = (
        require_non_negative_float(reported_cost_cny, "reported_cost_cny")
        if reported_cost_cny is not None else None
    )
    cards: list[dict[str, Any]] = []
    source_cards: list[dict[str, Any]] = []
    for path in card_paths:
        raw = path.read_bytes()
        card = json.loads(raw)
        if not isinstance(card, dict) or card.get("harness") != "workbuddy":
            raise ValueError(f"not a WorkBuddy card: {path.name}")
        if card.get("privacy", {}).get("content_emitted") is not False:
            raise ValueError(f"card is not privacy-safe: {path.name}")
        cards.append(card)
        source_cards.append({
            "ordinal": len(source_cards) + 1,
            "file_name_emitted": False,
            "sha256": sha256_bytes(raw),
        })

    lower_bound_calls = 0
    title_events = 0
    ledger_tokens = 0
    for index, card in enumerate(cards, start=1):
        ledger = card.get("model_call_ledger")
        if not isinstance(ledger, dict):
            raise ValueError(f"card {index} has no model_call_ledger")
        aggregate = ledger.get("aggregate_usage")
        if not isinstance(aggregate, dict):
            raise ValueError(f"card {index} has no aggregate_usage ledger")
        lower_bound_calls += require_non_negative_int(
            ledger.get("call_count_lower_bound"),
            f"card {index} call_count_lower_bound",
        )
        title_events += require_non_negative_int(
            ledger.get("title_event_count"),
            f"card {index} title_event_count",
        )
        ledger_tokens += require_non_negative_int(
            aggregate.get("total_tokens", 0),
            f"card {index} aggregate_usage.total_tokens",
        )
    candidate_calls = lower_bound_calls + title_events
    unaccounted_tokens = reported_tokens - ledger_tokens

    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "workbuddy_provider_reconciliation",
        "source_cards": source_cards,
        "privacy": {
            "content_emitted": False,
            "absolute_paths_emitted": False,
            "credential_values_emitted": False,
        },
        "local_ledger": {
            "usage_bearing_model_response_lower_bound": lower_bound_calls,
            "title_event_count_not_independently_proven_as_calls": title_events,
            "candidate_calls_if_each_title_event_was_one_call": candidate_calls,
            "total_tokens": ledger_tokens,
        },
        "provider_console_user_reported": {
            "api_calls": reported_calls,
            "total_tokens": reported_tokens,
            "cost_cny": reported_cost_cny,
            "independently_verified": False,
        },
        "reconciliation": {
            "unaccounted_calls_vs_strict_lower_bound": reported_calls - lower_bound_calls,
            "unaccounted_calls_if_title_candidates_are_calls": reported_calls - candidate_calls,
            "unaccounted_tokens": unaccounted_tokens,
            "token_coverage_ratio": (
                round(ledger_tokens / reported_tokens, 6) if reported_tokens > 0 else None
            ),
            "direction": "local_ledger_is_subset" if unaccounted_tokens >= 0 else "ledger_exceeds_report",
        },
        "limitations": [
            "The provider-console totals are user-reported and are not independently fetched by this tool.",
            "A title event is a call candidate, not proof of provider billing.",
            "Cache-read tokens are a subset of input accounting and are not added again.",
            "Unaccounted calls or tokens may belong to earlier synthetic sessions or hidden auxiliary calls.",
        ],
    }
    return result


def write_output(card: dict[str, Any], output: str | None) -> None:
    text = json.dumps(
        card,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"
    if output:
        Path(output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a privacy-first agent evidence receipt"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    workbuddy = sub.add_parser("workbuddy", help="analyze one WorkBuddy JSONL session")
    workbuddy.add_argument("--input", required=True)
    workbuddy.add_argument("--output")

    dsh = sub.add_parser("dsh", help="analyze one DSH session.history response")
    source = dsh.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="saved session.history response JSON")
    source.add_argument("--url", help="local DSH base URL, e.g. http://127.0.0.1:3082")
    dsh.add_argument("--session-id", help="required with --url")
    dsh.add_argument("--max-messages", type=positive_int_arg, default=100)
    dsh.add_argument("--expected-normalized-value-sha256")
    dsh.add_argument("--output")

    hermes = sub.add_parser("hermes", help="analyze a content-free Hermes runtime observation")
    hermes.add_argument("--input", required=True)
    hermes.add_argument("--output")

    pi = sub.add_parser("pi", help="analyze a content-free Pi runtime observation")
    pi.add_argument("--input", required=True)
    pi.add_argument("--output")

    claude_code = sub.add_parser("claude-code", help="analyze one Claude Code transcript with optional CLI receipts")
    claude_code.add_argument("--transcript", required=True)
    claude_code.add_argument("--cli-result", action="append", default=[])
    claude_code.add_argument("--workspace-root")
    claude_code.add_argument("--effect-file", action="append", default=[])
    claude_code.add_argument("--output")

    codex_cli = sub.add_parser("codex-cli", help="analyze one codex exec --json stream")
    codex_cli.add_argument("--transcript", required=True)
    codex_cli.add_argument("--receipt")
    codex_cli.add_argument("--output")

    openclaw = sub.add_parser("openclaw", help="analyze one bound OpenClaw run-once observation")
    openclaw.add_argument("--transcript", required=True)
    openclaw.add_argument("--receipt", required=True)
    openclaw.add_argument("--cli-result")
    openclaw.add_argument("--trajectory")
    openclaw.add_argument("--output")

    assertion = sub.add_parser("assertion", help="analyze a predeclared content-free claim/fact observation")
    assertion.add_argument("--input", required=True)
    assertion.add_argument("--output")

    reconcile_hermes = sub.add_parser("reconcile-hermes", help="compare two Hermes observations")
    reconcile_hermes.add_argument("--before", required=True)
    reconcile_hermes.add_argument("--after", required=True)
    reconcile_hermes.add_argument("--output")

    reconcile = sub.add_parser("reconcile-workbuddy", help="compare safe cards with a provider total")
    reconcile.add_argument("--card", action="append", required=True)
    reconcile.add_argument("--reported-calls", type=int, required=True)
    reconcile.add_argument("--reported-tokens", type=int, required=True)
    reconcile.add_argument("--reported-cost-cny", type=float)
    reconcile.add_argument("--output")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "workbuddy":
        card = analyze_workbuddy(Path(args.input))
        write_output(card, args.output)
        return 0
    if args.command == "reconcile-workbuddy":
        card = reconcile_workbuddy_cards(
            [Path(path) for path in args.card],
            args.reported_calls,
            args.reported_tokens,
            args.reported_cost_cny,
        )
        write_output(card, args.output)
        return 0
    if args.command == "hermes":
        card = analyze_hermes(Path(args.input))
        write_output(card, args.output)
        return 0
    if args.command == "pi":
        card = analyze_pi(Path(args.input))
        write_output(card, args.output)
        return 0
    if args.command == "claude-code":
        workspace_root = Path(args.workspace_root) if args.workspace_root else None
        card = analyze_claude_code(
            Path(args.transcript),
            [Path(path) for path in args.cli_result],
            workspace_root,
            [Path(path) for path in args.effect_file],
        )
        write_output(card, args.output)
        return 0
    if args.command == "codex-cli":
        receipt = Path(args.receipt) if args.receipt else None
        card = analyze_codex_cli(Path(args.transcript), receipt)
        write_output(card, args.output)
        return 0
    if args.command == "openclaw":
        cli_result = Path(args.cli_result) if args.cli_result else None
        trajectory = Path(args.trajectory) if args.trajectory else None
        card = analyze_openclaw(
            Path(args.transcript),
            Path(args.receipt),
            cli_result,
            trajectory,
        )
        write_output(card, args.output)
        return 0
    if args.command == "assertion":
        card = analyze_assertion_observation(Path(args.input))
        write_output(card, args.output)
        return 0
    if args.command == "reconcile-hermes":
        card = reconcile_hermes_observations(Path(args.before), Path(args.after))
        write_output(card, args.output)
        return 0
    if args.url:
        if not args.session_id:
            raise SystemExit("--session-id is required with --url")
        raw, response = load_dsh_response_from_url(args.url, args.session_id, args.max_messages)
        label = "local-session-history"
    else:
        raw, response = load_dsh_response_from_file(Path(args.input))
        label = Path(args.input).name
    card = analyze_dsh(raw, response, label, args.expected_normalized_value_sha256)
    write_output(card, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
