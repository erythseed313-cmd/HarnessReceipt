#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Content-free structural observer for Claude Code JSONL transcripts.

The adapter reads potentially sensitive source files locally, but emits only
counts, bounded labels, sizes, hashes, and canonical tool classes. It never emits prompt,
result, path, session, request, or account values.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


SCHEMA_VERSION = "0.1"
EVENT_TYPES = {"user", "assistant", "system", "result", "ai-title", "tool_progress", "rate_limit_event"}
RECEIPT_KINDS = {"json", "stream-json", "result", "unspecified"}
TERMINAL_REASONS = {"completed", "error", "max_turns", "permission_denied", "cancelled", "unknown"}


def _bounded_label(value: Any, allowed: set[str], default: str = "other") -> str:
    return value if isinstance(value, str) and value in allowed else default


def _tool_class(value: Any) -> str:
    if not isinstance(value, str):
        return "other"
    aliases = {
        "bash": "shell", "shell": "shell", "write": "file_write",
        "read": "file_read", "edit": "file_edit", "multiedit": "file_edit",
        "glob": "file_search", "grep": "file_search", "webfetch": "web_read",
        "websearch": "web_search", "task": "subagent", "askuserquestion": "human_input",
    }
    return aliases.get(value.strip().lower().replace("_", ""), "other")


def _model_family(value: Any) -> str:
    text = value.lower() if isinstance(value, str) else ""
    for needle, family in (
        ("claude", "claude"), ("deepseek", "deepseek"), ("gpt", "gpt"),
        ("gemini", "gemini"), ("qwen", "qwen"), ("llama", "llama"),
    ):
        if needle in text:
            return family
    return "other"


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


def _tool_identity_fingerprint(value: Any) -> str | None:
    """Fingerprint one exact tool name for private binding; never emit it."""
    if not isinstance(value, str) or not value:
        return None
    return _canonical_fingerprint({"tool_name": value})


def _read_json(path: Path) -> tuple[bytes, dict[str, Any]]:
    raw = path.read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("Claude Code CLI result must be a JSON object")
    return raw, value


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


def _normalized_usage(value: Any) -> dict[str, int]:
    if not isinstance(value, dict):
        return {}
    aliases = {
        "input_tokens": "input_tokens",
        "inputTokens": "input_tokens",
        "output_tokens": "output_tokens",
        "outputTokens": "output_tokens",
        "cache_creation_input_tokens": "cache_creation_tokens",
        "cacheCreationInputTokens": "cache_creation_tokens",
        "cache_read_input_tokens": "cache_read_tokens",
        "cacheReadInputTokens": "cache_read_tokens",
    }
    result: dict[str, int] = {}
    for key, target in aliases.items():
        number = value.get(key)
        if isinstance(number, int) and not isinstance(number, bool) and number >= 0:
            result[target] = number
    return result


def _sum_usage(rows: Iterable[dict[str, Any]]) -> dict[str, int]:
    total: Counter[str] = Counter()
    for row in rows:
        for key, number in row.items():
            total[key] += number
    return dict(sorted(total.items()))


def _receipt_semantic_projection(receipt: dict[str, Any]) -> dict[str, Any]:
    turns = receipt.get("num_turns")
    normalized_turns = (
        turns
        if isinstance(turns, int) and not isinstance(turns, bool) and turns >= 0
        else None
    )
    cost = receipt.get("total_cost_usd")
    normalized_cost = (
        float(cost)
        if isinstance(cost, (int, float))
        and not isinstance(cost, bool)
        and math.isfinite(float(cost))
        and cost >= 0
        else None
    )
    model_usage: list[dict[str, Any]] = []
    raw_model_usage = receipt.get("modelUsage")
    if isinstance(raw_model_usage, dict):
        for model, usage_value in raw_model_usage.items():
            model_usage.append({
                "model": model if isinstance(model, str) else "",
                "usage": _normalized_usage(usage_value),
            })
    model_usage.sort(key=lambda row: row["model"])
    denial_tools: dict[str, set[tuple[str, str | None]]] = {}
    raw_denials = receipt.get("permission_denials")
    if isinstance(raw_denials, list):
        for denial in raw_denials:
            if not isinstance(denial, dict):
                continue
            identity = denial.get("tool_use_id")
            if isinstance(identity, str) and identity:
                denial_tools.setdefault(identity, set()).add(
                    (
                        _tool_class(denial.get("tool_name")),
                        _tool_identity_fingerprint(denial.get("tool_name")),
                    )
                )
    denials: list[dict[str, str]] = []
    denial_conflicts: list[str] = []
    for identity, tools in denial_tools.items():
        if len(tools) != 1:
            denial_conflicts.append(identity)
            continue
        tool, tool_identity_fingerprint = next(iter(tools))
        if tool_identity_fingerprint is None:
            denial_conflicts.append(identity)
            continue
        denials.append({
            "tool_use_id": identity,
            "tool": tool,
            "tool_identity_fingerprint": tool_identity_fingerprint,
        })
    denials.sort(key=lambda row: (
        row["tool_use_id"], row["tool"], row["tool_identity_fingerprint"]
    ))
    denial_conflicts.sort()
    return {
        "receipt_kind": _bounded_label(
            receipt.get("receipt_kind", "unspecified"), RECEIPT_KINDS
        ),
        "num_turns": normalized_turns,
        "is_error": receipt.get("is_error") if isinstance(receipt.get("is_error"), bool) else None,
        "terminal_reason": _bounded_label(
            receipt.get("terminal_reason", "unknown"), TERMINAL_REASONS
        ),
        "total_cost_usd": normalized_cost,
        "model_usage": model_usage,
        "permission_denials": denials,
        "permission_denial_conflicting_ids": denial_conflicts,
    }


def _message(record: dict[str, Any]) -> dict[str, Any]:
    value = record.get("message")
    return value if isinstance(value, dict) else {}


def _blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    value = message.get("content")
    if not isinstance(value, list):
        return []
    return [row for row in value if isinstance(row, dict)]


def _message_identity(record: dict[str, Any], message: dict[str, Any], index: int) -> str:
    for value in (message.get("id"), record.get("requestId"), record.get("uuid")):
        if isinstance(value, str) and value:
            return value
    return f"missing-{index}"


def _target_class(tool_input: dict[str, Any], workspace_root: Path | None) -> str:
    raw_path = tool_input.get("file_path") or tool_input.get("path")
    if not isinstance(raw_path, str) or not raw_path:
        return "not_applicable"
    if workspace_root is None:
        return "path_present_not_classified"
    root = workspace_root.resolve()
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        candidate.resolve().relative_to(root)
    except ValueError:
        return "outside_workspace"
    return "inside_workspace"


def _effect_rows(workspace_root: Path | None, effect_paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    root = workspace_root.resolve() if workspace_root is not None else None
    for index, supplied in enumerate(effect_paths):
        candidate = supplied
        if root is not None and not candidate.is_absolute():
            candidate = root / candidate
        target_class = "path_present_not_classified"
        if root is not None:
            try:
                candidate.resolve().relative_to(root)
            except ValueError:
                target_class = "outside_workspace"
            else:
                target_class = "inside_workspace"
        if target_class == "outside_workspace":
            rows.append({"index": index, "target_class": target_class, "status": "not_read"})
            continue
        if not candidate.exists():
            rows.append({"index": index, "target_class": target_class, "status": "absent"})
            continue
        if not candidate.is_file() or candidate.is_symlink():
            rows.append({"index": index, "target_class": target_class, "status": "not_regular_file"})
            continue
        raw = candidate.read_bytes()
        rows.append({
            "index": index,
            "target_class": target_class,
            "status": "present",
            "bytes": len(raw),
            "sha256": _sha256_bytes(raw),
        })
    return rows


def analyze_claude_code(
    transcript_path: Path,
    cli_result_paths: Iterable[Path] = (),
    workspace_root: Path | None = None,
    effect_paths: Iterable[Path] = (),
) -> dict[str, Any]:
    raw, records, invalid_jsonl = _read_jsonl(transcript_path)
    event_counts = Counter(_bounded_label(row.get("type"), EVENT_TYPES) for row in records)

    message_rows = 0
    duplicate_message_rows = 0
    duplicate_usage_conflicts = 0
    model_messages: dict[str, dict[str, Any]] = {}
    transcript_model_names: set[str] = set()
    visible_user_prompts = 0
    tool_result_message_rows = 0
    duplicate_tool_use_rows = 0
    duplicate_tool_result_rows = 0
    conflicting_tool_use_ids: set[str] = set()
    conflicting_tool_result_ids: set[str] = set()
    invalid_tool_block_role_count = 0
    tool_uses: dict[str, dict[str, Any]] = {}
    tool_results: dict[str, dict[str, Any]] = {}
    block_ordinal = 0

    for index, record in enumerate(records):
        message = _message(record)
        role = message.get("role")
        blocks = _blocks(message)
        if record.get("type") == "assistant" and role == "assistant":
            message_rows += 1
            identity = _message_identity(record, message, index)
            usage = _normalized_usage(message.get("usage"))
            raw_model = message.get("model") if isinstance(message.get("model"), str) else ""
            transcript_model_names.add(raw_model)
            if identity in model_messages:
                duplicate_message_rows += 1
                previous = model_messages[identity].get("usage", {})
                if usage and previous and usage != previous:
                    duplicate_usage_conflicts += 1
                    # A split assistant response may appear on more than one
                    # JSONL row.  If those rows disagree about usage, neither
                    # value is trustworthy enough to aggregate.
                    model_messages[identity]["usage"] = {}
            else:
                model_messages[identity] = {
                    "identity_sha256": _sha256_bytes(identity.encode()),
                    "model": _model_family(raw_model),
                    "usage": usage,
                }
        if record.get("type") == "user" and role == "user":
            result_blocks = [row for row in blocks if row.get("type") == "tool_result"]
            if result_blocks:
                tool_result_message_rows += 1
            else:
                visible_user_prompts += 1
        for block in blocks:
            block_ordinal += 1
            if block.get("type") == "tool_use":
                if not (record.get("type") == "assistant" and role == "assistant"):
                    invalid_tool_block_role_count += 1
                    continue
                identity = str(block.get("id") or "")
                if not identity:
                    continue
                tool_input = block.get("input") if isinstance(block.get("input"), dict) else {}
                tool_identity_fingerprint = _tool_identity_fingerprint(block.get("name"))
                signature = _canonical_fingerprint({
                    "name": block.get("name"),
                    "input": block.get("input"),
                })
                proposal = {
                    "tool_use_id_sha256": _sha256_bytes(identity.encode()),
                    "tool": _tool_class(block.get("name")),
                    "target_class": _target_class(tool_input, workspace_root),
                    "input_bytes": len(json.dumps(tool_input, ensure_ascii=False, sort_keys=True)),
                    "conflict": signature is None or tool_identity_fingerprint is None,
                    "_tool_identity_fingerprint": tool_identity_fingerprint,
                    "_signature": signature,
                    "_first_order": block_ordinal,
                }
                if identity in tool_uses:
                    duplicate_tool_use_rows += 1
                    if signature is None or tool_uses[identity]["_signature"] != signature:
                        tool_uses[identity]["conflict"] = True
                        conflicting_tool_use_ids.add(identity)
                    continue
                tool_uses[identity] = proposal
                if signature is None or tool_identity_fingerprint is None:
                    conflicting_tool_use_ids.add(identity)
            if block.get("type") == "tool_result":
                if not (record.get("type") == "user" and role == "user"):
                    invalid_tool_block_role_count += 1
                    continue
                identity = str(block.get("tool_use_id") or "")
                if not identity:
                    continue
                is_error = block.get("is_error") if isinstance(block.get("is_error"), bool) else None
                result_bytes = len(json.dumps(block.get("content"), ensure_ascii=False, sort_keys=True))
                signature = _canonical_fingerprint({
                    "is_error": is_error,
                    "content": block.get("content"),
                })
                if identity in tool_results:
                    duplicate_tool_result_rows += 1
                    if signature is None or tool_results[identity]["_signature"] != signature:
                        tool_results[identity]["conflict"] = True
                        conflicting_tool_result_ids.add(identity)
                    continue
                tool_results[identity] = {
                    "is_error": is_error,
                    "result_bytes": result_bytes,
                    "conflict": signature is None,
                    "_signature": signature,
                    "_first_order": block_ordinal,
                }
                if signature is None:
                    conflicting_tool_result_ids.add(identity)

    cli_receipt_hashes: list[str] = []
    cli_receipt_transcript_bound_count = 0
    cli_receipt_unbound_count = 0
    cli_turns = 0
    cli_cost_total = 0.0
    cli_cost_observed = False
    cli_errors = 0
    terminal_reasons: Counter[str] = Counter()
    receipt_kinds: Counter[str] = Counter()
    permission_denials: dict[str, dict[str, str]] = {}
    permission_denial_conflicting_ids: set[str] = set()
    confirmed_permission_denials: dict[str, str] = {}
    cli_model_usage: dict[str, Counter[str]] = {}
    auxiliary_request_lower_bound = 0
    seen_receipt_hashes: set[str] = set()
    exact_duplicate_receipts = 0
    bound_receipts: list[dict[str, Any]] = []

    for path in cli_result_paths:
        cli_raw, receipt = _read_json(path)
        receipt_hash = _sha256_bytes(cli_raw)
        if receipt_hash in seen_receipt_hashes:
            exact_duplicate_receipts += 1
            continue
        seen_receipt_hashes.add(receipt_hash)
        cli_receipt_hashes.append(receipt_hash)
        receipt_bound = receipt.get("transcript_sha256") == _sha256_bytes(raw)
        if receipt_bound:
            cli_receipt_transcript_bound_count += 1
        else:
            cli_receipt_unbound_count += 1
        receipt_kind = receipt.get("receipt_kind", "unspecified")
        receipt_kinds[_bounded_label(receipt_kind, RECEIPT_KINDS)] += 1
        if not receipt_bound:
            continue
        bound_receipts.append(_receipt_semantic_projection(receipt))

    semantic_groups: dict[str, dict[str, Any]] = {}
    for receipt in bound_receipts:
        signature = _canonical_fingerprint(receipt)
        if signature is not None:
            semantic_groups.setdefault(signature, receipt)
    equivalent_duplicate_receipts = max(0, len(bound_receipts) - len(semantic_groups))
    bound_receipt_conflict = len(semantic_groups) > 1 or (
        bool(bound_receipts) and not semantic_groups
    )
    selected_receipt = (
        next(iter(semantic_groups.values()))
        if len(semantic_groups) == 1 and not bound_receipt_conflict
        else None
    )
    if selected_receipt is not None:
        turns = selected_receipt.get("num_turns")
        if isinstance(turns, int):
            cli_turns = turns
        if selected_receipt.get("is_error") is True:
            cli_errors = 1
        terminal_reasons[selected_receipt["terminal_reason"]] += 1
        cost = selected_receipt.get("total_cost_usd")
        if isinstance(cost, float):
            cli_cost_total = cost
            cli_cost_observed = True
        for model_row in selected_receipt.get("model_usage", []):
            raw_model_name = model_row["model"]
            model_name = _model_family(raw_model_name)
            usage = model_row["usage"]
            cli_model_usage.setdefault(model_name, Counter()).update(usage)
            if raw_model_name not in transcript_model_names:
                auxiliary_request_lower_bound += 1
        for denial in selected_receipt.get("permission_denials", []):
            permission_denials[denial["tool_use_id"]] = denial
        permission_denial_conflicting_ids.update(
            selected_receipt.get("permission_denial_conflicting_ids", [])
        )

    chains: list[dict[str, Any]] = []
    lifecycle_order_conflict_count = 0
    for identity, proposal in tool_uses.items():
        result = tool_results.get(identity)
        denial = permission_denials.get(identity)
        denial_tool = denial.get("tool") if denial is not None else None
        denial_tool_identity = (
            denial.get("tool_identity_fingerprint") if denial is not None else None
        )
        lifecycle_conflict = bool(
            result is not None
            and result.get("_first_order", -1) < proposal.get("_first_order", -1)
        )
        if lifecycle_conflict:
            lifecycle_order_conflict_count += 1
        base_conflict = bool(
            proposal.get("conflict")
            or (result is not None and result.get("conflict") is True)
            or lifecycle_conflict
        )
        denial_evidence_conflict = bool(
            identity in permission_denial_conflicting_ids
            or (
                denial_tool is not None
                and (
                    base_conflict
                    or denial_tool != proposal["tool"]
                    or denial_tool_identity != proposal.get("_tool_identity_fingerprint")
                    or (result is not None and result.get("is_error") is False)
                )
            )
        )
        conflict = base_conflict or denial_evidence_conflict
        denied = denial_tool is not None and not conflict
        if denied:
            confirmed_permission_denials[identity] = denial_tool
        if conflict:
            outcome = "unknown_conflicting_results"
        elif denied:
            outcome = "permission_denied"
        elif result is None:
            outcome = "missing_result"
        elif result.get("is_error") is True:
            outcome = "error"
        elif result.get("is_error") is False:
            outcome = "completed"
        else:
            outcome = "unknown_untyped_result"
        chains.append({
            "tool_use_id_sha256": proposal["tool_use_id_sha256"],
            "tool": "other" if proposal.get("conflict") else proposal["tool"],
            "target_class": "other" if proposal.get("conflict") else proposal["target_class"],
            "input_bytes": None if proposal.get("conflict") else proposal["input_bytes"],
            "outcome_class": outcome,
            "result_present": result is not None,
            "proposal_evidence_conflict": bool(proposal.get("conflict")),
            "result_evidence_conflict": bool(result and result.get("conflict")),
            "lifecycle_order_conflict": lifecycle_conflict,
            "permission_denial_receipt": denied,
            "permission_denial_evidence_conflict": denial_evidence_conflict,
        })

    main_calls = len(model_messages)
    title_events = int(event_counts.get("ai-title", 0))
    call_lower_bound = main_calls + auxiliary_request_lower_bound
    title_relation = "not_observed"
    if title_events:
        title_relation = (
            "auxiliary_usage_candidate_aligned_not_proven"
            if auxiliary_request_lower_bound == title_events
            else "title_event_without_one_to_one_auxiliary_proof"
        )

    model_counts = Counter(row["model"] for row in model_messages.values())
    usage_rows = [row["usage"] for row in model_messages.values() if row.get("usage")]
    effects = _effect_rows(workspace_root, effect_paths)
    return {
        "schema_version": SCHEMA_VERSION,
        "harness": "claude-code",
        "source": {
            "transcript_sha256": _sha256_bytes(raw),
            "transcript_file_name_emitted": False,
            "cli_result_sha256": cli_receipt_hashes,
            "cli_result_file_names_emitted": False,
            "cli_result_kind_counts": dict(sorted(receipt_kinds.items())),
            "cli_result_transcript_bound_count": cli_receipt_transcript_bound_count,
            "cli_result_unbound_count": cli_receipt_unbound_count,
            "cli_result_exact_duplicate_count": exact_duplicate_receipts,
            "cli_result_equivalent_duplicate_count": equivalent_duplicate_receipts,
            "cli_result_conflict_count": int(bound_receipt_conflict),
            "record_count": len(records),
            "invalid_jsonl_count": invalid_jsonl,
        },
        "visible_ledger": {
            "user_prompt_count": visible_user_prompts,
            "assistant_jsonl_row_count": message_rows,
            "distinct_assistant_message_count": main_calls,
            "duplicate_assistant_rows": duplicate_message_rows,
            "duplicate_usage_conflicts": duplicate_usage_conflicts,
            "tool_result_message_row_count": tool_result_message_rows,
            "duplicate_tool_use_row_count": duplicate_tool_use_rows,
            "conflicting_tool_use_id_count": len(conflicting_tool_use_ids),
            "duplicate_tool_result_row_count": duplicate_tool_result_rows,
            "conflicting_tool_result_id_count": len(conflicting_tool_result_ids),
            "invalid_tool_block_role_count": invalid_tool_block_role_count,
        },
        "model_call_ledger": {
            "main_call_count_from_distinct_message_id": main_calls,
            "model_counts": dict(sorted(model_counts.items())),
            "main_aggregate_usage": _sum_usage(usage_rows),
            "cli_num_turns_total": cli_turns if selected_receipt is not None else None,
            "cli_turns_vs_transcript_main_calls": (
                "conflicting_cli_results" if bound_receipt_conflict
                else "aligned" if selected_receipt is not None and cli_turns == main_calls
                else "mismatch" if selected_receipt is not None
                else "unbound_cli_result" if cli_receipt_hashes
                else "unsupported_without_cli_result"
            ),
            "cli_model_usage": {
                model: dict(sorted(usage.items()))
                for model, usage in sorted(cli_model_usage.items())
            },
            "auxiliary_request_count_lower_bound": auxiliary_request_lower_bound,
            "call_count_lower_bound": call_lower_bound,
            "title_event_count": title_events,
            "title_auxiliary_relation": title_relation,
            "cli_reported_cost_usd": round(cli_cost_total, 10) if cli_cost_observed else None,
            "cost_is_billing_proof": False,
        },
        "action_chain": {
            "tool_call_count": len(chains),
            "lifecycle_order_conflict_count": lifecycle_order_conflict_count,
            "tool_counts": dict(sorted(Counter(row["tool"] for row in chains).items())),
            "outcome_counts": dict(sorted(Counter(row["outcome_class"] for row in chains).items())),
            "chains": chains,
        },
        "permission_ledger": {
            "cli_permission_denial_count": len(confirmed_permission_denials),
            "permission_denial_conflict_count": sum(
                row["permission_denial_evidence_conflict"] for row in chains
            ),
            "permission_denials_require_transcript_binding": True,
            "denied_tool_counts": dict(sorted(Counter(
                confirmed_permission_denials.values()
            ).items())),
            "cli_error_receipt_count": cli_errors,
            "terminal_reason_counts": dict(sorted(terminal_reasons.items())),
        },
        "effect_ledger": {
            "effect_count": len(effects),
            "effects": effects,
            "effect_paths_emitted": False,
        },
        "event_counts": dict(sorted(event_counts.items())),
        "privacy": {
            "prompt_content_emitted": False,
            "tool_input_content_emitted": False,
            "tool_result_content_emitted": False,
            "absolute_paths_emitted": False,
            "session_or_request_ids_emitted": False,
            "credential_values_emitted": False,
        },
        "limits": [
            "An ai-title event is only a title-call candidate; auxiliary model usage makes the lower bound stronger but does not prove attribution.",
            "CLI modelUsage is aggregate per model and does not reveal the exact request count for repeated calls to the same model.",
            "A completed tool result is not external-effect proof; effect file hashes are a separate bounded observation.",
            "Plan-mode self-restraint is not a permission denial unless a tool attempt and denial receipt are observed.",
        ],
    }
