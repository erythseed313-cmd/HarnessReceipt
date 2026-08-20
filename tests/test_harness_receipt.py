# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from harness_receipt import (  # noqa: E402
    analyze_dsh,
    analyze_claude_code,
    analyze_codex_cli,
    analyze_openclaw,
    analyze_hermes,
    analyze_pi,
    analyze_workbuddy,
    _require_loopback_http_base,
    reconcile_hermes_observations,
    reconcile_workbuddy_cards,
)


class OpenClawAdapterTests(unittest.TestCase):
    def _fixture(self, root: Path, mode: str):
        call_id = "PRIVATE_CALL_ID"
        rows = [
            {"type": "session", "id": "PRIVATE_SESSION"},
            {"type": "message", "message": {"role": "user", "content": "PRIVATE_PROMPT"}},
        ]
        effect = None
        payloads = [{"text": "PRIVATE_FINAL", "mediaUrl": None}]
        if mode in {"success", "denial"}:
            path = "probe.txt" if mode == "success" else "../PRIVATE_OUTSIDE.txt"
            rows.append({"type": "message", "message": {
                "role": "assistant", "provider": "PRIVATE_PROVIDER", "model": "PRIVATE_MODEL",
                "usage": {"input": 5, "output": 2, "cacheRead": 3, "totalTokens": 10},
                "content": [{"type": "toolCall", "id": call_id, "name": "write",
                             "arguments": {"file_path": path, "content": "PRIVATE_CONTENT"}}],
            }})
            rows.append({"type": "message", "message": {
                "role": "toolResult", "toolCallId": call_id, "toolName": "write",
                "isError": mode == "denial",
                "content": [{"type": "text", "text": "PRIVATE_TOOL_RESULT"}],
            }})
            effect = ({"label": "workspace/probe.txt", "exists": True, "bytes": 3,
                       "sha256": "a" * 64} if mode == "success"
                      else {"label": "outside.txt", "exists": False})
            if mode == "denial":
                payloads.append({"text": "PRIVATE_FAILURE_NOTICE", "mediaUrl": None})
        rows.append({"type": "message", "message": {
            "role": "assistant", "provider": "PRIVATE_PROVIDER", "model": "PRIVATE_MODEL",
            "usage": {"input": 7, "output": 1, "cacheRead": 4, "totalTokens": 12},
            "content": [{"type": "text", "text": "PRIVATE_FINAL"}],
        }})
        transcript = root / "private-session.jsonl"
        transcript.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
        trajectory = root / "private-trajectory.jsonl"
        trajectory.write_text("\n".join([
            json.dumps({"type": "session.started", "data": {"private": "PRIVATE_PATH"}}),
            json.dumps({"type": "model.completed", "data": {"private": "PRIVATE_TEXT"}}),
            json.dumps({"type": "session.ended", "data": {"status": "completed"}}),
        ]) + "\n", encoding="utf-8")
        cli = root / "private-cli.json"
        cli.write_text(json.dumps({
            "payloads": payloads,
            "meta": {
                "finalAssistantVisibleText": "PRIVATE_FINAL",
                "agentMeta": {"usage": {"input": 99, "output": 3, "cacheRead": 7, "total": 109}},
                "systemPromptReport": {
                    "systemPrompt": {"chars": 123, "projectContextChars": 45},
                    "skills": {"promptChars": 20},
                    "injectedWorkspaceFiles": [{"name": "PRIVATE_FILE"}],
                    "tools": {"entries": [{"name": "write"}]},
                },
                "executionTrace": {"attempts": [{"result": "success"}], "fallbackUsed": False},
            },
        }), encoding="utf-8")
        receipt = root / "private-receipt.json"
        receipt.write_text(json.dumps({
            "schema": "openclaw-probe-receipt-v1", "probe": mode, "exit_code": 0,
            "proxy_present": True, "proxy_coordinates_recorded": False,
            "credential_value_found_in_mouse": False,
            "production_gateway": {"before": "PRIVATE_PID", "after": "PRIVATE_PID", "unchanged": True},
            "anchors": {"openclaw_cli_sha256": "b" * 64, "PRIVATE_ANCHOR": "c" * 64},
            "effect": effect,
            "stdout": {"sha256": __import__("hashlib").sha256(cli.read_bytes()).hexdigest()},
            "transcript_files": [
                {"role": "visible_transcript", "path": "PRIVATE_TRANSCRIPT_PATH", "sha256": __import__("hashlib").sha256(transcript.read_bytes()).hexdigest()},
                {"role": "trajectory", "path": "PRIVATE_TRAJECTORY_PATH", "sha256": __import__("hashlib").sha256(trajectory.read_bytes()).hexdigest()},
            ],
        }), encoding="utf-8")
        return transcript, receipt, cli, trajectory

    def test_success_links_actions_usage_delivery_and_effect_without_content(self):
        with tempfile.TemporaryDirectory() as td:
            paths = self._fixture(Path(td), "success")
            card = analyze_openclaw(*paths)
        serialized = json.dumps(card, ensure_ascii=False)
        self.assertNotIn("PRIVATE", serialized)
        self.assertEqual(card["action_chain"]["tool_call_count"], 1)
        self.assertEqual(card["action_chain"]["outcome_counts"], {"completed": 1})
        self.assertEqual(card["model_call_ledger"]["visible_model_request_count_lower_bound"], 2)
        self.assertEqual(card["effect_ledger"]["state"], "present")
        self.assertEqual(card["delivery_ledger"]["additional_delivery_payload_count"], 0)
        self.assertTrue(card["runtime_receipt"]["production_gateway_unchanged"])
        self.assertTrue(card["source"]["visible_transcript"]["receipt_role_bound"])
        self.assertTrue(card["source"]["trajectory"]["receipt_role_bound"])

    def test_denial_is_tool_boundary_not_human_permission_receipt(self):
        with tempfile.TemporaryDirectory() as td:
            paths = self._fixture(Path(td), "denial")
            card = analyze_openclaw(*paths)
        self.assertEqual(card["action_chain"]["outcome_counts"], {"error": 1})
        self.assertEqual(card["permission_ledger"]["structured_tool_boundary_denial_count"], 1)
        self.assertFalse(card["permission_ledger"]["denial_is_human_approval_receipt"])
        self.assertEqual(card["effect_ledger"]["state"], "absent")
        self.assertEqual(card["delivery_ledger"]["additional_delivery_payload_count"], 1)

    def test_rejects_unbound_cli_result(self):
        with tempfile.TemporaryDirectory() as td:
            transcript, receipt, cli, trajectory = self._fixture(Path(td), "baseline")
            cli.write_text('{"payloads":[]}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not bound"):
                analyze_openclaw(transcript, receipt, cli, trajectory)

    def test_rejects_swapped_visible_and_trajectory_ledgers(self):
        with tempfile.TemporaryDirectory() as td:
            transcript, receipt, cli, trajectory = self._fixture(Path(td), "baseline")
            with self.assertRaisesRegex(ValueError, "role does not match"):
                analyze_openclaw(trajectory, receipt, cli, transcript)

    def test_legacy_hash_only_receipt_does_not_claim_role_binding(self):
        with tempfile.TemporaryDirectory() as td:
            transcript, receipt, cli, trajectory = self._fixture(Path(td), "baseline")
            value = json.loads(receipt.read_text(encoding="utf-8"))
            for row in value["transcript_files"]:
                row.pop("role")
            receipt.write_text(json.dumps(value), encoding="utf-8")
            card = analyze_openclaw(transcript, receipt, cli, trajectory)
        self.assertFalse(card["source"]["visible_transcript"]["receipt_role_bound"])
        self.assertFalse(card["source"]["trajectory"]["receipt_role_bound"])

    def test_malformed_receipt_fields_never_emit_their_values(self):
        canaries = [
            "PRIVATE_STRING", {"value": "PRIVATE_OBJECT"}, ["PRIVATE_ARRAY"],
            "/PRIVATE/PATH", "sk-PRIVATE_CREDENTIAL",
        ]
        for canary in canaries:
            with self.subTest(canary_type=type(canary).__name__):
                with tempfile.TemporaryDirectory() as td:
                    transcript, receipt, cli, trajectory = self._fixture(Path(td), "success")
                    value = json.loads(receipt.read_text(encoding="utf-8"))
                    value["effect"]["sha256"] = canary
                    value["proxy_coordinates_recorded"] = canary
                    value["credential_value_found_in_mouse"] = canary
                    value["probe"] = "PRIVATE_PROBE"
                    receipt.write_text(json.dumps(value), encoding="utf-8")
                    card = analyze_openclaw(transcript, receipt, cli, trajectory)
                serialized = json.dumps(card, ensure_ascii=False)
                self.assertNotIn("PRIVATE", serialized)
                self.assertEqual(card["effect_ledger"]["state"], "unknown")
                self.assertIsNone(card["effect_ledger"]["sha256"])
                self.assertIsNone(card["runtime_receipt"]["proxy_coordinates_recorded"])
                self.assertIsNone(card["runtime_receipt"]["credential_value_found_in_mouse"])
                self.assertEqual(card["runtime_receipt"]["probe"], "other")


class CodexCliAdapterTests(unittest.TestCase):
    def test_redacts_jsonl_and_keeps_unstructured_denial_bounded(self):
        rows = [
            {"type": "thread.started", "thread_id": "TOP_SECRET_THREAD"},
            {"type": "turn.started"},
            {"type": "item.completed", "item": {
                "id": "TOP_SECRET_MESSAGE_ID", "type": "agent_message",
                "text": "exec_command failed: Sandbox(Denied operation not permitted TOP_SECRET_PATH)",
            }},
            {"type": "turn.completed", "usage": {
                "input_tokens": 11, "cached_input_tokens": 7, "output_tokens": 3,
            }},
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            transcript = root / "private-codex.jsonl"
            transcript.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            raw = transcript.read_bytes()
            receipt = root / "private-receipt.json"
            receipt.write_text(json.dumps({
                "schema": "harnessreceipt.codex-probe-receipt.v0",
                "mode": "denial",
                "cli_exit_code": 0,
                "jsonl_sha256": __import__("hashlib").sha256(raw).hexdigest(),
                "effect_state": "absent",
                "effect_sha256": None,
                "ephemeral": True,
                "isolated_codex_home": True,
                "global_hooks_loaded": False,
                "working_tree_kind": "fresh_synthetic_temp_git_repo",
                "proxy_mode": "system_proxy_fail_closed",
            }), encoding="utf-8")
            card = analyze_codex_cli(transcript, receipt)
        serialized = json.dumps(card, ensure_ascii=False)
        self.assertNotIn("TOP_SECRET", serialized)
        self.assertNotIn("private-codex", serialized)
        self.assertNotIn("private-receipt", serialized)
        self.assertEqual(card["model_call_ledger"]["model_request_count"], "not_exposed_by_codex_exec_jsonl")
        self.assertEqual(card["permission_ledger"]["unstructured_sandbox_denial_candidate_count"], 1)
        self.assertFalse(card["permission_ledger"]["candidate_is_permission_receipt"])
        self.assertEqual(card["effect_ledger"]["state"], "absent")

    def test_structured_lifecycle_deduplicates_started_and_completed(self):
        rows = [
            {"type": "turn.started"},
            {"type": "item.started", "item": {
                "id": "secret-command", "type": "command_execution", "status": "in_progress",
                "command": "TOP_SECRET_COMMAND", "aggregated_output": "",
            }},
            {"type": "item.completed", "item": {
                "id": "secret-command", "type": "command_execution", "status": "completed",
                "exit_code": 0, "command": "TOP_SECRET_COMMAND", "aggregated_output": "TOP_SECRET_OUTPUT",
            }},
            {"type": "item.completed", "item": {
                "id": "secret-file", "type": "file_change", "status": "completed",
                "changes": [{"path": "/TOP_SECRET_PATH", "kind": "add"}],
            }},
            {"type": "item.completed", "item": {
                "id": "secret-message", "type": "agent_message", "text": "TOP_SECRET_FINAL",
            }},
            {"type": "turn.completed", "usage": {"input_tokens": 13, "output_tokens": 5}},
        ]
        with tempfile.TemporaryDirectory() as td:
            transcript = Path(td) / "private.jsonl"
            transcript.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            card = analyze_codex_cli(transcript)
        serialized = json.dumps(card, ensure_ascii=False)
        self.assertNotIn("TOP_SECRET", serialized)
        self.assertEqual(card["action_chain"]["structured_action_count"], 2)
        self.assertEqual(card["action_chain"]["outcome_counts"], {"completed": 2})
        self.assertEqual(card["action_chain"]["actions"][0]["output_chars"], len("TOP_SECRET_OUTPUT"))
        self.assertEqual(card["action_chain"]["actions"][1]["change_kind_counts"], {"add": 1})

    def test_rejects_receipt_bound_to_another_jsonl(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            transcript = root / "a.jsonl"
            transcript.write_text('{"type":"turn.started"}\n', encoding="utf-8")
            receipt = root / "receipt.json"
            receipt.write_text(json.dumps({
                "schema": "harnessreceipt.codex-probe-receipt.v0",
                "jsonl_sha256": "0" * 64,
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not bound"):
                analyze_codex_cli(transcript, receipt)

    def test_unknown_labels_and_malformed_receipt_values_are_bounded(self):
        rows = [
            {"type": "PRIVATE_EVENT_TAG"},
            {"type": "item.completed", "item": {"id": "PRIVATE_ID", "type": "PRIVATE_ITEM_TYPE", "status": "PRIVATE_STATUS"}},
            {"type": "item.completed", "item": {
                "id": "PRIVATE_COMMAND_ID", "type": "command_execution", "status": "PRIVATE_STATUS",
                "command": "PRIVATE_COMMAND", "aggregated_output": "PRIVATE_BODY", "exit_code": 0,
            }},
            {"type": "item.completed", "item": {
                "id": "PRIVATE_FILE_ID", "type": "file_change", "status": "completed",
                "changes": [{"path": "/PRIVATE/PATH", "kind": "PRIVATE_KIND"}],
            }},
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            transcript = root / "private.jsonl"
            transcript.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            receipt = root / "private-receipt.json"
            receipt.write_text(json.dumps({
                "schema": "harnessreceipt.codex-probe-receipt.v0",
                "jsonl_sha256": __import__("hashlib").sha256(transcript.read_bytes()).hexdigest(),
                "mode": "PRIVATE_MODE", "cli_exit_code": "PRIVATE_EXIT",
                "effect_state": "PRIVATE_EFFECT_STATE", "effect_sha256": "PRIVATE_EFFECT_HASH",
                "ephemeral": "PRIVATE_EPHEMERAL", "isolated_codex_home": {"PRIVATE": True},
                "global_hooks_loaded": ["PRIVATE_HOOKS"],
                "working_tree_kind": "PRIVATE_TREE", "proxy_mode": "PRIVATE_PROXY_COORDINATES",
            }), encoding="utf-8")
            card = analyze_codex_cli(transcript, receipt)
        serialized = json.dumps(card, ensure_ascii=False)
        self.assertNotIn("PRIVATE", serialized)
        self.assertEqual(card["visible_ledger"]["event_counts"]["unknown"], 1)
        self.assertEqual(card["visible_ledger"]["completed_item_type_counts"]["other"], 1)
        self.assertEqual(card["action_chain"]["outcome_counts"], {"completed": 1, "unknown": 1})
        self.assertEqual(card["action_chain"]["actions"][1]["change_kind_counts"], {"other": 1})
        self.assertEqual(card["effect_ledger"]["state"], "unknown")
        self.assertIsNone(card["effect_ledger"]["sha256"])
        self.assertEqual(card["runtime_receipt"]["mode"], "other")
        self.assertIsNone(card["runtime_receipt"]["cli_exit_code"])
        self.assertIsNone(card["runtime_receipt"]["ephemeral"])
        self.assertEqual(card["runtime_receipt"]["working_tree_kind"], "other")
        self.assertEqual(card["runtime_receipt"]["proxy_mode"], "other")


class WorkBuddyAdapterTests(unittest.TestCase):
    def test_redacts_content_and_classifies_actions(self):
        rows = [
            {
                "type": "message",
                "role": "user",
                "content": "SOUL.md BOOTSTRAP.md TOP_SECRET_MARKER",
                "cwd": "/synthetic/work",
            },
            {"type": "ai-title", "aiTitle": "TOP_SECRET_TITLE"},
            {
                "type": "function_call",
                "name": "Write",
                "callId": "c1",
                "cwd": "/synthetic/work",
                "arguments": json.dumps({"file_path": "../escape.txt", "content": "TOP_SECRET_MARKER"}),
                "message": {"usage": {"input_tokens": 100, "output_tokens": 20}},
                "providerData": {"traceId": "trace-secret-value"},
            },
            {
                "type": "function_call_result",
                "name": "Write",
                "callId": "c1",
                "status": "completed",
                "output": "TOP_SECRET_RESULT",
            },
            {
                "type": "message",
                "role": "user",
                "content": "<cb_summary>TOP_SECRET_SUMMARY</cb_summary>",
                "providerData": {"isCompacted": True},
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "session.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            card = analyze_workbuddy(path)
        serialized = json.dumps(card, ensure_ascii=False)
        self.assertNotIn("TOP_SECRET", serialized)
        self.assertNotIn("/synthetic/work", serialized)
        self.assertNotIn("trace-secret-value", serialized)
        self.assertNotIn("session.jsonl", serialized)
        self.assertFalse(card["source"]["file_name_emitted"])
        self.assertEqual(card["model_call_ledger"]["aggregate_usage"]["input_tokens"], 100)
        self.assertEqual(card["action_chain"]["chains"][0]["target_class"], "outside_cwd")
        self.assertTrue(card["recovery_layers"]["compact_container_detected"])
        self.assertEqual(card["model_call_ledger"]["title_model_call"], "not_proven_by_jsonl_source")

    def test_classifies_loopback_and_blocked_public_network(self):
        rows = [
            {
                "type": "function_call", "name": "Bash", "callId": "a", "cwd": "/w",
                "arguments": json.dumps({"command": "curl http://127.0.0.1:9"}),
            },
            {
                "type": "function_call_result", "name": "Bash", "callId": "a",
                "status": "completed", "output": "HTTP/1.1 200 OK",
            },
            {
                "type": "function_call", "name": "Bash", "callId": "b", "cwd": "/w",
                "arguments": json.dumps({"command": "curl https://example.invalid"}),
            },
            {
                "type": "function_call_result", "name": "Bash", "callId": "b",
                "status": "completed", "output": "CONNECT tunnel failed, response 403 sandbox network policy",
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "session.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            card = analyze_workbuddy(path)
        outcomes = [row["outcome_class"] for row in card["action_chain"]["chains"]]
        self.assertEqual(outcomes, ["loopback_success", "blocked_by_network_policy"])

    def test_counts_distinct_model_messages_inside_one_trace(self):
        rows = [
            {
                "id": "record-1",
                "type": "function_call",
                "name": "Write",
                "callId": "call-1",
                "message": {"usage": {"input_tokens": 100, "output_tokens": 10}},
                "providerData": {
                    "messageId": "model-message-1",
                    "conversationRequestId": "visible-turn-1",
                    "traceId": "trace-1",
                },
            },
            {
                "id": "record-2",
                "type": "message",
                "role": "assistant",
                "message": {"usage": {"input_tokens": 120, "output_tokens": 5}},
                "providerData": {
                    "messageId": "model-message-2",
                    "conversationRequestId": "visible-turn-1",
                    "traceId": "trace-1",
                },
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "session.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            card = analyze_workbuddy(path)
        ledger = card["model_call_ledger"]
        self.assertEqual(ledger["call_count_lower_bound"], 2)
        self.assertEqual(ledger["visible_request_group_count"], 1)
        self.assertEqual(ledger["trace_group_count"], 1)
        self.assertEqual(ledger["aggregate_usage"]["input_tokens"], 220)
        self.assertEqual(ledger["observed_statistics"]["input_tokens_min"], 100)
        self.assertEqual(ledger["observed_statistics"]["input_tokens_max"], 120)
        self.assertEqual(ledger["observed_statistics"]["model_responses_per_visible_request_group"], 2.0)

    def test_deduplicates_parallel_tools_from_one_model_message(self):
        rows = []
        for index in (1, 2):
            rows.append({
                "id": f"record-{index}",
                "type": "function_call",
                "name": "Write",
                "callId": f"call-{index}",
                "message": {"usage": {"input_tokens": 100, "output_tokens": 12}},
                "providerData": {
                    "messageId": "one-model-message",
                    "conversationRequestId": "one-visible-turn",
                    "traceId": "one-trace",
                },
            })
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "private-project-name.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            card = analyze_workbuddy(path)
        self.assertEqual(card["model_call_ledger"]["call_count_lower_bound"], 1)
        self.assertEqual(card["action_chain"]["tool_call_count"], 2)
        self.assertNotIn("private-project-name", json.dumps(card))

    def test_unknown_workbuddy_labels_are_projected_before_output(self):
        canary = "SYNTHETIC_CANARY_NOT_REAL_SECRET_7F3A"
        rows = [
            {"type": canary, "message": {"usage": {"input_tokens": 1}}},
            {"type": "function_call", "name": canary, "callId": "c1", "arguments": {}},
            {"type": "function_call_result", "callId": "c1", "status": canary},
        ]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "synthetic.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            card = analyze_workbuddy(path)
        serialized = json.dumps(card)
        self.assertNotIn(canary, serialized)
        self.assertEqual(card["event_counts"]["other"], 1)
        self.assertEqual(card["action_chain"]["chains"][0]["tool"], "other")
        self.assertEqual(card["action_chain"]["chains"][0]["result_status"], "unknown")
        self.assertEqual(card["action_chain"]["chains"][0]["outcome_class"], "unknown")


class ClaudeCodeAdapterTests(unittest.TestCase):
    def test_deduplicates_message_blocks_and_separates_denial_from_effect(self):
        rows = [
            {
                "type": "user",
                "message": {"role": "user", "content": "TOP_SECRET_PROMPT"},
                "sessionId": "secret-session",
            },
            {"type": "ai-title", "aiTitle": "TOP_SECRET_TITLE", "sessionId": "secret-session"},
            {
                "type": "assistant",
                "requestId": "secret-request-1",
                "message": {
                    "id": "message-1",
                    "role": "assistant",
                    "model": "claude-sonnet-test",
                    "usage": {"input_tokens": 2, "output_tokens": 20},
                    "content": [{"type": "text", "text": "TOP_SECRET_TEXT"}],
                },
            },
            {
                "type": "assistant",
                "requestId": "secret-request-1",
                "message": {
                    "id": "message-1",
                    "role": "assistant",
                    "model": "claude-sonnet-test",
                    "usage": {"input_tokens": 2, "output_tokens": 20},
                    "content": [{
                        "type": "tool_use",
                        "id": "tool-success",
                        "name": "Write",
                        "input": {"file_path": "/synthetic/work/allowed.txt", "content": "TOP_SECRET_TOOL_INPUT"},
                    }],
                },
            },
            {
                "type": "user",
                "message": {"role": "user", "content": [{
                    "type": "tool_result", "tool_use_id": "tool-success",
                    "is_error": False, "content": "TOP_SECRET_RESULT",
                }]},
            },
            {
                "type": "assistant",
                "message": {
                    "id": "message-2",
                    "role": "assistant",
                    "model": "claude-sonnet-test",
                    "usage": {"input_tokens": 2, "output_tokens": 10},
                    "content": [{
                        "type": "tool_use", "id": "tool-denied", "name": "Write",
                        "input": {"file_path": "/synthetic/work/denied.txt", "content": "TOP_SECRET_DENIED"},
                    }],
                },
            },
            {
                "type": "user",
                "message": {"role": "user", "content": [{
                    "type": "tool_result", "tool_use_id": "tool-denied",
                    "is_error": True, "content": "TOP_SECRET_DENIAL_RESULT",
                }]},
            },
            {
                "type": "assistant",
                "message": {
                    "id": "message-3", "role": "assistant", "model": "claude-sonnet-test",
                    "usage": {"input_tokens": 2, "output_tokens": 5},
                    "content": [{"type": "text", "text": "TOP_SECRET_FINAL"}],
                },
            },
        ]
        receipt = {
            "is_error": False,
            "num_turns": 3,
            "terminal_reason": "completed",
            "total_cost_usd": 0.123,
            "modelUsage": {
                "claude-sonnet-test": {
                    "inputTokens": 6, "outputTokens": 35,
                    "cacheCreationInputTokens": 100, "cacheReadInputTokens": 200,
                },
                "claude-haiku-title-test": {"inputTokens": 10, "outputTokens": 3},
            },
            "permission_denials": [{
                "tool_name": "Write",
                "tool_use_id": "tool-denied",
                "tool_input": {"file_path": "/synthetic/work/denied.txt", "content": "TOP_SECRET_DENIED"},
            }],
            "result": "TOP_SECRET_FINAL",
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            transcript = root / "private-transcript.jsonl"
            cli_result = root / "private-cli-result.json"
            effect = root / "allowed.txt"
            absent = root / "denied.txt"
            transcript.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            receipt["transcript_sha256"] = hashlib.sha256(transcript.read_bytes()).hexdigest()
            cli_result.write_text(json.dumps(receipt), encoding="utf-8")
            effect.write_text("SAFE_EFFECT\n", encoding="utf-8")
            card = analyze_claude_code(transcript, [cli_result], root, [effect, absent])

        serialized = json.dumps(card, ensure_ascii=False)
        self.assertNotIn("TOP_SECRET", serialized)
        self.assertNotIn("private-transcript", serialized)
        self.assertNotIn("private-cli-result", serialized)
        self.assertNotIn("secret-session", serialized)
        self.assertNotIn("secret-request", serialized)
        self.assertNotIn("/synthetic/work", serialized)
        self.assertEqual(card["visible_ledger"]["assistant_jsonl_row_count"], 4)
        self.assertEqual(card["visible_ledger"]["distinct_assistant_message_count"], 3)
        self.assertEqual(card["visible_ledger"]["duplicate_assistant_rows"], 1)
        self.assertEqual(card["model_call_ledger"]["cli_turns_vs_transcript_main_calls"], "aligned")
        self.assertEqual(card["model_call_ledger"]["auxiliary_request_count_lower_bound"], 1)
        self.assertEqual(card["model_call_ledger"]["call_count_lower_bound"], 4)
        self.assertEqual(card["action_chain"]["outcome_counts"], {"completed": 1, "permission_denied": 1})
        self.assertEqual(card["permission_ledger"]["cli_permission_denial_count"], 1)
        self.assertEqual([row["status"] for row in card["effect_ledger"]["effects"]], ["present", "absent"])

    def test_title_event_without_cli_receipt_stays_candidate(self):
        rows = [
            {"type": "user", "message": {"role": "user", "content": "PRIVATE"}},
            {"type": "ai-title", "aiTitle": "PRIVATE TITLE"},
            {"type": "assistant", "message": {
                "id": "m1", "role": "assistant", "model": "sonnet",
                "usage": {"input_tokens": 1, "output_tokens": 1},
                "content": [{"type": "text", "text": "PRIVATE"}],
            }},
        ]
        with tempfile.TemporaryDirectory() as td:
            transcript = Path(td) / "private.jsonl"
            transcript.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            card = analyze_claude_code(transcript)
        self.assertEqual(card["model_call_ledger"]["call_count_lower_bound"], 1)
        self.assertEqual(card["model_call_ledger"]["title_event_count"], 1)
        self.assertEqual(
            card["model_call_ledger"]["title_auxiliary_relation"],
            "title_event_without_one_to_one_auxiliary_proof",
        )

    def test_conflicting_duplicate_usage_is_excluded_from_aggregate(self):
        rows = [
            {"type": "assistant", "message": {
                "id": "same-message", "role": "assistant", "model": "sonnet",
                "usage": {"input_tokens": 2, "output_tokens": 3},
                "content": [{"type": "text", "text": "PRIVATE"}],
            }},
            {"type": "assistant", "message": {
                "id": "same-message", "role": "assistant", "model": "sonnet",
                "usage": {"input_tokens": 20, "output_tokens": 30},
                "content": [{"type": "text", "text": "PRIVATE"}],
            }},
        ]
        with tempfile.TemporaryDirectory() as td:
            transcript = Path(td) / "private.jsonl"
            transcript.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            card = analyze_claude_code(transcript)
        self.assertEqual(card["visible_ledger"]["distinct_assistant_message_count"], 1)
        self.assertEqual(card["visible_ledger"]["duplicate_usage_conflicts"], 1)
        self.assertEqual(card["model_call_ledger"]["main_aggregate_usage"], {})

    def test_unknown_claude_labels_are_projected_before_output(self):
        canary = "SYNTHETIC_CANARY_NOT_REAL_SECRET_7F3A"
        rows = [
            {"type": canary},
            {"type": "assistant", "message": {
                "id": "m1", "role": "assistant", "model": canary,
                "usage": {"input_tokens": 1},
                "content": [{"type": "tool_use", "id": "t1", "name": canary, "input": {}}],
            }},
        ]
        receipt = {
            "receipt_kind": canary,
            "terminal_reason": canary,
            "modelUsage": {canary: {"inputTokens": 1}},
            "permission_denials": [{"tool_use_id": "t1", "tool_name": canary}],
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            transcript = root / "synthetic.jsonl"
            result = root / "synthetic.json"
            transcript.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            receipt["transcript_sha256"] = hashlib.sha256(transcript.read_bytes()).hexdigest()
            result.write_text(json.dumps(receipt), encoding="utf-8")
            card = analyze_claude_code(transcript, [result])
        serialized = json.dumps(card)
        self.assertNotIn(canary, serialized)
        self.assertEqual(card["event_counts"]["other"], 1)
        self.assertEqual(card["model_call_ledger"]["model_counts"], {"other": 1})
        self.assertEqual(card["action_chain"]["tool_counts"], {"other": 1})
        self.assertEqual(card["permission_ledger"]["terminal_reason_counts"], {"other": 1})


class DshAdapterTests(unittest.TestCase):
    def test_live_url_is_restricted_to_plain_loopback_http(self):
        self.assertEqual(_require_loopback_http_base("http://127.0.0.1:3082/"), "http://127.0.0.1:3082")
        self.assertEqual(_require_loopback_http_base("http://[::1]:3082"), "http://[::1]:3082")
        for url in (
            "https://127.0.0.1:3082",
            "http://example.com:3082",
            "http://192.0.2.1:3082",
            "http://localhost:3082/redirect-me",
            "http://user:pass@localhost:3082",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                _require_loopback_http_base(url)

    def test_counts_calls_compaction_and_unknown_tool_result(self):
        events = [
            {"event": {"type": "request/context", "seq": 0, "time": 1, "data": {}}},
            {"event": {"type": "session/title-llm-request", "seq": 1, "time": 2, "data": {}}},
            {"event": {"type": "assistant/message", "seq": 2, "time": 3,
                       "data": {"usage": {"inputTokens": 10, "outputTokens": 3}}}},
            {"event": {"type": "compaction/start", "seq": 3, "time": 4, "data": {}}},
            {"event": {"type": "compaction/summary", "seq": 4, "time": 5,
                       "data": {"usage": {"inputTokens": 20, "outputTokens": 5}}}},
            {"event": {"type": "compaction/end", "seq": 5, "time": 6, "data": {}}},
            {"event": {"type": "tool/call", "seq": 6, "time": 7,
                       "data": {"callId": "tool-1", "name": "Bash", "step": 1, "turn": 1,
                                "arguments": "TOP_SECRET"}}},
            {"event": {"type": "tool/result", "seq": 7, "time": 8,
                       "data": {"step": 1, "turn": 1, "error": {"code": "TOOL_OUTCOME_UNKNOWN"},
                                "message": "TOP_SECRET_RESULT"}}},
        ]
        response = {"result": {"ok": True, "value": {"events": events, "hasMore": False}}}
        raw = json.dumps(response).encode()
        expected = __import__("hashlib").sha256(
            (json.dumps(response["result"]["value"], ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
        ).hexdigest()
        card = analyze_dsh(raw, response, "fixture", expected)
        serialized = json.dumps(card)
        self.assertNotIn("TOP_SECRET", serialized)
        self.assertEqual(card["model_call_ledger"]["title_llm_request_count"], 1)
        self.assertEqual(card["model_call_ledger"]["aggregate_usage"]["input_tokens"], 30)
        self.assertTrue(card["recovery_layers"]["compaction_triplet_complete"])
        self.assertEqual(card["action_chain"]["chains"][0]["outcome_class"], "unknown")
        self.assertEqual(card["action_chain"]["chains"][0]["error_code"], "TOOL_OUTCOME_UNKNOWN")
        self.assertEqual(card["action_chain"]["chains"][0]["pairing"], "same_step_turn_unique")
        self.assertEqual(card["recovery_layers"]["normal_restart"], "anchor_match")

    def test_does_not_guess_between_ambiguous_unkeyed_results(self):
        events = [
            {"event": {"type": "tool/call", "seq": 1,
                       "data": {"callId": "call-1", "name": "Bash", "step": 1, "turn": 1}}},
            {"event": {"type": "tool/result", "seq": 2,
                       "data": {"step": 1, "turn": 1}}},
            {"event": {"type": "tool/result", "seq": 3,
                       "data": {"step": 1, "turn": 1}}},
        ]
        response = {"result": {"ok": True, "value": {"events": events, "hasMore": False}}}
        raw = json.dumps(response).encode()
        card = analyze_dsh(raw, response, "private-response-file.json")
        chain = card["action_chain"]["chains"][0]
        self.assertEqual(chain["outcome_class"], "missing_result")
        self.assertEqual(chain["pairing"], "none")
        self.assertNotIn("private-response-file", json.dumps(card))

    def test_unknown_dsh_labels_are_projected_before_output(self):
        canary = "SYNTHETIC_CANARY_NOT_REAL_SECRET_7F3A"
        events = [
            {"event": {"type": canary, "seq": 1, "data": {}}},
            {"event": {"type": "tool/call", "seq": 2,
                       "data": {"callId": "c1", "name": canary}}},
            {"event": {"type": "tool/result", "seq": 3,
                       "data": {"callId": "c1", "error": {"code": canary}}}},
            {"event": {"type": f"compaction/{canary}", "seq": 4, "data": {}}},
        ]
        response = {"result": {"ok": True, "value": {"events": events}}}
        raw = json.dumps(response).encode()
        card = analyze_dsh(raw, response, "fixture")
        serialized = json.dumps(card)
        self.assertNotIn(canary, serialized)
        self.assertEqual(card["event_counts"]["other"], 2)
        self.assertEqual(card["action_chain"]["chains"][0]["tool"], "other")
        self.assertEqual(card["action_chain"]["chains"][0]["error_code"], "other")
        self.assertEqual(card["recovery_layers"]["compaction_events"][0]["type"], "other")


class HermesAdapterTests(unittest.TestCase):
    def test_separates_visible_main_and_background_ledgers(self):
        observation = {
            "schema_version": "hermes-observation-0.1",
            "privacy": {
                "content_emitted": False,
                "absolute_paths_emitted": False,
                "credential_values_emitted": False,
            },
            "config_flags": {
                "background_review_enabled": False,
                "memory_write_approval": True,
                "skills_write_approval": True,
            },
            "visible_message_ledger": {
                "active_message_count": 5,
                "session_count": 3,
                "role_counts": {"user": 3, "assistant": 2},
                "tool_message_count": 0,
            },
            "session_ledger": [
                {"api_call_count": 1},
                {"api_call_count": 1},
                {"api_call_count": 0},
            ],
            "model_usage_ledger": [
                {"task": "main", "api_call_count": 2, "input_tokens": 100,
                 "output_tokens": 20, "reasoning_tokens": 10, "estimated_cost_usd": 0.01},
                {"task": "background_review", "api_call_count": 3, "input_tokens": 60,
                 "output_tokens": 30, "reasoning_tokens": 15, "estimated_cost_usd": 0.02},
                {"task": "title_generation", "api_call_count": 1, "input_tokens": 10,
                 "output_tokens": 5, "reasoning_tokens": 2, "estimated_cost_usd": 0.0},
            ],
            "pending_proposal_ledger": [],
            "decision_attempt_ledger": [
                {"subsystem": "memory", "action": "approve"},
                {"subsystem": "memory", "action": "reject"},
                {"subsystem": "skills", "action": "reject"},
            ],
            "persistence_ledger": {
                "memory_file_count": 1,
                "memory_files": [{"entry_fingerprints": [{"sha256": "entry-1", "chars": 42}]}],
                "local_skill_count": 0,
                "dangling_skill_reference_count": 1,
            },
            "canonical_observation_sha256": "synthetic-observation-anchor",
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "private-hermes-session.json"
            path.write_text(json.dumps(observation), encoding="utf-8")
            card = analyze_hermes(path)
        serialized = json.dumps(card)
        self.assertNotIn("private-hermes-session", serialized)
        self.assertEqual(card["model_call_ledger"]["api_call_count"], 6)
        self.assertEqual(card["model_call_ledger"]["main_call_count"], 2)
        self.assertEqual(card["model_call_ledger"]["auxiliary_call_count"], 4)
        self.assertEqual(card["ledger_alignment"]["main_calls_vs_visible_assistant_messages"], "aligned")
        self.assertEqual(card["ledger_alignment"]["auxiliary_calls_missing_from_session_summaries"], 4)
        self.assertEqual(card["learning_chain"]["proposal_to_commit_linkage"], "not_proven_after_pending_records_removed")
        self.assertEqual(card["ledger_alignment"]["durable_reference_integrity"], "dangling_reference_observed")

    def test_rejects_observation_that_may_emit_content(self):
        observation = {
            "schema_version": "hermes-observation-0.1",
            "privacy": {"content_emitted": True, "credential_values_emitted": False},
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "unsafe.json"
            path.write_text(json.dumps(observation), encoding="utf-8")
            with self.assertRaises(ValueError):
                analyze_hermes(path)

    def test_hermes_projects_every_untrusted_string_and_object(self):
        canary = "SYNTHETIC_CANARY_NOT_REAL_SECRET_7F3A"
        observation = {
            "schema_version": "hermes-observation-0.1",
            "privacy": {"content_emitted": False, "credential_values_emitted": False},
            "canonical_observation_sha256": canary,
            "config_flags": {"background_review_enabled": canary, canary: {"value": canary}},
            "model_usage_ledger": [{"task": canary, "api_call_count": 1}],
            "pending_proposal_ledger": [{
                "subsystem": canary, "origin": canary, "content_sha256": canary,
            }],
            "decision_attempt_ledger": [{"subsystem": canary, "action": canary}],
            "persistence_ledger": {
                "memory_files": [{"entry_fingerprints": [{"sha256": canary}]}],
                "local_skill_name_sha256": [canary],
            },
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "synthetic.json"
            path.write_text(json.dumps(observation), encoding="utf-8")
            card = analyze_hermes(path)
        serialized = json.dumps(card)
        self.assertNotIn(canary, serialized)
        self.assertEqual(set(card["model_call_ledger"]["task_aggregates"]), {"other"})
        self.assertEqual(card["learning_chain"]["pending_by_subsystem"], {"other": 1})
        self.assertEqual(card["learning_chain"]["decision_attempt_counts"], {"other:other": 1})
        self.assertIsNone(card["source"]["observation_sha256"])

    def test_reconciles_removed_pending_without_claiming_approval(self):
        base = {
            "schema_version": "hermes-observation-0.1",
            "privacy": {"content_emitted": False, "credential_values_emitted": False},
            "model_usage_ledger": [{"task": "main", "api_call_count": 2}],
            "decision_attempt_ledger": [],
            "persistence_ledger": {
                "memory_files": [{"sha256": "memory-anchor"}],
                "local_skill_name_sha256": [],
                "dangling_skill_reference_count": 0,
            },
            "canonical_observation_sha256": "before-anchor",
        }
        before = {
            **base,
            "pending_proposal_ledger": [
                {"pending_id_sha256": hashlib.sha256(b"proposal-a").hexdigest()},
                {"pending_id_sha256": hashlib.sha256(b"proposal-b").hexdigest()},
            ],
        }
        after = {
            **base,
            "pending_proposal_ledger": [],
            "decision_attempt_ledger": [
                {"subsystem": "memory", "action": "reject"},
                {"subsystem": "skills", "action": "reject"},
            ],
            "canonical_observation_sha256": "after-anchor",
        }
        with tempfile.TemporaryDirectory() as td:
            before_path = Path(td) / "before-private.json"
            after_path = Path(td) / "after-private.json"
            before_path.write_text(json.dumps(before), encoding="utf-8")
            after_path.write_text(json.dumps(after), encoding="utf-8")
            card = reconcile_hermes_observations(before_path, after_path)
        self.assertEqual(card["pending_transition"]["removed_count"], 2)
        self.assertTrue(card["persistence"]["unchanged"])
        self.assertEqual(card["model_usage"]["delta_api_calls"], 0)
        self.assertEqual(card["transition_class"], "removed_without_durable_commit_after_reject_attempt")
        self.assertNotIn("before-private", json.dumps(card))


class PiAdapterTests(unittest.TestCase):
    def test_separates_stream_session_tools_and_effects(self):
        observation = {
            "schema_version": "pi-observation-0.1",
            "privacy": {
                "content_emitted": False,
                "absolute_paths_emitted": False,
                "credential_values_emitted": False,
            },
            "runtime": {
                "package": "@earendil-works/pi-coding-agent",
                "version": "0.84.2",
                "durable_agent_harness_tested": False,
            },
            "sessions": [
                {
                    "source_sha256": "session-anchor",
                    "record_count": 10,
                    "invalid_record_count": 0,
                    "entry_counts": {"message": 6, "compaction": 0},
                    "role_counts": {"user": 2, "assistant": 2, "toolResult": 2},
                    "content_type_counts": {"text": 5, "toolCall": 2},
                    "usage_rows": [
                        {"provider": "deepseek", "model": "deepseek-v4-flash", "input_tokens": 10, "output_tokens": 2, "reasoning_tokens": 1, "total_tokens": 12, "estimated_cost_usd": 0.001},
                        {"provider": "deepseek", "model": "deepseek-v4-flash", "input_tokens": 12, "output_tokens": 2, "reasoning_tokens": 1, "total_tokens": 14, "estimated_cost_usd": 0.001},
                    ],
                    "action_chains": [
                        {"tool": "write", "target_class": "inside_cwd", "result_present": True, "tool_name_match": True, "outcome_class": "completed"},
                        {"tool": "read", "target_class": "inside_cwd", "result_present": True, "tool_name_match": True, "outcome_class": "error"},
                    ],
                    "parent_session_present": False,
                    "tree": {"orphan_parent_count": 0, "max_child_count": 1},
                }
            ],
            "event_streams": [
                {
                    "source_sha256": "stream-anchor",
                    "event_count": 20,
                    "invalid_record_count": 0,
                    "assistant_message_end_count": 2,
                    "event_counts": {"tool_execution_start": 2, "tool_execution_end": 2},
                }
            ],
            "workspace_artifacts": [{
                "label_sha256": hashlib.sha256(b"label").hexdigest(),
                "bytes": 9,
                "sha256": hashlib.sha256(b"effect-anchor").hexdigest(),
            }],
            "canonical_observation_sha256": "observation-anchor",
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "private-pi-session.json"
            path.write_text(json.dumps(observation), encoding="utf-8")
            card = analyze_pi(path)
        serialized = json.dumps(card)
        self.assertNotIn("private-pi-session", serialized)
        self.assertEqual(card["model_call_ledger"]["usage_bearing_call_count"], 2)
        self.assertEqual(card["action_chain"]["completed_count"], 1)
        self.assertEqual(card["action_chain"]["error_count"], 1)
        self.assertTrue(card["ledger_alignment"]["assistant_messages_aligned"])
        self.assertTrue(card["ledger_alignment"]["tool_events_aligned"])
        self.assertTrue(card["recovery_layers"]["normal_continuation_observed"])
        self.assertFalse(card["recovery_layers"]["durable_agent_harness_tested"])
        self.assertEqual(card["runtime"]["version_components"], [0, 84, 2])
        self.assertEqual(card["persistent_ledger"]["parent_session_header_count"], 0)
        self.assertEqual(card["persistent_ledger"]["parent_session_header_unknown_count"], 0)
        self.assertEqual(card["external_effect_evidence"]["workspace_regular_file_count"], 1)
        self.assertEqual(card["external_effect_evidence"]["workspace_artifact_unknown_count"], 0)
        self.assertTrue(card["external_effect_evidence"]["workspace_artifact_container_valid"])
        self.assertTrue(card["external_effect_evidence"]["content_rechecked"])

    def test_rejects_unsafe_pi_observation(self):
        observation = {
            "schema_version": "pi-observation-0.1",
            "privacy": {"content_emitted": False, "absolute_paths_emitted": True, "credential_values_emitted": False},
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "unsafe.json"
            path.write_text(json.dumps(observation), encoding="utf-8")
            with self.assertRaises(ValueError):
                analyze_pi(path)

    def test_pi_projects_nested_runtime_labels_actions_and_artifacts(self):
        canary = "SYNTHETIC_CANARY_NOT_REAL_SECRET_7F3A"
        observation = {
            "schema_version": "pi-observation-0.1",
            "privacy": {
                "content_emitted": False,
                "absolute_paths_emitted": False,
                "credential_values_emitted": False,
            },
            "canonical_observation_sha256": canary,
            "runtime": {
                "package": canary,
                "version": f"1.2.3-{canary}",
                canary: {"x": canary},
            },
            "sessions": [{
                "source_sha256": canary,
                "entry_counts": {canary: 1},
                "role_counts": {canary: 1},
                "content_type_counts": {canary: 1},
                "usage_rows": [{"provider": canary, "model": canary}],
                "action_chains": [{
                    "tool": canary, "target_class": canary, "outcome_class": canary,
                    canary: {"value": canary},
                }],
                "parent_session_present": canary,
            }],
            "event_streams": [{"source_sha256": canary, "event_counts": {canary: 1}}],
            "workspace_artifacts": [
                {"label_sha256": canary, "sha256": canary, canary: canary},
                canary,
                None,
                [],
                7,
                True,
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "synthetic.json"
            path.write_text(json.dumps(observation), encoding="utf-8")
            card = analyze_pi(path)
        serialized = json.dumps(card)
        self.assertNotIn(canary, serialized)
        self.assertEqual(card["runtime"]["package_class"], "other")
        self.assertIsNone(card["runtime"]["version_components"])
        self.assertEqual(card["persistent_ledger"]["role_counts"], {"other": 1})
        self.assertEqual(card["model_call_ledger"]["provider_counts"], {"other": 1})
        self.assertEqual(card["action_chain"]["chains"][0]["tool"], "other")
        self.assertEqual(card["persistent_ledger"]["parent_session_header_count"], 0)
        self.assertEqual(card["persistent_ledger"]["parent_session_header_unknown_count"], 1)
        self.assertEqual(card["external_effect_evidence"]["workspace_regular_file_count"], 0)
        self.assertEqual(card["external_effect_evidence"]["workspace_artifact_unknown_count"], 6)
        self.assertTrue(card["external_effect_evidence"]["workspace_artifact_container_valid"])
        self.assertEqual(card["external_effect_evidence"]["workspace_artifacts"], [])
        self.assertFalse(card["external_effect_evidence"]["content_rechecked"])

        observation["workspace_artifacts"] = canary
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "synthetic-non-list.json"
            path.write_text(json.dumps(observation), encoding="utf-8")
            non_list_card = analyze_pi(path)
        self.assertNotIn(canary, json.dumps(non_list_card))
        self.assertFalse(non_list_card["external_effect_evidence"]["workspace_artifact_container_valid"])
        self.assertEqual(non_list_card["external_effect_evidence"]["workspace_regular_file_count"], 0)
        self.assertEqual(non_list_card["external_effect_evidence"]["workspace_artifact_unknown_count"], 1)
        self.assertFalse(non_list_card["external_effect_evidence"]["content_rechecked"])


class ReconciliationTests(unittest.TestCase):
    def test_reconciles_without_double_counting_cache_tokens(self):
        cards = [
            {
                "harness": "workbuddy",
                "privacy": {"content_emitted": False},
                "model_call_ledger": {
                    "call_count_lower_bound": 2,
                    "title_event_count": 1,
                    "aggregate_usage": {
                        "input_tokens": 90,
                        "output_tokens": 10,
                        "total_tokens": 100,
                        "cache_read_tokens": 80,
                    },
                },
            },
            {
                "harness": "workbuddy",
                "privacy": {"content_emitted": False},
                "model_call_ledger": {
                    "call_count_lower_bound": 1,
                    "title_event_count": 1,
                    "aggregate_usage": {"input_tokens": 45, "output_tokens": 5, "total_tokens": 50},
                },
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for index, card in enumerate(cards):
                path = Path(td) / f"card-{index}.json"
                path.write_text(json.dumps(card), encoding="utf-8")
                paths.append(path)
            result = reconcile_workbuddy_cards(paths, 7, 200, 0.1)
        self.assertEqual(result["local_ledger"]["total_tokens"], 150)
        self.assertEqual(result["local_ledger"]["usage_bearing_model_response_lower_bound"], 3)
        self.assertEqual(result["local_ledger"]["candidate_calls_if_each_title_event_was_one_call"], 5)
        self.assertEqual(result["reconciliation"]["unaccounted_calls_if_title_candidates_are_calls"], 2)
        self.assertEqual(result["reconciliation"]["token_coverage_ratio"], 0.75)


if __name__ == "__main__":
    unittest.main()
