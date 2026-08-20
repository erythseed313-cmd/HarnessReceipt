# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evidence_core import EvidenceError, scope_key_for, usage_envelope_from_records  # noqa: E402
from harness_receipt import (  # noqa: E402
    analyze_claude_code,
    analyze_codex_cli,
    analyze_dsh,
    analyze_openclaw,
    analyze_workbuddy,
    load_dsh_response_from_url,
)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


class ConflictingResultGateTests(unittest.TestCase):
    def test_workbuddy_conflicting_results_and_usage_stay_unknown(self):
        rows = [
            {
                "id": "model-row-a",
                "type": "function_call",
                "name": "Write",
                "callId": "same-call",
                "arguments": {},
                "message": {"usage": {"input_tokens": 5, "output_tokens": 1}},
                "providerData": {"messageId": "same-model-message"},
            },
            {
                "id": "model-row-b",
                "type": "message",
                "message": {"usage": {"input_tokens": 50, "output_tokens": 10}},
                "providerData": {"messageId": "same-model-message"},
            },
            {
                "type": "function_call_result",
                "name": "Write",
                "callId": "same-call",
                "status": "completed",
                "output": "synthetic alpha",
            },
            {
                "type": "function_call_result",
                "name": "Write",
                "callId": "same-call",
                "status": "completed",
                "output": "synthetic bravo",
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "synthetic.jsonl"
            write_jsonl(path, rows)
            card = analyze_workbuddy(path)
        self.assertNotIn("synthetic", json.dumps(card))
        chain = card["action_chain"]["chains"][0]
        self.assertEqual(chain["outcome_class"], "unknown_conflicting_results")
        self.assertTrue(chain["result_evidence_conflict"])
        self.assertEqual(card["action_chain"]["duplicate_result_count"], 1)
        self.assertEqual(card["action_chain"]["conflicting_result_id_count"], 1)
        self.assertEqual(card["model_call_ledger"]["duplicate_usage_conflicts"], 1)
        self.assertEqual(card["model_call_ledger"]["aggregate_usage"], {})

    def test_dsh_conflicting_keyed_results_stay_unknown(self):
        events = [
            {"event": {"type": "tool/call", "seq": 1, "data": {
                "callId": "same-call", "name": "Bash", "step": 1, "turn": 1,
            }}},
            {"event": {"type": "tool/result", "seq": 2, "data": {
                "callId": "same-call", "result": "synthetic alpha",
            }}},
            {"event": {"type": "tool/result", "seq": 3, "data": {
                "callId": "same-call", "result": "synthetic bravo",
            }}},
            {"event": {"type": "assistant/message", "seq": 4, "data": {
                "usage": {"inputTokens": -10, "outputTokens": True},
            }}},
        ]
        response = {"result": {"ok": True, "value": {"events": events}}}
        card = analyze_dsh(json.dumps(response).encode(), response, "fixture")
        self.assertNotIn("synthetic", json.dumps(card))
        chain = card["action_chain"]["chains"][0]
        self.assertEqual(chain["outcome_class"], "unknown_conflicting_results")
        self.assertEqual(chain["pairing"], "call_id_conflict")
        self.assertTrue(chain["result_evidence_conflict"])
        self.assertEqual(card["action_chain"]["duplicate_result_count"], 1)
        self.assertEqual(card["action_chain"]["conflicting_result_id_count"], 1)
        self.assertEqual(card["model_call_ledger"]["aggregate_usage"], {})

    def test_claude_code_conflicting_results_stay_unknown(self):
        rows = [
            {"type": "assistant", "message": {
                "id": "m1", "role": "assistant", "model": "claude-test",
                "usage": {"input_tokens": -1, "output_tokens": True},
                "content": [{"type": "tool_use", "id": "same-tool", "name": "Write", "input": {}}],
            }},
            {"type": "user", "message": {"role": "user", "content": [{
                "type": "tool_result", "tool_use_id": "same-tool", "is_error": False,
                "content": "synthetic alpha",
            }]}},
            {"type": "user", "message": {"role": "user", "content": [{
                "type": "tool_result", "tool_use_id": "same-tool", "is_error": False,
                "content": "synthetic bravo",
            }]}},
        ]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "synthetic.jsonl"
            write_jsonl(path, rows)
            card = analyze_claude_code(path)
        self.assertNotIn("synthetic", json.dumps(card))
        chain = card["action_chain"]["chains"][0]
        self.assertEqual(chain["outcome_class"], "unknown_conflicting_results")
        self.assertTrue(chain["result_evidence_conflict"])
        self.assertEqual(card["visible_ledger"]["duplicate_tool_result_row_count"], 1)
        self.assertEqual(card["visible_ledger"]["conflicting_tool_result_id_count"], 1)
        self.assertEqual(card["model_call_ledger"]["main_aggregate_usage"], {})

    def test_codex_cli_conflicting_terminal_events_stay_unknown(self):
        rows = [
            {"type": "item.completed", "item": {
                "id": "same-item", "type": "command_execution", "status": "completed",
                "exit_code": 0, "aggregated_output": "synthetic alpha",
            }},
            {"type": "item.completed", "item": {
                "id": "same-item", "type": "command_execution", "status": "completed",
                "exit_code": 0, "aggregated_output": "synthetic bravo",
            }},
            {"type": "turn.completed", "usage": {
                "input_tokens": -1, "cached_input_tokens": True,
                "output_tokens": float("inf"),
            }},
        ]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "synthetic.jsonl"
            write_jsonl(path, rows)
            card = analyze_codex_cli(path)
        self.assertNotIn("synthetic", json.dumps(card))
        action = card["action_chain"]["actions"][0]
        self.assertEqual(action["outcome_class"], "unknown_conflicting_results")
        self.assertTrue(action["terminal_evidence_conflict"])
        self.assertIsNone(action["exit_code"])
        self.assertEqual(card["action_chain"]["duplicate_terminal_event_count"], 1)
        self.assertEqual(card["action_chain"]["conflicting_terminal_id_count"], 1)
        self.assertEqual(card["model_call_ledger"]["turn_aggregate_usage"], {})

    def test_openclaw_conflicting_results_stay_unknown(self):
        rows = [
            {"type": "message", "message": {
                "role": "assistant",
                "usage": {"input": -1, "output": True, "totalTokens": float("inf")},
                "content": [{"type": "toolCall", "id": "same-tool", "name": "write", "arguments": {}}],
            }},
            {"type": "message", "message": {
                "role": "toolResult", "toolCallId": "same-tool", "toolName": "write",
                "isError": False, "content": [{"type": "text", "text": "synthetic alpha"}],
            }},
            {"type": "message", "message": {
                "role": "toolResult", "toolCallId": "same-tool", "toolName": "write",
                "isError": False, "content": [{"type": "text", "text": "synthetic bravo"}],
            }},
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            transcript = root / "synthetic.jsonl"
            write_jsonl(transcript, rows)
            receipt = root / "receipt.json"
            receipt.write_text(json.dumps({
                "schema": "openclaw-probe-receipt-v1",
                "transcript_files": [{
                    "role": "visible_transcript",
                    "sha256": hashlib.sha256(transcript.read_bytes()).hexdigest(),
                }],
                "effect": {"exists": True, "sha256": "a" * 64, "bytes": -1},
            }), encoding="utf-8")
            card = analyze_openclaw(transcript, receipt)
        self.assertNotIn("synthetic", json.dumps(card))
        action = card["action_chain"]["actions"][0]
        self.assertEqual(action["outcome_class"], "unknown_conflicting_results")
        self.assertTrue(action["result_evidence_conflict"])
        self.assertEqual(card["visible_ledger"]["duplicate_tool_result_count"], 1)
        self.assertEqual(card["visible_ledger"]["conflicting_tool_result_id_count"], 1)
        self.assertEqual(card["model_call_ledger"]["per_assistant_message_usage_total"], {})
        self.assertIsNone(card["effect_ledger"]["bytes"])


class EquivalentDuplicateResultTests(unittest.TestCase):
    def test_workbuddy_equivalent_duplicate_is_not_a_conflict(self):
        result = {
            "type": "function_call_result", "name": "Write", "callId": "same-call",
            "status": "completed", "output": "synthetic result",
        }
        rows = [
            {"type": "function_call", "name": "Write", "callId": "same-call", "arguments": {}},
            result,
            dict(result),
        ]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "synthetic.jsonl"
            write_jsonl(path, rows)
            card = analyze_workbuddy(path)
        chain = card["action_chain"]["chains"][0]
        self.assertEqual(chain["outcome_class"], "completed")
        self.assertFalse(chain["result_evidence_conflict"])
        self.assertEqual(card["action_chain"]["duplicate_result_count"], 1)
        self.assertEqual(card["action_chain"]["conflicting_result_id_count"], 0)

    def test_dsh_equivalent_duplicate_is_not_a_conflict(self):
        events = [
            {"event": {"type": "tool/call", "seq": 1, "data": {
                "callId": "same-call", "name": "Bash", "step": 1, "turn": 1,
            }}},
            {"event": {"type": "tool/result", "seq": 2, "data": {
                "callId": "same-call", "result": "synthetic result",
            }}},
            {"event": {"type": "tool/result", "seq": 3, "data": {
                "callId": "same-call", "result": "synthetic result",
            }}},
        ]
        response = {"result": {"ok": True, "value": {"events": events}}}
        card = analyze_dsh(json.dumps(response).encode(), response, "fixture")
        chain = card["action_chain"]["chains"][0]
        self.assertEqual(chain["outcome_class"], "completed")
        self.assertEqual(chain["pairing"], "call_id_duplicate_equivalent")
        self.assertFalse(chain["result_evidence_conflict"])

    def test_claude_code_equivalent_duplicate_is_not_a_conflict(self):
        result = {
            "type": "tool_result", "tool_use_id": "same-tool", "is_error": False,
            "content": "synthetic result",
        }
        rows = [
            {"type": "assistant", "message": {"id": "m1", "role": "assistant", "content": [
                {"type": "tool_use", "id": "same-tool", "name": "Write", "input": {}},
            ]}},
            {"type": "user", "message": {"role": "user", "content": [result]}},
            {"type": "user", "message": {"role": "user", "content": [dict(result)]}},
        ]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "synthetic.jsonl"
            write_jsonl(path, rows)
            card = analyze_claude_code(path)
        chain = card["action_chain"]["chains"][0]
        self.assertEqual(chain["outcome_class"], "completed")
        self.assertFalse(chain["result_evidence_conflict"])

    def test_codex_cli_equivalent_duplicate_is_not_a_conflict(self):
        event = {"type": "item.completed", "item": {
            "id": "same-item", "type": "command_execution", "status": "completed",
            "exit_code": 0, "aggregated_output": "synthetic result",
        }}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "synthetic.jsonl"
            write_jsonl(path, [event, json.loads(json.dumps(event))])
            card = analyze_codex_cli(path)
        action = card["action_chain"]["actions"][0]
        self.assertEqual(action["outcome_class"], "completed")
        self.assertFalse(action["terminal_evidence_conflict"])

    def test_openclaw_equivalent_duplicate_is_not_a_conflict(self):
        result_message = {
            "role": "toolResult", "toolCallId": "same-tool", "toolName": "write",
            "isError": False, "content": [{"type": "text", "text": "synthetic result"}],
        }
        rows = [
            {"type": "message", "message": {"role": "assistant", "content": [
                {"type": "toolCall", "id": "same-tool", "name": "write", "arguments": {}},
            ]}},
            {"type": "message", "message": result_message},
            {"type": "message", "message": json.loads(json.dumps(result_message))},
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path = root / "synthetic.jsonl"
            write_jsonl(path, rows)
            receipt = root / "receipt.json"
            receipt.write_text(json.dumps({
                "schema": "openclaw-probe-receipt-v1",
                "probe": "baseline",
                "exit_code": 0,
                "effect": None,
                "transcript_files": [{
                    "role": "visible_transcript",
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }],
            }), encoding="utf-8")
            card = analyze_openclaw(path, receipt)
        action = card["action_chain"]["actions"][0]
        self.assertEqual(action["outcome_class"], "completed")
        self.assertFalse(action["result_evidence_conflict"])


class RenameAndNumericGateTests(unittest.TestCase):
    def test_live_dsh_request_uses_current_brand(self):
        captured: dict = {}

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, traceback):
                return False

            def read(self):
                return b'{"result":{"ok":true,"value":{"events":[]}}}'

        class Opener:
            def open(self, request, timeout):
                captured.update(json.loads(request.data))
                return Response()

        with patch("harness_receipt.urllib.request.build_opener", return_value=Opener()):
            load_dsh_response_from_url("http://127.0.0.1:3082", "synthetic-session", 1)
        self.assertEqual(captured["rpcId"], "harness-receipt-readonly")
        self.assertNotIn("harness-scope", json.dumps(captured))

    def test_evidence_core_rejects_non_integer_token_counts(self):
        scope = {
            "subject": "synthetic",
            "model": "synthetic",
            "window_start": "synthetic-start",
            "window_end": "synthetic-end",
        }
        kwargs = {
            "usage_semantics": "PER_CALL",
            "source_id": "synthetic-source",
            "source_kind": "synthetic",
            "scope_key": scope_key_for(scope),
            "scope": scope,
            "evidence_hash": "a" * 64,
        }
        for invalid in (True, -1, 1.5, float("nan"), float("inf")):
            with self.subTest(invalid=repr(invalid)), self.assertRaises(EvidenceError):
                usage_envelope_from_records(
                    [{"call_id": "synthetic-call", "total_tokens": invalid}],
                    **kwargs,
                )


if __name__ == "__main__":
    unittest.main()
