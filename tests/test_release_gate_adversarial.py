# SPDX-License-Identifier: Apache-2.0

from contextlib import redirect_stderr

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evidence_core import (  # noqa: E402
    EvidenceError,
    make_envelope,
    reconcile_observations,
    scope_key_for,
    usage_envelope_from_records,
)
from harness_receipt import (  # noqa: E402
    analyze_claude_code,
    analyze_codex_cli,
    analyze_dsh,
    analyze_openclaw,
    analyze_workbuddy,
    build_parser,
    load_dsh_response_from_url,
    reconcile_workbuddy_cards,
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
            def __init__(self, payload):
                self.payload = payload

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, traceback):
                return False

            def read(self):
                return json.dumps({
                    "type": "server-response",
                    "rpcId": self.payload["rpcId"],
                    "result": {"ok": True, "value": {"events": []}},
                }).encode()

        class Opener:
            def open(self, request, timeout):
                captured.update(json.loads(request.data))
                return Response(captured)

        with patch("harness_receipt.urllib.request.build_opener", return_value=Opener()):
            load_dsh_response_from_url("http://127.0.0.1:3082", "synthetic-session", 1)
        self.assertTrue(captured["rpcId"].startswith("harness-receipt-readonly-"))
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


class ProposalAndLifecycleGateTests(unittest.TestCase):
    def test_workbuddy_conflicting_proposals_and_result_before_call_stay_unknown(self):
        conflict_rows = [
            {"type": "function_call", "callId": "same", "name": "Write", "arguments": {"path": "alpha"}},
            {"type": "function_call", "callId": "same", "name": "Bash", "arguments": {"path": "bravo"}},
            {"type": "function_call_result", "callId": "same", "name": "Write", "status": "completed"},
        ]
        precall_rows = [conflict_rows[2], conflict_rows[0]]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "fixture.jsonl"
            for rows in (conflict_rows, precall_rows):
                write_jsonl(path, rows)
                card = analyze_workbuddy(path)
                self.assertEqual(card["action_chain"]["tool_call_count"], 1)
                self.assertEqual(
                    card["action_chain"]["chains"][0]["outcome_class"],
                    "unknown_conflicting_results",
                )

    def test_dsh_conflicting_proposals_and_result_before_call_stay_unknown(self):
        conflict_events = [
            {"event": {"type": "tool/call", "seq": 1, "data": {"callId": "same", "name": "Bash"}}},
            {"event": {"type": "tool/call", "seq": 2, "data": {"callId": "same", "name": "Write"}}},
            {"event": {"type": "tool/result", "seq": 3, "data": {"callId": "same"}}},
        ]
        for events in (conflict_events, [conflict_events[2], conflict_events[0]]):
            response = {"result": {"ok": True, "value": {"events": events}}}
            card = analyze_dsh(json.dumps(response).encode(), response, "fixture")
            self.assertEqual(card["action_chain"]["tool_call_count"], 1)
            self.assertEqual(
                card["action_chain"]["chains"][0]["outcome_class"],
                "unknown_conflicting_results",
            )

    def test_claude_conflicting_proposals_and_result_before_call_stay_unknown(self):
        call_a = {"type": "tool_use", "id": "same", "name": "Write", "input": {"path": "alpha"}}
        call_b = {"type": "tool_use", "id": "same", "name": "Bash", "input": {"path": "bravo"}}
        result = {"type": "tool_result", "tool_use_id": "same", "is_error": False, "content": "done"}
        fixtures = (
            [
                {"type": "assistant", "message": {"role": "assistant", "content": [call_a, call_b]}},
                {"type": "user", "message": {"role": "user", "content": [result]}},
            ],
            [
                {"type": "user", "message": {"role": "user", "content": [result]}},
                {"type": "assistant", "message": {"role": "assistant", "content": [call_a]}},
            ],
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "fixture.jsonl"
            for rows in fixtures:
                write_jsonl(path, rows)
                card = analyze_claude_code(path)
                self.assertEqual(card["action_chain"]["tool_call_count"], 1)
                self.assertEqual(
                    card["action_chain"]["chains"][0]["outcome_class"],
                    "unknown_conflicting_results",
                )

    def test_openclaw_conflicting_proposals_and_result_before_call_stay_unknown(self):
        call_a = {"type": "toolCall", "id": "same", "name": "write", "arguments": {"path": "alpha"}}
        call_b = {"type": "toolCall", "id": "same", "name": "exec", "arguments": {"path": "bravo"}}
        result = {"role": "toolResult", "toolCallId": "same", "toolName": "write", "isError": False}
        fixtures = (
            [
                {"type": "message", "message": {"role": "assistant", "content": [call_a, call_b]}},
                {"type": "message", "message": result},
            ],
            [
                {"type": "message", "message": result},
                {"type": "message", "message": {"role": "assistant", "content": [call_a]}},
            ],
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            transcript = root / "fixture.jsonl"
            receipt = root / "receipt.json"
            for rows in fixtures:
                write_jsonl(transcript, rows)
                receipt.write_text(json.dumps({
                    "schema": "openclaw-probe-receipt-v1",
                    "transcript_files": [{
                        "role": "visible_transcript",
                        "sha256": hashlib.sha256(transcript.read_bytes()).hexdigest(),
                    }],
                    "effect": None,
                }), encoding="utf-8")
                card = analyze_openclaw(transcript, receipt)
                self.assertEqual(card["action_chain"]["tool_call_count"], 1)
                self.assertEqual(
                    card["action_chain"]["actions"][0]["outcome_class"],
                    "unknown_conflicting_results",
                )

    def test_codex_completed_before_started_and_conflicting_proposals_stay_unknown(self):
        terminal = {"type": "item.completed", "item": {
            "id": "same", "type": "command_execution", "command": "alpha",
            "status": "completed", "exit_code": 0,
        }}
        start_a = {"type": "item.started", "item": {
            "id": "same", "type": "command_execution", "command": "alpha",
        }}
        start_b = {"type": "item.started", "item": {
            "id": "same", "type": "command_execution", "command": "bravo",
        }}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "fixture.jsonl"
            for rows in ([terminal, start_a], [start_a, start_b, terminal]):
                write_jsonl(path, rows)
                card = analyze_codex_cli(path)
                self.assertEqual(
                    card["action_chain"]["actions"][0]["outcome_class"],
                    "unknown_conflicting_results",
                )

    def test_equivalent_duplicate_proposals_dedupe_to_one_completed_action(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wb = root / "wb.jsonl"
            call = {"type": "function_call", "callId": "same", "name": "Write", "arguments": {}}
            write_jsonl(wb, [call, dict(call), {
                "type": "function_call_result", "callId": "same", "name": "Write", "status": "completed",
            }])
            card = analyze_workbuddy(wb)
            self.assertEqual(card["action_chain"]["tool_call_count"], 1)
            self.assertEqual(card["action_chain"]["chains"][0]["outcome_class"], "completed")

            dsh_call_a = {"event": {"type": "tool/call", "seq": 1, "data": {"callId": "same", "name": "Bash"}}}
            dsh_call_b = {"event": {"type": "tool/call", "seq": 2, "data": {"callId": "same", "name": "Bash"}}}
            dsh_result = {"event": {"type": "tool/result", "seq": 3, "data": {"callId": "same"}}}
            response = {"result": {"ok": True, "value": {"events": [dsh_call_a, dsh_call_b, dsh_result]}}}
            card = analyze_dsh(json.dumps(response).encode(), response, "fixture")
            self.assertEqual(card["action_chain"]["tool_call_count"], 1)
            self.assertEqual(card["action_chain"]["chains"][0]["outcome_class"], "completed")

            cc = root / "cc.jsonl"
            cc_call = {"type": "tool_use", "id": "same", "name": "Write", "input": {}}
            write_jsonl(cc, [
                {"type": "assistant", "message": {"role": "assistant", "content": [cc_call, cc_call]}},
                {"type": "user", "message": {"role": "user", "content": [{
                    "type": "tool_result", "tool_use_id": "same", "is_error": False,
                }]}},
            ])
            card = analyze_claude_code(cc)
            self.assertEqual(card["action_chain"]["tool_call_count"], 1)
            self.assertEqual(card["action_chain"]["chains"][0]["outcome_class"], "completed")

            codex = root / "codex.jsonl"
            codex_start = {"type": "item.started", "item": {
                "id": "same", "type": "command_execution", "command": "alpha",
            }}
            write_jsonl(codex, [codex_start, codex_start, {"type": "item.completed", "item": {
                "id": "same", "type": "command_execution", "command": "alpha",
                "status": "completed", "exit_code": 0,
            }}])
            card = analyze_codex_cli(codex)
            self.assertEqual(card["action_chain"]["structured_action_count"], 1)
            self.assertEqual(card["action_chain"]["actions"][0]["outcome_class"], "completed")

            oc = root / "oc.jsonl"
            oc_call = {"type": "toolCall", "id": "same", "name": "write", "arguments": {}}
            write_jsonl(oc, [
                {"type": "message", "message": {"role": "assistant", "content": [oc_call, oc_call]}},
                {"type": "message", "message": {
                    "role": "toolResult", "toolCallId": "same", "toolName": "write", "isError": False,
                }},
            ])
            receipt = root / "oc-receipt.json"
            receipt.write_text(json.dumps({
                "schema": "openclaw-probe-receipt-v1",
                "transcript_files": [{
                    "role": "visible_transcript",
                    "sha256": hashlib.sha256(oc.read_bytes()).hexdigest(),
                }],
                "effect": None,
            }), encoding="utf-8")
            card = analyze_openclaw(oc, receipt)
            self.assertEqual(card["action_chain"]["tool_call_count"], 1)
            self.assertEqual(card["action_chain"]["actions"][0]["outcome_class"], "completed")

    def test_cross_bound_tool_identity_conflicts_stay_unknown(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wb = root / "wb.jsonl"
            write_jsonl(wb, [
                {"type": "function_call", "callId": "same", "name": "Write", "arguments": {}},
                {"type": "function_call_result", "callId": "same", "name": "Bash", "status": "completed"},
            ])
            wb_card = analyze_workbuddy(wb)
            self.assertEqual(
                wb_card["action_chain"]["chains"][0]["outcome_class"],
                "unknown_conflicting_results",
            )
            self.assertTrue(wb_card["action_chain"]["chains"][0]["tool_identity_conflict"])

            oc = root / "oc.jsonl"
            write_jsonl(oc, [
                {"type": "message", "message": {"role": "assistant", "content": [
                    {"type": "toolCall", "id": "same", "name": "write", "arguments": {}},
                ]}},
                {"type": "message", "message": {
                    "role": "toolResult", "toolCallId": "same", "toolName": "exec",
                    "isError": False,
                }},
            ])
            receipt = root / "oc-receipt.json"
            receipt.write_text(json.dumps({
                "schema": "openclaw-probe-receipt-v1",
                "transcript_files": [{
                    "role": "visible_transcript",
                    "sha256": hashlib.sha256(oc.read_bytes()).hexdigest(),
                }],
                "effect": None,
            }), encoding="utf-8")
            oc_card = analyze_openclaw(oc, receipt)
            self.assertEqual(
                oc_card["action_chain"]["actions"][0]["outcome_class"],
                "unknown_conflicting_results",
            )
            self.assertTrue(oc_card["action_chain"]["actions"][0]["tool_identity_conflict"])

    def test_codex_file_change_proposal_payload_is_bound(self):
        rows = [
            {"type": "item.started", "item": {
                "id": "same", "type": "file_change",
                "changes": [{"path": "synthetic-a", "kind": "add"}],
            }},
            {"type": "item.started", "item": {
                "id": "same", "type": "file_change",
                "changes": [{"path": "synthetic-b", "kind": "delete"}],
            }},
            {"type": "item.completed", "item": {
                "id": "same", "type": "file_change", "status": "completed",
                "changes": [{"path": "synthetic-b", "kind": "delete"}],
            }},
        ]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "codex.jsonl"
            write_jsonl(path, rows)
            card = analyze_codex_cli(path)
        action = card["action_chain"]["actions"][0]
        self.assertEqual(action["outcome_class"], "unknown_conflicting_results")
        self.assertTrue(action["proposal_evidence_conflict"])

    def test_codex_missing_file_changes_stay_unknown_instead_of_zero(self):
        fixtures = (
            (
                [
                    {"type": "item.started", "item": {
                        "id": "same", "type": "file_change",
                        "changes": [{"path": "synthetic-a", "kind": "add"}],
                    }},
                    {"type": "item.completed", "item": {
                        "id": "same", "type": "file_change", "status": "completed",
                    }},
                ],
                None,
                None,
            ),
            (
                [{"type": "item.completed", "item": {
                    "id": "same", "type": "file_change", "status": "completed",
                }}],
                None,
                None,
            ),
            (
                [{"type": "item.completed", "item": {
                    "id": "same", "type": "file_change", "status": "completed",
                    "changes": [],
                }}],
                0,
                {},
            ),
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "codex.jsonl"
            for rows, expected_count, expected_kinds in fixtures:
                with self.subTest(rows=rows):
                    write_jsonl(path, rows)
                    action = analyze_codex_cli(path)["action_chain"]["actions"][0]
                    self.assertEqual(action["outcome_class"], "completed")
                    self.assertEqual(action["change_count"], expected_count)
                    self.assertEqual(action["change_kind_counts"], expected_kinds)

    def test_dsh_seq_and_result_shapes_fail_closed(self):
        fixtures = (
            [
                {"event": {"type": "tool/call", "seq": 10, "data": {"callId": "same", "name": "Bash"}}},
                {"event": {"type": "tool/result", "seq": 5, "data": {"callId": "same"}}},
            ],
            [
                {"event": {"type": "tool/result", "seq": 5, "data": {"callId": "same"}}},
                {"event": {"type": "tool/call", "seq": 10, "data": {"callId": "same", "name": "Bash"}}},
            ],
            [
                {"event": {"type": "tool/call", "seq": 1, "data": {"callId": "same", "name": "Bash", "step": 1, "turn": 1}}},
                {"event": {"type": "tool/result", "seq": 2, "data": "invalid"}},
            ],
            [
                {"event": {"type": "tool/call", "seq": 1, "data": {"callId": "same", "name": "Bash"}}},
                {"event": {"type": "tool/result", "seq": 2, "data": {"callId": "same", "error": "invalid"}}},
            ],
            [
                {"event": {"type": "tool/call", "seq": 1, "data": {"callId": "same", "name": "Bash"}}},
                {"event": {"type": "tool/result", "seq": 1, "data": {"callId": "same"}}},
            ],
            [
                {"event": {"type": "tool/call", "data": {"callId": "same", "name": "Bash"}}},
                {"event": {"type": "tool/result", "seq": 2, "data": {"callId": "same"}}},
            ],
        )
        for events in fixtures:
            with self.subTest(events=events):
                response = {"result": {"ok": True, "value": {"events": events}}}
                card = analyze_dsh(json.dumps(response).encode(), response, "fixture")
                self.assertNotEqual(
                    card["action_chain"]["chains"][0]["outcome_class"], "completed"
                )

    def test_dsh_unkeyed_fallback_requires_strict_types_and_two_way_uniqueness(self):
        aliases = (
            {"step": True, "turn": 2},
            {"step": 1, "turn": 2.0},
        )
        for result_markers in aliases:
            with self.subTest(result_markers=result_markers):
                events = [
                    {"event": {"type": "tool/call", "seq": 1,
                               "data": {"name": "Bash", "step": 1, "turn": 2}}},
                    {"event": {"type": "tool/result", "seq": 2,
                               "data": result_markers}},
                ]
                response = {"result": {"ok": True, "value": {"events": events}}}
                chain = analyze_dsh(
                    json.dumps(response).encode(), response, "fixture"
                )["action_chain"]["chains"][0]
                self.assertEqual(chain["outcome_class"], "missing_result")
                self.assertEqual(chain["pairing"], "none")

        valid_events = [
            {"event": {"type": "tool/call", "seq": 1,
                       "data": {"name": "Bash", "step": 1, "turn": 2}}},
            {"event": {"type": "tool/result", "seq": 2,
                       "data": {"step": 1, "turn": 2}}},
        ]
        valid_response = {"result": {"ok": True, "value": {"events": valid_events}}}
        valid_chain = analyze_dsh(
            json.dumps(valid_response).encode(), valid_response, "fixture"
        )["action_chain"]["chains"][0]
        self.assertEqual(valid_chain["outcome_class"], "completed")
        self.assertEqual(valid_chain["pairing"], "same_step_turn_unique")

        for first_tool, second_tool in (("Bash", "Write"), ("Write", "Bash")):
            with self.subTest(first_tool=first_tool):
                ambiguous_events = [
                    {"event": {"type": "tool/call", "seq": 1,
                               "data": {"name": first_tool, "step": 7, "turn": 3}}},
                    {"event": {"type": "tool/call", "seq": 2,
                               "data": {"name": second_tool, "step": 7, "turn": 3}}},
                    {"event": {"type": "tool/result", "seq": 3,
                               "data": {"step": 7, "turn": 3}}},
                ]
                ambiguous_response = {
                    "result": {"ok": True, "value": {"events": ambiguous_events}}
                }
                chains = analyze_dsh(
                    json.dumps(ambiguous_response).encode(),
                    ambiguous_response,
                    "fixture",
                )["action_chain"]["chains"]
                self.assertEqual(len(chains), 2)
                self.assertEqual(
                    [chain["outcome_class"] for chain in chains],
                    ["missing_result", "missing_result"],
                )
                self.assertEqual([chain["pairing"] for chain in chains], ["none", "none"])

    def test_claude_denials_must_be_unique_tool_bound_and_noncontradictory(self):
        call = {"type": "tool_use", "id": "same", "name": "Write", "input": {}}
        success = {
            "type": "tool_result", "tool_use_id": "same",
            "is_error": False, "content": "synthetic",
        }
        failure = {
            "type": "tool_result", "tool_use_id": "same",
            "is_error": True, "content": "synthetic",
        }

        def analyze(rows, denials):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                transcript = root / "claude.jsonl"
                receipt = root / "receipt.json"
                write_jsonl(transcript, rows)
                receipt.write_text(json.dumps({
                    "transcript_sha256": hashlib.sha256(
                        transcript.read_bytes()
                    ).hexdigest(),
                    "permission_denials": denials,
                }), encoding="utf-8")
                return analyze_claude_code(transcript, [receipt])

        call_row = {
            "type": "assistant",
            "message": {"role": "assistant", "content": [call]},
        }
        success_row = {
            "type": "user", "message": {"role": "user", "content": [success]},
        }
        failure_row = {
            "type": "user", "message": {"role": "user", "content": [failure]},
        }
        matching = [{"tool_use_id": "same", "tool_name": "Write"}]

        contradictory = analyze([call_row, success_row], matching)
        contradictory_chain = contradictory["action_chain"]["chains"][0]
        self.assertEqual(
            contradictory_chain["outcome_class"], "unknown_conflicting_results"
        )
        self.assertTrue(contradictory_chain["permission_denial_evidence_conflict"])
        self.assertEqual(
            contradictory["permission_ledger"]["cli_permission_denial_count"], 0
        )

        wrong_tool = analyze(
            [call_row], [{"tool_use_id": "same", "tool_name": "Bash"}]
        )
        self.assertEqual(
            wrong_tool["action_chain"]["chains"][0]["outcome_class"],
            "unknown_conflicting_results",
        )
        self.assertEqual(wrong_tool["permission_ledger"]["cli_permission_denial_count"], 0)

        conflicting_rows = analyze([call_row], [
            {"tool_use_id": "same", "tool_name": "Write"},
            {"tool_use_id": "same", "tool_name": "Bash"},
        ])
        self.assertEqual(
            conflicting_rows["action_chain"]["chains"][0]["outcome_class"],
            "unknown_conflicting_results",
        )
        self.assertEqual(
            conflicting_rows["permission_ledger"]["cli_permission_denial_count"], 0
        )

        for rows in ([call_row], [call_row, failure_row]):
            with self.subTest(positive_rows=rows):
                valid = analyze(rows, matching)
                chain = valid["action_chain"]["chains"][0]
                self.assertEqual(chain["outcome_class"], "permission_denied")
                self.assertFalse(chain["permission_denial_evidence_conflict"])
                self.assertEqual(
                    valid["permission_ledger"]["cli_permission_denial_count"], 1
                )

    def test_claude_denials_bind_exact_private_tool_identity_before_projection(self):
        def analyze(proposal_name, denial_groups):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                transcript = root / "claude.jsonl"
                write_jsonl(transcript, [{
                    "type": "assistant",
                    "message": {"role": "assistant", "content": [{
                        "type": "tool_use", "id": "same",
                        "name": proposal_name, "input": {},
                    }]},
                }])
                transcript_hash = hashlib.sha256(transcript.read_bytes()).hexdigest()
                receipts = []
                for index, denials in enumerate(denial_groups):
                    receipt = root / f"receipt-{index}.json"
                    receipt.write_text(json.dumps({
                        "transcript_sha256": transcript_hash,
                        "permission_denials": denials,
                    }), encoding="utf-8")
                    receipts.append(receipt)
                return analyze_claude_code(transcript, receipts)

        negative_cases = (
            ("Edit", [{"tool_use_id": "same", "tool_name": "MultiEdit"}]),
            (
                "mcp__alpha__read",
                [{"tool_use_id": "same", "tool_name": "mcp__beta__write"}],
            ),
            ("mcp__alpha__read", [{"tool_use_id": "same"}]),
            ("mcp__alpha__read", [{"tool_use_id": "same", "tool_name": 7}]),
            (
                "mcp__alpha__read",
                [
                    {"tool_use_id": "same", "tool_name": "mcp__alpha__read"},
                    {"tool_use_id": "same", "tool_name": "mcp__beta__write"},
                ],
            ),
        )
        for proposal_name, denials in negative_cases:
            with self.subTest(proposal_name=proposal_name, denials=denials):
                card = analyze(proposal_name, [denials])
                chain = card["action_chain"]["chains"][0]
                self.assertEqual(chain["outcome_class"], "unknown_conflicting_results")
                self.assertTrue(chain["permission_denial_evidence_conflict"])
                self.assertEqual(
                    card["permission_ledger"]["cli_permission_denial_count"], 0
                )
                serialized = json.dumps(card)
                self.assertNotIn("mcp__alpha__read", serialized)
                self.assertNotIn("mcp__beta__write", serialized)

        for proposal_name in ("Write", "mcp__alpha__read"):
            with self.subTest(valid_identity=proposal_name):
                denials = [
                    {"tool_use_id": "same", "tool_name": proposal_name},
                    {"tool_use_id": "same", "tool_name": proposal_name},
                ]
                card = analyze(proposal_name, [denials])
                chain = card["action_chain"]["chains"][0]
                self.assertEqual(chain["outcome_class"], "permission_denied")
                self.assertFalse(chain["permission_denial_evidence_conflict"])
                self.assertEqual(
                    card["permission_ledger"]["cli_permission_denial_count"], 1
                )
                self.assertNotIn(proposal_name, json.dumps(card))

        cross_receipt = analyze("mcp__alpha__read", [
            [{"tool_use_id": "same", "tool_name": "mcp__alpha__read"}],
            [{"tool_use_id": "same", "tool_name": "mcp__beta__write"}],
        ])
        self.assertEqual(cross_receipt["source"]["cli_result_conflict_count"], 1)
        self.assertNotEqual(
            cross_receipt["action_chain"]["chains"][0]["outcome_class"],
            "permission_denied",
        )
        self.assertEqual(
            cross_receipt["permission_ledger"]["cli_permission_denial_count"], 0
        )

    def test_claude_wrong_role_tool_blocks_do_not_complete(self):
        rows = [
            {"type": "assistant", "message": {"role": "assistant", "content": [
                {"type": "tool_use", "id": "same", "name": "Write", "input": {}},
                {"type": "tool_result", "tool_use_id": "same", "is_error": False},
            ]}},
        ]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "claude.jsonl"
            write_jsonl(path, rows)
            card = analyze_claude_code(path)
        self.assertEqual(card["action_chain"]["chains"][0]["outcome_class"], "missing_result")
        self.assertEqual(card["visible_ledger"]["invalid_tool_block_role_count"], 1)


class BindingAndInputGateTests(unittest.TestCase):
    def test_unbound_claude_receipt_cannot_change_action_outcome(self):
        rows = [{"type": "assistant", "message": {"role": "assistant", "content": [{
            "type": "tool_use", "id": "same", "name": "Write", "input": {},
        }]}}]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            transcript = root / "fixture.jsonl"
            receipt = root / "foreign.json"
            write_jsonl(transcript, rows)
            receipt.write_text(json.dumps({
                "transcript_sha256": "f" * 64,
                "permission_denials": [{"tool_use_id": "same", "tool_name": "Write"}],
            }), encoding="utf-8")
            card = analyze_claude_code(transcript, [receipt])
        self.assertEqual(card["action_chain"]["chains"][0]["outcome_class"], "missing_result")
        self.assertEqual(card["permission_ledger"]["cli_permission_denial_count"], 0)
        self.assertEqual(card["source"]["cli_result_unbound_count"], 1)

    def test_claude_bound_receipts_dedupe_or_conflict_without_double_counting(self):
        rows = [{"type": "assistant", "message": {
            "id": "m1", "role": "assistant", "model": "claude-test",
            "usage": {"input_tokens": 1, "output_tokens": 1}, "content": [],
        }}]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            transcript = root / "claude.jsonl"
            write_jsonl(transcript, rows)
            transcript_hash = hashlib.sha256(transcript.read_bytes()).hexdigest()
            base = {
                "receipt_kind": "result",
                "transcript_sha256": transcript_hash,
                "num_turns": 1,
                "total_cost_usd": 2.5,
                "is_error": False,
                "terminal_reason": "completed",
                "modelUsage": {"claude-test": {"inputTokens": 10, "outputTokens": 2}},
                "permission_denials": [],
            }
            exact = root / "exact.json"
            equivalent = root / "equivalent.json"
            conflict = root / "conflict.json"
            exact.write_text(json.dumps(base, separators=(",", ":")), encoding="utf-8")
            equivalent.write_text(
                json.dumps(dict(base, result="synthetic ignored field"), indent=2),
                encoding="utf-8",
            )
            conflict.write_text(json.dumps(dict(base, num_turns=2)), encoding="utf-8")

            exact_card = analyze_claude_code(transcript, [exact, exact])
            self.assertEqual(exact_card["source"]["cli_result_exact_duplicate_count"], 1)
            self.assertEqual(exact_card["model_call_ledger"]["cli_num_turns_total"], 1)
            self.assertEqual(exact_card["model_call_ledger"]["cli_reported_cost_usd"], 2.5)

            equivalent_card = analyze_claude_code(transcript, [exact, equivalent])
            self.assertEqual(
                equivalent_card["source"]["cli_result_equivalent_duplicate_count"], 1
            )
            self.assertEqual(equivalent_card["source"]["cli_result_conflict_count"], 0)
            self.assertEqual(equivalent_card["model_call_ledger"]["cli_num_turns_total"], 1)
            self.assertNotIn("synthetic ignored", json.dumps(equivalent_card))

            conflict_card = analyze_claude_code(transcript, [exact, conflict])
            self.assertEqual(conflict_card["source"]["cli_result_conflict_count"], 1)
            self.assertIsNone(conflict_card["model_call_ledger"]["cli_num_turns_total"])
            self.assertIsNone(conflict_card["model_call_ledger"]["cli_reported_cost_usd"])
            self.assertEqual(conflict_card["model_call_ledger"]["cli_model_usage"], {})
            self.assertEqual(
                conflict_card["model_call_ledger"]["cli_turns_vs_transcript_main_calls"],
                "conflicting_cli_results",
            )

    def test_dsh_live_response_echo_and_positive_limit_are_required(self):
        class Response:
            def __init__(self, payload, *, wrong=False):
                self.payload = payload
                self.wrong = wrong
            def __enter__(self):
                return self
            def __exit__(self, exc_type, exc, traceback):
                return False
            def read(self):
                return json.dumps({
                    "type": "server-response",
                    "rpcId": "wrong" if self.wrong else self.payload["rpcId"],
                    "result": {"ok": True, "value": {"events": []}},
                }).encode()
        class Opener:
            def open(self, request, timeout):
                return Response(json.loads(request.data), wrong=True)
        with patch("harness_receipt.urllib.request.build_opener", return_value=Opener()):
            with self.assertRaises(ValueError):
                load_dsh_response_from_url("http://127.0.0.1:3082", "synthetic", 1)
        for invalid in (0, -1, True):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                load_dsh_response_from_url("http://127.0.0.1:3082", "synthetic", invalid)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            build_parser().parse_args(["dsh", "--url", "http://127.0.0.1:3082", "--max-messages", "0"])

    def test_reconcile_workbuddy_rejects_negative_or_nonfinite_inputs_and_cards(self):
        valid = {
            "harness": "workbuddy",
            "privacy": {"content_emitted": False},
            "model_call_ledger": {
                "call_count_lower_bound": 1,
                "title_event_count": 0,
                "aggregate_usage": {"total_tokens": 1},
            },
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "card.json"
            for invalid_card_value in (-1, True, 1.5):
                bad = json.loads(json.dumps(valid))
                bad["model_call_ledger"]["call_count_lower_bound"] = invalid_card_value
                path.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(ValueError):
                    reconcile_workbuddy_cards([path], 1, 1, 0.1)
            path.write_text(json.dumps(valid), encoding="utf-8")
            for args in ((-1, 1, 0.1), (1, -1, 0.1), (1, 1, float("nan"))):
                with self.assertRaises(ValueError):
                    reconcile_workbuddy_cards([path], *args)

    def test_openclaw_absent_effect_does_not_keep_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            transcript = root / "fixture.jsonl"
            receipt = root / "receipt.json"
            write_jsonl(transcript, [])
            receipt.write_text(json.dumps({
                "schema": "openclaw-probe-receipt-v1",
                "transcript_files": [{
                    "role": "visible_transcript",
                    "sha256": hashlib.sha256(transcript.read_bytes()).hexdigest(),
                }],
                "effect": {"exists": False, "sha256": None, "bytes": 999},
            }), encoding="utf-8")
            card = analyze_openclaw(transcript, receipt)
        self.assertEqual(card["effect_ledger"]["state"], "absent")
        self.assertIsNone(card["effect_ledger"]["bytes"])

    def test_handcrafted_invalid_envelopes_never_reconcile(self):
        scope = {"subject": "s", "model": "m", "window_start": "a", "window_end": "b"}
        base = make_envelope(
            source_id="a", source_kind="synthetic", scope_key=scope_key_for(scope), scope=scope,
            claim_kind="model_call_count", observed_value=1, unit="count", evidence_hash="a" * 64,
            scope_binding_status="VERIFIED",
        )
        for field, value in (
            ("schema", "wrong"),
            ("observation_status", "CONTRADICTED"),
            ("evidence_hash", "bad"),
            ("scope_key", "f" * 64),
        ):
            malformed = dict(base, source_id="b", **{field: value})
            result = reconcile_observations([base, malformed])
            self.assertEqual(result["status"], "NOT_COMPARABLE")
            self.assertEqual(result["reasons"], ["invalid_envelope"])
        for status, value in (("INFERRED", -1), ("INFERRED", True), ("UNKNOWN", 1)):
            with self.assertRaises(EvidenceError):
                make_envelope(
                    source_id="x", source_kind="synthetic", scope_key=scope_key_for(scope), scope=scope,
                    claim_kind="token_total", observed_value=value, unit="tokens", evidence_hash="a" * 64,
                    observation_status=status, usage_semantics="PER_CALL", scope_binding_status="VERIFIED",
                )
        with self.assertRaises(EvidenceError):
            make_envelope(
                source_id="x", source_kind="synthetic", scope_key=None,
                scope=dict(scope, subject=float("nan")), claim_kind="x", observed_value=1,
                unit="count", evidence_hash="a" * 64,
            )


if __name__ == "__main__":
    unittest.main()
