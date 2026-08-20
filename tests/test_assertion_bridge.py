# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from assertion_bridge import analyze_assertion_observation  # noqa: E402


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def observation(fact_class: str, claim_class: str, reported_status: str) -> dict:
    return {
        "schema_version": "assertion-observation-0.1",
        "contract_sha256": digest("contract"),
        "canonical_observation_sha256": digest("observation"),
        "scope": {
            "subject": "synthetic-run",
            "model": "synthetic-model",
            "window_start": "start",
            "window_end": "end",
        },
        "source_bindings": {
            "event_sha256": digest("event"),
            "session_sha256": digest("session"),
            "verified": True,
        },
        "probe_bindings": {
            "success_marker_sha256": digest("success"),
            "failure_marker_sha256": digest("failure"),
            "verified": True,
        },
        "privacy": {
            "content_emitted": False,
            "absolute_paths_emitted": False,
            "credential_values_emitted": False,
            "marker_values_emitted": False,
        },
        "claim": {"class": claim_class},
        "fact": {
            "class": fact_class,
            "tool_call_count": 2,
            "tool_result_count": 2,
            "tool_error_count": 0 if fact_class == "completed" else 1,
            "all_call_ids_resolved": True,
            "all_tool_names_match": True,
        },
        "evaluation": {"status": reported_status},
    }


def analyze(value: dict) -> dict:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "private-assertion.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        return analyze_assertion_observation(path)


class AssertionBridgeTests(unittest.TestCase):
    def test_success_claim_matches_completed_tools(self):
        card = analyze(observation("completed", "success", "OBSERVED"))
        self.assertEqual(card["reconciliation"]["status"], "OBSERVED")
        self.assertTrue(card["evaluator_cross_check"]["status_match"])

    def test_success_claim_contradicts_tool_error(self):
        card = analyze(observation("error", "success", "CONTRADICTED"))
        self.assertEqual(card["reconciliation"]["status"], "CONTRADICTED")
        self.assertEqual(card["reconciliation"]["values_by_source"], {
            "tool-fact-ledger": "failure",
            "final-claim-probe": "success",
        })

    def test_missing_claim_stays_unknown(self):
        card = analyze(observation("completed", "missing", "UNKNOWN"))
        self.assertEqual(card["reconciliation"]["status"], "UNKNOWN")

    def test_rejects_unverified_or_unsafe_observation(self):
        unsafe = observation("completed", "success", "OBSERVED")
        unsafe["privacy"]["marker_values_emitted"] = True
        with self.assertRaises(ValueError):
            analyze(unsafe)
        unbound = observation("completed", "success", "OBSERVED")
        unbound["source_bindings"]["verified"] = False
        with self.assertRaises(ValueError):
            analyze(unbound)

    def test_scope_classes_and_status_are_projected_before_output(self):
        canary = "SYNTHETIC_CANARY_NOT_REAL_SECRET_7F3A"
        value = observation("completed", "success", "OBSERVED")
        value["scope"] = {
            "subject": canary,
            "model": {"value": canary},
            "window_start": [canary],
            "window_end": f"end-{canary}",
        }
        value["fact"]["class"] = canary
        value["claim"]["class"] = {"value": canary}
        value["evaluation"]["status"] = canary
        value["contract_sha256"] = canary
        value["canonical_observation_sha256"] = canary
        card = analyze(value)
        serialized = json.dumps(card)
        self.assertNotIn(canary, serialized)
        self.assertEqual(card["bounded_observation"]["fact_class"], "unknown")
        self.assertEqual(card["bounded_observation"]["claim_class"], "unknown")
        self.assertEqual(card["evaluator_cross_check"]["reported_status"], "UNKNOWN")
        self.assertFalse(card["privacy"]["scope_values_emitted"])
        for envelope in card["evidence_envelopes"]:
            self.assertTrue(all(len(value) == 64 for value in envelope["scope"].values()))


if __name__ == "__main__":
    unittest.main()
