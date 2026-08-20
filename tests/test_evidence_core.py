# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import unittest

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evidence_core import (  # noqa: E402
    EvidenceError,
    make_envelope,
    make_subset_relation_proof,
    reconcile_observations,
    reconcile_subset_total,
    scope_key_for,
    usage_envelope_from_records,
)


HASH_A = hashlib.sha256(b"a").hexdigest()
HASH_B = hashlib.sha256(b"b").hexdigest()
SCOPE = {
    "subject": "synthetic-run",
    "model": "synthetic-model",
    "window_start": "2026-01-01T00:00:00Z",
    "window_end": "2026-01-01T01:00:00Z",
}


def member_hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def envelope(source, value, *, scope=None, status="OBSERVED", role="PEER"):
    actual_scope = scope or SCOPE
    return make_envelope(
        source_id=source,
        source_kind="synthetic",
        scope_key=scope_key_for(actual_scope),
        scope=actual_scope,
        claim_kind="model_call_count",
        observed_value=value,
        unit="count",
        evidence_hash=HASH_A if source == "a" else HASH_B,
        observation_status=status,
        aggregation_role=role,
        scope_binding_status="VERIFIED",
    )


def relation(subset, total):
    return make_subset_relation_proof(
        subset,
        total,
        subset_member_hashes=[member_hash("m1"), member_hash("m2")],
        total_member_hashes=[member_hash("m1"), member_hash("m2"), member_hash("m3")],
    )


class ReconciliationTests(unittest.TestCase):
    def test_same_scope_same_value_is_observed(self):
        result = reconcile_observations([envelope("a", 7), envelope("b", 7)])
        self.assertEqual(result["status"], "OBSERVED")

    def test_same_scope_different_values_are_contradicted(self):
        result = reconcile_observations([envelope("a", 7), envelope("b", 8)])
        self.assertEqual(result["status"], "CONTRADICTED")
        self.assertEqual(result["values_by_source"], {"a": 7, "b": 8})

    def test_unknown_source_keeps_result_unknown(self):
        result = reconcile_observations([envelope("a", 7), envelope("b", None, status="UNKNOWN")])
        self.assertEqual(result["status"], "UNKNOWN")

    def test_time_window_mismatch_is_not_comparable(self):
        changed = dict(SCOPE, window_end="2026-01-01T02:00:00Z")
        result = reconcile_observations([envelope("a", 7), envelope("b", 7, scope=changed)])
        self.assertEqual(result["status"], "NOT_COMPARABLE")
        self.assertIn("time_window_mismatch", result["reasons"])

    def test_model_mismatch_is_not_comparable(self):
        changed = dict(SCOPE, model="synthetic-model-b")
        result = reconcile_observations([envelope("a", 7), envelope("b", 7, scope=changed)])
        self.assertEqual(result["status"], "NOT_COMPARABLE")
        self.assertIn("model_mismatch", result["reasons"])

    def test_missing_scope_key_is_not_comparable(self):
        malformed = dict(envelope("b", 7), scope_key=None, scope_binding_status="UNVERIFIED")
        result = reconcile_observations([envelope("a", 7), malformed])
        self.assertEqual(result["status"], "NOT_COMPARABLE")
        self.assertIn("scope_key_missing", result["reasons"])

    def test_duplicate_source_id_is_not_comparable(self):
        result = reconcile_observations([envelope("a", 7), envelope("a", 8)])
        self.assertEqual(result, {"status": "NOT_COMPARABLE", "reasons": ["source_id_missing_or_duplicate"]})

    def test_subset_total_requires_membership_proof(self):
        subset = envelope("a", 75, role="SUBSET")
        total = envelope("b", 100, role="TOTAL")
        refused = reconcile_subset_total(subset, total)
        self.assertEqual(refused["status"], "NOT_COMPARABLE")
        self.assertNotIn("coverage_ratio", refused)
        accepted = reconcile_subset_total(subset, total, relation(subset, total))
        self.assertEqual(accepted["status"], "INFERRED")
        self.assertEqual(accepted["coverage_ratio"], 0.75)

    def test_unrelated_roles_cannot_fabricate_coverage(self):
        subset = envelope("unrelated-a", 10, role="SUBSET")
        total = envelope("unrelated-b", 100, role="TOTAL")
        result = reconcile_subset_total(subset, total)
        self.assertEqual(result["status"], "NOT_COMPARABLE")
        self.assertNotIn("coverage_ratio", result)

    def test_subset_scope_mismatch_prevents_arithmetic(self):
        subset = envelope("a", 75, role="SUBSET")
        total = envelope("b", 100, role="TOTAL", scope=dict(SCOPE, model="other-model"))
        result = reconcile_subset_total(subset, total)
        self.assertEqual(result["status"], "NOT_COMPARABLE")
        self.assertNotIn("coverage_ratio", result)

    def test_subset_proof_is_bound_to_the_full_evidence_envelopes(self):
        subset = envelope("a", 10, role="SUBSET")
        total = envelope("b", 100, role="TOTAL")
        proof = relation(subset, total)
        accepted = reconcile_subset_total(subset, total, proof)
        self.assertEqual(accepted["coverage_ratio"], 0.1)
        for mutation in (
            dict(subset, observed_value=90),
            dict(subset, observation_status="INFERRED"),
            dict(subset, aggregation_role="TOTAL"),
        ):
            with self.subTest(mutation=mutation):
                result = reconcile_subset_total(mutation, total, proof)
                self.assertEqual(result["status"], "NOT_COMPARABLE")
                self.assertNotIn("coverage_ratio", result)


class UsageSemanticsTests(unittest.TestCase):
    def usage(self, records, semantics):
        return usage_envelope_from_records(
            records,
            usage_semantics=semantics,
            source_id="a",
            source_kind="synthetic",
            scope_key=scope_key_for(SCOPE),
            scope=SCOPE,
            evidence_hash=HASH_A,
        )

    def test_per_call_deduplicates_call_id_then_sums(self):
        result = self.usage([
            {"call_id": "c1", "total_tokens": 100},
            {"call_id": "c2", "total_tokens": 150},
            {"call_id": "c2", "total_tokens": 150},
        ], "PER_CALL")
        self.assertEqual(result["observed_value"], 250)
        self.assertEqual(result["derivation"]["distinct_call_count"], 2)

    def test_cumulative_snapshot_takes_last_ordered_value(self):
        result = self.usage([
            {"sequence": 2, "total_tokens": 250},
            {"sequence": 1, "total_tokens": 100},
        ], "CUMULATIVE_SNAPSHOT")
        self.assertEqual(result["observed_value"], 250)

    def test_unknown_semantics_refuses_to_sum(self):
        result = self.usage([{"total_tokens": 100}, {"total_tokens": 250}], "UNKNOWN")
        self.assertEqual(result["observation_status"], "UNKNOWN")
        self.assertEqual(result["reason_code"], "USAGE_SEMANTICS_UNKNOWN")

    def test_conflicting_duplicate_call_stays_unknown(self):
        result = self.usage([
            {"call_id": "c1", "total_tokens": 100},
            {"call_id": "c1", "total_tokens": 101},
        ], "PER_CALL")
        self.assertEqual(result["reason_code"], "DUPLICATE_CALL_CONFLICT")

    def test_conflicting_duplicate_snapshot_stays_unknown(self):
        result = self.usage([
            {"sequence": 1, "total_tokens": 100},
            {"sequence": 1, "total_tokens": 999},
        ], "CUMULATIVE_SNAPSHOT")
        self.assertEqual(result["observation_status"], "UNKNOWN")
        self.assertEqual(result["reason_code"], "DUPLICATE_SNAPSHOT_CONFLICT")

    def test_decreasing_cumulative_counter_stays_unknown(self):
        result = self.usage([
            {"sequence": 1, "total_tokens": 250},
            {"sequence": 2, "total_tokens": 100},
        ], "CUMULATIVE_SNAPSHOT")
        self.assertEqual(result["observation_status"], "UNKNOWN")
        self.assertEqual(result["reason_code"], "CUMULATIVE_COUNTER_DECREASE")

    def test_token_total_requires_explicit_semantics(self):
        with self.assertRaises(EvidenceError):
            make_envelope(
                source_id="a", source_kind="synthetic", scope_key=scope_key_for(SCOPE),
                scope=SCOPE, claim_kind="token_total", observed_value=1, unit="tokens",
                evidence_hash=HASH_A, scope_binding_status="VERIFIED",
            )

    def test_unknown_semantics_cannot_carry_an_observed_total(self):
        with self.assertRaises(EvidenceError):
            make_envelope(
                source_id="a", source_kind="synthetic", scope_key=scope_key_for(SCOPE),
                scope=SCOPE, claim_kind="token_total", observed_value=10, unit="tokens",
                evidence_hash=HASH_A, observation_status="OBSERVED",
                usage_semantics="UNKNOWN", scope_binding_status="VERIFIED",
            )

    def test_mixed_known_usage_semantics_are_not_comparable(self):
        def token(source, semantics):
            return make_envelope(
                source_id=source, source_kind="synthetic", scope_key=scope_key_for(SCOPE),
                scope=SCOPE, claim_kind="token_total", observed_value=10, unit="tokens",
                evidence_hash=HASH_A if source == "a" else HASH_B,
                usage_semantics=semantics, scope_binding_status="VERIFIED",
            )

        result = reconcile_observations([
            token("a", "PER_CALL"), token("b", "CUMULATIVE_SNAPSHOT")
        ])
        self.assertEqual(result["status"], "NOT_COMPARABLE")
        self.assertEqual(result["reasons"], ["usage_semantics_incompatible"])

    def test_subset_proof_cannot_survive_usage_semantics_mutation(self):
        subset = make_envelope(
            source_id="a", source_kind="synthetic", scope_key=scope_key_for(SCOPE),
            scope=SCOPE, claim_kind="token_total", observed_value=10, unit="tokens",
            evidence_hash=HASH_A, usage_semantics="PER_CALL", aggregation_role="SUBSET",
            scope_binding_status="VERIFIED",
        )
        total = make_envelope(
            source_id="b", source_kind="synthetic", scope_key=scope_key_for(SCOPE),
            scope=SCOPE, claim_kind="token_total", observed_value=100, unit="tokens",
            evidence_hash=HASH_B, usage_semantics="CUMULATIVE_SNAPSHOT",
            aggregation_role="TOTAL", scope_binding_status="VERIFIED",
        )
        proof = make_subset_relation_proof(
            subset, total,
            subset_member_hashes=[member_hash("m1")],
            total_member_hashes=[member_hash("m1"), member_hash("m2")],
        )
        mutated = dict(subset, usage_semantics="CUMULATIVE_SNAPSHOT")
        result = reconcile_subset_total(mutated, total, proof)
        self.assertEqual(result["status"], "NOT_COMPARABLE")
        self.assertEqual(result["reasons"], ["subset_relation_unverified"])

    def test_handcrafted_unknown_semantics_cannot_bypass_arithmetic(self):
        subset = self.usage([{"call_id": "c1", "total_tokens": 10}], "PER_CALL")
        total = dict(
            subset,
            source_id="b",
            aggregation_role="TOTAL",
            usage_semantics="UNKNOWN",
            observation_status="UNKNOWN",
            observed_value=None,
            reason_code="USAGE_SEMANTICS_UNKNOWN",
        )
        proof = make_subset_relation_proof(
            subset, total,
            subset_member_hashes=[member_hash("m1")],
            total_member_hashes=[member_hash("m1"), member_hash("m2")],
        )
        result = reconcile_subset_total(subset, total, proof)
        self.assertEqual(result["status"], "UNKNOWN")
        self.assertNotIn("coverage_ratio", result)

    def test_handcrafted_invalid_token_totals_cannot_bypass_reconciliation(self):
        valid = self.usage([{"call_id": "c1", "total_tokens": 10}], "PER_CALL")
        for invalid in (True, -1, 1.5, float("nan"), float("inf")):
            with self.subTest(invalid=repr(invalid)):
                malformed = dict(valid, source_id="b", observed_value=invalid)
                result = reconcile_observations([valid, malformed])
                self.assertEqual(result["status"], "NOT_COMPARABLE")
                self.assertEqual(result["reasons"], ["invalid_envelope"])

    def test_invalid_hash_is_rejected(self):
        with self.assertRaises(EvidenceError):
            make_envelope(
                source_id="a", source_kind="synthetic", scope_key=scope_key_for(SCOPE),
                scope=SCOPE, claim_kind="x", observed_value=1, unit="count",
                evidence_hash="not-a-hash", scope_binding_status="VERIFIED",
            )


class PrivacyShapeTests(unittest.TestCase):
    def test_envelope_does_not_grow_raw_content_fields(self):
        serialized = json.dumps(envelope("a", 7))
        for forbidden in ("prompt", "content", "arguments", "result_body", "absolute_path"):
            self.assertNotIn(forbidden, serialized)


if __name__ == "__main__":
    unittest.main()
