"""
test_fact_checker.py — Tests for FactChecker.

Covers: confirmed, contradicted, unknown verdicts, temporal filtering,
batch checking, predicate normalisation, and case-insensitive entity matching.
"""

import pytest
from mempalace.fact_checker import FactChecker


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def checker(seeded_kg):
    """FactChecker wired to the seeded knowledge graph from conftest."""
    return FactChecker(seeded_kg)


# ── Confirmed ─────────────────────────────────────────────────────────────────


class TestConfirmed:
    def test_active_triple_is_confirmed(self, checker):
        result = checker.check("Alice", "parent_of", "Max")
        assert result["verdict"] == "confirmed"
        assert len(result["evidence"]) == 1
        assert result["conflicts"] == []

    def test_confirmed_includes_subject_predicate_object(self, checker):
        result = checker.check("Max", "does", "swimming")
        assert result["subject"] == "Max"
        assert result["predicate"] == "does"
        assert result["object"] == "swimming"

    def test_confirmed_current_employer(self, checker):
        # NewCo is Alice's current employer (valid_from 2025-01-01, no valid_to)
        result = checker.check("Alice", "works_at", "NewCo")
        assert result["verdict"] == "confirmed"

    def test_confirmed_multiple_active_triples_same_predicate(self, checker):
        # Max does both swimming AND chess — both should confirm independently
        r1 = checker.check("Max", "does", "swimming")
        r2 = checker.check("Max", "does", "chess")
        assert r1["verdict"] == "confirmed"
        assert r2["verdict"] == "confirmed"


# ── Contradicted ──────────────────────────────────────────────────────────────


class TestContradicted:
    def test_wrong_object_is_contradicted(self, checker):
        # seeded_kg has Alice parent_of Max; claiming a different child contradicts it
        result = checker.check("Alice", "parent_of", "nobody")
        assert result["verdict"] == "contradicted"
        assert len(result["conflicts"]) >= 1
        assert result["evidence"] == []

    def test_contradicted_wrong_employer(self, checker):
        # Acme Corp expired 2024-12-31; as_of 2026 only NewCo is active — contradiction
        result = checker.check("Alice", "works_at", "Acme Corp", as_of="2026-01-01")
        assert result["verdict"] == "contradicted"
        assert any(r["object"] == "NewCo" for r in result["conflicts"])


# ── Unknown ───────────────────────────────────────────────────────────────────


class TestUnknown:
    def test_unknown_entity(self, checker):
        result = checker.check("Zelda", "works_at", "Hyrule Castle")
        assert result["verdict"] == "unknown"
        assert result["evidence"] == []
        assert result["conflicts"] == []

    def test_unknown_predicate(self, checker):
        result = checker.check("Max", "owns", "bicycle")
        assert result["verdict"] == "unknown"

    def test_unknown_when_predicate_absent_on_subject(self, checker):
        # Max has no outgoing child_of triple — the KG has no opinion on this
        result = checker.check("Max", "child_of", "Bob")
        assert result["verdict"] == "unknown"

    def test_unknown_returns_as_of(self, checker):
        result = checker.check("Zelda", "loves", "Link", as_of="2025-01-01")
        assert result["as_of"] == "2025-01-01"
        assert result["verdict"] == "unknown"


# ── Temporal filtering ────────────────────────────────────────────────────────


class TestTemporalFiltering:
    def test_expired_fact_not_confirmed_when_as_of_is_after(self, checker):
        # Acme Corp was Alice's employer until 2024-12-31
        result = checker.check("Alice", "works_at", "Acme Corp", as_of="2025-06-01")
        # Acme Corp triple is expired — NewCo is active — so contradicted
        assert result["verdict"] == "contradicted"

    def test_expired_fact_confirmed_when_as_of_is_before_expiry(self, checker):
        result = checker.check("Alice", "works_at", "Acme Corp", as_of="2023-01-01")
        assert result["verdict"] == "confirmed"

    def test_future_fact_unknown_before_valid_from(self, checker):
        # Max does swimming since 2025-01-01; ask in 2024
        result = checker.check("Max", "does", "swimming", as_of="2024-01-01")
        assert result["verdict"] == "unknown"


# ── Predicate & entity normalisation ─────────────────────────────────────────


class TestNormalisation:
    def test_predicate_spaces_normalised(self, checker):
        # "parent of" should resolve the same as "parent_of"
        result = checker.check("Alice", "parent of", "Max")
        assert result["verdict"] == "confirmed"

    def test_predicate_uppercase_normalised(self, checker):
        result = checker.check("Alice", "PARENT_OF", "Max")
        assert result["verdict"] == "confirmed"

    def test_object_case_insensitive(self, checker):
        result = checker.check("Alice", "parent_of", "max")
        assert result["verdict"] == "confirmed"

    def test_subject_case_insensitive(self, checker):
        result = checker.check("alice", "parent_of", "Max")
        assert result["verdict"] == "confirmed"


# ── Batch checking ────────────────────────────────────────────────────────────


class TestBatchCheck:
    def test_batch_returns_one_result_per_claim(self, checker):
        claims = [
            {"subject": "Alice", "predicate": "parent_of", "object": "Max"},
            {"subject": "Max", "predicate": "does", "object": "swimming"},
            {"subject": "Zelda", "predicate": "loves", "object": "Link"},
        ]
        results = checker.check_batch(claims)
        assert len(results) == 3

    def test_batch_verdicts(self, checker):
        claims = [
            {"subject": "Alice", "predicate": "parent_of", "object": "Max"},
            {"subject": "Alice", "predicate": "parent_of", "object": "nobody"},
            {"subject": "Zelda", "predicate": "loves", "object": "Link"},
        ]
        results = checker.check_batch(claims)
        assert results[0]["verdict"] == "confirmed"
        assert results[1]["verdict"] == "contradicted"
        assert results[2]["verdict"] == "unknown"

    def test_batch_per_claim_as_of_overrides_global(self, checker):
        claims = [
            # This claim has its own as_of that puts Acme Corp in the past
            {"subject": "Alice", "predicate": "works_at", "object": "Acme Corp", "as_of": "2023-01-01"},
            # This one uses the global as_of (2026)
            {"subject": "Alice", "predicate": "works_at", "object": "Acme Corp"},
        ]
        results = checker.check_batch(claims, as_of="2026-01-01")
        assert results[0]["verdict"] == "confirmed"   # per-claim as_of 2023
        assert results[1]["verdict"] == "contradicted"  # global as_of 2026

    def test_batch_empty_list(self, checker):
        results = checker.check_batch([])
        assert results == []

    def test_batch_malformed_claim_returns_error_verdict(self, checker):
        # Missing "object" key — should not raise, should return error entry
        claims = [
            {"subject": "Alice", "predicate": "parent_of"},  # missing "object"
            {"subject": "Max", "predicate": "does", "object": "swimming"},
        ]
        results = checker.check_batch(claims)
        assert len(results) == 2
        assert results[0]["verdict"] == "error"
        assert "object" in results[0]["error"]
        assert results[1]["verdict"] == "confirmed"
