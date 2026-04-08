"""
fact_checker.py — Fact verification against the MemPalace Knowledge Graph
=========================================================================

Checks whether a statement (subject → predicate → object) is supported,
contradicted, or unknown based on the triples stored in the KG.

Three possible verdicts:
  - confirmed:    an active triple matching subject + predicate + object exists
  - contradicted: an active triple with the same subject + predicate but a
                  different object exists (i.e. the KG disagrees)
  - unknown:      no relevant triple found — the KG has no opinion

Usage:
    from mempalace.fact_checker import FactChecker
    from mempalace.knowledge_graph import KnowledgeGraph

    kg = KnowledgeGraph()
    checker = FactChecker(kg)

    result = checker.check("Max", "child_of", "Alice")
    # {"verdict": "confirmed", "evidence": [...], "conflicts": []}

    result = checker.check("Alice", "parent_of", "nobody")
    # {"verdict": "contradicted", "conflicts": [...], "evidence": []}

    result = checker.check("Max", "works_at", "Acme")
    # {"verdict": "unknown", "evidence": [], "conflicts": []}
"""

from __future__ import annotations

from .knowledge_graph import KnowledgeGraph


class FactChecker:
    def __init__(self, kg: KnowledgeGraph):
        """Initialise FactChecker with a KnowledgeGraph instance."""
        self.kg = kg

    @staticmethod
    def _normalise(name: str) -> str:
        """Normalise an entity name or predicate to a comparable form.

        Mirrors the logic in KnowledgeGraph._entity_id without coupling to
        that private method, so internal KG refactors don't silently break us.
        """
        return name.lower().replace(" ", "_").replace("'", "")

    def check(
        self,
        subject: str,
        predicate: str,
        obj: str,
        as_of: str = None,
    ) -> dict:
        """
        Check whether (subject, predicate, obj) is supported by the KG.

        Args:
            subject:   The entity doing/being something (e.g. "Max")
            predicate: The relationship type (e.g. "child_of", "works_at")
            obj:       The connected entity (e.g. "Alice")
            as_of:     Optional date (YYYY-MM-DD). If given, only considers
                       facts that were active on that date.

        Returns a dict with keys:
            verdict:   "confirmed" | "contradicted" | "unknown"
            evidence:  list of matching triples (support for the claim)
            conflicts: list of triples that contradict the claim
            subject:   echoed back
            predicate: echoed back (original casing preserved)
            obj:       echoed back as key "object" in the result dict
            as_of:     echoed back
        """
        pred_norm = self._normalise(predicate)
        outgoing = self.kg.query_entity(subject, as_of=as_of, direction="outgoing")

        # All active triples with the same subject + predicate
        same_predicate = [
            r for r in outgoing if self._normalise(r["predicate"]) == pred_norm
        ]

        # Among those, which match the claimed object?
        # r["object"] is the canonical entity name stored in the KG.
        # We normalise both sides so "New Co" and "NewCo" compare equal.
        obj_norm = self._normalise(obj)
        evidence = [
            r for r in same_predicate
            if self._normalise(r["object"]) == obj_norm
        ]

        # Triples with same predicate but different object = conflicts
        conflicts = [
            r for r in same_predicate
            if self._normalise(r["object"]) != obj_norm
        ]

        if evidence:
            verdict = "confirmed"
        elif conflicts:
            verdict = "contradicted"
        else:
            verdict = "unknown"

        return {
            "verdict": verdict,
            "subject": subject,
            "predicate": predicate,
            "object": obj,
            "as_of": as_of,
            "evidence": evidence,
            "conflicts": conflicts,
        }

    def check_batch(self, claims: list[dict], as_of: str = None) -> list[dict]:
        """
        Check multiple claims at once.

        Each claim must be a dict with keys: subject, predicate, object.
        Optionally each claim may carry its own "as_of" key — it overrides
        the global as_of argument for that specific claim.

        Example:
            claims = [
                {"subject": "Max", "predicate": "child_of", "object": "Alice"},
                {"subject": "Alice", "predicate": "works_at", "object": "NewCo"},
            ]
            results = checker.check_batch(claims)
        """
        results = []
        for i, claim in enumerate(claims):
            missing = [k for k in ("subject", "predicate", "object") if k not in claim]
            if missing:
                results.append({
                    "verdict": "error",
                    "error": f"claim[{i}] missing required keys: {missing}",
                    "claim": claim,
                })
                continue
            effective_as_of = claim.get("as_of", as_of)
            result = self.check(
                subject=claim["subject"],
                predicate=claim["predicate"],
                obj=claim["object"],
                as_of=effective_as_of,
            )
            results.append(result)
        return results
