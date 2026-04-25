"""Placeholder evaluation hooks for future RAGAS-style evaluation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class EvaluationRecord:
    """A single query evaluation record."""

    query: str
    answer: str
    context_count: int
    confidence: float


class EvaluationHook:
    """No-op evaluation hook that can later publish to RAGAS or observability tooling."""

    def record(self, query: str, answer: str, context_count: int, confidence: float) -> EvaluationRecord:
        """Create and return an evaluation record."""

        return EvaluationRecord(query=query, answer=answer, context_count=context_count, confidence=confidence)
