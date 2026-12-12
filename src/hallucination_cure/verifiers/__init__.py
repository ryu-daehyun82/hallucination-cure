from typing import Protocol, Sequence

from ..sources import KnowledgeSource
from ..types import Claim, ClaimResult, Verdict


class Verifier(Protocol):
    name: str
    def verify(self, claim: Claim, sources: Sequence[KnowledgeSource]) -> ClaimResult: ...


class VerifierChain:
    name = "chain"

    def __init__(self, verifiers):
        self.verifiers = tuple(verifiers)

    def verify(self, claim, sources):
        reasons = []
        result = ClaimResult(claim, Verdict.UNKNOWN, verifier=self.name, reasons=["no_verifiers"])
        for verifier in self.verifiers:
            result = verifier.verify(claim, sources)
            reasons.extend(result.reasons)
            if result.verdict is not Verdict.UNKNOWN:
                return result
        result.reasons = reasons or result.reasons
        return result


from .structural import StructuralVerifier
from .llm_judge import LLMJudgeVerifier

__all__ = ["Verifier", "VerifierChain", "StructuralVerifier", "LLMJudgeVerifier"]
