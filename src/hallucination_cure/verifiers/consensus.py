"""Require independent judges to agree before emitting a decisive verdict."""
from collections import Counter

from ..config import CureConfig
from ..language import LanguageManager
from ..types import ClaimResult, Verdict
from .llm_judge import LLMJudgeVerifier


class ConsensusVerifier:
    name = "consensus"

    def __init__(self, judges, languages=None, config=None, *, consensus_min_judges=None, reranker=None):
        self.config = config or CureConfig()
        self.languages = languages or LanguageManager(self.config)
        self.judges = tuple(judges)
        self.minimum = (self.config.consensus_min_judges if consensus_min_judges is None
                        else consensus_min_judges)
        if type(self.minimum) is not int or self.minimum < 1:
            raise ValueError("consensus_min_judges must be a positive integer")
        if len(self.judges) < max(2, self.minimum):
            raise ValueError("Consensus requires at least two independent judges and at least "
                             "consensus_min_judges configured judges. Supply LLM + local NLI "
                             "(nli_model_path / --nli-model-path), inject independent judges, "
                             "or explicitly select judge_mode='quote'/'legacy'.")
        names = [j.name for j in self.judges]
        if (any(not isinstance(n, str) or not n or any(c not in
                'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in n) for n in names)
                or len(set(names)) != len(names) or len({id(j) for j in self.judges}) != len(names)):
            raise ValueError("Independent judges need unique names and distinct instances")
        self.reranker, self._id_cache = reranker, {}
        self.model_calls = 0
        self.guard_counts, self.reason_counts = Counter(), Counter()

    def judge_evidences(self, claim, evidences):
        reasons, selected, votes = [], None, []
        calls_before = self.model_calls
        pack = self.languages.get(claim.lang)
        code = None
        if pack is None:
            code = "unsupported_language:" + claim.lang
        elif claim.modality != "assert" or pack.analyze(claim.text).modality != "assert":
            code = "not_a_claim"
        elif not evidences:
            code = "no_evidence"
        else:
            for judge in self.judges:
                before = getattr(judge, "model_calls", 0)
                try:
                    verdict, evidence, meta = judge.judge(claim, evidences)
                    if not isinstance(verdict, Verdict):
                        raise ValueError("Invalid judge verdict")
                    reasons.extend(meta.get("reason_codes", []))
                    self.model_calls += meta.get("model_calls", 0)
                except Exception as exc:
                    self.model_calls += max(0, getattr(judge, "model_calls", 0) - before)
                    verdict, evidence = Verdict.UNKNOWN, None
                    reasons.extend(["judge_request_error", "judge_error:" + type(exc).__name__])
                reasons.append(f"judge:{judge.name}={verdict.value}")
                if verdict is not Verdict.UNKNOWN:
                    votes.append(verdict)
                    if selected is None:
                        selected = evidence
            code = ("judges_disagree" if len(set(votes)) > 1 else "judge_abstained"
                    if len(votes) < self.minimum else "consensus_agreed")
        if not reasons:
            reasons = [f"judge:{judge.name}=UNKNOWN" for judge in self.judges]
        verdict = votes[0] if code == "consensus_agreed" else Verdict.UNKNOWN
        self.reason_counts[code] += 1
        return ClaimResult(claim, verdict,
                           self.config.thresholds["judge_confidence"] if verdict is not Verdict.UNKNOWN else 0.0,
                           selected if verdict is not Verdict.UNKNOWN else None, verifier=self.name,
                           reasons=[*reasons, code, "model_calls:" + str(self.model_calls - calls_before)])

    def verify(self, claim, sources):
        pack = self.languages.get(claim.lang)
        if pack is None or claim.modality != "assert" or pack.analyze(claim.text).modality != "assert":
            return self.judge_evidences(claim, [])
        candidates, seen, origins = [], {}, {}
        k = self.config.retrieval["k"]
        for source in sources:
            for evidence in source.search(claim, k):
                if evidence.meta.get("lang", claim.lang) != claim.lang:
                    continue
                if evidence.id in seen:
                    if seen[evidence.id] != evidence:
                        return ClaimResult(claim, Verdict.UNKNOWN, verifier=self.name,
                                           reasons=["ambiguous_evidence_id"])
                    continue
                seen[evidence.id], origins[evidence.id] = evidence, source
                candidates.append(evidence)
        if self.reranker:
            candidates = self.reranker.rerank(claim, candidates)
        result = self.judge_evidences(claim, candidates[:k])
        evidence = result.evidence
        if result.verdict is Verdict.FALSE and evidence is not None:
            if evidence.truth:
                result.correction = evidence.text
            elif evidence.contradicts:
                result.correction = LLMJudgeVerifier._find_correction(
                    self, origins[evidence.id], evidence, claim.lang)
        return result
