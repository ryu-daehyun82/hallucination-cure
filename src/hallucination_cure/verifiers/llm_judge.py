"""Evidence-bound optional model judge; malformed or failed calls abstain."""
import json
from collections import Counter

from ..config import CureConfig, data_resource
from ..language import LanguageManager
from ..retrieval.embedding import EmbeddingReranker
from ..types import ClaimResult, Verdict
from ..json_output import extract_json_object, _unique_object


class LLMJudgeVerifier:
    name = "llm_judge"

    def __init__(self, client, languages=None, config=None, reranker=None, *, judges=None):
        self.client = client
        self.config = config or CureConfig()
        self.languages = languages or LanguageManager(self.config)
        quote_mode = self.config.judge_mode == "quote"
        prompt = self.config.judge["quote_prompt" if quote_mode else "prompt"]
        self.prompt = data_resource("prompts/" + prompt).read_text(encoding="utf-8")
        confirm_prompt = self.config.judge["refute_confirm_prompt" if quote_mode else "confirm_prompt"]
        self.confirm_prompt = data_resource("prompts/" + confirm_prompt).read_text(encoding="utf-8")
        self.reranker = reranker
        self._id_cache = {}
        self.model_calls = 0
        self.guard_counts = Counter()
        self.reason_counts = Counter()
        if reranker is None and self.config.embedding_model:
            self.reranker = EmbeddingReranker(client, self.config.embedding_model)
        self._consensus = None
        if self.config.judge_mode == "consensus":
            from .consensus import ConsensusVerifier
            from .relation import LLMRelationJudge, NLIJudge
            if judges is None:
                if not self.config.nli_model_path:
                    raise ValueError("consensus requires two independent judges: set nli_model_path "
                                     "(CLI: --nli-model-path) to a local NLI model and install [nli], "
                                     "inject judges, or explicitly use judge_mode='quote'/'legacy'.")
                judges = [LLMRelationJudge(client, self.config), NLIJudge(
                    self.config.nli_model_path, self.config.nli_threshold)]
            self._consensus = ConsensusVerifier(judges, self.languages, self.config, reranker=self.reranker)

    def _find_correction(self, source, evidence, lang):
        cache = self._id_cache.get(id(source))
        if cache is None or cache[0] is not source:
            index = {}
            for item in source.entries():
                code = item.meta.get("lang") or self.languages.detect(item.text)
                index.setdefault((item.id, code), []).append(item)
            cache = (source, index)
            self._id_cache[id(source)] = cache
        matches = cache[1].get((evidence.contradicts, lang), ())
        texts = {e.text for e in matches if e.truth}
        return next(iter(texts)) if len(texts) == 1 else None

    def verify(self, claim, sources):
        if self._consensus is not None:
            before = self._consensus.model_calls
            result = self._consensus.verify(claim, sources)
            self.model_calls += self._consensus.model_calls - before
            self.reason_counts = self._consensus.reason_counts
            result.verifier = self.name
            return result
        if self.config.judge_mode == "quote":
            from .quote_check import QuoteCheckJudgeVerifier
            return QuoteCheckJudgeVerifier.verify(self, claim, sources)
        return self._verify_legacy(claim, sources)

    def _verify_legacy(self, claim, sources):
        reasons = []
        evidence = None

        def unknown(reason, guarded=False):
            if guarded:
                self.guard_counts[reason] += 1
            return ClaimResult(claim, Verdict.UNKNOWN, evidence=evidence,
                               verifier=self.name, reasons=[*reasons, reason])
        pack = self.languages.get(claim.lang)
        if pack is None:
            return unknown("unsupported_language:" + claim.lang)
        proposition = pack.analyze(claim.text)
        strict = self.config.judge_guard == "strict"
        if claim.modality != "assert" or proposition.modality != "assert":
            return unknown("non_assertion", guarded=strict)
        if strict and proposition.compound:
            return unknown("compound_claim", guarded=True)
        if strict and proposition.scope:
            return unknown("scope_marker", guarded=True)
        k = self.config.retrieval["k"]
        try:
            candidates = []
            seen = {}
            origins = {}
            for source in sources:
                for candidate in source.search(claim, k):
                    if candidate.meta.get("lang", claim.lang) != claim.lang:
                        continue
                    if candidate.id in seen:
                        if seen[candidate.id] != candidate:
                            return unknown("ambiguous_evidence_id")
                        continue
                    seen[candidate.id] = candidate
                    origins[candidate.id] = source
                    candidates.append(candidate)
            if not candidates:
                return unknown("no_candidates")
            if self.reranker:
                candidates = self.reranker.rerank(claim, candidates)
            candidates = candidates[:k]
            allowed = {e.id: e for e in candidates}
            payload = {"claim": claim.text, "evidence": [
                {"number": i + 1, "evidence_id": e.id, "text": e.text}
                for i, e in enumerate(candidates)]}
            self.model_calls += 1
            raw = self.client.complete([
                {"role": "system", "content": self.prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                **self.config.judge["completion_options"])
            reasons.append("judge_raw:" + str(raw))
            response = extract_json_object(raw)
        except Exception as exc:
            return unknown("judge_error:" + type(exc).__name__)
        if not isinstance(response, dict) or set(response) != {"verdict", "evidence_id"}:
            return unknown("invalid_judge_schema")
        label, evidence_id = response["verdict"], response["evidence_id"]
        if not isinstance(label, str) or label not in self.config.judge["verdicts"]:
            return unknown("invalid_judge_verdict")
        if not isinstance(evidence_id, str) or evidence_id not in allowed:
            return unknown("invalid_evidence_id")
        evidence = allowed[evidence_id]
        relation = self.config.judge["verdicts"][label]
        if relation is None:
            return unknown("not_enough_info")
        # Disagreement with a registered false statement never proves a claim.
        refuted_false = not evidence.truth and relation is False
        if refuted_false:
            reasons.append("refuted_false_evidence_is_not_proof")
        if self.config.judge_confirm:
            payload = {"claim": claim.text, "evidence": {
                "evidence_id": evidence.id, "text": evidence.text}}
            try:
                self.model_calls += 1
                raw = self.client.complete([
                    {"role": "system", "content": self.confirm_prompt},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                    **self.config.judge["completion_options"])
                reasons.append("confirm_raw:" + str(raw))
                confirmation = extract_json_object(raw)
            except Exception as exc:
                return unknown("confirm_error:" + type(exc).__name__)
            if (not isinstance(confirmation, dict)
                    or set(confirmation) != {"same_subject", "same_property", "relation"}
                    or type(confirmation["same_subject"]) is not bool
                    or type(confirmation["same_property"]) is not bool
                    or not isinstance(confirmation["relation"], str)
                    or confirmation["relation"] not in {"EQUIVALENT", "CONTRADICTS", "DIFFERENT"}):
                return unknown("invalid_confirm_schema")
            if not confirmation["same_subject"]:
                return unknown("confirm_subject_mismatch")
            if not confirmation["same_property"]:
                return unknown("confirm_property_mismatch")
            expected = "EQUIVALENT" if relation else "CONTRADICTS"
            if confirmation["relation"] != expected:
                return unknown("confirm_relation_mismatch")
            reasons.append("confirmed_relationship")
        else:
            reasons.append("judge_confirm_disabled")
        if strict:
            selected = pack.analyze(evidence.text)
            if {word for word, _ in proposition.terms} != {word for word, _ in selected.terms}:
                return unknown("term_mismatch", guarded=True)
            if proposition.polarity != selected.polarity:
                if proposition.terms != selected.terms:
                    return unknown("double_transformation", guarded=True)
                return unknown("polarity_conflict", guarded=True)
        if refuted_false:
            return ClaimResult(claim, Verdict.UNKNOWN, evidence=evidence,
                               verifier=self.name, reasons=reasons)
        verdict = Verdict.TRUE if evidence.truth and relation else Verdict.FALSE
        correction = None
        if verdict is Verdict.FALSE:
            if evidence.truth:
                correction = evidence.text
            elif evidence.contradicts:
                # Direct ID lookup, confined to the originating source and language.
                correction = self._find_correction(origins[evidence.id], evidence, claim.lang)
        return ClaimResult(claim, verdict, self.config.thresholds["judge_confidence"], evidence,
                           correction, self.name, [*reasons, "candidate_bound_judgment"])
