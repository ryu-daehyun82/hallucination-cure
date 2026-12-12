"""Exact proposition lookup. No retrieval score is used for a verdict."""
from collections import defaultdict

from ..config import CureConfig
from ..language import LanguageManager
from ..types import ClaimResult, Verdict


class StructuralVerifier:
    name = "structural"

    def __init__(self, languages=None, config=None):
        self.config = config or CureConfig()
        self.languages = languages or LanguageManager(self.config)
        self._sources = None
        self._index = {}
        self._ids = {}

    def rebuild(self, sources):
        index = defaultdict(dict)
        ids = defaultdict(list)
        for source in sources:
            for evidence in source.entries():
                lang = evidence.meta.get("lang") or self.languages.detect(evidence.text)
                ids[(id(source), evidence.id, lang)].append(evidence)
                pack = self.languages.get(lang)
                if pack is None:
                    continue
                proposition = pack.analyze(evidence.text)
                if proposition.modality == "assert" and proposition.terms:
                    # At most two conclusions per key, regardless of duplicate
                    # evidence count. A lookup never scans an evidence bucket.
                    conclusion = bool(evidence.truth) ^ bool(proposition.polarity)
                    index[(lang, proposition.terms, proposition.scope)].setdefault(conclusion, (evidence, id(source)))
        self._index, self._ids = index, ids
        self._sources = tuple(sources)

    def _correction(self, evidence, source_id, lang):
        if evidence.truth:
            return evidence.text
        if evidence.contradicts:
            candidates = self._ids.get((source_id, evidence.contradicts, lang), ())
            texts = {e.text for e in candidates if e.truth}
            if len(texts) == 1:
                return next(iter(texts))
        return None

    def verify(self, claim, sources):
        def unknown(reason):
            return ClaimResult(claim, Verdict.UNKNOWN, verifier=self.name, reasons=[reason])
        pack = self.languages.get(claim.lang)
        if pack is None:
            return unknown("unsupported_language:" + claim.lang)
        proposition = pack.analyze(claim.text)
        if claim.modality != "assert" or proposition.modality != "assert":
            return unknown("non_assertion:" + proposition.modality)
        if self._sources is None or tuple(sources) != self._sources:
            self.rebuild(sources)
        matches = self._index.get((claim.lang, proposition.terms, proposition.scope), {})
        if not proposition.terms or not matches:
            return unknown("no_structural_match")
        if len(matches) != 1:
            return unknown("conflicting_evidence")
        conclusion, (evidence, source_id) = next(iter(matches.items()))
        verdict = Verdict.TRUE if conclusion ^ bool(proposition.polarity) else Verdict.FALSE
        correction = self._correction(evidence, source_id, claim.lang) if verdict is Verdict.FALSE else None
        return ClaimResult(claim, verdict, self.config.thresholds["matched_confidence"], evidence,
                           correction, self.name, ["exact_structure", "polarity_parity"])
