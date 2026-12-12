"""Thin compatibility facade; fuzzy matching has been removed."""
from .config import CureConfig
from .cure import Cure
from .sources import JsonFactSource
from .types import Claim, ClaimResult, Verdict

Judgment = Verdict
MatchResult = ClaimResult


class TruthGate:
    def __init__(self, kb_path=None, default_lang=None, config=None):
        self.config = config or CureConfig.from_env()
        self.default_lang = default_lang
        sources = [JsonFactSource(kb_path, config=self.config)] if kb_path is not None else []
        self.cure = Cure(sources, config=self.config)

    def load_kb(self, kb_path):
        self.cure = Cure([JsonFactSource(kb_path, config=self.config)], config=self.config)

    def judge(self, text, lang=None):
        code = lang or self.default_lang or self.cure.languages.detect(text)
        return self.cure.verifier.verify(Claim(text, code, (0, len(text))), self.cure.sources)

    def batch_judge(self, texts, lang=None):
        return [self.judge(text, lang) for text in texts]

    def get_stats(self):
        entries = [e for source in self.cure.sources for e in source.entries()]
        return {"entries": len(entries), "positives": sum(e.truth for e in entries),
                "negatives": sum(not e.truth for e in entries),
                "languages": sorted({e.meta.get("lang") or self.cure.languages.detect(e.text) for e in entries})}
