"""Posting-list retrieval; scores select candidates and never decide truth."""
import heapq
import re
from collections import defaultdict

from ..config import CureConfig


def features(text):
    words = re.findall(r"\w+", text.casefold())
    tokens = {("token", word) for word in words}
    for word in words:
        tokens.update(("bigram", word[i:i + 2]) for i in range(len(word) - 1))
    return tokens


class LexicalIndex:
    def __init__(self, entries, languages, config=None):
        self.config = config or CureConfig()
        self.entries = tuple(entries)
        self.postings = defaultdict(list)
        self.languages = languages
        for i, evidence in enumerate(self.entries):
            lang = evidence.meta.get("lang") or languages.detect(evidence.text)
            for feature in self._features(evidence.text, lang):
                self.postings[(lang, feature)].append(i)

    def _features(self, text, lang):
        result = features(text)
        pack = self.languages.get(lang)
        if pack is not None:
            # Lemma overlap admits candidates; it never establishes a verdict.
            result.update(("token", word) for word, _ in pack.analyze(text).terms)
        return result

    def search(self, claim, k=5):
        if k <= 0:
            return []
        scores = defaultdict(float)
        for feature in self._features(claim.text, claim.lang):
            weight = self.config.retrieval[feature[0] + "_weight"]
            for i in self.postings.get((claim.lang, feature), ()):
                scores[i] += weight
        selected = heapq.nsmallest(k, scores, key=lambda i: (-scores[i], i))
        return [self.entries[i] for i in selected]
