"""Optional re-ranking of lexical candidates. Failure preserves lexical order."""
import math


class EmbeddingReranker:
    def __init__(self, client, model):
        if not model:
            raise ValueError("An embedding model must be configured")
        self.client, self.model = client, model

    def rerank(self, claim, candidates):
        if not candidates:
            return []
        try:
            vectors = self.client.embed([claim.text] + [e.text for e in candidates], model=self.model)
            if len(vectors) != len(candidates) + 1:
                return candidates
            query = vectors[0]
            if not query or any(len(v) != len(query) for v in vectors):
                return candidates
            if any(not math.isfinite(x) for v in vectors for x in v):
                return candidates
            def cosine(vector):
                norm = math.sqrt(sum(x * x for x in query) * sum(x * x for x in vector))
                return sum(a * b for a, b in zip(query, vector)) / norm if norm else 0
            ranked = sorted(zip(candidates, vectors[1:]), key=lambda pair: cosine(pair[1]), reverse=True)
            return [e for e, _ in ranked]
        except Exception:
            return candidates
