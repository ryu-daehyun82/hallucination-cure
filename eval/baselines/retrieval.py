"""Language-independent evidence retrieval using only the standard library."""

import unicodedata


def character_ngrams(text):
    """Return character bigrams, or a unigram for one normalized character."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = unicodedata.normalize("NFKC", normalized.casefold())
    normalized = "".join(normalized.split())
    if not normalized:
        return set()
    size = min(2, len(normalized))
    return {normalized[start:start + size] for start in range(len(normalized) - size + 1)}


def _jaccard(left, right):
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def jaccard_similarity(left, right):
    return _jaccard(character_ngrams(left), character_ngrams(right))


def validate_retrieval(retrieval, top_k):
    if retrieval not in {"all", "lexical"}:
        raise ValueError("retrieval must be all or lexical")
    if retrieval == "lexical" and (type(top_k) is not int or top_k <= 0):
        raise ValueError("top_k must be a positive integer for lexical retrieval")


def retrieve_evidence(evidence, claim, *, retrieval="all", top_k=1):
    """Return (evidence, similarity) pairs; all preserves the original order."""
    validate_retrieval(retrieval, top_k)
    claim_ngrams = character_ngrams(claim)
    candidates = [(item, _jaccard(claim_ngrams, character_ngrams(item.text)))
                  for item in evidence]
    if retrieval == "all":
        return candidates
    ranked = sorted((pair for pair in candidates if pair[1] > 0),
                    key=lambda pair: (-pair[1], pair[0].id))
    return ranked[:top_k]
