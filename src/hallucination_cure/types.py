"""Public value objects; confidence denotes structural support, not probability."""
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class Verdict(str, Enum):
    TRUE = "TRUE"
    FALSE = "FALSE"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class Claim:
    text: str
    lang: str
    span: Tuple[int, int] = (0, 0)
    modality: str = "assert"


@dataclass(frozen=True)
class Evidence:
    id: str
    text: str
    source: str
    truth: bool = True
    contradicts: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Proposition:
    terms: Tuple[Tuple[str, str], ...]
    polarity: int = 0
    modality: str = "assert"
    compound: bool = False
    scope: Tuple[str, ...] = ()


@dataclass
class ClaimResult:
    claim: Claim
    verdict: Verdict
    confidence: float = 0.0
    evidence: Optional[Evidence] = None
    correction: Optional[str] = None
    verifier: str = ""
    reasons: List[str] = field(default_factory=list)

    @property
    def judgment(self):
        return self.verdict

    @property
    def matched_id(self):
        return self.evidence.id if self.evidence else None

    @property
    def matched_text(self):
        return self.evidence.text if self.evidence else None

    @property
    def contradicts(self):
        return self.evidence.contradicts if self.evidence else None

    def is_true(self):
        return self.verdict is Verdict.TRUE

    def is_false(self):
        return self.verdict is Verdict.FALSE

    def is_unknown(self):
        return self.verdict is Verdict.UNKNOWN


@dataclass
class Report:
    text: str
    claims: List[ClaimResult] = field(default_factory=list)
    style_signals: Dict[str, Any] = field(default_factory=dict)
    _languages: Any = field(default=None, repr=False, compare=False)
    _mode: Optional[str] = field(default=None, repr=False, compare=False)

    @property
    def counts(self):
        return {v.value: sum(c.verdict is v for c in self.claims) for v in Verdict}

    def render(self, mode=None):
        from .output import render
        return render(self, mode or self._mode, self._languages)

    def to_dict(self):
        claims = []
        for result in self.claims:
            item = asdict(result)
            item["verdict"] = result.verdict.value
            claims.append(item)
        return {"text": self.text, "claims": claims,
                "counts": self.counts, "style_signals": self.style_signals}
