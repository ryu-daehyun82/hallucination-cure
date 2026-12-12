from .config import CureConfig
from .language import LanguageManager
from .style import StyleSignalDetector
from .types import ClaimResult, Report, Verdict
from .verifiers import StructuralVerifier, VerifierChain


class Cure:
    def __init__(self, sources=(), verifiers=None, config=None, languages=None):
        self.config = config or CureConfig.from_env()
        self.languages = languages or LanguageManager(self.config)
        self.sources = tuple(sources)
        self.verifier = VerifierChain([StructuralVerifier(self.languages, self.config)]
                                     if verifiers is None else verifiers)
        self.style = StyleSignalDetector(self.config) if self.config.style_enabled else None

    def check(self, text, lang=None):
        if not isinstance(text, str):
            raise TypeError("Cure.check expects text")
        claims = self.languages.split_claims(text, lang)
        results = []
        for claim in claims:
            if self.languages.get(claim.lang) is None:
                result = ClaimResult(claim, Verdict.UNKNOWN, verifier=self.verifier.name,
                                     reasons=["unsupported_language:" + claim.lang])
            else:
                result = self.verifier.verify(claim, self.sources)
            results.append(result)
        signals = {}
        if self.style:
            signals = {"claims": [{"span": list(claim.span), **self.style.detect(claim.text, claim.lang)}
                                  for claim in claims]}
        return Report(text, results, signals, self.languages, self.config.output_mode)

    def wrap(self, function):
        def checked(*args, **kwargs):
            return self.check(function(*args, **kwargs))
        return checked


def wrap(function, cure=None):
    return (cure or Cure()).wrap(function)
