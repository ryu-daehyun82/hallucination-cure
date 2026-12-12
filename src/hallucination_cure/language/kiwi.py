"""Optional analyzer hook. Importing this module does not require the extra."""
from dataclasses import replace


class KiwiAnalyzer:
    def __init__(self, pack, kiwi=None):
        self.pack = pack
        if kiwi is None:
            try:
                from kiwipiepy import Kiwi
            except ImportError:
                Kiwi = None
            kiwi = Kiwi() if Kiwi is not None else None
        self.kiwi = kiwi

    def analyze(self, text):
        # Preserve source spelling/roles and the pack's conservative policy.
        # Kiwi validates token boundaries; normalized lemmas only replace exact
        # configured forms, so optional morphology cannot invent equivalences.
        result = self.pack._analyze_data(text)
        if self.kiwi is None:
            return result
        tokens = self.kiwi.tokenize(text)
        stems = self.pack.data["stems"]
        known = {token.form: stems[token.form] for token in tokens if token.form in stems}
        return replace(result, terms=tuple((known.get(word, word), role) for word, role in result.terms))
