"""Rendering never mutates the original text or any verdict."""
import re

from ..config import read_data
from ..language import LanguageManager
from ..types import Verdict


def _terminate(replacement, original, pack, defaults):
    data = getattr(pack, "data", {})
    if "terminal_pattern" not in data:
        data = read_data("lang/" + defaults["fallback_template_language"] + ".json")
    pattern = data["terminal_pattern"]
    replacement = replacement.rstrip()
    ending = re.search(pattern, replacement)
    original_ending = re.search(pattern, original)
    selected_ending = original_ending or ending
    suffix = selected_ending.group() if selected_ending else data["default_terminal"]
    body = replacement[:ending.start()] if ending else replacement
    return data["templates"]["terminated"].format(text=body, ending=suffix)


def render(report, mode=None, languages=None):
    defaults = read_data("defaults.json")
    mode = mode or defaults["output_mode"]
    if mode not in defaults["output_modes"]:
        raise ValueError("Unsupported output mode: " + str(mode))
    languages = languages or LanguageManager()
    rendered = report.text
    for result in reversed(report.claims):
        pack = languages.get(result.claim.lang) or languages.fallback()
        text = result.claim.text
        if mode == "annotate":
            symbol = pack.symbol(result.verdict.value) if hasattr(pack, "symbol") else result.verdict.value
            replacement = pack.template("annotated").format(symbol=symbol, text=text)
        elif result.verdict is Verdict.TRUE:
            replacement = text
        elif result.verdict is Verdict.FALSE:
            key = "correction" if result.correction else "false"
            replacement = pack.template(key).format(text=text, correct=result.correction)
        else:
            replacement = pack.template("uncertain").format(text=text)
        if mode == "strict" and result.verdict is not Verdict.TRUE:
            replacement = _terminate(replacement, text, pack, defaults)
        start, end = result.claim.span
        if not (0 <= start < end <= len(report.text)) or report.text[start:end] != text:
            raise ValueError("Claim span does not identify the original text")
        rendered = rendered[:start] + replacement + rendered[end:]
    if mode == "annotate":
        return {**report.to_dict(), "annotated": rendered}
    return rendered


class OutputFilter:
    """Compatibility adapter using the same strict report renderer."""
    def __init__(self, gate):
        self.gate = gate

    def filter(self, claim, lang=None):
        return self.gate.cure.check(claim, lang=lang).render(mode="strict")
