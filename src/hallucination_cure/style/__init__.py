"""Style heuristics are metadata only. They do not consume or produce verdicts."""
import json
import re
from pathlib import Path

from ..config import CureConfig, read_data


class StyleSignalDetector:
    def __init__(self, config=None):
        self.config = config or CureConfig()
        self.packs = {}
        for filename in read_data("defaults.json")["style_files"]:
            data = read_data("style/" + filename)
            self._add(data)
        for code, path in self.config.style_paths.items():
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if code != data["code"]:
                raise ValueError("Style language code does not match configuration")
            self._add(data)

    def _add(self, data):
        compiled = []
        for rule in data["rules"]:
            flags = 0
            for flag in rule.get("regex_flags", ()):
                flags |= getattr(re, flag)
            groups = rule.get("all_of") or [[rule["pattern"]]]
            compiled.append((rule, [[re.compile(p, flags) for p in group] for group in groups]))
        self.packs[data["code"]] = (data, compiled)

    def detect(self, text, lang):
        if lang not in self.packs:
            return {"signals": [], "score": 0, "reasons": ["unsupported_style_language:" + lang]}
        data, rules = self.packs[lang]
        signals = []
        for rule, groups in rules:
            if all(any(pattern.search(text) for pattern in group) for group in groups):
                signals.append({"id": rule["id"], "category": rule["category"],
                                "weight": rule["weight"], "flags": rule["flags"]})
        score = min(data["score_max"], max(data["score_min"], sum(s["weight"] for s in signals)))
        return {"signals": signals, "score": score}
