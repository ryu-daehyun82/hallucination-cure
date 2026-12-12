"""Replaceable language packs. Linguistic rules are loaded exclusively from JSON."""
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import List, Protocol

from ..config import CureConfig, read_data
from ..types import Claim, Proposition


class Analyzer(Protocol):
    def analyze(self, text: str) -> Proposition: ...


class LanguagePack(Protocol):
    code: str
    def split_claims(self, text: str) -> List[Claim]: ...
    def analyze(self, text: str) -> Proposition: ...
    def template(self, key: str) -> str: ...


class DataLanguagePack:
    def __init__(self, data, analyzer=None):
        if not isinstance(data, dict):
            data = json.loads(Path(data).read_text(encoding="utf-8"))
        self.data = data
        self.code = data["code"]
        self.analyzer = analyzer
        flags = re.IGNORECASE if data.get("ignore_case") else 0
        self._sentence = re.compile(data["sentence_pattern"])
        self._tokens = re.compile(data["token_pattern"], flags)
        self._negative = re.compile("|".join("(?:" + p + ")" for p in data["negation_patterns"]), flags) if data["negation_patterns"] else None
        self._modalities = [(mode, re.compile(p, flags)) for mode, patterns in data["modality"].items() for p in patterns]
        self._compound = [re.compile(p, flags) for p in data.get("compound_markers", [])]
        self._scope = [(marker, re.compile(p, flags)) for marker, p in data.get("scope_markers", {}).items()]
        self._ignored = set(data["ignored_words"]) | set(data["stopwords"]) | set(data.get("function_words", []))
        self._particles = sorted(data["particles"].items(), key=lambda p: len(p[0]), reverse=True)
        self._endings = sorted(data["endings"], key=len, reverse=True)
        self._stems = data["stems"]
        self._replacements = [(re.compile(p["pattern"], flags), p["replacement"]) for p in data["replacements"]]

    def modality(self, text):
        for mode, pattern in self._modalities:
            if pattern.search(text):
                return mode
        return "assert"

    def split_claims(self, text):
        claims = []
        for match in self._sentence.finditer(text):
            raw = match.group()
            start = match.start() + len(raw) - len(raw.lstrip())
            end = match.end() - (len(raw) - len(raw.rstrip()))
            if start < end:
                segment = text[start:end]
                claims.append(Claim(segment, self.code, (start, end), self.modality(segment)))
        return claims

    def _predicate(self, word):
        if word in self._stems:
            return self._stems[word]
        for ending in self._endings:
            if word.endswith(ending) and len(word) > len(ending):
                word = word[:-len(ending)]
                break
        return self._stems.get(word, word)

    def analyze(self, text):
        if self.analyzer is not None:
            return self.analyzer.analyze(text)
        return self._analyze_data(text)

    def _analyze_data(self, text):
        modality = self.modality(text)
        value = text.casefold() if self.data.get("ignore_case") else text
        for pattern, replacement in self._replacements:
            value = pattern.sub(replacement, value)
        compound = any(pattern.search(value) for pattern in self._compound)
        polarity = 0
        if self._negative:
            matches = list(self._negative.finditer(value))
            polarity = len(matches) % 2
            value = self._negative.sub("", value)
        # Negation consumes its markers first (for example, a negative determiner).
        scope = tuple(marker for marker, pattern in self._scope if pattern.search(value))
        words = [w for w in self._tokens.findall(value) if w not in self._ignored]
        if self.data["analysis"] == "ordered":
            return Proposition(tuple((self._stems.get(w, w), str(i)) for i, w in enumerate(words)),
                               polarity, modality, compound, scope)
        terms = []
        for i, word in enumerate(words):
            if i == len(words) - 1:
                word, role = self._predicate(word), "pred"
            elif word in self._stems:
                # Configured attributive forms are lemmas, not particle suffixes.
                word, role = self._stems[word], ""
            else:
                role = ""
                for particle, mark in self._particles:
                    if word.endswith(particle) and len(word) > len(particle):
                        word, role = word[:-len(particle)], mark
                        break
            if word not in self._ignored:
                terms.append((word, role))
        return Proposition(tuple(terms), polarity, modality, compound, scope)

    def template(self, key):
        return self.data["templates"][key]

    def symbol(self, verdict):
        return self.data["symbols"][verdict]


class LanguageManager:
    def __init__(self, config=None, packs=None):
        from ..registry import get_language, plugin_names
        self.config = config or CureConfig()
        self.packs = {}
        self._detection = []
        for filename in read_data("defaults.json")["language_files"]:
            data = read_data("lang/" + filename)
            self.add(DataLanguagePack(data))
        for code in plugin_names("language"):
            self.add(get_language(code)())
        for code, path in self.config.language_paths.items():
            pack = DataLanguagePack(path)
            if pack.code != code:
                raise ValueError("Language code does not match configuration: " + code)
            self.add(pack)
        for pack in packs or ():
            self.add(pack)

    def add(self, pack):
        self.packs[pack.code] = pack
        self._detection = [item for item in self._detection if item[0] != pack.code]
        pattern = getattr(pack, "data", {}).get("detection_pattern")
        if pattern:
            self._detection.append((pack.code, re.compile(pattern), getattr(pack, "data", {}).get("detection_priority", 0)))

    def get(self, code):
        return self.packs.get(code)

    def detect(self, text):
        # Prefer the most specific (non-ASCII) script when text mixes scripts.
        for code, pattern, _ in sorted(reversed(self._detection), key=lambda item: item[2], reverse=True):
            if pattern.search(text):
                return code
        return self.config.default_language

    def split_claims(self, text, lang=None):
        code = lang or self.detect(text)
        pack = self.get(code)
        splitter = pack or self.fallback()
        claims = splitter.split_claims(text)
        return [replace(c, lang=lang or self.detect(c.text)) for c in claims]

    def fallback(self):
        return self.get(self.config.default_language) or self.packs[read_data("defaults.json")["fallback_template_language"]]


def detect_language(text, default=None):
    config = CureConfig(default_language=default)
    return LanguageManager(config).detect(text)
