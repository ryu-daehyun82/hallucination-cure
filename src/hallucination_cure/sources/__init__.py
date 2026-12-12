"""Knowledge adapters. Entries are snapshots; construct a new source after edits."""
import json
from pathlib import Path
from typing import Iterable, List, Protocol

from ..config import CureConfig, read_data
from ..language import LanguageManager
from ..retrieval.lexical import LexicalIndex
from ..types import Claim, Evidence


class KnowledgeSource(Protocol):
    name: str
    def entries(self) -> Iterable[Evidence]: ...
    def search(self, claim: Claim, k: int = 5) -> List[Evidence]: ...


class IndexedSource:
    def _initialize(self, entries, languages=None, config=None):
        self._entries = tuple(entries)
        self.languages = languages or LanguageManager(config)
        self.index = LexicalIndex(self._entries, self.languages, config)
        self._ids = {(e.id, e.meta.get("lang") or self.languages.detect(e.text)): e for e in self._entries}

    def entries(self):
        return iter(self._entries)

    def search(self, claim, k=5):
        return self.index.search(claim, k)

    def get(self, evidence_id, lang):
        return self._ids.get((evidence_id, lang))


class JsonFactSource(IndexedSource):
    name = "json"

    def __init__(self, path, name=None, languages=None, config=None):
        self.path = Path(path)
        if name is not None:
            self.name = name
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        files = sorted(self.path.rglob("*.json")) if self.path.is_dir() else [self.path]
        entries = []
        seen = set()
        for filename in files:
            data = json.loads(filename.read_text(encoding="utf-8"))
            for section, truth in (("data", True), ("negatives", False)):
                for item in data.get(section, []):
                    for lang, text in item["statement"].items():
                        key = (item["id"], lang)
                        if key in seen:
                            raise ValueError("Duplicate evidence ID/language: " + repr(key))
                        seen.add(key)
                        entries.append(Evidence(item["id"], text, self.name, truth,
                                                item.get("contradicts"),
                                                {**item.get("meta", {}), "lang": lang,
                                                 "file": str(filename), "category": data.get("category")}))
        self._initialize(entries, languages, config)


class TextFolderSource(IndexedSource):
    name = "text"

    def __init__(self, path, glob=None, name=None, lang=None, languages=None, config=None):
        self.path = Path(path)
        if not self.path.is_dir():
            raise NotADirectoryError(self.path)
        if name is not None:
            self.name = name
        languages = languages or LanguageManager(config)
        patterns = (glob or read_data("defaults.json")["text_glob"]).split("|")
        files = sorted({p for pattern in patterns for p in self.path.glob(pattern) if p.is_file()})
        entries = []
        for filename in files:
            text = filename.read_text(encoding="utf-8")
            for i, claim in enumerate(languages.split_claims(text, lang)):
                evidence_id = "%s:%s" % (filename.relative_to(self.path).as_posix(), i)
                entries.append(Evidence(evidence_id, claim.text, self.name,
                                        meta={"lang": claim.lang, "file": str(filename), "span": claim.span}))
        self._initialize(entries, languages, config)
