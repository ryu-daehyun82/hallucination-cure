"""Configuration defaults are package data, never model or language policy in code."""
import json
import os
from dataclasses import dataclass, field, fields
from importlib import resources
from pathlib import Path
from typing import Any, Dict, Optional


def data_resource(relative):
    resource = resources.files("hallucination_cure").joinpath("data")
    # Python 3.9 Traversable/zip paths accept a single child per joinpath.
    for part in relative.split("/"):
        resource = resource.joinpath(part)
    return resource


def read_data(relative):
    return json.loads(data_resource(relative).read_text(encoding="utf-8"))


@dataclass
class CureConfig:
    default_language: Optional[str] = None
    output_mode: Optional[str] = None
    style_enabled: Optional[bool] = None
    judge_confirm: Optional[bool] = None
    judge_guard: Optional[str] = None
    judge_mode: Optional[str] = None
    quote_min_chars: Optional[int] = None
    refute_confirm: Optional[bool] = None
    consensus_min_judges: Optional[int] = None
    nli_model_path: Optional[str] = None
    nli_threshold: Optional[float] = None
    language_paths: Dict[str, str] = field(default_factory=dict)
    style_paths: Dict[str, str] = field(default_factory=dict)
    thresholds: Dict[str, float] = field(default_factory=dict)
    retrieval: Dict[str, Any] = field(default_factory=dict)
    llm: Dict[str, Any] = field(default_factory=dict)
    judge: Dict[str, Any] = field(default_factory=dict)
    embedding_model: Optional[str] = None

    def __post_init__(self):
        defaults = read_data("defaults.json")
        for name in ("default_language", "output_mode", "style_enabled", "judge_confirm", "judge_guard",
                     "judge_mode", "quote_min_chars", "refute_confirm", "consensus_min_judges",
                     "nli_threshold"):
            if getattr(self, name) is None:
                setattr(self, name, defaults[name])
        for name in ("thresholds", "retrieval", "llm", "judge"):
            setattr(self, name, {**defaults[name], **getattr(self, name)})
        if self.output_mode not in defaults["output_modes"]:
            raise ValueError("Unsupported output mode: " + str(self.output_mode))
        if not isinstance(self.style_enabled, bool):
            raise ValueError("style_enabled must be boolean")
        if not isinstance(self.judge_confirm, bool):
            raise ValueError("judge_confirm must be boolean")
        if self.judge_guard not in ("strict", "off"):
            raise ValueError("judge_guard must be strict or off")
        if self.judge_mode not in ("consensus", "quote", "legacy"):
            raise ValueError("judge_mode must be consensus, quote or legacy")
        if type(self.consensus_min_judges) is not int or self.consensus_min_judges < 1:
            raise ValueError("consensus_min_judges must be a positive integer")
        if (isinstance(self.nli_threshold, bool) or not isinstance(self.nli_threshold, (int, float))
                or not 0 <= self.nli_threshold <= 1):
            raise ValueError("nli_threshold must be finite and between 0 and 1")
        if type(self.quote_min_chars) is not int or self.quote_min_chars <= 0:
            raise ValueError("quote_min_chars must be a positive integer")
        if not isinstance(self.refute_confirm, bool):
            raise ValueError("refute_confirm must be boolean")
        if not isinstance(self.retrieval["k"], int) or self.retrieval["k"] <= 0:
            raise ValueError("retrieval.k must be a positive integer")

    @classmethod
    def from_file(cls, path, environ=None):
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError("Unknown configuration keys: " + ", ".join(sorted(unknown)))
        for key in ("language_paths", "style_paths"):
            data[key] = {code: str(path.parent / value) for code, value in data.get(key, {}).items()}
        if data.get("nli_model_path"):
            data["nli_model_path"] = str(path.parent / data["nli_model_path"])
        return cls._with_env(data, environ)

    @classmethod
    def from_env(cls, environ=None):
        return cls._with_env({}, environ)

    @classmethod
    def _with_env(cls, data, environ):
        env = os.environ if environ is None else environ
        data = dict(data)
        llm = dict(data.get("llm", {}))
        for field_name in ("base_url", "model", "api_key", "timeout"):
            value = env.get("HCURE_LLM_" + field_name.upper())
            if value is not None:
                llm[field_name] = float(value) if field_name == "timeout" else value
        data["llm"] = llm
        if "HCURE_EMBED_MODEL" in env:
            data["embedding_model"] = env["HCURE_EMBED_MODEL"]
        for name in ("judge_mode", "quote_min_chars", "refute_confirm", "nli_model_path",
                     "nli_threshold", "consensus_min_judges"):
            value = env.get("HCURE_" + name.upper())
            if value is not None:
                if name in {"quote_min_chars", "consensus_min_judges"}:
                    value = int(value)
                elif name == "nli_threshold":
                    value = float(value)
                elif name == "refute_confirm":
                    if value.casefold() not in {"true", "false", "on", "off"}:
                        raise ValueError("HCURE_REFUTE_CONFIRM must be true/false or on/off")
                    value = value.casefold() in {"true", "on"}
                data[name] = value
        return cls(**data)
