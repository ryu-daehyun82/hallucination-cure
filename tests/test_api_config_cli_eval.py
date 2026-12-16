import ast
import copy
import configparser
import importlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from hallucination_cure import (Claim, ClaimResult, Cure, CureConfig, DataLanguagePack, Evidence,
                               Report, TruthGate, Verdict, get_language, get_llm, get_source,
                               get_verifier, register_language, register_llm, register_source,
                               register_verifier, wrap)
from hallucination_cure.cli import main
from hallucination_cure.config import read_data

ROOT = Path(__file__).resolve().parents[1]


def test_types_report_and_compatibility(cure):
    assert {v.value for v in Verdict} == {"TRUE", "FALSE", "UNKNOWN"}
    report = cure.check("불은 뜨겁다. 불은 차갑다. 알 수 없다.")
    assert report.counts == {"TRUE": 1, "FALSE": 1, "UNKNOWN": 1}
    data = json.loads(json.dumps(report.to_dict(), ensure_ascii=False))
    assert data["claims"][1]["verdict"] == "FALSE"
    assert data["claims"][1]["evidence"]["id"] == "nature_neg_002"
    result = TruthGate("knowledge/base").judge("불은 뜨겁다")
    assert result.judgment is Verdict.TRUE
    assert result.is_true() and not result.is_false() and not result.is_unknown()
    assert result.matched_id == "nature_002"
    assert result.matched_text == "불은 뜨겁다"
    gate = TruthGate()
    assert gate.judge("불은 뜨겁다").is_unknown()
    gate.load_kb("knowledge/base")
    assert gate.batch_judge(["불은 뜨겁다", "불은 차갑다"])[1].contradicts == "nature_002"
    assert gate.get_stats()["entries"] == 54


def test_cure_callable_wrap(cure):
    def fake(prompt, ending=""):
        assert prompt == "prompt"
        return "불은 뜨겁다" + ending
    assert cure.wrap(fake)("prompt", ending=".").claims[0].is_true()
    assert wrap(fake, cure)("prompt").claims[0].is_true()


def test_config_file_and_env(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"default_language": "en", "output_mode": "strict", "style_enabled": True,
        "llm": {"model": "file-model", "timeout": 4}, "thresholds": {"matched_confidence": 0.8},
        "language_paths": {"xx": "language.json"}}))
    config = CureConfig.from_file(path, environ={"HCURE_LLM_MODEL": "env-model",
        "HCURE_LLM_BASE_URL": "https://unit.invalid/v1", "HCURE_LLM_API_KEY": "key",
        "HCURE_EMBED_MODEL": "fake-embed", "HCURE_LLM_TIMEOUT": "7"})
    assert config.default_language == "en" and config.style_enabled
    assert config.output_mode == "strict"
    assert config.llm == {"model": "env-model", "base_url": "https://unit.invalid/v1", "api_key": "key", "timeout": 7}
    assert config.embedding_model == "fake-embed"
    assert config.thresholds["matched_confidence"] == 0.8
    assert Path(config.language_paths["xx"]) == tmp_path / "language.json"
    assert CureConfig.from_env({}).llm.get("model") is None
    assert CureConfig.from_env({}).judge_confirm is True
    assert CureConfig.from_env({}).judge_guard == "strict"
    path.write_text(json.dumps({"judge_confirm": False, "judge_guard": "off"}))
    loaded = CureConfig.from_file(path, environ={})
    assert loaded.judge_confirm is False and loaded.judge_guard == "off"


@pytest.mark.parametrize("data", [{"output_mode": "invalid"}, {"style_enabled": "yes"},
                                      {"retrieval": {"k": 0}}, {"typo": True},
                                      {"judge_confirm": "false"}, {"judge_confirm": 0},
                                      {"judge_guard": "loose"}, {"judge_guard": False},
                                      {"judge_guard": []}])
def test_invalid_config_rejected(tmp_path, data):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError): CureConfig.from_file(path, environ={})


def test_configured_rendering_and_confidence(source):
    config = CureConfig(output_mode="strict", thresholds={"matched_confidence": 0.75})
    report = Cure([source], config=config).check("불은 뜨겁다")
    assert report.render() == "불은 뜨겁다"
    assert report.claims[0].confidence == 0.75


def test_registry_all_four_types(monkeypatch):
    from hallucination_cure import registry
    for kind, register, get in [("source", register_source, get_source),
        ("verifier", register_verifier, get_verifier), ("language", register_language, get_language),
        ("llm", register_llm, get_llm)]:
        monkeypatch.setitem(registry._registries, kind, dict(registry._registries[kind]))
        def factory(): return "custom"
        assert register("test-plugin")(factory) is factory
        assert get("test-plugin")() == "custom"
        with pytest.raises(KeyError): get("absent-plugin")


def test_registered_language_used_by_pipeline(monkeypatch, source):
    from hallucination_cure import registry
    monkeypatch.setitem(registry._registries, "language", dict(registry._registries["language"]))
    data = copy.deepcopy(read_data("lang/ko.json"))
    data["ignored_words"].append("빙글")
    register_language("ko", lambda: DataLanguagePack(data))
    assert Cure([source]).check("불은 빙글 뜨겁다").claims[0].is_true()


@pytest.mark.parametrize("modern", [True, False])
def test_entrypoints_both_metadata_apis(monkeypatch, modern):
    from hallucination_cure import registry
    called = []
    class Entry:
        def load(self): return lambda: called.append("loaded")
    class Entries:
        def select(self, group):
            assert group == "hallucination_cure.plugins"
            return [Entry()]
    entries = Entries() if modern else {"hallucination_cure.plugins": [Entry()]}
    monkeypatch.setattr(registry.metadata, "entry_points", lambda: entries)
    monkeypatch.setattr(registry, "_loaded", False)
    registry.load_plugins()
    registry.load_plugins()
    assert called == ["loaded"]


def test_cli_check_stats_and_stdin(capsys, monkeypatch):
    from io import StringIO
    assert main(["check", "--kb", "knowledge/base", "--json", "불은 차갑다"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["claims"][0]["correction"] == "불은 뜨겁다"
    assert main(["kb-stats", "--kb", "knowledge/base"]) == 0
    assert json.loads(capsys.readouterr().out)["entries"] == 54
    monkeypatch.setattr(sys, "stdin", StringIO("불은 차갑다"))
    assert main(["check", "--kb", "knowledge/base", "--mode", "strict"]) == 0
    assert "불은 뜨겁다" in capsys.readouterr().out


def test_cli_module_subprocess():
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run([sys.executable, "-m", "hallucination_cure", "check", "--kb", "knowledge/base",
                             "--lang", "en", "--json", "Fire is not hot"],
                            cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)["claims"][0]["verdict"] == "FALSE"


def test_cli_bad_path(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["kb-stats", "--kb", "absent-kb"])
    assert exc.value.code == 2


def test_evaluator(cure, tmp_path, capsys):
    from eval.run_eval import evaluate, main as evaluate_main
    dataset = [json.loads(line) for line in (ROOT / "eval/datasets/probe_v1.jsonl").read_text().splitlines()]
    assert len(dataset) == 36
    assert sum(row["rule_min"] == "exact" for row in dataset) == 31
    result = evaluate(cure, dataset)
    assert result["exact_pass"] == 31 and result["safe_pass"] == 5
    assert result["totals"] == {"correct": 31, "withheld": 5, "opposite": 0}
    assert result["model_calls"] == result["guard_withheld"] == 0
    assert result["guard_reasons"] == {}
    assert all(row["verifier"] == "structural" and row["reasons"] for row in result["rows"])
    assert result["rows"][0]["evidence_text"] == "불은 뜨겁다"
    output = tmp_path / "evaluation.json"
    assert evaluate_main(["--kb", "knowledge/base", "--output", str(output)]) == 0
    assert json.loads(output.read_text())["totals"]["opposite"] == 0
    stdout = capsys.readouterr().out
    assert "TOTAL\t31\t5\t0" in stdout
    assert "model_calls=0 guard_withheld=0" in stdout


def test_evaluator_detects_wrong_and_withheld(cure):
    from eval.run_eval import evaluate
    rows = [{"id": "wrong", "lang": "ko", "text": "불은 차갑다", "expect": "TRUE", "rule_min": "safe", "category": "bad"},
            {"id": "withheld", "lang": "ko", "text": "새 주장", "expect": "TRUE", "rule_min": "exact", "category": "bad"}]
    result = evaluate(cure, rows)
    assert result["totals"] == {"correct": 0, "withheld": 1, "opposite": 1}
    assert result["failures"] == 2


def test_probe_v2_no_opposite_verdicts(cure, tmp_path, capsys):
    from eval.run_eval import evaluate, main as evaluate_main
    path = ROOT / "eval/datasets/probe_v2.jsonl"
    dataset = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(dataset) == 31 and len({row["id"] for row in dataset}) == 31
    result = evaluate(cure, dataset)
    assert result["totals"]["opposite"] == result["failures"] == 0
    assert all(row["actual"] in row["accept"] for row in result["rows"])
    output = tmp_path / "v2.json"
    assert evaluate_main(["--kb", "knowledge/base", "--dataset", str(path), "--output", str(output)]) == 0
    assert json.loads(output.read_text())["totals"]["opposite"] == 0


def test_evaluator_default_output_follows_dataset(tmp_path, monkeypatch):
    from eval import run_eval
    dataset = ROOT / "eval/datasets/probe_v2.jsonl"
    monkeypatch.setattr(run_eval, "ROOT", tmp_path)
    assert run_eval.main(["--kb", "knowledge/base", "--dataset", str(dataset)]) == 0
    assert (tmp_path / "eval/results/probe_v2.json").is_file()
    assert not (tmp_path / "eval/results/probe_v1.json").exists()


@pytest.mark.parametrize("text,expect,accept,outcome", [
    ("새 주장", "TRUE", ["TRUE"], "opposite"),
    ("새 주장", "TRUE", ["TRUE", "UNKNOWN"], "withheld"),
    ("불은 뜨겁다", "UNKNOWN", ["UNKNOWN"], "opposite"),
    ("불은 차갑다", "UNKNOWN", ["UNKNOWN"], "opposite"),
    ("불은 뜨겁다", "FALSE", ["FALSE", "TRUE"], "correct"),
])
def test_evaluator_accept_is_authoritative(cure, text, expect, accept, outcome):
    from eval.run_eval import evaluate
    row = {"id": "accept", "lang": "ko", "text": text, "expect": expect,
           "accept": accept, "rule_min": "safe", "category": "accept"}
    result = evaluate(cure, [row])
    assert result["rows"][0]["outcome"] == outcome
    assert result["failures"] == (outcome == "opposite")


@pytest.mark.parametrize("accept", [[], "UNKNOWN", ["INVALID"], [[]], ["FALSE"]])
def test_evaluator_rejects_invalid_accept(cure, accept):
    from eval.run_eval import evaluate
    row = {"id": "invalid", "lang": "ko", "text": "새 주장", "expect": "UNKNOWN",
           "accept": accept, "rule_min": "safe", "category": "accept"}
    with pytest.raises(ValueError, match="Invalid accept"):
        evaluate(cure, [row])


def test_evaluator_records_both_judge_stages(languages):
    from eval.run_eval import evaluate
    from hallucination_cure import CallableLLM, IndexedSource, LLMJudgeVerifier
    source = IndexedSource()
    source._initialize([Evidence("hot", "Fire is hot", "fake", meta={"lang": "en"})], languages)
    replies = iter(['{"verdict":"SUPPORTED","evidence_id":"hot"}',
                    '{"same_subject":false,"same_property":true,"relation":"DIFFERENT"}'])
    judge = LLMJudgeVerifier(CallableLLM(lambda messages, **opts: next(replies)), languages,
                             CureConfig(judge_mode="legacy"))
    cure = Cure([source], verifiers=[judge], languages=languages)
    result = evaluate(cure, [{"id": "judge", "lang": "en", "text": "Water is hot",
                             "expect": "UNKNOWN", "rule_min": "exact", "category": "unseen"}])
    row = json.loads(json.dumps(result))["rows"][0]
    assert row["actual"] == "UNKNOWN" and row["passed"]
    assert row["verifier"] == "llm_judge" and row["evidence_text"] == "Fire is hot"
    assert any(reason.startswith("judge_raw:") for reason in row["reasons"])
    assert any(reason.startswith("confirm_raw:") for reason in row["reasons"])
    assert "confirm_subject_mismatch" in row["reasons"]
    assert result["model_calls"] == row["model_calls"] == 2
    assert result["guard_withheld"] == 0


def test_evaluator_saves_and_prints_fake_model_calls_and_guard_reasons(tmp_path, monkeypatch, capsys):
    from eval import run_eval
    from hallucination_cure import CallableLLM
    cases = [("불만 뜨겁다", "ko"), ("불은 얼음보다 뜨겁다", "ko"),
             ("He said fire is cold", "en"), ("Fire is hot and ice is hot", "en"),
             ("Whole is not smaller than part", "en")]
    dataset = [{"id": str(i), "text": text, "lang": lang, "expect": "UNKNOWN",
                "rule_min": "exact", "category": "guards"} for i, (text, lang) in enumerate(cases)]
    path = tmp_path / "fake_probes.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in dataset), encoding="utf-8")
    def respond(messages, **opts):
        payload = json.loads(messages[-1]["content"])
        inverted = payload["claim"].startswith("Whole")
        if isinstance(payload["evidence"], list):
            evidence_text = "Part is smaller than whole" if inverted else "불은 뜨겁다"
            selected = next(item for item in payload["evidence"] if item["text"] == evidence_text)
            return json.dumps({"verdict": "REFUTED" if inverted else "SUPPORTED",
                               "evidence_id": selected["evidence_id"]})
        return json.dumps({"same_subject": True, "same_property": True,
                           "relation": "CONTRADICTS" if inverted else "EQUIVALENT"})
    monkeypatch.setattr(run_eval, "OpenAICompatClient", lambda **kwargs: CallableLLM(respond))
    monkeypatch.setattr(run_eval.CureConfig, "from_env", classmethod(lambda cls: CureConfig(judge_mode="legacy")))
    output = tmp_path / "fake_results.json"
    assert run_eval.main(["--kb", "knowledge/base", "--judge", "--dataset", str(path),
                          "--output", str(output)]) == 0
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["model_calls"] == 4 and result["guard_withheld"] == 5
    assert result["guard_reasons"] == {"scope_marker": 1, "term_mismatch": 1,
        "non_assertion": 1, "compound_claim": 1, "double_transformation": 1}
    assert [row["model_calls"] for row in result["rows"]] == [0, 2, 0, 0, 2]
    stdout = capsys.readouterr().out
    assert "model_calls=4 guard_withheld=5" in stdout
    assert all("guard\t%s\t1" % reason in stdout for reason in result["guard_reasons"])


def test_evaluator_stats_are_per_run_and_include_failed_calls(languages):
    from eval.run_eval import evaluate
    from hallucination_cure import CallableLLM, IndexedSource, LLMJudgeVerifier
    source = IndexedSource()
    source._initialize([Evidence("hot", "Fire is hot", "fake", meta={"lang": "en"})], languages)
    replies = iter(['{"verdict":"SUPPORTED","evidence_id":"hot"}',
                    '{"same_subject":true,"same_property":true,"relation":"EQUIVALENT"}'])
    judge = LLMJudgeVerifier(CallableLLM(lambda messages, **opts: next(replies)), languages,
                             CureConfig(judge_mode="legacy"))
    cure = Cure([source], verifiers=[judge], languages=languages)
    polarity = {"id": "polarity", "lang": "en", "text": "Fire is not hot",
                "expect": "UNKNOWN", "rule_min": "exact", "category": "guard"}
    first = evaluate(cure, [polarity])
    assert first["model_calls"] == 2 and first["guard_reasons"] == {"polarity_conflict": 1}
    # An exhausted fake raises at the next attempted first call.
    second = evaluate(cure, [polarity])
    assert second["model_calls"] == 1 and second["guard_withheld"] == 0
    assert second["guard_reasons"] == {}
    assert "judge_error:StopIteration" in second["rows"][0]["reasons"]


def test_benchmark_smoke(tmp_path, capsys):
    from eval.bench_speed import main as benchmark_main
    path = tmp_path / "speed.json"
    assert benchmark_main(["--size", "20", "--queries", "30", "--rounds", "1", "--output", str(path)]) == 0
    result = json.loads(path.read_text())
    assert result["synthetic"]["entries"] == 20
    assert result["synthetic"]["structural_median_per_second"] > 0


def test_src_policy_is_data_driven():
    # The root package must not shadow src, even without editable installation.
    import hallucination_cure
    assert Path(hallucination_cure.__file__).resolve().is_relative_to(ROOT / "src")
    assert hallucination_cure.__version__ == "0.3.0" and hallucination_cure.__author__ == "dany"
    forbidden_strings = ["localhost", "gpt-", "/Users/"]
    for path in (ROOT / "src").rglob("*.py"):
        text = path.read_text()
        assert not any(value in text for value in forbidden_strings), path
        ast.parse(text, feature_version=(3, 9))
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert not any("가" <= c <= "힣" for c in node.value), path
    # Linguistic lists and numeric risk weights must be read from package data.
    ko = read_data("lang/ko.json")
    assert "안" in " ".join(ko["negation_patterns"])
    assert len(ko["stems"]) >= 80


def test_packaging_contract():
    # These scalar/list fields form an INI-compatible TOML subset. Reading them
    # with stdlib tools keeps this check runnable on Python 3.9 without tomllib.
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(ROOT / "pyproject.toml", encoding="utf-8")
    data = {section: {key: ast.literal_eval(value) for key, value in parser[section].items()
                      if key != "authors"} for section in parser.sections()}
    project = data["project"]
    assert project["name"] == "hallucination-cure" and project["version"] == "0.3.0"
    assert project["dependencies"] == [] and project["requires-python"] == ">=3.10"
    assert data["project.scripts"]["hallucination-cure"] == "hallucination_cure.cli:main"
    assert "data/lang/*.json" in data["tool.setuptools.package-data"]["hallucination_cure"]


def test_python39_single_child_resources(monkeypatch):
    from hallucination_cure import LanguageManager, LLMJudgeVerifier, StyleSignalDetector
    from hallucination_cure import config
    class SingleChildPath:
        def __init__(self, path): self.path = path
        def joinpath(self, child): return SingleChildPath(self.path / child)
        def read_text(self, encoding): return self.path.read_text(encoding=encoding)
    monkeypatch.setattr(config.resources, "files", lambda package: SingleChildPath(ROOT / "src/hallucination_cure"))
    assert LanguageManager().get("ko") is not None
    assert StyleSignalDetector().detect("always", "en")["signals"]
    assert LLMJudgeVerifier(None, config=CureConfig(judge_mode="legacy")).prompt
