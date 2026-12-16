"""Independent fake judges and fake tensor runtime; no model execution/download."""
from contextlib import nullcontext
import itertools
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from hallucination_cure import (Claim, ConsensusVerifier, Cure, CureConfig, Evidence, LLMJudgeVerifier,
                                LLMRelationJudge, NLIJudge, StructuralVerifier, Verdict)
from eval.baselines.core import Evidence as BaselineEvidence, aggregate_scores, decide
from eval.external.cure_source import MemoryEvidenceSource
from eval.external import run_external, sample

CLAIM = Claim("Fire feels warm", "en")
EVIDENCE = Evidence("fact", "Fire is hot", "test")


class FakeJudge:
    def __init__(self, name, verdict, evidence=EVIDENCE):
        self.name, self.verdict, self.evidence = name, verdict, evidence
        self.model_calls = 0

    def judge(self, claim, evidences):
        self.model_calls += 1
        if isinstance(self.verdict, Exception):
            raise self.verdict
        return self.verdict, self.evidence, {"model_calls": 1}


class FakeLLM:
    def __init__(self, raw):
        self.raw, self.calls = raw, []

    def complete(self, messages, **opts):
        self.calls.append(messages)
        if isinstance(self.raw, Exception):
            raise self.raw
        return self.raw


class Tensor:
    def __init__(self, rows): self.rows = rows
    def to(self, device): return self
    def softmax(self, dim): return self
    def cpu(self): return self
    def tolist(self): return self.rows


class FakeModel:
    def __init__(self, id2label, rows):
        self.config = SimpleNamespace(id2label=id2label)
        self.rows, self.offset = rows, 0
    def to(self, device): return self
    def eval(self): return self
    def __call__(self, **inputs):
        n = len(inputs["input_ids"].rows)
        rows = self.rows[self.offset:self.offset + n]
        self.offset += n
        return SimpleNamespace(logits=Tensor(rows))


def fake_nli(scores, labels=None, threshold=.5, batch_size=32):
    labels = labels or {0: "entailment", 1: "neutral", 2: "contradiction"}
    aliases = {"entailment": "entail", "neutral": "neutral", "contradiction": "contra"}
    rows = [[s[aliases[labels[i]]] for i in range(3)] for s in scores]
    def tokenizer(premises, hypotheses, **opts):
        assert len(premises) == len(hypotheses)
        assert opts == {"padding": True, "truncation": True, "return_tensors": "pt"}
        return {"input_ids": Tensor(premises)}
    return NLIJudge(threshold=threshold, model=FakeModel(labels, rows), tokenizer=tokenizer,
                    torch_module=SimpleNamespace(no_grad=nullcontext), batch_size=batch_size)


@pytest.mark.parametrize("a,b,expected,code", [
    (Verdict.TRUE, Verdict.TRUE, Verdict.TRUE, "consensus_agreed"),
    (Verdict.FALSE, Verdict.FALSE, Verdict.FALSE, "consensus_agreed"),
    (Verdict.TRUE, Verdict.FALSE, Verdict.UNKNOWN, "judges_disagree"),
    (Verdict.FALSE, Verdict.TRUE, Verdict.UNKNOWN, "judges_disagree"),
    (Verdict.TRUE, Verdict.UNKNOWN, Verdict.UNKNOWN, "judge_abstained"),
    (Verdict.UNKNOWN, Verdict.UNKNOWN, Verdict.UNKNOWN, "judge_abstained"),
])
def test_consensus_votes_and_reasons(a, b, expected, code):
    verifier = ConsensusVerifier([FakeJudge("one", a), FakeJudge("two", b)])
    result = verifier.judge_evidences(CLAIM, [EVIDENCE])
    assert result.verdict is expected and code in result.reasons
    assert f"judge:one={a.value}" in result.reasons and f"judge:two={b.value}" in result.reasons
    assert result.confidence == (0 if expected is Verdict.UNKNOWN else 1)
    assert verifier.model_calls == 2 and result.reasons[-1] == "model_calls:2"


@pytest.mark.parametrize("minimum,expected", [(1, Verdict.TRUE), (2, Verdict.TRUE), (3, Verdict.UNKNOWN)])
def test_minimum_counts_decisive_judges_only(minimum, expected):
    verifier = ConsensusVerifier([FakeJudge("a", Verdict.TRUE), FakeJudge("b", Verdict.TRUE),
                                   FakeJudge("c", Verdict.UNKNOWN)], consensus_min_judges=minimum)
    assert verifier.judge_evidences(CLAIM, [EVIDENCE]).verdict is expected


@pytest.mark.parametrize("judges,minimum", [([], 2), ([FakeJudge("one", Verdict.TRUE)], 1),
    ([FakeJudge("a", Verdict.TRUE), FakeJudge("b", Verdict.TRUE)], 3)])
def test_incomplete_configuration_fails_with_remedy(judges, minimum):
    with pytest.raises(ValueError, match="nli_model_path"):
        ConsensusVerifier(judges, consensus_min_judges=minimum)


def test_default_requires_local_second_judge_but_model_free_cure_works():
    assert CureConfig().judge_mode == "consensus"
    assert CureConfig().nli_model_path is None
    assert CureConfig().consensus_min_judges == 2 and CureConfig().nli_threshold == .5
    with pytest.raises(ValueError, match="nli_model_path"):
        LLMJudgeVerifier(None)
    assert Cure().check("Fire is hot").claims


def test_unique_independent_judges_and_no_evidence_nonassertion():
    judge = FakeJudge("a", Verdict.TRUE)
    with pytest.raises(ValueError, match="unique"):
        ConsensusVerifier([judge, judge])
    verifier = ConsensusVerifier([judge, FakeJudge("b", Verdict.TRUE)])
    assert "no_evidence" in verifier.judge_evidences(CLAIM, []).reasons
    assert "not_a_claim" in verifier.judge_evidences(Claim("Fire is hot?", "en"), [EVIDENCE]).reasons
    assert verifier.model_calls == 0


def test_structure_short_circuits_both_judges_and_failure_is_abstention():
    judges = [FakeJudge("a", RuntimeError("private")), FakeJudge("b", Verdict.TRUE)]
    judge = LLMJudgeVerifier(None, judges=judges)
    cure = Cure([MemoryEvidenceSource(["Fire is hot"], "en")],
                verifiers=[StructuralVerifier(), judge])
    assert cure.check("Fire is hot", "en").claims[0].verifier == "structural"
    assert all(j.model_calls == 0 for j in judges)
    result = judge.verify(CLAIM, cure.sources)
    assert result.is_unknown() and "judge_abstained" in result.reasons
    assert "judge:a=UNKNOWN" in result.reasons and judge.model_calls == 2


@pytest.mark.parametrize("label,truth,expected", [
    ("SUPPORTED", True, Verdict.TRUE), ("REFUTED", True, Verdict.FALSE),
    ("SUPPORTED", False, Verdict.FALSE), ("REFUTED", False, Verdict.UNKNOWN)])
def test_shared_registered_truth_contract_and_correction(label, truth, expected):
    false = Evidence("negative", "Fire is cold", "test", truth, "positive", {"lang": "en"})
    client = FakeLLM(json.dumps({"label": label, "evidence_id": 1}))
    relation = LLMRelationJudge(client)
    vote = relation.judge(CLAIM, [false])
    assert vote[0] is expected and len(client.calls) == 1
    verifier = ConsensusVerifier([relation, FakeJudge("second", expected, false)])
    source = MemoryEvidenceSource([], "en")
    source.evidence = (false, Evidence("positive", "Fire is hot", "test", meta={"lang": "en"}))
    result = verifier.verify(CLAIM, [source])
    assert result.verdict is expected
    if expected is Verdict.FALSE:
        assert result.correction == ("Fire is cold" if truth else "Fire is hot")
    if not truth and label == "REFUTED":
        assert "refuted_false_evidence_is_not_proof" in result.reasons


@pytest.mark.parametrize("raw,code", [("[]", "judge_format_error"), ("broken", "judge_format_error"),
    ('{"label":"SUPPORTED","label":"REFUTED"}', "judge_format_error"),
    ('{"label":"TRUE"}', "judge_format_error"), ('{"label":"NOT_ENOUGH_INFO"}', "no_evidence"),
    (TimeoutError("private"), "judge_request_error")])
def test_relation_errors(raw, code):
    judge = LLMRelationJudge(FakeLLM(raw))
    verdict, _, meta = judge.judge(CLAIM, [EVIDENCE])
    assert verdict is Verdict.UNKNOWN and code in meta["reason_codes"] and judge.model_calls == 1


def test_label_only_relation_and_mixed_registration_requires_attribution():
    judge = LLMRelationJudge(FakeLLM('{"label":"SUPPORTED"}'))
    assert judge.judge(CLAIM, [EVIDENCE])[0] is Verdict.TRUE
    false = Evidence("false", "cold", "test", False)
    assert judge.judge(CLAIM, [EVIDENCE, false])[0] is Verdict.UNKNOWN
    assert judge.judge(CLAIM, [])[2]["model_calls"] == 0
    other = Evidence("other", "Ice is cold", "test")
    assert judge.judge(CLAIM, [EVIDENCE, other])[:2] == (Verdict.TRUE, None)


@pytest.mark.parametrize("order", list(itertools.permutations(["entailment", "neutral", "contradiction"])))
@pytest.mark.parametrize("threshold,expected", [(.5, Verdict.TRUE), (.51, Verdict.UNKNOWN)])
def test_nli_label_order_and_threshold(order, threshold, expected):
    judge = fake_nli([{"entail": .5, "neutral": .4, "contra": .1}], dict(enumerate(order)), threshold)
    result = judge.judge(CLAIM, [EVIDENCE])
    assert result[0] is expected and result[2]["s_true"] == .5


@pytest.mark.parametrize("truths", list(itertools.product([True, False], repeat=2)))
@pytest.mark.parametrize("threshold", [0, .5, .8, 1])
def test_nli_maxima_ties_and_false_evidence_match_baseline(truths, threshold):
    scores = [{"entail": .6, "neutral": .1, "contra": .3},
              {"entail": .1, "neutral": .3, "contra": .6}]
    evidence = [Evidence(str(i), "premise", "test", truth) for i, truth in enumerate(truths)]
    reference = aggregate_scores([BaselineEvidence(e.id, "en", e.text, e.truth) for e in evidence], scores, "nli")
    judge = fake_nli(scores, threshold=threshold, batch_size=1)
    verdict, _, meta = judge.judge(CLAIM, evidence)
    assert verdict.value == decide(reference["s_true"], reference["s_false"], threshold)
    assert (meta["s_true"], meta["s_false"]) == (reference["s_true"], reference["s_false"])
    assert meta["model_calls"] == 2


@pytest.mark.parametrize("labels", [{0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"},
    {0: "entailment", 1: "entailment", 2: "contradiction"}])
def test_nli_generic_or_ambiguous_labels_rejected(labels):
    with pytest.raises(ValueError, match="id2label"):
        NLIJudge(model=FakeModel(labels, []), tokenizer=lambda: None,
                 torch_module=SimpleNamespace(no_grad=nullcontext))


def test_nli_missing_path_dependencies_and_empty_evidence(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="existing local"):
        NLIJudge(tmp_path / "missing")
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(RuntimeError, match=r"\[nli\]"):
        NLIJudge(tmp_path)
    assert fake_nli([]).judge(CLAIM, [])[0] is Verdict.UNKNOWN


def test_local_loader_safety_options(tmp_path, monkeypatch):
    options = []
    model = FakeModel({0: "entailment", 1: "neutral", 2: "contradiction"}, [])
    def load_model(path, **opts): options.append(opts); return model
    def load_tokenizer(path, **opts): options.append(opts); return lambda: None
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(no_grad=nullcontext))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForSequenceClassification=SimpleNamespace(from_pretrained=load_model),
        AutoTokenizer=SimpleNamespace(from_pretrained=load_tokenizer)))
    NLIJudge(tmp_path)
    assert options == [{"local_files_only": True, "trust_remote_code": False}] * 2


def test_import_and_cli_help_without_optional_libraries():
    code = '''import sys
sys.modules.update({name: None for name in ('torch', 'transformers', 'pyarrow')})
import hallucination_cure
import eval.external.run_rag
import eval.external.run_external
assert hallucination_cure.CureConfig().judge_mode == 'consensus'
'''
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("settings", [{"consensus_min_judges": 0}, {"consensus_min_judges": True},
    {"nli_threshold": float("nan")}, {"nli_threshold": float("inf")}, {"nli_threshold": -1}])
def test_new_config_validation(settings):
    with pytest.raises(ValueError): CureConfig(**settings)


def test_new_config_file_relative_model_and_env(tmp_path):
    file = tmp_path / "config.json"
    file.write_text(json.dumps({"nli_model_path": "models/nli"}))
    assert CureConfig.from_file(file, environ={}).nli_model_path == str(tmp_path / "models/nli")
    config = CureConfig.from_env({"HCURE_NLI_MODEL_PATH": "local", "HCURE_NLI_THRESHOLD": ".7",
                                  "HCURE_CONSENSUS_MIN_JUDGES": "3"})
    assert (config.nli_model_path, config.nli_threshold, config.consensus_min_judges) == ("local", .7, 3)


def test_external_consensus_cli_and_model_initialized_once(tmp_path, monkeypatch):
    root = tmp_path / "datasets"
    file = root / "copenlu__fever_gold_evidence/valid.jsonl"
    file.parent.mkdir(parents=True)
    file.write_text(json.dumps({"id": "one", "claim": CLAIM.text, "evidence": [["a", 0, EVIDENCE.text]],
                                "label": "SUPPORTS"}) + "\n")
    saved = sample.make_sample(root, "fever", "valid", n=1)
    sample_file = tmp_path / "sample.json"; sample_file.write_text(json.dumps(saved))
    fake = FakeJudge("nli", Verdict.TRUE)
    builds = []
    monkeypatch.setattr(run_external, "NLIJudge", lambda *args: builds.append(args) or fake)
    monkeypatch.setattr(run_external, "create_llm_client", lambda *args: FakeLLM('{"label":"SUPPORTED"}'))
    monkeypatch.setattr(run_external, "ROOT", tmp_path)
    assert run_external.main(["--method", "cure-llm", "--dataset", "fever", "--split", "valid",
        "--data-root", str(root), "--sample", str(sample_file), "--llm-base-url", "http://localhost/v1",
        "--llm-model", "fake", "--nli-model-path", str(tmp_path)]) == 0
    result = json.loads((tmp_path / "eval/results/external/cure-llm_fake_consensus_fever_valid.json").read_text())
    assert len(builds) == 1 and result["rows"][0]["actual"] == "TRUE"
    assert result["meta"]["judge_mode"] == "consensus" and result["rows"][0]["model_calls"] == 2
