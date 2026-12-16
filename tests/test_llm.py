import json

import pytest

from hallucination_cure import (CallableLLM, Claim, Cure, CureConfig, Evidence, IndexedSource,
                               LLMJudgeVerifier, OpenAICompatClient, StructuralVerifier, Verdict)
from hallucination_cure.retrieval import EmbeddingReranker


class FakeLLM:
    def __init__(self, response=None, error=None, responses=None):
        self.response = response
        self.error = error
        self.responses = iter(responses) if responses is not None else None
        self.calls = []

    def complete(self, messages, **opts):
        self.calls.append((messages, opts))
        if self.error:
            raise self.error
        if self.responses is not None:
            response = next(self.responses)
            if isinstance(response, Exception):
                raise response
            return response
        return self.response


@pytest.fixture
def judge_source(languages):
    source = IndexedSource()
    source._initialize([
        Evidence("positive", "Fire is hot", "fake", True, meta={"lang": "en"}),
        Evidence("negative", "Fire is cold", "fake", False, "positive", {"lang": "en"})], languages)
    return source


@pytest.mark.parametrize("label,evidence_id,expected", [
    ("SUPPORTED", "positive", Verdict.TRUE), ("REFUTED", "positive", Verdict.FALSE),
    ("SUPPORTED", "negative", Verdict.FALSE), ("REFUTED", "negative", Verdict.UNKNOWN),
    ("NOT_ENOUGH_INFO", "positive", Verdict.UNKNOWN)])
def test_valid_two_stage_judge_truth_table(judge_source, languages, label, evidence_id, expected):
    first = json.dumps({"verdict": label, "evidence_id": evidence_id})
    second = json.dumps({"same_subject": True, "same_property": True,
                         "relation": "EQUIVALENT" if label == "SUPPORTED" else "CONTRADICTS"})
    fake = FakeLLM(responses=[first, second])
    config = CureConfig(judge_mode="legacy", judge_guard="off")  # Preserve the legacy model-only truth table.
    result = LLMJudgeVerifier(fake, languages, config).verify(Claim("Fire feels hot", "en"), [judge_source])
    assert result.verdict is expected
    assert len(fake.calls) == (1 if label == "NOT_ENOUGH_INFO" else 2)
    assert "judge_raw:" + first in result.reasons
    if label != "NOT_ENOUGH_INFO":
        assert "confirm_raw:" + second in result.reasons
        confirmed = json.loads(fake.calls[1][0][1]["content"])
        assert confirmed == {"claim": "Fire feels hot", "evidence": {
            "evidence_id": evidence_id, "text": result.evidence.text}}
        assert fake.calls[1][1] == fake.calls[0][1]
    if label == "REFUTED" and evidence_id == "negative":
        assert "refuted_false_evidence_is_not_proof" in result.reasons
    if expected is Verdict.FALSE:
        assert result.correction == "Fire is hot"
    payload = json.loads(fake.calls[0][0][1]["content"])
    assert payload["claim"] == "Fire feels hot"
    assert all(set(row) == {"number", "evidence_id", "text"} for row in payload["evidence"])


@pytest.mark.parametrize("label,evidence_id,expected", [
    ("SUPPORTED", "positive", Verdict.TRUE), ("REFUTED", "positive", Verdict.FALSE),
    ("SUPPORTED", "negative", Verdict.FALSE), ("REFUTED", "negative", Verdict.UNKNOWN)])
def test_confirmation_can_be_disabled_without_false_evidence_promotion(
        judge_source, languages, label, evidence_id, expected):
    fake = FakeLLM(responses=[json.dumps({"verdict": label, "evidence_id": evidence_id})])
    config = CureConfig(judge_mode="legacy", judge_confirm=False, judge_guard="off")
    result = LLMJudgeVerifier(fake, languages, config).verify(Claim("Fire feels hot", "en"), [judge_source])
    assert result.verdict is expected
    assert len(fake.calls) == 1
    assert "judge_confirm_disabled" in result.reasons
    if label == "REFUTED" and evidence_id == "negative":
        assert "refuted_false_evidence_is_not_proof" in result.reasons


@pytest.mark.parametrize("label,subject,prop,relation,reason", [
    ("SUPPORTED", False, True, "EQUIVALENT", "confirm_subject_mismatch"),
    ("REFUTED", False, True, "CONTRADICTS", "confirm_subject_mismatch"),
    ("SUPPORTED", True, False, "EQUIVALENT", "confirm_property_mismatch"),
    ("REFUTED", True, False, "CONTRADICTS", "confirm_property_mismatch"),
    ("SUPPORTED", True, True, "CONTRADICTS", "confirm_relation_mismatch"),
    ("REFUTED", True, True, "EQUIVALENT", "confirm_relation_mismatch"),
    ("SUPPORTED", True, True, "DIFFERENT", "confirm_relation_mismatch"),
    ("REFUTED", True, True, "DIFFERENT", "confirm_relation_mismatch")])
def test_confirmation_mismatch_abstains(judge_source, languages, label, subject, prop, relation, reason):
    fake = FakeLLM(responses=[json.dumps({"verdict": label, "evidence_id": "positive"}),
                             json.dumps({"same_subject": subject, "same_property": prop, "relation": relation})])
    result = LLMJudgeVerifier(fake, languages, CureConfig(judge_mode="legacy")).verify(Claim("Water feels hot", "en"), [judge_source])
    assert result.is_unknown() and result.confidence == 0
    assert reason in result.reasons
    assert result.evidence.id == "positive"
    assert result.correction is None
    assert len(fake.calls) == 2
    assert any(reason.startswith("judge_raw:") for reason in result.reasons)
    assert any(reason.startswith("confirm_raw:") for reason in result.reasons)


@pytest.mark.parametrize("response", [
    "not JSON", '```json\n{}\n```', '[]', 'null', '1', '"EQUIVALENT"', '{}',
    '{"same_subject":true,"same_property":true}',
    '{"same_subject":true,"same_property":true,"relation":"SUPPORTED"}',
    '{"same_subject":true,"same_property":true,"relation":[]}',
    '{"same_subject":"true","same_property":true,"relation":"EQUIVALENT"}',
    '{"same_subject":1,"same_property":true,"relation":"EQUIVALENT"}',
    '{"same_subject":true,"same_property":1,"relation":"EQUIVALENT"}',
    '{"same_subject":true,"same_property":null,"relation":"EQUIVALENT"}',
    '{"same_subject":true,"same_property":true,"relation":"EQUIVALENT","extra":1}',
    '{"same_subject":false,"same_subject":true,"same_property":true,"relation":"EQUIVALENT"}'
])
def test_malformed_confirmation_abstains(judge_source, languages, response):
    fake = FakeLLM(responses=['{"verdict":"SUPPORTED","evidence_id":"positive"}', response])
    result = LLMJudgeVerifier(fake, languages, CureConfig(judge_mode="legacy")).verify(Claim("Fire feels hot", "en"), [judge_source])
    assert result.is_unknown() and len(fake.calls) == 2
    assert "confirm_raw:" + response in result.reasons
    assert result.reasons[-1].startswith(("confirm_error:", "invalid_confirm_schema"))


@pytest.mark.parametrize("error", [TimeoutError("timeout"), OSError("offline"), RuntimeError("failed")])
def test_confirmation_exceptions_abstain(judge_source, languages, error):
    fake = FakeLLM(responses=['{"verdict":"REFUTED","evidence_id":"positive"}', error])
    result = LLMJudgeVerifier(fake, languages, CureConfig(judge_mode="legacy")).verify(Claim("Fire feels cold", "en"), [judge_source])
    assert result.is_unknown() and len(fake.calls) == 2
    assert "confirm_error:" + type(error).__name__ in result.reasons
    assert any(reason.startswith("judge_raw:") for reason in result.reasons)
    assert result.evidence.id == "positive"


@pytest.mark.parametrize("text,lang,evidence_text,label", [
    ("방은 어둡다", "ko", "밤은 어둡다", "SUPPORTED"),
    ("물은 차갑다", "ko", "얼음은 차갑다", "SUPPORTED"),
    ("눈은 차갑다", "ko", "얼음은 차갑다", "SUPPORTED"),
    ("Water is hot", "en", "Fire is hot", "SUPPORTED"),
    ("Water is hot", "en", "Ice is hot", "REFUTED"),
])
def test_reported_subject_confusions_remain_unknown(source, languages, text, lang, evidence_text, label):
    evidence = next(item for item in source.entries() if item.text == evidence_text)
    fake = FakeLLM(responses=[json.dumps({"verdict": label, "evidence_id": evidence.id}),
                             '{"same_subject":false,"same_property":true,"relation":"DIFFERENT"}'])
    cure = Cure([source], verifiers=[StructuralVerifier(languages), LLMJudgeVerifier(fake, languages, CureConfig(judge_mode="legacy"))],
                languages=languages)
    result = cure.check(text, lang=lang).claims[0]
    assert result.is_unknown() and len(fake.calls) == 2
    assert "no_structural_match" in result.reasons
    assert "confirm_subject_mismatch" in result.reasons
    assert result.evidence.text == evidence_text


@pytest.mark.parametrize("response", [
    "not JSON", '```json\n{"verdict":"SUPPORTED","evidence_id":"positive","extra":1}\n```',
    '[]', 'null', '1', '"SUPPORTED"',
    '{"verdict":"SUPPORTED"}',
    '{"verdict":"TRUE","evidence_id":"positive"}',
    '{"verdict":"SUPPORTED","evidence_id":"absent"}',
    '{"verdict":"SUPPORTED","evidence_id":null}',
    '{"verdict":[],"evidence_id":"positive"}',
    '{"verdict":"SUPPORTED","evidence_id":"positive","extra":1}',
    '{"verdict":"REFUTED","verdict":"SUPPORTED","evidence_id":"positive"}',
    '{"verdict":"SUPPORTED","evidence_id":[]}'])
def test_invalid_json_or_schema_abstains(judge_source, languages, response):
    fake = FakeLLM(response)
    result = LLMJudgeVerifier(fake, languages, CureConfig(judge_mode="legacy")).verify(Claim("Fire feels hot", "en"), [judge_source])
    assert result.is_unknown()
    assert result.reasons
    assert result.evidence is None


@pytest.mark.parametrize("error", [TimeoutError("timeout"), OSError("offline"), RuntimeError("failed")])
def test_failures_do_not_escape(judge_source, languages, error):
    fake = FakeLLM(error=error)
    result = LLMJudgeVerifier(fake, languages, CureConfig(judge_mode="legacy")).verify(Claim("Fire is hot", "en"), [judge_source])
    assert result.is_unknown()
    assert type(error).__name__ in result.reasons[0]


@pytest.mark.parametrize("text,sources", [("Zzzzzz", "fixture"), ("Fire is hot", "empty")])
def test_no_candidates_no_call(judge_source, languages, text, sources):
    fake = FakeLLM(error=AssertionError("must not call model"))
    result = LLMJudgeVerifier(fake, languages, CureConfig(judge_mode="legacy")).verify(Claim(text, "en"), [judge_source] if sources == "fixture" else [])
    assert result.is_unknown()
    assert result.reasons == ["no_candidates"]
    assert fake.calls == []


@pytest.mark.parametrize("text,lang", [("Fire is hot?", "en"), ("If fire is hot", "en"), ("text", "fr")])
def test_nonassertions_and_missing_pack_no_call(judge_source, languages, text, lang):
    fake = FakeLLM()
    assert LLMJudgeVerifier(fake, languages, CureConfig(judge_mode="legacy")).verify(Claim(text, lang), [judge_source]).is_unknown()
    assert not fake.calls


def test_candidate_id_must_be_in_truncated_prompt(judge_source, languages):
    config = CureConfig(judge_mode="legacy", retrieval={"k": 1})
    fake = FakeLLM('{"verdict":"SUPPORTED","evidence_id":"negative"}')
    result = LLMJudgeVerifier(fake, languages, config).verify(Claim("Fire is hot", "en"), [judge_source])
    assert result.is_unknown()
    assert result.reasons[-1] == "invalid_evidence_id"
    assert len(fake.calls) == 1


def test_ambiguous_ids_abstain(judge_source, languages):
    other = IndexedSource()
    other._initialize([Evidence("positive", "Fire is hot", "other", False, meta={"lang": "en"})], languages)
    fake = FakeLLM()
    result = LLMJudgeVerifier(fake, languages, CureConfig(judge_mode="legacy")).verify(Claim("Fire is hot", "en"), [judge_source, other])
    assert result.reasons == ["ambiguous_evidence_id"]
    assert fake.calls == []


def test_callable_llm():
    client = CallableLLM(lambda messages, **opts: messages[0]["content"] + str(opts["x"]))
    assert client.complete([{"role": "user", "content": "yes"}], x=2) == "yes2"


def test_transport_requests_with_fake_urlopen(monkeypatch):
    calls = []
    class Response:
        def __init__(self, data): self.data = data
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return json.dumps(self.data).encode()
    def fake_open(request, timeout):
        calls.append((request, timeout))
        if request.full_url.endswith("embeddings"):
            return Response({"data": [{"index": 1, "embedding": [0, 1]}, {"index": 0, "embedding": [1, 0]}]})
        return Response({"choices": [{"message": {"content": "response"}}]})
    monkeypatch.setattr("hallucination_cure.llm.openai_compat.urlopen", fake_open)
    client = OpenAICompatClient(base_url="https://unit.invalid/v1", model="test-model", api_key="secret", timeout=7)
    assert client.complete([{"role": "user", "content": "prompt"}], temperature=0) == "response"
    request, timeout = calls[0]
    assert request.full_url == "https://unit.invalid/v1/chat/completions"
    assert timeout == 7
    assert request.get_header("Authorization") == "Bearer secret"
    assert json.loads(request.data)["model"] == "test-model"
    assert client.embed(["a", "b"], model="test-embedding") == [[1, 0], [0, 1]]
    assert json.loads(calls[1][0].data)["model"] == "test-embedding"


@pytest.mark.parametrize("kwargs", [{}, {"base_url": "https://unit.invalid"}])
def test_transport_requires_configuration(kwargs):
    with pytest.raises(ValueError):
        OpenAICompatClient(config=CureConfig(), **kwargs)


def test_missing_embedding_model():
    client = OpenAICompatClient(base_url="https://unit.invalid", model="test")
    with pytest.raises(ValueError): client.embed(["text"])


def test_embedding_rerank_and_fallback(judge_source):
    entries = list(judge_source.entries())
    class Embedder:
        def embed(self, texts, model):
            assert model == "fake-embed"
            return [[1, 0], [0, 1], [1, 0]]
    claim = Claim("Fire", "en")
    assert EmbeddingReranker(Embedder(), "fake-embed").rerank(claim, entries) == list(reversed(entries))
    class Broken:
        def embed(self, *args, **kwargs): raise TimeoutError()
    assert EmbeddingReranker(Broken(), "fake-embed").rerank(claim, entries) == entries
    with pytest.raises(ValueError): EmbeddingReranker(Broken(), None)


@pytest.mark.parametrize("vectors", [[], [[1], [1], [1, 2]], [[float("nan")], [1], [1]]])
def test_invalid_embedding_vectors_fallback(judge_source, vectors):
    class Embedder:
        def embed(self, *args, **kwargs): return vectors
    entries = list(judge_source.entries())
    assert EmbeddingReranker(Embedder(), "fake").rerank(Claim("Fire", "en"), entries) == entries


def test_configured_embedding_model_is_used(judge_source, languages):
    class Fake(FakeLLM):
        embedded = False
        def embed(self, texts, model):
            assert model == "fake-embed"
            self.embedded = True
            return [[1] for _ in texts]
    fake = Fake(responses=['{"verdict":"SUPPORTED","evidence_id":"positive"}',
                           '{"same_subject":true,"same_property":true,"relation":"EQUIVALENT"}'])
    config = CureConfig(judge_mode="legacy", embedding_model="fake-embed")
    assert LLMJudgeVerifier(fake, languages, config).verify(Claim("Fire is hot", "en"), [judge_source]).is_true()
    assert fake.embedded


GUARD_PROBES = [
    ("불만 뜨겁다", "ko", "불은 뜨겁다", True, "SUPPORTED", "scope_marker", 0),
    ("불은 얼음보다 뜨겁다", "ko", "불은 뜨겁다", True, "SUPPORTED", "term_mismatch", 2),
    ("안불은 뜨겁다", "ko", "불은 뜨겁다", True, "SUPPORTED", "term_mismatch", 2),
    ("물불은 뜨겁다", "ko", "불은 뜨겁다", True, "SUPPORTED", "term_mismatch", 2),
    ("He said fire is cold", "en", "Fire is cold", False, "SUPPORTED", "non_assertion", 0),
    ("Fire is hot and ice is hot", "en", "Fire is hot", True, "SUPPORTED", "compound_claim", 0),
    ("Whole is not smaller than part", "en", "Part is smaller than whole", True,
     "REFUTED", "double_transformation", 2),
]


def guarded_judge(languages, text, lang, evidence_text, truth, label, config=None):
    source = IndexedSource()
    source._initialize([Evidence("chosen", evidence_text, "fake", truth, meta={"lang": lang})], languages)
    first = json.dumps({"verdict": label, "evidence_id": "chosen"})
    second = json.dumps({"same_subject": True, "same_property": True,
                         "relation": "EQUIVALENT" if label == "SUPPORTED" else "CONTRADICTS"})
    fake = FakeLLM(responses=[first, second])
    judge = LLMJudgeVerifier(fake, languages, config or CureConfig(judge_mode="legacy"))
    return judge, fake, source, first, second


@pytest.mark.parametrize("text,lang,evidence_text,truth,label,reason,calls", GUARD_PROBES)
def test_strict_guard_overrules_both_model_stages(
        languages, text, lang, evidence_text, truth, label, reason, calls):
    judge, fake, source, first, second = guarded_judge(languages, text, lang, evidence_text, truth, label)
    if calls == 0:
        # Pre-call guards must run before retrieval and embedding reranking too.
        source.search = lambda *args: pytest.fail("Pre-call guard must skip retrieval")
        judge.reranker = lambda *args: pytest.fail("Pre-call guard must skip reranking")
    result = judge.verify(Claim(text, lang), [source])
    assert result.is_unknown() and result.confidence == 0 and result.correction is None
    assert result.reasons[-1] == reason
    assert len(fake.calls) == judge.model_calls == calls
    assert judge.guard_counts == {reason: 1}
    if calls:
        assert "judge_raw:" + first in result.reasons
        assert "confirm_raw:" + second in result.reasons
        assert result.evidence.text == evidence_text
    else:
        assert result.evidence is None


@pytest.mark.parametrize("text,lang,evidence_text,truth,label,reason,calls",
                         [row for row in GUARD_PROBES if row[5] != "non_assertion"])
def test_guard_off_preserves_legacy_permissive_results(
        languages, text, lang, evidence_text, truth, label, reason, calls):
    judge, fake, source, first, second = guarded_judge(
        languages, text, lang, evidence_text, truth, label, CureConfig(judge_mode="legacy", judge_guard="off"))
    result = judge.verify(Claim(text, lang), [source])
    assert result.verdict is (Verdict.TRUE if label == "SUPPORTED" else Verdict.FALSE)
    assert len(fake.calls) == judge.model_calls == 2
    assert not judge.guard_counts


@pytest.mark.parametrize("text,lang,evidence_text,label,expected", [
    ("뜨거운 것은 불이다", "ko", "불은 뜨겁다", "SUPPORTED", Verdict.TRUE),
    ("Hot is fire", "en", "Fire is hot", "SUPPORTED", Verdict.TRUE),
    ("Whole is smaller than part", "en", "Part is smaller than whole", "REFUTED", Verdict.FALSE),
    ("Whole is larger than part", "en", "Part is smaller than whole", "SUPPORTED", Verdict.UNKNOWN),
])
def test_guard_allows_same_terms_reordering_but_not_antonym_inference(
        languages, text, lang, evidence_text, label, expected):
    judge, fake, source, _, _ = guarded_judge(languages, text, lang, evidence_text, True, label)
    cure = Cure([source], verifiers=[StructuralVerifier(languages), judge], languages=languages)
    result = cure.check(text, lang=lang).claims[0]
    assert result.verdict is expected and len(fake.calls) == 2
    if expected is Verdict.UNKNOWN:
        assert result.reasons[-1] == "term_mismatch"
    else:
        assert not judge.guard_counts


@pytest.mark.parametrize("label", ["SUPPORTED", "REFUTED"])
@pytest.mark.parametrize("confirm", [True, False])
def test_polarity_conflict_is_independent_of_model_label_and_confirmation(languages, label, confirm):
    config = CureConfig(judge_mode="legacy", judge_confirm=confirm)
    judge, fake, source, _, _ = guarded_judge(
        languages, "Fire is not hot", "en", "Fire is hot", True, label, config)
    result = judge.verify(Claim("Fire is not hot", "en"), [source])
    assert result.is_unknown() and result.reasons[-1] == "polarity_conflict"
    assert len(fake.calls) == judge.model_calls == (2 if confirm else 1)
    assert judge.guard_counts == {"polarity_conflict": 1}
    # The structural verifier still handles this ordinary polarity reversal.
    assert StructuralVerifier(languages).verify(Claim("Fire is not hot", "en"), [source]).is_false()


def test_post_guard_cannot_be_bypassed_by_disabling_confirmation(languages):
    judge, fake, source, _, _ = guarded_judge(languages, "물불은 뜨겁다", "ko", "불은 뜨겁다",
                                            True, "SUPPORTED", CureConfig(judge_mode="legacy", judge_confirm=False))
    result = judge.verify(Claim("물불은 뜨겁다", "ko"), [source])
    assert result.is_unknown() and result.reasons[-1] == "term_mismatch"
    assert len(fake.calls) == judge.model_calls == 1


def test_evidence_only_content_term_also_mismatches(languages):
    judge, fake, source, _, _ = guarded_judge(languages, "불은 뜨겁다", "ko", "불은 얼음보다 뜨겁다",
                                            True, "SUPPORTED")
    result = judge.verify(Claim("불은 뜨겁다", "ko"), [source])
    assert result.is_unknown() and result.reasons[-1] == "term_mismatch"
    assert len(fake.calls) == 2
