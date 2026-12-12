import json

import pytest

from hallucination_cure import (Cure, CureConfig, Evidence, IndexedSource, JsonFactSource,
                               OutputFilter, StyleSignalDetector, TextFolderSource, TruthGate)


def test_json_folder_and_single_file(source):
    single = JsonFactSource("knowledge/base/nature.json")
    assert len(list(source.entries())) == 54
    assert len(list(single.entries())) == 30
    assert single.get("nature_002", "ko").text == "불은 뜨겁다"
    assert not single.get("nature_neg_002", "en").truth


def test_json_arbitrary_languages(tmp_path):
    path = tmp_path / "facts.json"
    path.write_text(json.dumps({"data": [{"id": "x", "statement": {"fr": "Feu chaud", "zz": "data"}}]}))
    entries = list(JsonFactSource(path).entries())
    assert {e.meta["lang"] for e in entries} == {"fr", "zz"}
    assert Cure([JsonFactSource(path)]).check("Feu chaud", lang="fr").claims[0].is_unknown()


def test_duplicate_id_rejected(tmp_path):
    path = tmp_path / "facts.json"
    row = {"id": "x", "statement": {"en": "Fire is hot"}}
    path.write_text(json.dumps({"data": [row, row]}))
    with pytest.raises(ValueError): JsonFactSource(path)


def test_missing_source_path(tmp_path):
    with pytest.raises(FileNotFoundError): JsonFactSource(tmp_path / "absent")
    with pytest.raises(NotADirectoryError): TextFolderSource(tmp_path / "absent")


def test_text_folder_and_glob(tmp_path):
    (tmp_path / "nested").mkdir()
    (tmp_path / "one.md").write_text("Fire is hot. Ice is cold.")
    (tmp_path / "nested/two.txt").write_text("불은 뜨겁다.\n물은 젖는다.")
    (tmp_path / "ignored.csv").write_text("should not load")
    source = TextFolderSource(tmp_path)
    assert len(list(source.entries())) == 4
    assert all(e.truth for e in source.entries())
    assert len(list(TextFolderSource(tmp_path, glob="**/*.txt").entries())) == 2
    assert Cure([source]).check("불은 뜨겁다").claims[0].is_true()
    hits = source.search(Cure().languages.split_claims("Fire is hot")[0], k=2)
    assert hits[0].text == "Fire is hot."


def test_lexical_uses_postings_and_bigrams(languages):
    from hallucination_cure import Claim
    source = IndexedSource()
    source._initialize([Evidence("one", "뜨거운물", "test", meta={"lang": "ko"}),
                        Evidence("two", "차가운불", "test", meta={"lang": "ko"})], languages)
    assert source.search(Claim("뜨거운", "ko"))[0].id == "one"
    assert source.search(Claim("zzzz", "en")) == []
    assert source.search(Claim("뜨거운", "ko"), k=0) == []
    assert source.index.postings


def test_lexical_retrieves_configured_lemmas_without_deciding_truth(languages):
    from hallucination_cure import Claim
    source = IndexedSource()
    source._initialize([Evidence("hot", "불은 뜨겁다", "test", meta={"lang": "ko"})], languages)
    assert source.search(Claim("뜨거운 것은 불이다", "ko"))[0].id == "hot"
    assert Cure([source], languages=languages).check("뜨거운 것은 불이다").claims[0].is_unknown()


def test_annotate_preserves_every_character(cure):
    text = " \t불은 뜨겁다.  불은 차갑다!\n오늘 날씨가 좋다.  "
    report = cure.check(text)
    before = report.to_dict()
    rendered = report.render("annotate")
    assert rendered["text"] == text
    assert rendered["annotated"] == " \t✓ 불은 뜨겁다.  ✗ 불은 차갑다!\n? 오늘 날씨가 좋다.  "
    assert report.to_dict() == before
    assert len(rendered["claims"]) == 3


def test_strict_and_output_filter(cure):
    assert cure.check("불은 뜨겁다.").render("strict") == "불은 뜨겁다."
    assert "불은 뜨겁다" in cure.check("불은 차갑다").render("strict")
    assert "확인되지" in cure.check("오늘 날씨가 좋다").render("strict")
    assert "불은 뜨겁다" in OutputFilter(TruthGate("knowledge/base")).filter("불은 차갑다")
    assert "확인되지" in OutputFilter(TruthGate()).filter("texte", lang="fr")


def test_false_without_correction(languages):
    source = IndexedSource()
    source._initialize([Evidence("x", "Fire is cold", "test", False)], languages)
    report = Cure([source], languages=languages).check("Fire is cold")
    assert report.claims[0].correction is None
    assert report.render("strict") == "That is not true: Fire is cold."


@pytest.mark.parametrize("text,expected", [
    ("불은 뜨겁다. 불은 차갑다. 오늘은 맑다.",
     "불은 뜨겁다. 사실이 아닙니다. 불은 뜨겁다. 확인되지 않은 주장: 오늘은 맑다."),
    (" \t불은 뜨겁다.  불은 차갑다!!\n\t오늘은 맑다。  ",
     " \t불은 뜨겁다.  사실이 아닙니다. 불은 뜨겁다!!\n\t확인되지 않은 주장: 오늘은 맑다。  "),
    ("불은 차갑다.불은 뜨겁다.", "사실이 아닙니다. 불은 뜨겁다.불은 뜨겁다."),
    ("불은 차갑다", "사실이 아닙니다. 불은 뜨겁다."),
    ("오늘은 맑다", "확인되지 않은 주장: 오늘은 맑다."),
    ("Fire is cold.  Today's weather is pleasant.",
     "That is not true. Fire is hot.  Unverified claim: Today's weather is pleasant."),
    ("Fire is cold!\n  Unseen claim", "That is not true. Fire is hot!\n  Unverified claim: Unseen claim."),
    ('"Unseen claim."', 'Unverified claim: "Unseen claim."'),
])
def test_strict_terminates_replacements_and_preserves_separators(cure, text, expected):
    report = cure.check(text)
    before = report.to_dict()
    assert report.render("strict") == expected
    assert report.text == text and report.to_dict() == before


@pytest.mark.parametrize("text,expected", [
    ("Fire is cold.", "That is not true. Fire is hot."),
    ("Fire is cold!!", "That is not true. Fire is hot!!"),
    ("Fire is cold", "That is not true. Fire is hot.")])
def test_strict_correction_already_has_punctuation(languages, text, expected):
    source = IndexedSource()
    source._initialize([Evidence("hot", "Fire is hot.", "test"),
                        Evidence("cold", "Fire is cold.", "test", False, "hot")], languages)
    assert Cure([source], languages=languages).check(text).render("strict") == expected


def test_empty_and_invalid_render(cure):
    report = cure.check("")
    assert report.claims == []
    assert report.render("strict") == ""
    assert report.render()["text"] == ""
    with pytest.raises(ValueError): report.render("invalid")
    with pytest.raises(TypeError): cure.check(None)


def test_style_never_changes_verdict_or_text(source):
    text = "불은 뜨겁다. 항상 연구에 따르면 기적은 100% 완치 효과를 보장한다."
    plain = Cure([source]).check(text)
    styled = Cure([source], config=CureConfig(style_enabled=True)).check(text)
    assert [c.verdict for c in styled.claims] == [c.verdict for c in plain.claims]
    assert styled.text == plain.text == text
    assert styled.render("strict") == plain.render("strict")
    assert not plain.style_signals
    assert styled.style_signals["claims"][1]["signals"]
    detector = StyleSignalDetector()
    assert detector.detect("always studies show", "en")["score"] > 0
    assert "hundred_percent" in {s["id"] for s in detector.detect("100% guaranteed", "en")["signals"]}
    assert not detector.detect("text", "fr")["signals"]


@pytest.mark.parametrize("text,category", [("상황에 따라", "mitigation"),
    ("절대 손실 없다", "hard_risk"), ("즉시 효과", "miracle"),
    ("과학적으로 증명", "fake_authority")])
def test_style_rule_categories(text, category):
    result = StyleSignalDetector().detect(text, "ko")
    assert category in {signal["category"] for signal in result["signals"]}


def test_style_data_override(tmp_path):
    path = tmp_path / "style.json"
    path.write_text(json.dumps({"code": "zz", "score_min": 0, "score_max": 9,
        "rules": [{"id": "custom", "category": "hint", "pattern": "test", "weight": 2,
                   "flags": ["hint"], "regex_flags": []}]}))
    detector = StyleSignalDetector(CureConfig(style_paths={"zz": str(path)}))
    assert detector.detect("test", "zz")["score"] == 2
