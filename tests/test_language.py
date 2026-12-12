import copy
import json

import pytest

from hallucination_cure import Claim, Cure, CureConfig, DataLanguagePack, LanguageManager, Verdict, detect_language
from hallucination_cure.config import read_data


@pytest.mark.parametrize("text,subject", [("불은 뜨겁다", "불"), ("물은 뜨겁다", "물"),
                                        ("해는 뜨겁다", "해"), ("안은 뜨겁다", "안")])
def test_single_character_subject(languages, text, subject):
    assert languages.get("ko").analyze(text).terms[0] == (subject, "subj")


@pytest.mark.parametrize("text,parity", [("불은 안 뜨겁다", 1), ("불은 못 뜨겁다", 1),
    ("불은 뜨겁지 않다", 1), ("물은 젖지 않는다", 1), ("불은 뜨겁지 못다", 1),
    ("불은 안 안 뜨겁다", 0), ("Fire is not hot", 1), ("Fire isn't hot", 1),
    ("Fire is never hot", 1), ("Fire is no hot", 1), ("Fire is not not hot", 0)])
def test_negation(languages, text, parity):
    proposition = languages.get(detect_language(text)).analyze(text)
    assert proposition.polarity == parity
    if "불" in text:
        assert proposition.terms == languages.get("ko").analyze("불은 뜨겁다").terms


@pytest.mark.parametrize("lang,text,mode", [("ko", "불은 뜨거운가?", "question"),
    ("ko", "불은 뜨겁습니까", "question"), ("ko", "만약 불은 차갑다면", "conditional"),
    ("ko", "불은 차갑다면.", "conditional"), ("ko", "불은 뜨겁다고.", "reported"),
    ("ko", "불은 차갑다는 말", "reported"), ("en", "If fire is hot", "conditional"),
    ("en", 'He said that fire is hot', "reported"), ("en", '"Fire is hot"', "reported")])
def test_modality(languages, lang, text, mode):
    assert languages.get(lang).analyze(text).modality == mode


@pytest.mark.parametrize("lang,a,b", [("ko", "불은 뜨겁다", "불은 매우 아주 정말 뜨겁다"),
    ("ko", "부분은 전체보다 크다", "부분이 전체보다 더 크다"),
    ("en", "Fire is hot", "The fire is very really hot")])
def test_ignored_emphasis(languages, lang, a, b):
    assert languages.get(lang).analyze(a).terms == languages.get(lang).analyze(b).terms


def test_roles_and_order(languages):
    ko = languages.get("ko")
    assert ko.analyze("고양이가 개를 본다").terms != ko.analyze("개가 고양이를 본다").terms
    assert ko.analyze("부분은 전체보다 크다").terms != ko.analyze("전체는 부분보다 크다").terms
    assert ("전체", "compare") in ko.analyze("부분은 전체보다 크다").terms
    en = languages.get("en")
    assert en.analyze("Dog bites cat").terms != en.analyze("Cat bites dog").terms


def test_negative_substring_in_name_is_preserved(languages):
    proposition = languages.get("ko").analyze("아니카는 뜨겁다")
    assert proposition.polarity == 0
    assert proposition.terms[0] == ("아니카", "subj")


def test_spans(languages):
    text = "  불은 뜨겁다.\n\t물은 뜨겁다?  "
    claims = languages.split_claims(text)
    assert len(claims) == 2
    for claim in claims:
        assert text[slice(*claim.span)] == claim.text
    assert claims[1].modality == "question"


@pytest.mark.parametrize("text,expect", [("불 is hot", "ko"), ("Fire is hot", "en"), ("123", "ko")])
def test_detection(text, expect):
    assert detect_language(text) == expect


def test_language_data_override_changes_behavior(tmp_path, source):
    data = copy.deepcopy(read_data("lang/ko.json"))
    data["ignored_words"].append("빙글")
    path = tmp_path / "ko.json"
    path.write_text(json.dumps(data, ensure_ascii=False))
    text = "불은 빙글 뜨겁다"
    assert Cure([source]).check(text).claims[0].verdict is Verdict.UNKNOWN
    config = CureConfig(language_paths={"ko": str(path)})
    assert Cure([source], config=config).check(text).claims[0].verdict is Verdict.TRUE
    assert LanguageManager(config).detect("불 A") == "ko"
    data["templates"]["uncertain"] = "CUSTOM {text}"
    path.write_text(json.dumps(data))
    assert Cure([source], config=config).check("새로운 주장").render("strict").startswith("CUSTOM")


def test_new_language_pack(tmp_path):
    from hallucination_cure import Evidence, IndexedSource
    data = copy.deepcopy(read_data("lang/en.json"))
    data.update(code="zz", detection_pattern="[Жж]")
    data["stopwords"] = []
    pack = DataLanguagePack(data)
    manager = LanguageManager(packs=[pack])
    assert manager.detect("Ж bright") == "zz"
    source = IndexedSource()
    source._initialize([Evidence("z", "Ж bright", "custom", meta={"lang": "zz"})], manager)
    assert Cure([source], languages=manager).check("Ж bright", lang="zz").claims[0].is_true()


def test_kiwi_adapter_fallback(monkeypatch, languages):
    import sys
    from hallucination_cure.language.kiwi import KiwiAnalyzer
    monkeypatch.setitem(sys.modules, "kiwipiepy", None)
    pack = DataLanguagePack(read_data("lang/ko.json"))
    pack.analyzer = KiwiAnalyzer(pack)
    assert pack.analyze("불이 뜨거워").terms == languages.get("ko").analyze("불은 뜨겁다").terms


def test_kiwi_installed():
    pytest.importorskip("kiwipiepy")
    from hallucination_cure.language.kiwi import KiwiAnalyzer
    pack = DataLanguagePack(read_data("lang/ko.json"))
    adapter = KiwiAnalyzer(pack)
    pack.analyzer = adapter
    assert adapter.kiwi is not None
    assert pack.analyze("얼음이 차가워요").terms == (("얼음", "subj"), ("차갑", "pred"))


@pytest.mark.parametrize("lang,text", [
    ("ko", "불은 뜨겁고 얼음은 차갑다"), ("ko", "불은 뜨겁지만 차갑다"),
    ("ko", "불은 뜨거우며 얼음은 차갑다"), ("ko", "불은 뜨겁다 그리고 물은 젖다"),
    ("en", "Fire is hot and ice is hot"), ("en", "Fire is hot but ice is cold"),
    ("en", "Fire is hot or ice is cold"),
])
def test_compound_markers(languages, lang, text):
    assert languages.get(lang).analyze(text).compound is True


@pytest.mark.parametrize("lang,text,marker", [
    ("ko", "불만 뜨겁다", "만"), ("ko", "불도 뜨겁다", "도"),
    ("ko", "불조차 뜨겁다", "조차"), ("ko", "불마저 뜨겁다", "마저"),
    ("ko", "불뿐 뜨겁다", "뿐"), ("en", "Only fire is hot", "only"),
    ("en", "Even fire is hot", "even"), ("en", "Fire is also hot", "also"),
    ("en", "All fire is hot", "all"), ("en", "Every fire is hot", "every"),
    ("en", "Some fire is hot", "some"),
])
def test_scope_markers(languages, lang, text, marker):
    assert languages.get(lang).analyze(text).scope == (marker,)


def test_negative_determiner_is_not_counted_twice(languages, cure):
    proposition = languages.get("en").analyze("No fire is hot")
    assert proposition.polarity == 1 and proposition.scope == ()
    assert cure.check("No fire is hot", lang="en").claims[0].is_false()


def test_attributive_lemma_and_function_words(languages):
    inverted = languages.get("ko").analyze("뜨거운 것은 불이다")
    original = languages.get("ko").analyze("불은 뜨겁다")
    assert {word for word, _ in inverted.terms} == {word for word, _ in original.terms} == {"뜨겁", "불"}
    assert inverted.terms != original.terms
    assert not inverted.compound and not inverted.scope


def test_compound_scope_and_lemmas_are_language_data():
    data = copy.deepcopy(read_data("lang/en.json"))
    data["compound_markers"] = [r"\bplus\b"]
    data["scope_markers"] = {"solely": r"\bsolely\b"}
    data["stems"] = {"flames": "flame"}
    pack = DataLanguagePack(data)
    result = pack.analyze("Solely flames plus ice")
    assert result.compound and result.scope == ("solely",)
    assert ("flame", "1") in result.terms
    assert not pack.analyze("Fire and ice").compound
    assert not pack.analyze("Only fire is hot").scope


def test_kiwi_adapter_preserves_guard_metadata():
    from hallucination_cure.language.kiwi import KiwiAnalyzer
    class FakeKiwi:
        def tokenize(self, text): return []
    pack = DataLanguagePack(read_data("lang/ko.json"))
    text = "불만 뜨겁고 얼음은 차갑다"
    expected = pack.analyze(text)
    pack.analyzer = KiwiAnalyzer(pack, kiwi=FakeKiwi())
    assert pack.analyze(text) == expected
    assert expected.compound and expected.scope == ("만",)
