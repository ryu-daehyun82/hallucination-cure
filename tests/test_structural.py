import json
from pathlib import Path

import pytest

from hallucination_cure import Claim, Cure, Evidence, IndexedSource, StructuralVerifier, Verdict, VerifierChain

DATASET = [json.loads(line) for line in (Path(__file__).resolve().parents[1] / "eval/datasets/probe_v1.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("row", DATASET, ids=lambda row: row["id"] + ":" + row["text"])
def test_probe_structural(row, source, languages):
    verifier = StructuralVerifier(languages)
    result = verifier.verify(Claim(row["text"], row["lang"]), [source])
    expected = Verdict(row["expect"])
    if row["rule_min"] == "exact":
        assert result.verdict is expected
    else:
        assert result.verdict in (expected, Verdict.UNKNOWN)


def test_conflicting_evidence(languages):
    source = IndexedSource()
    source._initialize([Evidence("a", "불은 뜨겁다", "test", True), Evidence("b", "불은 안 뜨겁다", "test", True)], languages)
    result = StructuralVerifier(languages).verify(Claim("불은 뜨겁다", "ko"), [source])
    assert result.is_unknown()
    assert "conflicting_evidence" in result.reasons


@pytest.mark.parametrize("truth,evidence_text,claim_text,expected", [
    (True, "Fire is hot", "Fire is hot", Verdict.TRUE),
    (True, "Fire is hot", "Fire is not hot", Verdict.FALSE),
    (True, "Fire is not hot", "Fire is hot", Verdict.FALSE),
    (True, "Fire is not hot", "Fire is not hot", Verdict.TRUE),
    (False, "Fire is hot", "Fire is hot", Verdict.FALSE),
    (False, "Fire is hot", "Fire is not hot", Verdict.TRUE),
    (False, "Fire is not hot", "Fire is hot", Verdict.TRUE),
    (False, "Fire is not hot", "Fire is not hot", Verdict.FALSE)])
def test_polarity_truth_table(languages, truth, evidence_text, claim_text, expected):
    source = IndexedSource()
    source._initialize([Evidence("id", evidence_text, "test", truth, meta={"lang": "en"})], languages)
    assert StructuralVerifier(languages).verify(Claim(claim_text, "en"), [source]).verdict is expected


@pytest.mark.parametrize("text,correction", [("불은 차갑다", "불은 뜨겁다"),
    ("불은 안 뜨겁다", "불은 뜨겁다"), ("Fire is cold", "Fire is hot")])
def test_correction_is_direct_id(cure, text, correction):
    assert cure.check(text).claims[0].correction == correction


def test_build_once_no_search_per_judgment(languages):
    class CountingSource:
        name = "counting"
        calls = 0
        def entries(self):
            self.calls += 1
            return iter([Evidence("id", "불은 뜨겁다", self.name, meta={"lang": "ko"})])
        def search(self, *args, **kwargs):
            pytest.fail("Structural verdict must not use approximate search")
    source = CountingSource()
    verifier = StructuralVerifier(languages)
    for text in ["불은 뜨겁다", "물은 뜨겁다", "불은 차갑다"] * 10:
        verifier.verify(Claim(text, "ko"), [source])
    assert source.calls == 1
    verifier.rebuild([source])
    assert source.calls == 2


def test_duplicate_evidence_is_aggregated_before_queries(languages):
    source = IndexedSource()
    source._initialize([Evidence(str(i), "Fire is hot", "duplicate") for i in range(1000)], languages)
    verifier = StructuralVerifier(languages)
    assert verifier.verify(Claim("Fire is hot", "en"), [source]).is_true()
    assert len(next(iter(verifier._index.values()))) == 1


def test_source_change_rebuilds(languages):
    verifier = StructuralVerifier(languages)
    source = IndexedSource()
    source._initialize([Evidence("id", "Fire is hot", "new")], languages)
    claim = Claim("Fire is hot", "en")
    assert verifier.verify(claim, []).is_unknown()
    assert verifier.verify(claim, [source]).is_true()


def test_chain_stops_on_decision_and_falls_through(cure):
    class Stub:
        name = "stub"
        def __init__(self, result):
            self.result, self.calls = result, 0
        def verify(self, claim, sources):
            self.calls += 1
            return self.result
    unknown = Stub(cure.check("새로운 주장").claims[0])
    known = Stub(cure.check("불은 뜨겁다").claims[0])
    unused = Stub(known.result)
    assert VerifierChain([unknown, known, unused]).verify(known.result.claim, []).is_true()
    assert (unknown.calls, known.calls, unused.calls) == (1, 1, 0)


def test_non_asserting_evidence_not_indexed(languages):
    source = IndexedSource()
    source._initialize([Evidence("q", "Fire is hot?", "test")], languages)
    assert StructuralVerifier(languages).verify(Claim("Fire is hot", "en"), [source]).is_unknown()


def test_unsupported_language_is_unknown(cure):
    report = cure.check("Le feu est chaud.", lang="fr")
    assert report.claims[0].is_unknown()
    assert "unsupported_language:fr" in report.claims[0].reasons
    assert isinstance(report.render("strict"), str)


@pytest.mark.parametrize("claim_text,evidence_text", [
    ("불만 뜨겁다", "불 뜨겁다"), ("불 뜨겁다", "불만 뜨겁다"),
    ("불도 뜨겁다", "불 뜨겁다"), ("불 뜨겁다", "불도 뜨겁다"),
])
def test_scope_is_part_of_structure_key(languages, claim_text, evidence_text):
    pack = languages.get("ko")
    assert pack.analyze(claim_text).terms == pack.analyze(evidence_text).terms
    assert pack.analyze(claim_text).scope != pack.analyze(evidence_text).scope
    source = IndexedSource()
    source._initialize([Evidence("scoped", evidence_text, "fake", meta={"lang": "ko"})], languages)
    assert StructuralVerifier(languages).verify(Claim(claim_text, "ko"), [source]).is_unknown()
