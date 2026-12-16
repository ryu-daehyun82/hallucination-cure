import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from eval.external import compare, run_external, sample
from eval.external.metrics import random_abstention_baseline
from test_quote_judge import FakeLLM, response


def rows():
    return [{"id": str(i), "expect": expect, "actual": actual} for i, (expect, actual) in enumerate([
        ("TRUE", "TRUE"), ("FALSE", "FALSE"), ("TRUE", "FALSE"),
        ("UNKNOWN", "TRUE"), ("TRUE", "UNKNOWN"), ("UNKNOWN", "UNKNOWN")])]


def test_random_abstention_determinism_and_input_preservation():
    original = rows()
    before = copy.deepcopy(original)
    first = random_abstention_baseline(original, 0.5)
    assert first == random_abstention_baseline(original, 0.5)
    assert first["iterations"] == 1000 and first["seed"] == 13
    assert first["decided_after"] == 2 and first["removed"] == 2
    assert first != random_abstention_baseline(original, 0.5, seed=14)
    assert original == before
    assert sum(item["mean"] for item in first["outcomes"].values()) == pytest.approx(6)
    # Analytic expectation: keep half of the two wrong decisions.
    assert first["outcomes"]["opposite"]["mean"] == pytest.approx(1, abs=0.1)
    assert first["outcomes"]["opposite"]["low"] == 0
    assert first["outcomes"]["opposite"]["high"] == 2


@pytest.mark.parametrize("p,counts,decided", [(0, (3, 1, 2), 4), (1, (2, 4, 0), 0)])
def test_random_abstention_boundary_and_unknown_is_correct(p, counts, decided):
    result = random_abstention_baseline(rows(), p)
    assert result["decided_after"] == decided
    for key, count in zip(("correct", "withheld", "opposite"), counts):
        assert result["outcomes"][key] == {"mean": count, "low": count, "high": count}


@pytest.mark.parametrize("source", [[], [{"expect": "UNKNOWN", "actual": "UNKNOWN"}]])
def test_random_abstention_empty_or_no_decisions(source):
    result = random_abstention_baseline(source, 1)
    assert result["decided_before"] == result["decided_after"] == 0
    assert result["outcomes"]["opposite"]["mean"] == 0


@pytest.mark.parametrize("p", [-0.1, 1.1, float("nan"), float("inf"), True, "0.5"])
def test_random_abstention_invalid_probability(p):
    with pytest.raises(ValueError):
        random_abstention_baseline(rows(), p)


@pytest.mark.parametrize("iterations", [0, -1, True, 1.5])
def test_random_abstention_invalid_iterations(iterations):
    with pytest.raises(ValueError):
        random_abstention_baseline(rows(), 0.5, iterations=iterations)


def test_compare_markdown_cli_and_baseline_expectation(tmp_path, capsys):
    base = {"meta": {"dataset": "fever", "split": "valid"}, "rows": rows()}
    target = copy.deepcopy(base)
    for index in (2, 3):
        target["rows"][index]["actual"] = "UNKNOWN"
    baseline = tmp_path / "baseline.json"
    result = tmp_path / "quote.json"
    baseline.write_text(json.dumps(base))
    result.write_text(json.dumps(target))
    assert compare.main([str(result), "--baseline", str(baseline)]) == 0
    output = capsys.readouterr().out
    assert "| baseline | 3 | 1 | 2 | 66.67% | 50.00% | 2.00 (2.00–2.00) |" in output
    assert "| quote | 4 | 2 | 0 | 33.33% | 0.00% |" in output
    expected = random_abstention_baseline(base["rows"], 0.5)["outcomes"]["opposite"]["mean"]
    assert f"{expected:.2f} (0.00–2.00)" in output
    assert "1000회" in output and "5–95%" in output
    # The new CLI also supports direct file invocation, without source/model I/O.
    script = Path(compare.__file__)
    process = subprocess.run([sys.executable, str(script), str(result), "--baseline", str(baseline)],
                             capture_output=True, text=True)
    assert process.returncode == 0 and process.stdout == output


def test_compare_more_decisions_than_baseline_and_zero_coverage():
    base = {"rows": rows()}
    empty = {"rows": [{**row, "actual": "UNKNOWN"} for row in rows()]}
    assert "N/A (기준보다 판정 많음)" in compare.comparison_table([("more", base)], empty)
    table = compare.comparison_table([("empty", empty)], base)
    assert "0.00% | N/A | 0.00 (0.00–0.00)" in table


@pytest.mark.parametrize("change", ["id", "expect", "duplicate", "dataset"])
def test_compare_rejects_incomparable_results(change):
    base = {"rows": rows()}
    target = copy.deepcopy(base)
    if change == "id":
        target["rows"][0]["id"] = "different"
    elif change == "expect":
        target["rows"][0]["expect"] = "FALSE"
    elif change == "duplicate":
        target["rows"][0]["id"] = target["rows"][1]["id"]
    else:
        target["meta"] = {"dataset": "vitaminc"}
    with pytest.raises(ValueError):
        compare.comparison_table([("target", target)], base)


@pytest.mark.parametrize("refconf", [None, "off"])
def test_quote_cli_default_mode_filename_and_refute_option(tmp_path, monkeypatch, refconf):
    root = tmp_path / "datasets"
    source = root / "copenlu__fever_gold_evidence/valid.jsonl"
    source.parent.mkdir(parents=True)
    text = "The tower opened in 2001."
    source.write_text(json.dumps({"id": "one", "claim": "The tower opened in 1999",
        "label": "REFUTES", "evidence": [["title", 0, text]]}) + "\n")
    payload = sample.make_sample(root, "fever", "valid", n=1)
    file = tmp_path / "sample.json"
    file.write_text(json.dumps(payload))
    fake = FakeLLM(response("REFUTED", quote=text), '{"contradicts":true}')
    monkeypatch.setattr(run_external, "create_llm_client", lambda *args: fake)
    monkeypatch.setattr(run_external, "ROOT", tmp_path)
    args = ["--method", "cure-llm", "--dataset", "fever", "--split", "valid", "--data-root", str(root),
            "--sample", str(file), "--llm-base-url", "http://localhost/v1", "--llm-model", "tiny",
            "--judge-mode", "quote"]
    if refconf:
        args += ["--refute-confirm", refconf]
    assert run_external.main(args) == 0
    output = tmp_path / f"eval/results/external/cure-llm_tiny_quote_refconf-{refconf or 'on'}_fever_valid.json"
    result = json.loads(output.read_text())
    assert result["meta"]["judge_mode"] == "quote"
    assert result["meta"]["model_calls"] == (1 if refconf == "off" else 2)
    assert result["meta"]["refute_confirm"] is (refconf != "off")
    assert result["rows"][0]["actual"] == "FALSE"
    assert text not in output.read_text()
