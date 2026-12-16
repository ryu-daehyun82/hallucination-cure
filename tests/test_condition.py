"""Question condition checks with fake completions; no model runtime."""
import itertools
import json

import pytest

from hallucination_cure import CureConfig, Evidence, QuestionConditionJudge, Verdict
from hallucination_cure.config import data_resource
from hallucination_cure.verifiers import QuestionConditionJudge as ExportedJudge

QUESTION = "Which object in the passage is cold?"
ANSWER = "ice"
EVIDENCE = [Evidence("private-id", "Ice is cold.", "private-source",
                     meta={"private": "metadata"})]


class Client:
    def __init__(self, response):
        self.response, self.calls = response, []

    def complete(self, messages, **options):
        self.calls.append((messages, options))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def response(supported):
    return json.dumps({"conditions": [{"text": f"private condition {i}", "supported": value}
                                       for i, value in enumerate(supported)],
                       "all_supported": all(supported)})


@pytest.mark.parametrize("supported", [values for n in (1, 2, 3)
                                      for values in itertools.product((False, True), repeat=n)])
def test_condition_verdict_counts_and_never_false(supported):
    raw = response(supported)
    client = Client(raw)
    judge = QuestionConditionJudge(client)
    verdict, meta = judge.judge_answer(QUESTION, ANSWER, EVIDENCE)
    assert verdict is (Verdict.TRUE if all(supported) else Verdict.UNKNOWN)
    assert verdict is not Verdict.FALSE
    assert meta == {"reason_codes": ["conditions_supported" if all(supported) else "condition_unsupported"],
                    "model_calls": 1, "condition_count": len(supported),
                    "unsupported_count": supported.count(False)}
    assert judge.name == "condition" and judge.model_calls == 1
    assert len(client.calls) == 1 and raw not in json.dumps(meta)
    assert "private condition" not in json.dumps(meta)
    judge.judge_answer(QUESTION, ANSWER, EVIDENCE)
    assert judge.model_calls == len(client.calls) == 2


def test_question_answer_numbered_passages_and_config_options():
    client = Client(response([True]))
    config = CureConfig(judge={"completion_options": {"temperature": .8, "max_tokens": 123}})
    judge = QuestionConditionJudge(client, config)
    evidences = [*EVIDENCE, Evidence("other", "Snow is cold.", "private-source")]
    judge.judge_answer(QUESTION, ANSWER, evidences)
    messages, options = client.calls[0]
    assert messages[0] == {"role": "system", "content": data_resource(
        "prompts/condition_check.txt").read_text(encoding="utf-8")}
    assert len(messages) == 2 and messages[1]["role"] == "user"
    assert json.loads(messages[1]["content"]) == {
        "question": QUESTION, "proposed_answer": ANSWER,
        "passages": [{"number": 1, "text": "Ice is cold."}, {"number": 2, "text": "Snow is cold."}]}
    assert options == {"temperature": 0, "max_tokens": 123}
    assert config.judge["completion_options"]["temperature"] == .8
    assert ExportedJudge is QuestionConditionJudge
    assert not hasattr(judge, "verify")


@pytest.mark.parametrize("raw", [
    '```json\n' + response([True]) + '\n```',
    'Result: ' + response([True]) + ' Done.',
])
def test_condition_allows_code_fences_and_prose(raw):
    assert QuestionConditionJudge(Client(raw)).judge_answer(QUESTION, ANSWER, EVIDENCE)[0] is Verdict.TRUE


@pytest.mark.parametrize("raw", [
    '{"conditions":[{"text":"x","supported":true}],"all_supported":false}',
    '{"conditions":[{"text":"x","supported":false}],"all_supported":true}',
    '{"conditions":[],"all_supported":true}',
    '{"conditions":{},"all_supported":true}',
    '{"conditions":null,"all_supported":true}',
    '{"conditions":[{"text":"x","supported":true}],"all_supported":true,"extra":1}',
    '{"conditions":[{"text":"x","supported":true,"extra":1}],"all_supported":true}',
    '{"conditions":[{"text":"x","supported":true}],"all_supported":true,"all_supported":true}',
    '{"conditions":[{"text":"x","text":"x","supported":true}],"all_supported":true}',
    '{"conditions":[{"text":"x","supported":true,"supported":true}],"all_supported":true}',
    '{"conditions":[{"text":"x","supported":1}],"all_supported":true}',
    '{"conditions":[{"text":"x","supported":0}],"all_supported":false}',
    '{"conditions":[{"text":"x","supported":"true"}],"all_supported":true}',
    '{"conditions":[{"text":"x","supported":null}],"all_supported":false}',
    '{"conditions":[{"text":"x","supported":true}],"all_supported":1}',
    '{"conditions":[{"text":"x","supported":true}],"all_supported":"true"}',
    '{"conditions":[{"text":"","supported":true}],"all_supported":true}',
    '{"conditions":[{"text":"  ","supported":true}],"all_supported":true}',
    '{"conditions":[{"text":1,"supported":true}],"all_supported":true}',
    '{"conditions":[{"supported":true}],"all_supported":true}',
    '{"conditions":[{"text":"x"}],"all_supported":true}',
    '{"conditions":[true],"all_supported":true}',
    '{"conditions":[{"text":"x","supported":true}]}',
    '[]', '{}', 'private malformed response', None,
    response([True]) + ' ' + response([True]),
    '[' + response([True]) + ']',
])
def test_condition_strict_schema_abstains_without_raw_metadata(raw):
    judge = QuestionConditionJudge(Client(raw))
    verdict, meta = judge.judge_answer(QUESTION, ANSWER, EVIDENCE)
    assert verdict is Verdict.UNKNOWN and judge.model_calls == 1
    assert meta == {"reason_codes": ["judge_format_error"], "model_calls": 1,
                    "condition_count": 0, "unsupported_count": 0}


@pytest.mark.parametrize("error", [TimeoutError("private error"), RuntimeError("private error"),
                                  TypeError("private error")])
def test_condition_request_error_abstains_without_error_text(error):
    client = Client(error)
    judge = QuestionConditionJudge(client)
    verdict, meta = judge.judge_answer(QUESTION, ANSWER, EVIDENCE)
    assert verdict is Verdict.UNKNOWN and judge.model_calls == len(client.calls) == 1
    assert meta == {"reason_codes": ["judge_request_error"], "model_calls": 1,
                    "condition_count": 0, "unsupported_count": 0}


@pytest.mark.parametrize("question,answer,evidences,reason", [
    (QUESTION, ANSWER, [], "no_evidence"), ("", ANSWER, EVIDENCE, "not_a_claim"),
    (" \n", ANSWER, EVIDENCE, "not_a_claim"), (QUESTION, "", EVIDENCE, "not_a_claim"),
    (QUESTION, " \t", EVIDENCE, "not_a_claim"), ("", "", [], "no_evidence"),
])
def test_condition_empty_input_never_calls_model(question, answer, evidences, reason):
    client = Client(RuntimeError("must not be called"))
    judge = QuestionConditionJudge(client)
    verdict, meta = judge.judge_answer(question, answer, evidences)
    assert verdict is Verdict.UNKNOWN and not client.calls and judge.model_calls == 0
    assert meta == {"reason_codes": [reason], "model_calls": 0,
                    "condition_count": 0, "unsupported_count": 0}
