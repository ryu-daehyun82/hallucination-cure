# Hallucination Cure

[![CI](https://github.com/ryu-daehyun82/hallucination-cure/actions/workflows/ci.yml/badge.svg)](https://github.com/ryu-daehyun82/hallucination-cure/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**한국어** | [English](README.en.md)

> **사람이 규칙을 세우고, AI는 말을 돕는다.**  
> **사람과 AI는 함께하는 거야.**  
> **이건 하스토리다.**

LLM 응답의 주장을 등록된 근거에 비춰 **TRUE / FALSE / UNKNOWN**으로 판정하는 범용 플러그인입니다. UNKNOWN은 strict 출력에서 불확실한 주장으로 표시합니다. 판정은 실제 세계 전체가 아니라 사용자가 연결한 지식 출처를 기준으로 합니다. 작성자: **dany**.

## 설치

Python 3.10 이상, 핵심 실행 의존성은 표준 라이브러리뿐입니다.

```sh
python -m pip install .
hallucination-cure check --kb knowledge/base "불은 차갑다"
```

설치 없이 저장소 루트에서 실행할 수도 있습니다.

```sh
PYTHONPATH=src .venv/bin/python examples/basic_usage.py
PYTHONPATH=src .venv/bin/python -m hallucination_cure check --kb knowledge/base --mode strict "불은 차갑다"
```

## 빠른 시작

```python
from hallucination_cure import Cure, JsonFactSource, Verdict, TruthGate

cure = Cure(sources=[JsonFactSource("knowledge/base")])
report = cure.check("불은 차갑다. 오늘 날씨가 좋다.")
assert report.claims[0].verdict is Verdict.FALSE
assert report.claims[0].correction == "불은 뜨겁다"
print(report.render(mode="strict"))
# 사실이 아닙니다. 불은 뜨겁다. 확인되지 않은 주장: 오늘 날씨가 좋다.

annotated = report.render(mode="annotate")
assert annotated["text"] == report.text  # 공백·구두점까지 원문 보존
print(annotated["annotated"])            # 표시 기호를 붙인 별도 사본
print(report.counts)
print(report.to_dict())

safe_llm = cure.wrap(lambda prompt: "불은 차갑다. 오늘 날씨가 좋다.")
assert safe_llm("응답해 줘").claims[0].verdict is Verdict.FALSE
gate = TruthGate(kb_path="knowledge/base")
assert gate.judge("불은 뜨겁다").judgment is Verdict.TRUE
```

`Cure.wrap()`은 callable의 문자열 응답을 검사해 `Report`를 반환합니다. 호출 인수는 그대로 전달합니다. `TruthGate`는 `judge`, `batch_judge`, `load_kb`, `get_stats`를 제공하는 호환용 어댑터입니다. 과거의 근사 임계값 인수는 제거됐습니다. 모델 연결용 `CallableLLM`은 messages 목록을 받는 callable을 감쌉니다.

## 구조와 판정

```text
입력 → LanguagePack(문장·역할·극성·양상)
     → VerifierChain → StructuralVerifier → [선택: LLMJudgeVerifier (기본 consensus: LLM + NLI)]
                           ↑                        ↑
                    구조 키 색인              어휘 역색인 → [임베딩 재정렬]
                           └──── KnowledgeSource ───┘
     → Report → annotate(원문 + 판정 + 표시 사본) / strict(정정·보류)
말투 신호 → 별도 메타데이터 (기본 꺼짐)
```

```text
src/hallucination_cure/
  types.py, config.py, registry.py, cure.py, gate.py, cli.py
  language/  sources/  verifiers/  retrieval/  llm/  output/  style/
  data/lang/  data/style/  data/prompts/  data/defaults.json
knowledge/base/       기존 JSON KB
eval/                 v1 36문항·v2 31문항 평가·속도 측정·측정 결과
tests/                네트워크 없는 자동 시험
examples/             기본 사용·가짜 callable·사용자 지식 출처
```

모델 없는 판정기는 한 글자도 버리지 않고 한국어 조사 역할과 서술어, 영어 낱말 순서를 보존합니다. 규칙 데이터에 있는 강조어·불용어를 제외하고 부정 표지 개수의 홀짝을 비교합니다. **구조 키가 완전히 같을 때만** 근거의 참·거짓 등록값과 극성으로 결론을 냅니다. 일치 없음, 비단정문, 충돌하는 근거, 없는 언어 팩은 UNKNOWN입니다. 확신 값은 구조 일치 표시이며 보정된 확률이 아닙니다. 어휘 검색 점수는 근거 후보 선택에만 쓰입니다.

첫 조회에서 근거 구조를 색인하며 이후 구조 키를 사전 조회합니다. 지식 출처는 생성 시점의 스냅샷입니다. 데이터나 언어 규칙을 바꾸면 출처와 판정기를 새로 만들거나 `StructuralVerifier.rebuild(sources)`를 호출하세요. 새 언어 규칙은 새 `LanguageManager`로 읽어야 합니다.

## 네 가지 교체 지점과 플러그인

각 인터페이스는 Protocol입니다. 상속 없이 메서드 계약을 구현해도 됩니다.

| 지점 | 계약 | 등록 / 조회 |
|---|---|---|
| 지식 출처 | `name`, `entries()`, `search(claim, k=5)` | `register_source` / `get_source` |
| 판정기 | `name`, `verify(claim, sources) -> ClaimResult` | `register_verifier` / `get_verifier` |
| 언어 | `code`, `split_claims(text)`, `analyze(text) -> Proposition`, `template(key)` | `register_language` / `get_language` |
| 모델 연결 | `complete(messages, **opts) -> str` | `register_llm` / `get_llm` |

```python
from hallucination_cure import Cure, Evidence, IndexedSource, register_source, get_source

@register_source("notes")
class Notes(IndexedSource):
    name = "notes"
    def __init__(self):
        self._initialize([
            Evidence("n1", "Fire is hot", self.name, meta={"lang": "en"})
        ])

report = Cure([get_source("notes")()]).check("Fire is hot")
assert report.claims[0].is_true()
```

`IndexedSource`는 기본 어휘 역색인을 제공합니다. 근거 ID는 출처·언어 안에서 유일해야 합니다. 사용자 판정기는 `Cure(..., verifiers=[...])`로 주입합니다. `VerifierChain`은 UNKNOWN에서 다음 판정기로 진행하고 TRUE/FALSE에서 멈춥니다. 언어 팩은 등록 factory 또는 `LanguageManager(packs=[pack])`로 연결합니다. 언어가 없는 입력은 이유를 남기며 보류합니다. `detect_language`는 팩의 문자 범위 패턴을 사용하며 모르면 기본 언어를 선택합니다.

외부 패키지의 `pyproject.toml`:

```toml
[project.entry-points."hallucination_cure.plugins"]
my_plugin = "my_package:register"
```

`my_package.register()`는 인수 없이 네 등록 함수 중 필요한 것을 호출합니다. 앱에서 `from hallucination_cure import load_plugins; load_plugins()`를 명시적으로 실행하세요. 외부 코드는 import 시 자동으로 실행하지 않습니다. entry point 조회는 Python 3.10 이상의 API를 지원합니다.

`language/kiwi.py`의 `KiwiAnalyzer`는 선택형 형태소 분석 지점입니다. `kiwipiepy`가 설치되면 토큰 분석을 사용하며 미설치면 데이터 기반 분석으로 동작합니다. `pack.analyzer = KiwiAnalyzer(pack)`으로 연결한 뒤 그 팩을 `LanguageManager(packs=[pack])`에 전달하세요. 모델 없는 기본 경로에서는 추가 패키지를 불러오지 않습니다.

## KB 형식

`JsonFactSource(path)`는 폴더 안 JSON 또는 단일 파일을 읽으며 존재하는 모든 언어 키를 가져옵니다. `data`는 사실로, `negatives`는 거짓으로 등록합니다. 기존 수치형 `truth` 필드는 형식 호환을 위해 남길 수 있고 등록 구분은 두 배열을 따릅니다.

```json
{
  "data": [
    {"id":"fact_1", "statement":{"ko":"불은 뜨겁다", "en":"Fire is hot"}, "truth":1.0}
  ],
  "negatives": [
    {"id":"neg_1", "statement":{"ko":"불은 차갑다", "en":"Fire is cold"},
     "truth":0.0, "contradicts":"fact_1"}
  ]
}
```

`contradicts`는 같은 출처의 사실 ID입니다. 정정문은 ID로 직접 조회하며 같은 언어의 사실 문장이 없으면 비워 둡니다. 사실 문장을 부정한 주장에는 그 사실 문장을 정정문으로 씁니다.

`TextFolderSource(path, glob="**/*.md|**/*.txt")`는 문서의 각 문장을 `truth=True` 근거로 등록합니다. 이는 문서의 진위를 보증하지 않습니다. 어휘 검색은 토큰·글자 2-gram의 posting list를 사용합니다.

## 설정과 언어 데이터

`CureConfig.from_file("settings.json")` 또는 `CureConfig.from_env()`를 사용합니다. 파일 설정보다 환경변수가 우선합니다. 파일의 언어·말투 경로는 설정 파일 기준 상대 경로 또는 절대 경로를 받습니다.

```json
{
  "default_language": "ko",
  "output_mode": "annotate",
  "style_enabled": false,
  "judge_mode": "consensus",
  "consensus_min_judges": 2,
  "nli_model_path": "models/local-nli",
  "nli_threshold": 0.5,
  "judge_confirm": true,
  "judge_guard": "strict",
  "language_paths": {"ko": "custom-ko.json"},
  "style_paths": {},
  "retrieval": {"k": 5, "token_weight": 1.0, "bigram_weight": 0.25},
  "thresholds": {"matched_confidence": 1.0, "judge_confidence": 1.0},
  "llm": {"timeout": 30}
}
```

이 예시의 `custom-ko.json`은 배포된 `data/lang/ko.json` 전체 스키마를 따라 준비해야 합니다. 언어 JSON에는 분리·토큰 규칙, 역할 조사, 어미, 어간, 부정, 강조어·불용어, 양상, 묶임 표지(`compound_markers`), 범위 표지(`scope_markers`), 형식 명사·계사(`function_words`), 템플릿, 종결 부호 규칙, 표시 기호, 감지 패턴이 있습니다. `analyze()`는 묶임 여부 `Proposition.compound`와 범위 표지 튜플 `Proposition.scope`를 반환합니다. 구조 판정 키에는 `scope`도 포함하므로 범위가 다른 문장은 일치하지 않습니다. `no`처럼 부정으로 먼저 소비된 표지는 범위 표지로 중복 계산하지 않습니다. strict 출력은 교체한 문장에도 원래 종결 부호를 적용하며, 부호가 없으면 언어 팩의 기본 부호로 끝냅니다. 주장 사이 원문의 공백·줄바꿈을 보존합니다. `language_paths`에 새 언어 코드를 추가할 수 있습니다. `.py`의 낱말 목록을 고칠 필요가 없습니다. 기본값·검색 가중치·표시 확신 값은 `data/defaults.json`에 있습니다. 구조 판정에는 유사도 임계값을 사용하지 않습니다.

말투 신호는 `style_enabled=true`로 켜며 `data/style/*.json`을 바꿀 수 있습니다. 패턴·가중치·플래그로 신호와 점수만 만듭니다. 완화·강위험·기적·권위 표현은 검토용 단서이며 사실 판정이나 문장 수정으로 이어지지 않습니다. 점수는 진위 확률이 아닙니다.

선택형 LLM 연결 환경변수:

| 변수 | 의미 |
|---|---|
| `HCURE_LLM_BASE_URL` | 사용자가 고른 API 기준 URL (`/v1` 등이 필요한 서버는 포함) |
| `HCURE_LLM_MODEL` | 판정 모델 이름, 기본값 없음 |
| `HCURE_LLM_API_KEY` | 서버가 요구하는 인증키 |
| `HCURE_LLM_TIMEOUT` | 시간 제한(초) |
| `HCURE_EMBED_MODEL` | 선택형 임베딩 모델, 없으면 어휘 검색만 |
| `HCURE_JUDGE_MODE` | `consensus`(기본) / `quote` / `legacy` |
| `HCURE_NLI_MODEL_PATH` | 이미 준비된 로컬 NLI 모델 폴더, 기본값 없음 |
| `HCURE_NLI_THRESHOLD` | NLI 판정 문턱, 기본 0.5 |
| `HCURE_CONSENSUS_MIN_JUDGES` | 필요한 최소 판정 수, 기본 2 |
| `HCURE_QUOTE_MIN_CHARS` | 정규화한 인용의 최소 글자 수, 기본 8 |
| `HCURE_REFUTE_CONFIRM` | 반박만 재확인, `true`/`false` 또는 `on`/`off`, 기본 true |

모델 판정기 연결 예시(환경변수 설정 후 실행하면 네트워크를 사용함):

```python
from hallucination_cure import (Cure, CureConfig, JsonFactSource, LanguageManager,
    StructuralVerifier, LLMJudgeVerifier, OpenAICompatClient)

# HCURE_NLI_MODEL_PATH에 로컬 NLI 폴더도 지정해야 합니다.
config = CureConfig.from_env()
languages = LanguageManager(config)
client = OpenAICompatClient(config=config)
cure = Cure(
    [JsonFactSource("knowledge/base", languages=languages, config=config)],
    verifiers=[StructuralVerifier(languages, config), LLMJudgeVerifier(client, languages, config)],
    languages=languages, config=config,
)
```

클라이언트는 urllib로 `/chat/completions`, `/embeddings`에 요청합니다. 기준 URL과 모델이 없으면 명확한 오류를 냅니다. 후보가 없으면 모델을 호출하지 않습니다. 어휘 검색은 언어 팩의 기본형 내용어도 색인하여 “뜨거운 것은 불이다”에서 “불은 뜨겁다”를 후보로 찾습니다. 검색 점수는 판정 근거가 아닙니다. 임베딩은 어휘 후보만 재정렬하며 실패하면 어휘 순서를 유지합니다.

### LLM 판정기: 독립 판정자 합의가 기본값 (0.3.0)

`LLMJudgeVerifier`의 기본값은 `judge_mode="consensus"`입니다. LLM 관계 판정과 로컬 NLI 판정을 각각 수행하고, **판정을 낸 판정자 모두의 결론이 같으며 `consensus_min_judges`개 이상이 판정한 경우에만** TRUE/FALSE를 냅니다. 기본 구성은 `LLMRelationJudge` + `NLIJudge`, 최소 판정 수는 2입니다. TRUE/FALSE가 섞이면 UNKNOWN(`judges_disagree`), 판정 수가 모자라면 UNKNOWN(`judge_abstained`), 후보 근거가 없으면 UNKNOWN(`no_evidence`)입니다. 비단정문은 모델 호출 없이 `not_a_claim`로 보류합니다. 위 예시처럼 `StructuralVerifier`를 앞에 두면 구조로 판정할 수 있는 주장은 모델 없이 끝납니다.

실제 NLI 실행 환경에는 선택 의존성 `hallucination-cure[nli]`(torch·transformers·sentencepiece·protobuf)가 필요합니다. 실행 전에 로컬에 모델을 준비하고 `CureConfig(nli_model_path="models/local-nli")` 또는 `HCURE_NLI_MODEL_PATH`로 지정하세요. 기본 모델 경로는 없습니다. LLM 판정기를 구성할 때 NLI 경로가 없거나 판정자가 두 개 미만이면 해결 방법을 담은 오류를 냅니다. 모델 없는 기본 `Cure`는 이 설정이 필요 없습니다. NLI 로더는 `local_files_only=True`, `trust_remote_code=False`만 사용하며 모델을 내려받지 않습니다. 이 라이브러리들은 패키지 import만으로 불러오지 않습니다.

- `LLMRelationJudge`는 `judge_relation.txt`로 한 번 호출합니다. 근거·주장을 데이터로 취급하고 외부 지식을 금지하며, JSON의 SUPPORTED/REFUTED/NOT_ENOUGH_INFO 한 관계 라벨을 받습니다. 결정적 라벨에는 근거 번호 `evidence_id`를 요청해 등록 진위와 정정문을 연결합니다. 인용 대조와 재확인은 하지 않습니다. 라벨만 응답한 경우 모든 후보의 등록 진위가 같을 때만 수용하며, 진위가 섞인 후보는 유효한 번호가 필요합니다.
- `NLIJudge`는 `config.id2label`에서 함의·중립·모순 위치를 읽습니다. 참 근거의 entail 최댓값이 S_T이고, 참 근거의 contra 및 거짓 근거의 entail 최댓값이 S_F입니다. 두 점수가 모두 `nli_threshold`(기본 0.5) 미만이면 UNKNOWN, 아니면 큰 쪽이며 동점은 TRUE입니다. 근거 문장별 확률을 쓰므로 여러 문장을 결합해야 하는 추론에는 한계가 있습니다.
- `RelationJudge` Protocol(`name`, `judge(claim, evidences) -> (verdict, evidence, meta)`)을 구현한 판정자들을 `ConsensusVerifier([...])` 또는 `LLMJudgeVerifier(..., judges=[...])`에 주입할 수 있습니다. 서로 다른 이름과 인스턴스가 필요하며, 독립성의 실제 확보는 구성자의 책임입니다. 이 인터페이스의 verdict는 등록 진위 변환이 끝난 값이며, 사용자 판정자는 공통 함수 `registered_relation`으로 같은 계약을 적용할 수 있습니다.

기존 근거 등록 진위 계약을 그대로 따릅니다. 관계 라벨은 근거 텍스트와 주장의 관계입니다.

| 근거 등록값 | 관계 | 결론 |
|---|---|---|
| 사실 (`truth=True`) | SUPPORTED | TRUE |
| 사실 (`truth=True`) | REFUTED | FALSE |
| 거짓 (`truth=False`) | SUPPORTED | FALSE |
| 거짓 (`truth=False`) | REFUTED | UNKNOWN (`refuted_false_evidence_is_not_proof`) |

FALSE의 정정문은 선택한 참 근거 원문 또는 거짓 근거의 `contradicts` ID로 같은 출처·언어에서 찾습니다. UNKNOWN confidence는 0, 결정 confidence는 `thresholds.judge_confidence`이며 확률이 아닙니다. reasons는 사유 코드와 `judge:<name>=<TRUE|FALSE|UNKNOWN>`, 주장별 `model_calls:`를 기록합니다. 합의 경로의 호출 수는 LLM completion 및 NLI forward 배치 시도 수의 합이며 실패도 포함합니다. NLI는 기본 배치 32개라 근거 수가 많으면 문장당 여러 번 호출될 수 있습니다. 합의가 실제 정확도를 보증하지는 않으며 판정자들의 공통 오류가 남을 수 있습니다.

**선택 모드:** `judge_mode="quote"`는 기존 `QuoteCheckJudgeVerifier`의 인용 대조·SUPPORTED 숫자 대조·선택형 REFUTED 재확인(`quote_min_chars=8`, `refute_confirm=True`)을 사용합니다. `judge_mode="legacy"`는 기존 구조 가드(`judge_guard="strict"`)와 양방향 재확인(`judge_confirm=True`)을 사용합니다. 기존 프롬프트와 진위·정정 계약은 유지합니다. quote·legacy 설정은 consensus에 적용하지 않습니다. 모드별 재현·RAG 출력 평가 방법은 [외부 평가 안내](eval/external/README.md)를 참고하세요.

## CLI와 평가

```sh
PYTHONPATH=src .venv/bin/python -m hallucination_cure check --kb knowledge/base --lang ko --mode strict "불은 차갑다"
printf 'Fire is not hot' | PYTHONPATH=src .venv/bin/python -m hallucination_cure check --kb knowledge/base --json
PYTHONPATH=src .venv/bin/python -m hallucination_cure kb-stats --kb knowledge/base
python -m pytest -q
PYTHONPATH=src .venv/bin/python eval/run_eval.py --kb knowledge/base
PYTHONPATH=src .venv/bin/python eval/run_eval.py --kb knowledge/base --dataset eval/datasets/probe_v2.jsonl
PYTHONPATH=src .venv/bin/python eval/bench_speed.py --kb knowledge/base
```

CLI의 `--config settings.json`, `--json`과 stdin 입력을 지원합니다. 평가는 범주별 정답·보류·반대로 틀림, 모델 호출 수(`model_calls`: 1차·2차 호출 시도, 실패 포함), 가드로 보류된 수(`guard_withheld`)와 이유별 수(`guard_reasons`)를 출력·저장하며 기본 데이터셋은 v1입니다. 모델 없는 실행에서는 이 수들이 0입니다. `--dataset`으로 데이터셋을 고르고 결과는 `eval/results/<데이터셋 이름>.json`에 저장합니다. `--output`으로 위치를 바꿉니다. 결과 항목에는 `verifier`, `evidence_id`, `evidence_text`, `reasons`, 문항별 `model_calls`·`guard_reasons`가 포함됩니다. 일치하는 근거가 없는 UNKNOWN은 근거 필드가 null입니다. `accept` 목록이 있으면 그 안의 판정만 통과시키며, UNKNOWN도 목록 밖이면 반대로 틀림입니다. 목록 안의 UNKNOWN이 `expect`와 다르면 보류로 집계합니다. `accept`가 없는 v1의 기존 집계 방식은 유지합니다. `eval/run_eval.py --kb knowledge/base --judge`는 환경변수의 LLM을 사용합니다.

### LLM 판정기 실측 (2026-12-12)

아래 표는 **legacy 모드의 결과**입니다.

Ollama의 OpenAI 호환 주소로 로컬 모델 두 개를 붙여 잰 결과입니다. 가드와 이중 확인은 기본값(켜짐)입니다. [원시 결과](eval/results/judge/)

| 모델 | 데이터셋 | 정답 | 보류 | 반대로 틀림 |
|---|---|---:|---:|---:|
| 모델 없음 | v1 (36문항) | 31 | 5 | 0 |
| gemma3:12b | v1 | 33 | 3 | 0 |
| gemma3:27b | v1 | 32 | 4 | 0 |
| 모델 없음 | v2 (31문항) | 20 | 11 | 0 |
| gemma3:12b | v2 | 21 | 10 | 0 |
| gemma3:27b | v2 | 21 | 10 | 0 |

가드를 넣기 전 같은 모델은 v2에서 반대 결론을 12b 7건, 27b 3건 냈습니다(예: "불만 뜨겁다"를 근거 "불은 뜨겁다"로 TRUE). 모델 응답만으로는 3단 논리 계약을 지킬 수 없어 구조 가드를 기본값으로 두었습니다. 그 결과 LLM 판정기가 추가로 푸는 문항은 어순·역할이 바뀐 문장 1~2개에 그칩니다. 이 표는 저자가 만든 67문항 진단 세트의 결과이며 일반 정확도 추정이 아닙니다. 아래 수치는 해당 진단 세트 범위에 한정됩니다.

2026-12-12 로컬 측정: Python 3.11.17, macOS 27.2.1 arm64. 모델 없는 36문항에서 exact **31/31** 정답, safe **5/5** UNKNOWN 보류, 반대로 틀림 **0건**입니다. 이 고정 진단 문항의 결과이며 일반 정확도 추정이 아닙니다. [원시 결과](eval/results/probe_v1.json)

같은 모델 없는 판정기로 v2 적대 문장 **31/31**이 허용 판정에 들었습니다. 정답 20, 보류 11, 반대로 틀림 **0건**이며 정답으로 지정된 UNKNOWN을 포함한 총 UNKNOWN은 25건입니다. [v2 원시 결과](eval/results/probe_v2.json)

속도는 준비된 메모리 색인에서 20,000회씩 3회 반복한 구조 판정 중앙값입니다. 기본 KB 54개 언어별 근거에서 **187,907판정/초**, 합성 20,000개 영어 근거에서 **231,845판정/초**를 측정했습니다. `Cure.check`의 문장 분리 포함 단일 회차는 각각 **115,828**, **118,707판정/초**입니다. 기본 KB는 참·거짓·미등록·부정문을 순환하고 합성 KB는 서로 다른 주어의 일치·극성 반전·미등록 문장을 섞었습니다. 로드·색인·모델·출력 렌더링 시간은 처리율에서 제외하며 입력 결과 캐시는 없습니다. 합성 자료의 짧은 문장 길이에 한정된 측정입니다. [조건·회차별 원시 결과](eval/results/speed.json)

### 기준 방법 비교 (2026-12-13)

같은 67문항, 같은 KB, 같은 채점 규칙으로 공개 모델 두 개를 돌려 비교했습니다. 각 주장마다 문자 2-gram 겹침이 가장 큰 근거 1개만 모델에 넘겼습니다. 실행 방법과 판정 규칙은 [eval/baselines/README.md](eval/baselines/README.md), 원시 결과는 [eval/results/baselines/](eval/results/baselines/)에 있습니다.

| 방법 | v1 정답 | v1 보류 | v1 반대로 틀림 | v2 정답 | v2 보류 | v2 반대로 틀림 |
|---|---:|---:|---:|---:|---:|---:|
| 큐어 (모델 없음) | 31 | 5 | 0 | 20 | 11 | 0 |
| mDeBERTa-v3 다국어 NLI, 문턱 0.5 | 27 | 8 | 1 | 21 | 4 | 6 |
| mDeBERTa-v3 다국어 NLI, 문턱 0.9 | 27 | 9 | 0 | 24 | 6 | 1 |
| MiniCheck Flan-T5-Large, 문턱 0.5 | 15 | 21 | 0 | 13 | 16 | 2 |

- v1(기본 36문항)에서는 큐어가 정답 수와 반대로 틀림 모두 앞섭니다.
- v2(적대 31문항)에서는 문턱 0.9의 NLI가 정답 수에서 큐어를 앞섭니다(24 대 20). 대신 1건을 반대로 틀렸습니다. 큐어는 더 많이 보류하고 반대로 틀림이 없습니다.
- NLI 결과는 문턱과 근거 선택에 따라 크게 달라집니다. 문턱 0.5에서는 v2에서 6건을 반대로 틀리고, 근거를 상위 3개로 넓히면 문턱 0.5 기준 10건으로 늘어납니다. 근거를 고르지 않고 KB 전체에 대해 최댓값을 쓰면 무관한 근거에 높은 모순 확률을 주어 v1 15건, v2 16건을 반대로 틀립니다(예: 주장 "불은 뜨겁다", 근거 "얼음은 차갑다").
- MiniCheck은 영어 모델이라 한국어 45문항을 대부분 보류했고, 참 근거와의 모순은 검출하지 못합니다. 영어 문항만의 결과는 원시 결과의 `by_lang`에 있습니다.

이 비교의 한계: NLI의 문턱 0.9는 이 문항들의 결과를 본 뒤에 고른 값이라 NLI에 유리합니다. 67문항은 1~4건 차이를 구분하기에 적습니다. 근거 선택 방식은 한 가지만 썼습니다. 아래 수치는 해당 진단 세트 범위에 한정됩니다. 이 표는 "큐어가 기존 방법보다 많이 맞힌다"는 근거가 아니며, 확인된 것은 문턱 조정 없이 반대로 틀림이 0건이라는 점입니다.

측정 환경: Python 3.11, torch 2.15.0, transformers 5.27.1, Apple MPS. 모델은 `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`(MIT), `lytang/MiniCheck-Flan-T5-Large`(MIT)입니다.

### 공개 데이터 3자 대조 실측 (2026-12-14~15)

같은 질문에 대해 모델 단독 답, 근거를 제공한 답, 근거를 제공한 뒤 관문을 통과한 답을 비교했습니다. 생성 모델은 gemma3 12b(로컬 Ollama), 채점은 문자열 일치 뒤 gemma3 27b 동치 재채점입니다. 아래는 검색(BM25 상위 3개 문단)으로 근거를 붙인 조건이며, 칸은 맞는 답 / 틀린 답 수입니다. 괄호는 관문과 같은 수의 답을 무작위로 보류했을 때 남는 틀린 답의 기대값과 95% 구간입니다.

| 데이터 | 문항 | 모델 단독 틀린 답 | 근거 제공 | + 재도출 관문 (12b 판정) | + 재도출 관문 (27b 판정) |
|---|---:|---:|---|---|---|
| HaluEval QA (영어) | 900 (세 표본, 19문항 중복) | 486 | 763 / 70 | 671 / 36 | 재지 않음 |
| SQuAD v2 (영어) | 300 | 163 | 257 / 23 | 238 / 11 (20.5, 17–23) | 241 / 16 (21.1, 18–23) |
| KorQuAD v1 (한국어) | 585 | 263 | 522 / 36 | 434 / 25 (29.6, 25–34) | 446 / 17 (29.8, 25–34) |

- 틀린 답을 가장 크게 줄인 것은 근거 제공입니다.
- 재도출 관문은 남은 틀린 답을 더 줄였지만 맞는 답도 6~17% 보류했습니다. 한국어 데이터에서는 생성과 같은 모델(12b)로 판정했을 때 무작위 보류와 거의 구분되지 않았고, 27b 판정에서 구분됐습니다. SQuAD v2에서는 27b 판정이 12b 판정보다 덜 걸렀습니다.
- 27b 판정 요청에 JSON 스키마를 지정하면(선택 기능, 2026-12-16 측정) 통과한 틀린 답 수는 그대로이고 보류된 맞는 답이 줄었습니다: KorQuAD v1 486 / 17, SQuAD v2 249 / 16.
- 정답 문단이 검색되지 않은 경우에는 관문으로 틀린 답을 막지 못했습니다(관문 뒤에도 남은 답의 절반 이상이 틀린 답).
- 생성 모델 하나, 데이터별 300문항 표본 1~3개의 결과이며 다른 모델·데이터로 일반화할 수 없습니다. 조건별 수치·조건 대조 관문 결과·측정 방법·한계는 [eval/external/README.md](eval/external/README.md)에 있습니다.

### 기존 방법과의 짝 비교 (2026-12-18)

재도출 관문을 자기 점검(생성 모델에게 근거가 답을 지지하는지 묻기), NLI(mDeBERTa-v3), MiniCheck(Flan-T5-Large, 영어만)와 같은 문항·같은 답에서 비교했습니다. 계획·문턱·판정 기준은 측정 전에 [PROTOCOL_compare.md](eval/external/PROTOCOL_compare.md)에 고정했고, 결론은 그 뒤에 처음 만든 표본(시드 16, 데이터별 300문항, 검색 조건)에서만 냈습니다. 칸은 맞는 답 / 틀린 답 수입니다.

| 방법 | KorQuAD v1 · gemma3 12b | SQuAD v2 · gemma3 12b | KorQuAD v1 · qwen2.5 7b | SQuAD v2 · qwen2.5 7b |
|---|---|---|---|---|
| 근거 제공 | 278 / 13 | 247 / 17 | 247 / 19 | 221 / 29 |
| + 재도출 | 265 / 5 | 234 / 11 | 233 / 8 | 213 / 15 |
| + 자기 점검 | 261 / 13 | 246 / 17 | 181 / 13 | 199 / 26 |
| + MiniCheck | 재지 않음 | 239 / 14 | 재지 않음 | 217 / 25 |
| + NLI | 181 / 10 | 182 / 12 | 135 / 13 | 147 / 18 |

**말할 수 있는 것**

- 재도출 관문은 네 경우 모두에서, 같은 수의 답을 무작위로 보류했을 때보다 틀린 답을 적게 남겼습니다. 자기 점검과 NLI는 네 경우 모두 무작위 보류와 구분되지 않았습니다.
- 재도출 관문이 기준 방법보다 못하다고 판정된 경우는 없었습니다.

**말할 수 없는 것**

- **"기존 방법보다 낫다"고는 말할 수 없습니다.** 미리 정한 기준(틀린 답 차이의 95% 구간이 0을 포함하지 않고, 맞는 답을 더 많이 보류하지 않음)을 넘은 것은 자기 점검 대비 네 경우 중 두 경우, NLI 대비 네 경우 중 한 경우뿐입니다.
- **MiniCheck보다 낫다고 판정된 경우는 한 번도 없습니다.** 틀린 답은 더 적게 남겼지만(3개, 10개) 맞는 답을 더 많이 보류했거나 차이의 구간이 0을 포함했습니다.
- NLI 대비 "낫다" 한 건은 채점 모델을 다른 계열로 바꾸자 "구분되지 않는다"로 바뀌었습니다. 틀린 답이 표본당 13~29개뿐이라 몇 문항 차이로 판정이 갈립니다.
- 재도출은 큰 모델을 한 번 더 부릅니다. NLI와 MiniCheck는 훨씬 가볍습니다. 이 비용 차이는 비교에 넣지 않았습니다.
- 단답형 추출 질의응답, 로컬 양자화 모델 두 개의 결과입니다. 다른 모델·과제로 일반화할 수 없습니다.

전체 표·무작위 보류 구간·채점 일치율·한계는 [eval/external/RESULTS_compare.md](eval/external/RESULTS_compare.md)에 있습니다.

## 한계

- 모델 없는 판정기는 규칙으로 정규화한 **동일 구조의 문장만** 판정합니다. 바꿔 말하기·역관계 추론·복잡한 부정 범위·여러 절·문맥은 처리하지 못하거나 UNKNOWN입니다. 데이터 기반 문장 분리에는 약어·소수점·인용 경계 같은 한계가 있습니다.
- 출처에 없는 것은 판정할 수 없습니다. 등록 근거의 오류·상충과 언어 팩의 과도한 정규화는 결과에 영향을 줍니다. 새 규칙을 넣을 때 실제 사용 문항으로 검증해야 합니다.
- LLM consensus는 판정자들의 공통 오류를 거르지 못할 수 있습니다. 선택형 quote 모드의 인용 대조는 인용의 존재와 숫자 토큰을 확인하며 의미 관계는 모델에 의존합니다. 복수 문장을 결합해야 하는 근거를 하나의 인용으로 증명하지 못할 수 있습니다. legacy의 strict 가드는 내용어가 다른 동의어·반의어 추론을 `term_mismatch`로 보류합니다. 두 방식 모두 모델의 의미 이해 정확도를 보장하지 않습니다.
- annotate는 원문을 그대로 보존하므로 원문의 UNKNOWN 단정도 남습니다. 사용자에게 안전하게 노출하려면 판정 목록을 함께 보여주거나 strict 렌더링을 사용하세요. 원문 자체를 수정하지 않습니다.
- 임베딩 재정렬은 실제 서버로 검증하지 않았습니다. 선택형 Kiwi는 미설치로 실행 검증하지 못했습니다.

## 관련 프로젝트

| 저장소 | 설명 |
|---|---|
| [`hallucination-cure-lite`](https://github.com/ryu-daehyun82/hallucination-cure-lite) | 외부 LLM 없이 규칙·KB 정규화 기반으로 작동하는 경량 한/영 단정 억제·완화 엔진 |
| [`llm-safety-guard`](https://github.com/ryu-daehyun82/llm-safety-guard) | 다층 LLM 방어 가드 · 불변 헌법 정책 엔진 · WriteGate · Context Trust Gate |
| [`aica-orchestrator`](https://github.com/ryu-daehyun82/aica-orchestrator) | 서명 허가·예산 예약·멱등 추론 기반 AI 실행 통제 및 하이브리드 라우팅 커널 |
| [`dev-verify-core`](https://github.com/ryu-daehyun82/dev-verify-core) | 스냅샷·오라클·실측 관측을 해시로 묶는 개발 검증 코어 엔진 |

MIT License. Copyright (c) 2025 dany.
