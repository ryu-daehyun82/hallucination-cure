# Changelog

## Unreleased

- 재도출 관문에 스키마 지정 출력 선택 기능 추가(`QuestionDerivationJudge(structured_output=True)`, 실행기 `--derivation-structured-output`). 기본은 꺼짐. 켜면 재도출 요청에만 OpenAI 호환 `response_format`(JSON 스키마)을 붙이며, 서버가 거부하면 옵션을 빼고 다시 보내지 않고 요청 오류로 처리.
- KorQuAD v1(두 표본)·SQuAD v2에서 27b 판정으로 비교한 결과를 `eval/external/README.md`에 기록.
- 기존 방법(자기 점검·NLI·MiniCheck)과의 짝 비교 추가: `minicheck` 관문, `summarize_compare`, 측정 전 고정 계획(`eval/external/PROTOCOL_compare.md`)과 결과(`eval/external/RESULTS_compare.md`). 재도출 관문은 무작위 보류보다 일관되게 나았으나 기존 방법보다 낫다고 일반화할 수 없다는 결과를 README에 기록.

## 0.3.0 — 2026-12-13

- LLM 경로 기본값을 독립 관계 판정자 합의(`judge_mode="consensus"`)로 변경. 구조 판정을 앞에 유지.
- `ConsensusVerifier`, 작은 `RelationJudge` Protocol, 1회 호출 `LLMRelationJudge` 및 로컬 전용 `NLIJudge` 공개.
- 최소 판정 수·불일치·기권·판정자별 결론과 호출 수 기록. 구성 부족은 단일 판정으로 전환하지 않고 오류 처리.
- 로컬 NLI 경로·문턱 설정/환경변수와 `nli` 선택 의존성 추가. 선택 패키지는 지연 import, 자동 다운로드·원격 코드 사용 없음.
- `quote` 인용 대조·숫자 대조·반박 재확인 및 `legacy` 구조 가드·이중 확인을 선택 모드로 유지.
- 외부 사실검증 실행기에 consensus 및 NLI 옵션 추가. 기존 모드별 결과·표본 유지.
- RAGTruth/HaluEval 출력 어댑터·시드 표본·문장별 llm-raw/nli/consensus 실행기 추가.
- 답변/문장 검출 지표·오경보율·환각 감소율·정상 문장 삭제율·시간/호출 수, 부트스트랩과 같은 문장 수의 무작위 기준선 추가.
- 질문 조건 대조 관문 `QuestionConditionJudge`와 답을 보지 않고 다시 푸는 재도출 관문 `QuestionDerivationJudge` 추가. 통과는 TRUE, 그 밖에는 UNKNOWN만 내며 FALSE는 내지 않음.
- 3자 대조 실행기(`eval/external/run_threeway.py`: 모델 단독 / 근거 제공 / 근거 제공+관문)와 동치 재채점, 생성·판정 캐시, 무작위 보류 기준선 추가. HaluEval QA·SQuAD v2·KorQuAD v1 어댑터와 시드 표본 포함.
- 공개 데이터 실측 결과와 한계는 `eval/external/README.md`에 기록. 결과 파일은 문항 ID·판정·지표만 담고 데이터 원문은 담지 않음.
- 판정자·모델 호출을 대체한 오프라인 시험으로 검증(1,410 passed, 3 skipped).

## 0.2.0 — 2026-12-12

- `src/hallucination_cure` 표준 패키지, 표준 라이브러리 실행 의존성, 공개 API와 CLI 추가.
- Jaccard 진위 판정을 제거하고 역할·순서·부정·양상을 보존하는 보수적 구조 판정으로 교체.
- 지식 출처·판정기·언어·LLM 등록 API와 선택형 entry point 로더 추가.
- 언어 규칙·가중치·설정 기본값·프롬프트·출력 템플릿을 패키지 데이터로 분리.
- JSON/텍스트 출처와 어휘 역색인, 선택형 임베딩 재정렬·LLM 판정 추가.
- 정정문 ID 직접 조회, 미지원 언어 보류, 원문 보존 annotate와 strict 출력 제공.
- 선택형 말투 신호를 진위 판정·문장 수정에서 분리.
- 36문항 진단 데이터·평가 실행기·속도 측정기·네트워크 없는 회귀 시험 추가.
- 검증되지 않은 성능 주장과 존재하지 않는 모듈 설명 제거. 저자·저작권 표기를 dany로 통일.

## 0.1.0 — 2025-12-15

- 최초 공개 구현: TRUE / FALSE / UNKNOWN 게이트, 한국어·영어 정규화, 기초 JSON KB.
- 당시의 원래 커밋 이력은 변경하지 않음.
