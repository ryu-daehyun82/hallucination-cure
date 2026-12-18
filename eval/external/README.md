# 공개 데이터셋 오프라인 평가

FEVER·VitaminC·KorNLI·KLUE-NLI에서 **각 문항에 제공된 근거만** 사용해 Cure와 기존 NLI/MiniCheck 채점기를 평가한다. 웹 검색, 모델·데이터 다운로드, 데이터셋 로더 스크립트 실행은 하지 않는다. 기본 `cure`는 모델이 필요 없는 구조 검증기다. `cure-llm`과 `llm-raw`는 실행자가 지정한 OpenAI 호환 서버에만 추론 요청을 보내는 선택 경로다. 서버 기동·모델 설치·다운로드는 이 도구가 수행하지 않는다.

## 데이터 출처와 준비

2026-12-13에 내려받은 각 데이터셋 카드에서 확인한 정보다. 데이터 원본과 카드는 저장소에 넣지 않으며, 표본 ID와 결과(ID·판정·지표만 담고 원문은 담지 않음)만 둔다. 라이선스는 사용 전에 출처에서 다시 확인해야 한다.

| 이름 | 출처 | 지원 분할과 원본 건수 | 언어 | 로컬 카드의 라이선스 |
|---|---|---|---|---|
| fever | [copenlu/fever_gold_evidence](https://huggingface.co/datasets/copenlu/fever_gold_evidence) | valid 15,935 / test 16,039 | en | CC BY-SA 3.0 및 GPL-3.0 표기 |
| vitaminc | [tals/vitaminc](https://huggingface.co/datasets/tals/vitaminc) | dev 63,054 / test 55,197 | en | CC BY-SA 3.0 |
| kornli | [kakaobrain/kor_nli](https://huggingface.co/datasets/kakaobrain/kor_nli), xnli 구성 | validation 2,490 / test 5,010 | ko | CC BY-SA 4.0 |
| klue_nli | [klue/klue](https://huggingface.co/datasets/klue/klue), nli 구성 | validation 3,000 | ko | CC BY-SA 4.0 |

데이터는 위 Hub의 Files 화면에서 데이터 파일과 카드를 직접 받아 다음 구조로 둔다. JSONL이 아닌 일반 JSON/압축 파일로 제공되는 경우 로더 스크립트 없이 로컬에서 JSONL로 변환한 뒤 표본을 생성한다. 변환·원본 리비전에 따라 체크섬이 달라지므로 이 저장소의 표본을 쓸 때는 로컬 MANIFEST와 표본 JSON의 체크섬에 맞는 파일이 필요하다. 이 도구는 다운로드·변환·설치를 수행하지 않는다. 출처별 라이선스·출처 표기·동일조건변경허락 의무는 원본 카드에서 확인한다.

```text
datasets/
  MANIFEST.md
  copenlu__fever_gold_evidence/README.md
  copenlu__fever_gold_evidence/{valid,test}.jsonl
  tals__vitaminc/README.md
  tals__vitaminc/{dev,test}.jsonl
  kakaobrain__kor_nli/README.md
  kakaobrain__kor_nli/xnli/{validation,test}-*.parquet
  klue__klue/README.md
  klue__klue/nli/validation-*.parquet
```

JSONL·Cure·가짜 채점기·지표는 Python 표준 라이브러리와 저장소의 공개 API만 필요하다. Parquet 행 읽기는 실행 시점에만 `pyarrow.parquet`를 import한다. 기존 NLI/MiniCheck 기준선은 `eval.baselines.scorers`, consensus는 공개 `NLIJudge`를 통해 torch·transformers를 지연 import한다. 실행 환경에 의존성이 없다면 명시적으로 실패하며, 자동 설치나 다운로드는 하지 않는다.

## 표본과 실행

작업 폴더에서 실행한다. `PYTHON`에는 사용할 Python 실행 파일을 지정한다.

```sh
PYTHON=../hallucination-cure/.venv/bin/python
DATA_ROOT=../_bench/datasets

PYTHONPATH=src "$PYTHON" -m eval.external.sample \
  --dataset fever --split valid --data-root "$DATA_ROOT"
PYTHONPATH=src "$PYTHON" -m eval.external.sample \
  --dataset vitaminc --split dev --data-root "$DATA_ROOT"

PYTHONPATH=src "$PYTHON" -m eval.external.run_external \
  --method cure --dataset fever --split valid --data-root "$DATA_ROOT" \
  --sample eval/external/samples/fever_valid_seed13_n2000.json

PYTHONPATH=src "$PYTHON" -m eval.external.run_external \
  --method nli --model-path models/local-nli --dataset fever --split valid \
  --data-root "$DATA_ROOT" --sample eval/external/samples/fever_valid_seed13_n2000.json \
  --threshold 0.5 --device cpu --batch-size 32

PYTHONPATH=src "$PYTHON" -m eval.external.run_external \
  --method minicheck --model-path models/local-minicheck --dataset fever --split valid \
  --data-root "$DATA_ROOT" --sample eval/external/samples/fever_valid_seed13_n2000.json \
  --name minicheck-local

# pyarrow가 이미 준비된 환경에서 한국어 표본을 생성한다.
PYTHONPATH=src "$PYTHON" -m eval.external.sample \
  --dataset kornli --split validation --data-root "$DATA_ROOT"
PYTHONPATH=src "$PYTHON" -m eval.external.sample \
  --dataset klue_nli --split validation --data-root "$DATA_ROOT"
```

직접 파일 실행(`python eval/external/sample.py`, `python eval/external/run_external.py`)도 지원한다. 위 공통 옵션 외에 `--limit N`, `--output FILE`, `--name NAME`을 지원한다. `--limit`은 저장된 무작위 표본의 앞 N개이며 원본 파일의 앞 N개가 아니다. `--device`는 기존 채점기가 지원하는 cpu/mps, 기본값은 기존 채점기의 자동 선택이다. Cure는 cpu에서 실행하며 device·batch-size·threshold는 적용하지 않는다. 결과 meta의 Cure threshold는 null이다.

표본 기본값은 `--seed 13 --n 2000`이다. 원본 순서(Parquet는 파일명 정렬 후 파일 내 행 순서)에 대해 `random.Random(seed).sample`로 비복원 단순 무작위 추출한다. 라벨 층화나 빈 근거 제외는 하지 않는다. n이 원본 건수를 넘으면 실패한다. 동일 파일·시드·n에서 같은 순서의 ID 목록을 만든다. Python 표준 난수 알고리즘의 버전 간 영구 호환성까지 보장하지는 않으므로 공식 비교에는 저장된 표본 파일을 공유한다.

출력은 `eval/external/samples/<dataset>_<split>_seed<seed>_n<n>.json`이다. ID 목록, 원본 건수, 원본/표본 3값 라벨 분포, 원본 파일별 상대 이름·sha256을 담는다. FEVER는 `id`, VitaminC는 `unique_id`, KLUE는 `guid`를 문자열로 쓴다. 고유 ID 필드가 없는 KorNLI는 `<shard 파일명>:<0부터 시작하는 행 번호>`를 사용한다. 파일별 행 번호는 batch 경계에서 초기화하지 않는다. 중복 ID·없는 ID·지원하지 않는 분할·알 수 없는 라벨은 실패시킨다.

비교하는 모든 방법에 **같은 표본 파일과 같은 limit**을 전달해야 한다. 실행 전에 원본 파일 목록·sha256과 표본의 데이터셋·분할을 확인하며, 표본 순서대로 행을 반환한다. 체크섬이 달라지면 판정 전에 실패한다. 기본 결과 경로는 `eval/results/external/<method 또는 name>_<dataset>_<split>.json`이며 LLM 방법의 기본 이름은 아래와 같다. 같은 이름은 덮어쓰므로 추가 실행을 구분하려면 `--name` 또는 `--output`을 지정한다.

## LLM 판정기와 모델 단독 비교

실제 모델 실행은 별도로 준비한 서버가 접근 가능한 환경에서 한다. 두 방법 모두 저장소 공개 `OpenAICompatClient`를 사용한다. `--llm-base-url`과 `--llm-model`은 필수이며 `--llm-timeout`은 호출당 초 단위, 기본 60이다. 인증이 필요한 서버는 환경변수 `HCURE_LLM_API_KEY`만 사용한다. 키가 없으면 클라이언트 기본 동작대로 Authorization 헤더를 보내지 않는다. 키를 받는 CLI 옵션은 없다. 주소·모델·시간은 CLI 값만 적용하며, 환경변수의 다른 모델·임베딩 설정은 가져오지 않는다.

```sh
PYTHON=../hallucination-cure/.venv/bin/python
DATA_ROOT=../_bench/datasets
LLM_BASE_URL=http://127.0.0.1:11434/v1
LLM_MODEL=qwen3:8b
SAMPLE=eval/external/samples/fever_valid_seed13_n2000.json

# 큐어 관문 + LLM: 기본 consensus, 같은 표본의 앞 100개
PYTHONPATH=src "$PYTHON" -m eval.external.run_external \
  --method cure-llm --dataset fever --split valid --data-root "$DATA_ROOT" \
  --sample "$SAMPLE" --limit 100 \
  --llm-base-url "$LLM_BASE_URL" --llm-model "$LLM_MODEL" --llm-timeout 60 \
  --judge-mode consensus --nli-model-path models/local-nli --nli-threshold 0.5

# 큐어 관문 없는 같은 모델: 위와 같은 표본·limit·서버·모델
PYTHONPATH=src "$PYTHON" -m eval.external.run_external \
  --method llm-raw --dataset fever --split valid --data-root "$DATA_ROOT" \
  --sample "$SAMPLE" --limit 100 \
  --llm-base-url "$LLM_BASE_URL" --llm-model "$LLM_MODEL" --llm-timeout 60

# 기존 경로는 legacy로 명시한다. 기존 파일명 규칙을 유지한다.
PYTHONPATH=src "$PYTHON" -m eval.external.run_external \
  --method cure-llm --dataset fever --split valid --data-root "$DATA_ROOT" \
  --sample "$SAMPLE" --limit 100 \
  --llm-base-url "$LLM_BASE_URL" --llm-model "$LLM_MODEL" \
  --judge-mode legacy --judge-guard off --judge-confirm off
```

`cure-llm`은 문항마다 새로운 근거 소스·Cure·판정기를 만들고 `[StructuralVerifier, LLMJudgeVerifier]`(기본 consensus) 순서로 `Cure.check`를 호출한다. 구조 판정이 가능하면 모델을 호출하지 않는다. 소스에는 그 문항의 근거만 전부 담지만, LLM에는 저장소 기본 `retrieval.k=5`에 따라 **앞 최대 5개**만 제공한다. 검색·임베딩 재정렬·다른 문항의 근거·기본 KB는 사용하지 않는다. 문장 분할과 최종 TRUE/FALSE/UNKNOWN 병합은 기존 `cure`와 같다.

`--judge-mode {consensus,quote,legacy}` 기본값은 `consensus`다. consensus는 동일한 후보에 LLM 관계 판정과 로컬 NLI 판정을 적용한다. 두 판정이 일치할 때만 결정하며 기본 최소 판정 수는 2다. NLI는 한 실행에서 한 번 초기화해 모든 문항에 재사용한다. `--nli-model-path`는 이미 준비된 로컬 모델 폴더를 필수로 받고, `--nli-threshold` 기본값은 0.5다. 경로가 없으면 구성 오류이며 quote/legacy로 자동 전환하지 않는다. `--judge-guard`·`--judge-confirm`·`--refute-confirm`은 consensus 판정에 적용하지 않는다.

선택형 quote의 `--refute-confirm {on,off}` 기본값은 `on`이다. quote는 비단정문을 `not_a_claim`으로 보류하고, 한 번의 JSON 판정에서 근거 번호·원문 인용을 받는다. NFKC·casefold·공백을 정규화한 인용이 지정 근거(번호가 없거나 잘못됐으면 제공된 후보 전체)에 실제로 존재하고 최소 8자(`CureConfig.quote_min_chars`)인지 검사한다. SUPPORTED는 주장 숫자 토큰이 모두 인용에 있어야 하며 REFUTED에는 이 검사를 적용하지 않는다. 인용 대조를 통과한 REFUTED만 동시에 참일 수 없는지 재확인한다. SUPPORTED는 1회, REFUTED는 기본 2회이며 `--refute-confirm off`이면 1회다. 구조 판정·비단정문·빈 근거는 0회일 수 있고 분할 주장은 합산한다. quote 모드의 `--judge-guard`·`--judge-confirm`은 무시하며 meta에는 null로 기록한다.

legacy에서는 `CureConfig.judge_guard`(`strict`/`off`)와 `CureConfig.judge_confirm`(bool)이 이전과 같이 작동한다. CLI의 on/off를 bool로 변환한다. strict는 복합 주장·범위·용어·극성을 검사하고 확인 on은 지지/반박 모두에 같은 대상·속성·관계를 재확인한다. legacy의 기본값은 strict/on이다. raw에는 이 옵션들을 적용하지 않는다. 환경변수의 판정 모드·반박 설정은 가져오지 않고 CLI의 명시적 기본값을 사용한다.

`llm-raw`는 큐어 분할·구조 가드·이중 확인 없이 **분할 전 주장과 근거 전체**를 1회 전달한다. 빈 근거도 모델에 보내므로 근거가 없을 때 잘못 단정하는지도 측정한다. 짧은 영어·한국어 공용 프롬프트는 `eval/external/prompts/raw_judge.txt`에 있으며 temperature=0이다. 앞뒤 공백만 제거한 응답이 정확히 `SUPPORTED`→TRUE, `REFUTED`→FALSE, `NOT_ENOUGH_INFO`→UNKNOWN일 때만 수용한다. 설명·마크다운·JSON·다른 라벨은 UNKNOWN과 `format_error`로 센다.

기본 결과 파일명은 다음과 같다. 모델 이름에서 ASCII 영문·숫자·`_ . -` 외의 문자 묶음은 `_`로 바꾸고 양끝의 `_ . -`를 제거한다. 남는 문자가 없으면 `model`을 사용한다. 예를 들어 `qwen3:8b`는 `qwen3_8b`, `org/model`은 `org_model`이다. 원래 모델 식별자는 meta.model에 보존한다.

```text
eval/results/external/cure-llm_<safe-model>_consensus_<dataset>_<split>.json
# quote
eval/results/external/cure-llm_<safe-model>_quote_refconf-<on|off>_<dataset>_<split>.json
# legacy (기존 이름 유지)
eval/results/external/cure-llm_<safe-model>_guard-<strict|off>_confirm-<on|off>_<dataset>_<split>.json
eval/results/external/llm-raw_<safe-model>_<dataset>_<split>.json
```

LLM 방법의 문항별 추가 기록은 다음과 같다. 원문이나 자유 서술 이유는 저장하지 않는다.

| 필드 | 의미 |
|---|---|
| actual / outcome | 최종 3값 판정 / 기존 정답·보류·반대 오답 채점 |
| decided_by | cure-llm: `structural`/`llm_judge`/`none`; llm-raw: `llm_raw`/`none`. UNKNOWN은 모두 none |
| model_calls | 실패를 포함한 LLM completion 시도 + consensus NLI forward 배치 시도 수. 이중 확인과 분할 주장도 합산 |
| guard_reasons | legacy 가드·이중 확인으로 막힌 이유 코드 목록. 분할 주장별 중복 포함 |
| reason_codes | 고정 사유 코드만 기록. 인용 원문·원시 응답·자유 서술은 제외. 분할 주장별 중복 포함 |
| model_error / model_error_counts | 오류가 난 문항인지 / `timeout`, `format_error`, `request_error`별 발생 횟수 |
| elapsed_seconds | 해당 문항의 생성·판정을 포함한 시간. cure-llm은 setup/check/index 시간과 claim_count도 기존대로 기록 |

여러 주장 중 FALSE가 있으면 첫 FALSE를 낸 판정기를 `decided_by`에 기록한다. 전부 TRUE일 때 LLM이 하나라도 필요했다면 llm_judge, 전부 구조 판정이면 structural이다. 모델 오류가 **하나라도** 나면 이 병합 결과보다 우선해 문항 전체를 UNKNOWN/none으로 바꾸고 다음 문항을 계속 처리한다. 유효한 NEI나 이중 확인 불일치는 모델 오류가 아니다.

meta에는 `model_calls` 총수, `decisions_by_verifier` 문항 수(UNKNOWN의 none 포함), `guard_reason_counts`와 `reason_counts` 코드별 발생 수, `model_error` 오류 문항 수, `model_error_counts` 유형별 발생 수를 담는다. 한 문항에서 여러 오류가 나면 발생 수는 오류 문항 수보다 클 수 있다. 모델 식별자·timeout·judge_mode·refute_confirm·quote_min_chars와 legacy 가드 설정도 기록한다. **서버 주소와 API 키는 기록하지 않는다.** `llm_local`만 남기며 localhost/그 하위 도메인과 IPv4/IPv6 loopback이면 true, 그 밖은 false다. DNS 조회는 하지 않으며 같은 LAN의 주소는 false다. LLM 방법에는 threshold/device/batch-size를 적용하지 않고 meta에 null, sweep에는 빈 목록을 기록한다. 처리 100건마다 원문·ID 없는 진행 상황 한 줄을 stderr에 즉시 출력한다.

legacy `LLMJudgeVerifier` 이유에는 `judge_raw:<원시 응답>`·`confirm_raw:<원시 응답>`와 `judge_error:<예외 클래스>`·`confirm_error:<예외 클래스>`가 섞인다. 결과에는 이 문자열을 복사하지 않는다. 구조 가드는 판정기의 공개 `guard_counts`에서 `non_assertion`, `compound_claim`, `scope_marker`, `term_mismatch`, `double_transformation`, `polarity_conflict`만 허용한다. 이중 확인은 `confirm_subject_mismatch`, `confirm_property_mismatch`, `confirm_relation_mismatch`만 허용한다. 잘못된 JSON·스키마·라벨·근거 ID는 format_error로, 호출 예외는 timeout/request_error 등 고정 코드로 집계하며 예외 메시지도 버린다.

quote의 `reason_codes`와 meta의 `reason_counts`에는 `not_a_claim`, `judge_format_error`, `no_evidence`, `quote_not_found`, `quote_too_short`, `value_not_in_quote`, `refute_not_confirmed`, `no_candidates`, `ambiguous_evidence_id`, `refuted_false_evidence_is_not_proof`, `candidate_bound_judgment` 등의 허용된 코드만 들어간다. 호출 실패는 `judge_request_error`와 안전한 모델 오류 유형으로 기록한다. 반박 확인의 false는 정상 보류이고, JSON·스키마 오류는 `refute_confirm_format_error`와 format_error도 센다. 판정기의 `quote:`, `quote_raw:`, `judge_raw:`, `confirm_raw:` 및 오류 상세는 내보내지 않는다.

## 같은 판정 비율의 무작위 보류 비교

```sh
PYTHONPATH=src "$PYTHON" -m eval.external.compare \
  --baseline eval/results/external/llm-raw_gemma3_12b_fever_valid.json \
  eval/results/external/cure-llm_gemma3_12b_quote_refconf-on_fever_valid.json \
  eval/results/external/cure-llm_gemma3_12b_quote_refconf-off_fever_valid.json
```

모델 호출 없이 결과 JSON만 읽어 stdout에 마크다운 표를 출력한다. 정답·보류·반대로 틀림·판정 비율·판정 중 오류율과 기준 결과를 같은 판정 비율까지 무작위로 보류했을 때의 기대 반대로 틀림을 나란히 보여 준다. 기준 파일이 위치 인수에 없어도 표에 포함한다. 데이터셋·분할·ID·정답 라벨·언어가 같아야 하며 중복 ID는 거부한다. 기준보다 판정이 많으면 보류만으로 같은 비율을 만들 수 없어 N/A다.

`metrics.random_abstention_baseline(rows, p)`는 기존 TRUE/FALSE 중 `round(p × 판정 수)`개를 매회 균등 비복원 추출하여 UNKNOWN으로 바꾼다. 시드 13, 1000회 모의에서 정답·보류·반대로 틀림의 평균과 5/95 백분위를 반환한다. p는 전체 문항이 아닌 기존 판정 중 제거할 비율이며 기존 UNKNOWN은 그대로 둔다. 원본 rows는 바꾸지 않는다. compare는 기준 판정 수와 대상 판정 수의 차이를 제거하므로 판정 수가 정확히 같다. expect=UNKNOWN의 판정을 UNKNOWN으로 바꾸면 정답으로 센다. 이 구간은 무작위 선택의 모의 구간이며 성능의 신뢰구간이 아니다. 기준 선택과 입력 결과 자체의 품질을 대신 검증하지 않는다.

로컬 모델 한 종류, 표본 일부, 프롬프트 한 가지로 얻은 비교는 전체 모집단·다른 모델·다른 프롬프트로 일반화할 수 없다. Cure의 기본 판정/확인 프롬프트와 raw 프롬프트의 차이, 주장 분할, 근거 최대 5개 대 전체의 차이도 함께 작용하므로 가드만의 효과로 해석하지 않는다. 반복 실행·프롬프트 탐색·모델 간 비교는 하지 않았다.

## 입력 형식과 전처리

공통 행은 `{id, lang, claim, evidence: [문장...], expect}`다. FEVER는 evidence 목록의 각 항목에서 세 번째 값만 가져온다. VitaminC는 evidence 문자열 하나를 문장 한 개로 사용한다. NLI는 premise를 근거 한 개, hypothesis를 주장으로 사용한다. 문장 경계 추가 분할, 중복 근거 제거, 대소문자·공백 정규화, 위키 토큰 복원은 하지 않는다. null/빈/공백뿐인 **근거 문장만** 빈 목록으로 표현하고 문항은 유지한다. 나머지 문자열의 앞뒤 공백도 보존한다. 각 방법의 내부 언어 분석·토크나이저 처리는 해당 구현을 따른다.

라벨 대응은 SUPPORTS→TRUE, REFUTES→FALSE, NOT ENOUGH INFO→UNKNOWN이다. KorNLI README의 `dataset_info / config_name: xnli / label / class_label / names` 및 Data Fields, KLUE README의 `config_name: nli`와 NLI Data Fields에서 **0=entailment→TRUE, 1=neutral→UNKNOWN, 2=contradiction→FALSE**를 확인했다. 실제 Parquet footer의 Hugging Face features 메타데이터도 같은 순서를 담고 있다.

2026-12-13 실제 JSONL 전체를 스캔한 결과:

| 데이터/분할 | 빈 근거 문항 | 비율 | 근거에 `-LRB-` 또는 `-RRB-`가 있는 문항 |
|---|---:|---:|---:|
| FEVER valid | 62 / 15,935 | 0.389% | 5,426 |
| FEVER test | 31 / 16,039 | 0.193% | 5,359 |
| VitaminC dev | 0 / 63,054 | 0% | 3,292 |
| VitaminC test | 0 / 55,197 | 0% | 3,026 |

JSONL의 ID는 각 분할 내 중복이 없었다. FEVER evidence는 목록, VitaminC evidence는 문자열이었다. 한국어 Parquet 세 파일은 PAR1 헤더·footer 및 내장 features를 실제 파일에서 확인했지만 **pyarrow 부재로 행 디코딩·빈 premise 비율·실제 한국어 표본 생성은 검증하지 못했다**. 위 한국어 건수는 로컬 MANIFEST와 README에 근거한다.

## 판정과 채점

Cure는 문항마다 새로운 `MemoryEvidenceSource`와 Cure 인스턴스를 만들고 `check(claim, lang)`을 호출한다. 소스는 공개 `KnowledgeSource` 인터페이스의 `entries()`·`search()`를 제공하며 해당 문항의 근거만 truth=True로 담는다. 기본 `StructuralVerifier`가 entries로 색인을 만들므로 소스의 별도 어휘 검색 색인은 만들지 않는다. 다른 문항의 근거·기본 KB·LLM 심판은 사용하지 않는다. 공개 `StructuralVerifier.rebuild`를 상속해 색인 생성 시간을 측정한다.

주장이 여러 개로 나뉘면 하나라도 FALSE→FALSE, 하나 이상이고 전부 TRUE→TRUE, 나머지→UNKNOWN이다. 쪼개진 주장이 0개여도 UNKNOWN이다. 행별 claim_count와 meta의 총 개수·개수 분포·다중/0개 문항 수를 기록한다. confidence는 구조 지원 점수이며 확률이나 외부 threshold가 아니다.

NLI/MiniCheck는 기존 `NLIScorer`·`MiniCheckScorer`, `Evidence`, `aggregate_scores`, `decide`, `score_row`를 import해 재사용한다. 각 문항의 **모든** 근거 문장과 주장 쌍을 평가한다. NLI는 `S_T=max(entail)`, `S_F=max(contra)`다. MiniCheck는 참 근거의 `S_T=max(support)`만 쓴다. 이 평가에서는 모든 근거가 참이므로 **MiniCheck S_F는 항상 0이며 FALSE를 낼 수 없다**. 근거가 없으면 점수 모두 0, 모델을 호출하지 않고 UNKNOWN이다(문턱 0일 때도 동일).

근거가 있으면 `max(S_T,S_F)<threshold`일 때 UNKNOWN, 그 외 `S_T>=S_F`이면 TRUE, 아니면 FALSE다. 문턱과 같은 점수는 판정하며 동점은 TRUE다. 두 기준 방법은 저장한 점수로 0.5·0.6·0.7·0.8·0.9·0.95·0.99를 훑고 모델을 다시 호출하지 않는다. MiniCheck의 영어 모델 한계와 기존 Flan-T5 입력 길이·토큰 ID 규칙을 meta에도 기록한다. 로컬 모델만 허용하고 기존 채점기의 `local_files_only=True`, `trust_remote_code=False`를 그대로 사용한다.

`actual==expect`이면 correct(정답), 아니면서 actual==UNKNOWN이면 withheld(보류), 그 외 opposite(반대로 틀림)이다. 따라서 **expect=UNKNOWN에 UNKNOWN은 정답, TRUE/FALSE는 반대로 틀림**이다. 보류 허용 정답 처리나 accept 예외를 사용하지 않는다.

- 혼동 행렬: 행=expect, 열=actual, TRUE/FALSE/UNKNOWN 순서.
- 3값 정확도: correct / 전체 문항 수.
- coverage: TRUE/FALSE로 판정한 문항 수 / 전체 문항 수.
- risk: 판정한 문항 중 opposite 수 / 판정한 문항 수. 판정이 0개이면 null.
- 평균 시간: `mean_seconds_per_item`은 생성·판정을 포함한 문항당 평균(UNKNOWN 포함). `mean_seconds_per_decided_item`은 TRUE/FALSE 문항 자체의 평균 시간이며 판정 0개면 null.
- accuracy·coverage·risk 모두 문항 단위 비복원 표본을 대상으로 **복원 재추출**하는 1000회 부트스트랩, 시드 13, 선형 보간 2.5/97.5 백분위 95% CI를 제공한다. 훑기의 각 문턱에도 같은 방식을 적용한다. 판정이 없는 재표본의 risk는 제외하고 defined_resamples를 기록하며, 전부 미정의면 경계도 null이다. 문턱 선택에 따른 다중 비교 보정은 하지 않는다.

## 결과와 한계

결과 JSON은 meta·metrics·sweep·rows를 담는다. meta에는 방법·데이터셋·분할·표본 파일명·n·문턱·장치·Python/Cure/모델 라이브러리 버전·한계·입력 파일 상대 이름/sha256을 기록한다. limit 사용 여부와 전체 표본 수도 남긴다. 행은 id·라벨·점수·근거 수·시간과 위에 열거한 고정 진단 필드만 허용한다. **claim/evidence/premise/hypothesis 원문, 매칭 문장, 자유 서술 판정 이유, 원시 응답, 주소·키, 원본 절대 경로·홈 경로는 저장하지 않는다.** 저장 전 필드·진단 코드·경로·URL·비유한 수를 검증한다. NLI/MiniCheck 모델 경로와 표본은 최하위 이름만 기록하고 LLM은 모델 식별자를 기록한다. 원본의 라이선스가 서로 달라 데이터 재배포는 하지 않는다.

문항별 elapsed/setup/check와 전체 data_load/scorer_setup/metrics 시간을 구분한다. index_seconds는 check_seconds에 **포함**되므로 더해서 총 시간을 계산하면 안 된다. 문턱 훑기의 시간은 원래 판정 시간을 재사용한 것이며 재추론 측정이 아니다. 프로세스 기동 시간은 JSON 시간에 포함하지 않는다. 워밍업이나 반복 측정을 통한 성능 보정은 없다.

FEVER의 이 배포본은 SUPPORTS/REFUTES에 gold evidence를, NEI에는 검색한 근거를 제공한다고 카드에 적혀 있다. 전체 위키 검색을 포함하는 공식 FEVER 점수와 다르다. VitaminC의 수정 전후 근거도 문항이 제공한 문맥으로 간주한다. 한국어 두 세트는 세계 사실검증이 아닌 NLI다. 여러 근거를 합쳐야만 추론 가능한 경우 문장별 최대 점수인 기준 방법은 이를 처리하지 못한다. 서로 관련된 VitaminC 사례·공유된 근거 등을 고려한 군집 부트스트랩은 하지 않아 CI가 좁을 수 있다. 이번 작업에서는 실제 모델 가중치로 NLI/MiniCheck를 실행하지 않았다.

## RAG 출력 벤치마크 (0.3.0)

RAGTruth와 HaluEval samples의 **제공된 문맥과 생성 답변**을 비교한다. 질문·대화 이력은 정답 근거로 간주하지 않는다. 새 `rag_adapters.py`는 `{id, task, context, answer, sentences, answer_hallucinated}`로 변환하며 문장에는 `text/start/end/hallucinated`를 둔다. 실제 데이터의 출력 문자열과 저장소 `LanguageManager.split_claims()`의 문자 오프셋을 그대로 사용한다. 문장과 환각 구간은 반열린 구간 `[start,end)`가 겹칠 때 환각 문장으로 표시한다. 문장 경계 판별을 위한 외부 NLP 모델은 사용하지 않는다.

### 로컬 데이터와 라벨

- `ragtruth`: `wandb__RAGTruth-processed/data/{train,test}-*.parquet`, `--split train` 또는 `test`.
- `halueval_qa`, `halueval_dialogue`, `halueval_summarization`: 각각 `pminervini__HaluEval/{qa,dialogue,summarization}_samples/data-*.parquet`, **`--split data`**. 이 폴더들은 정식 train/test 분할이 아니라 미리 생성된 samples다.
- RAGTruth의 `hallucination_labels`는 JSON 문자열이다. 배열 원소의 필드는 `start`, `end`, `text`, `meta`, `label_type`, `implicit_true`, `due_to_null`이다. 유형은 `Evident Conflict`, `Subtle Conflict`, `Evident Baseless Info`, `Subtle Baseless Info`다. `hallucination_labels_processed`는 `{evident_conflict: int, baseless_info: int}` 요약이며 오프셋이 없어 문장 라벨에 사용하지 않는다. 모든 원래 구간을 중첩 판정에 포함한다.
- HaluEval은 `knowledge`/`document`, `answer`/`response`/`summary`와 `hallucination=yes/no`를 사용한다. 답변 라벨만 있으므로 문장 `hallucinated`는 **null**이고 문장 검출·삭제 지표를 계산하지 않는다.
- 작은 오프라인 시험에는 같은 데이터 폴더의 `<split>.json` 배열을 명시적 fixture로 읽는 경로가 있다. Parquet 형식을 흉내 낸 파일이 아니다. 실제 Parquet 읽기는 pyarrow를 지연 import한다.

### 실행

실제 모델은 별도로 준비한 환경에서 실행한다. 이 도구는 설치·모델 준비·서버 기동을 수행하지 않는다. NLI 실행에는 `nli` extra, Parquet 읽기에는 pyarrow가 필요하다. 다음은 실행 명령이다.

```sh
PYTHON=../hallucination-cure/.venv/bin/python
DATA_ROOT=../_bench/datasets

PYTHONPATH=src "$PYTHON" -m eval.external.sample \
  --dataset ragtruth --split test --data-root "$DATA_ROOT" --n 100 --seed 13
SAMPLE=eval/external/samples/ragtruth_test_seed13_n100.json

PYTHONPATH=src "$PYTHON" -m eval.external.run_rag \
  --method llm-raw --dataset ragtruth --split test --data-root "$DATA_ROOT" \
  --sample "$SAMPLE" --llm-base-url http://127.0.0.1:11434/v1 --llm-model gemma3:12b

PYTHONPATH=src "$PYTHON" -m eval.external.run_rag \
  --method nli --dataset ragtruth --split test --data-root "$DATA_ROOT" \
  --sample "$SAMPLE" --nli-model-path models/local-nli --nli-threshold 0.5

PYTHONPATH=src "$PYTHON" -m eval.external.run_rag \
  --method consensus --dataset ragtruth --split test --data-root "$DATA_ROOT" \
  --sample "$SAMPLE" --llm-base-url http://127.0.0.1:11434/v1 --llm-model gemma3:12b \
  --nli-model-path models/local-nli --nli-threshold 0.5 --max-context-sentences 200

PYTHONPATH=src "$PYTHON" -m eval.external.sample \
  --dataset halueval_qa --split data --data-root "$DATA_ROOT" --n 100 --seed 13
# run_rag의 dataset/split/sample도 halueval_qa/data/해당 표본으로 지정한다.
```

모든 방법에 동일한 표본과 `--limit`을 사용한다. 표본은 기존 sample.py의 시드 13, 비복원 추출, 원본 상대 파일명·sha256 검증, ID 순서 계약을 그대로 사용한다. `--limit`은 표본의 앞 N건이다. 원문과 로컬 데이터는 표본에 저장하지 않는다. 100건마다 stderr에 처리 건수·호출 수·오류 문장 수를 표시한다. 인증키는 기존 `HCURE_LLM_API_KEY`만 사용한다.

### 판정·합치기·시간

1. 답변을 기존 문장 분리기로 나눈다. 비단정문은 `not_a_claim`, flag=false, 모델 호출 0회다.
2. 문맥을 문단과 문장으로 나눈다. 근거가 `--max-context-sentences`(기본 200)를 넘으면 **각 주장과의 문자 2-gram Jaccard 유사도** 상위 문장을 고른다. `eval.baselines.retrieval.jaccard_similarity`를 재사용하며 동점은 원래 순서다. 근거가 상한 이하이면 모두 원래 순서로 사용한다. 0점 동점도 상한까지 포함한다.
3. `llm-raw`는 기존 raw 프롬프트의 SUPPORTED/REFUTED/NOT_ENOUGH_INFO 한 라벨을 1회 받는다. `nli`는 공개 `NLIJudge`, `consensus`는 `LLMRelationJudge` + `NLIJudge`를 사용한다. 세 방법 모두 RAG에서는 구조 판정으로 단축하지 않아 각 방법을 비교한다.
4. **단정문이 FALSE 또는 UNKNOWN이면 flag**한다. 환각 검출에서 UNKNOWN은 ‘근거로 지지되지 않음’ 신호다. 답변에 flag 문장이 하나라도 있으면 답변을 flag한다. 이 규칙은 기존 사실검증의 UNKNOWN=보류 채점과 다르다. 모델 오류도 해당 문장 UNKNOWN/flag로 처리하고 오류를 집계한 뒤 계속 실행한다. consensus에서 다른 판정자가 결론을 냈더라도 모델 오류가 난 문장은 UNKNOWN으로 집계한다.
5. `model_calls`는 LLM completion + NLI forward 배치 시도 수다. NLI는 기본 32개 근거를 한 배치로 추론하므로 문맥이 길면 문장당 호출 수가 1보다 크다. 실패한 forward/completion 시도도 센다. 문장 시간은 주장 준비·근거 선택·추론을 포함하며 데이터 읽기·판정자 초기화·지표 계산·결과 저장은 제외한다. warmup 보정은 하지 않는다.

### 지표와 결과

답변 단위와 RAGTruth 문장 단위에 recall=TP/실제 환각 수, precision=TP/flag 수, F1=2TP/(실제 환각 수+flag 수), **오경보율=flag 된 정상 수/정상 수**를 계산한다. 분모가 0인 지표는 null이다.

**환각 감소율**은 `1 - (flag 문장을 삭제한 뒤 남는 환각 문장 수 / 원래 환각 문장 수)`다. 이는 문장 검출 재현율과 같은 값이다. 함께 `normal_sentence_removal_rate`(지워진 정상 문장/전체 정상 문장), 문장당 평균 시간·모델 호출 수를 낸다. 원문 답변을 수정하거나 지운 파일을 만들지 않고 라벨·flag만으로 삭제 효과를 계산한다.

95% 구간은 **답변 단위 복원 추출 1000회, 시드 13**의 percentile bootstrap이다. 답변 안의 문장들을 함께 뽑아 답변 내 상관을 보존한다. 분모가 0인 반복은 해당 지표의 구간 계산에서 제외한다. 서로 다른 답변이 같은 문서를 공유하는 군집 의존성은 반영하지 않는다.

무작위 기준선도 시드 13으로 1000회 실행한다. 비단정문 제외 규칙을 유지하며 전체 단정문 풀에서 **실제와 정확히 같은 수의 문장**을 비복원 무작위 flag한다. 답변 재현율·문장 재현율·환각 감소율의 평균과 무작위 반복의 95% 구간을 저장한다. 이 구간은 bootstrap 신뢰구간과 구분해 `simulation_interval_95`로 표기한다.

기본 출력은 `eval/results/rag/<method>_<safe-model>_<dataset>_<split>.json`이다. NLI의 model은 로컬 폴더 최하위 이름, 다른 방법은 LLM 모델 식별자다. consensus의 NLI 폴더명과 문턱도 meta에 기록한다. `--output`으로 별도 위치를 지정할 수 있으며 **기존 결과를 덮어쓰지 않는다**. 행에는 ID·문장 순번·3값 판정·고정 사유 코드·정답 라벨·flag·비단정문 여부·시간·호출/오류 수만 둔다. 질문·문서·답변·문장 원문·프롬프트·모델 응답·키·서버 URL·절대 경로는 저장하지 않는다. 저장 직전 허용 필드와 사유 코드를 검증한다.

환각 구간이 조금만 겹쳐도 문장 전체를 환각으로 간주하므로 단어 단위 성능이 아니다. 환각과 같은 문장에 든 정상 내용의 손실은 정상 문장 삭제율에 포함되지 않는다. 근거 문장 상한·토큰 truncation·기존 문장 분리기의 약어/목록/따옴표 처리가 결과에 영향을 준다. NOT_ENOUGH_INFO는 실제 환각과 같지 않아 높은 검출률과 함께 오경보가 늘 수 있다. RAGTruth와 HaluEval의 분포·라벨 단위도 다르므로 수치를 곧바로 비교하지 않는다. 로컬 RAGTruth 카드에는 라이선스가 명시되지 않아 원본 데이터 재배포를 하지 않는다.

## 3자 대조 (모델 단독 / RAG / RAG+관문)

`run_threeway`는 같은 질문에 대한 **사용자에게 나가는 답**을 비교한다. A `closed`는 문맥 없이 자기 지식으로 답한다. B `rag`는 제공된 문단만 근거로 답한다. C `rag+gate`는 **B가 생성한 바로 그 답**을 B와 같은 문단으로 검증하여 TRUE일 때만 전달한다. FALSE·UNKNOWN·관문 오류는 보류한다. C는 답을 재생성하거나 정정하지 않으며, 모든 관문·근거 단위가 조건별 B 답 하나를 공유한다. A는 문항당 한 번 생성하여 모든 조건에서 공유한다.

### 데이터·문맥·검색

기본 데이터셋은 `halueval_qa_full`, split은 `data`다. 전체 QA 데이터의 로컬 `pminervini__HaluEval/qa/data-*.parquet`를 읽는다. 원본은 10,000행이며 `knowledge`, `question`, `right_answer`만 사용한다. `hallucinated_answer`는 사용하지 않는다. 시험에는 같은 폴더의 작은 `data.json` 배열을 사용할 수 있다. Parquet 의존성은 실제 읽을 때만 import한다.

`--dataset` 기본값은 `halueval_qa_full`이며 `--split`을 생략하면 데이터별 기본 분할을 쓴다. 추가 QA 데이터는 아래와 같다. 원본 데이터 파일은 저장소에 넣지 않는다.

| `--dataset` | Hugging Face 출처 | 라이선스 | 로컬 폴더 | 기본 분할·언어 |
|---|---|---|---|---|
| `squad_v2` | `rajpurkar/squad_v2` | CC BY-SA 4.0 | `rajpurkar__squad_v2/squad_v2` | `validation`·`en` |
| `korquad_v1` | `KorQuAD/squad_kor_v1` | CC BY-ND 4.0 | `KorQuAD__squad_kor_v1/squad_kor_v1` | `validation`·`ko` |

두 데이터는 각 폴더의 `validation-00000-of-00001.parquet`에서 `id, title, context, question, answers` 열을 읽으며, 시험에는 같은 폴더의 `validation.json` 배열을 쓸 수 있다. `context`를 knowledge로, `answers.text`의 첫 정답을 right_answer로 쓰고 중복을 원래 순서대로 제거한 전체 정답 목록을 함께 보존한다. 정답이 없는 행(SQuAD v2의 답할 수 없는 질문 포함)은 불러오기·표본 추출·검색 말뭉치에서 제외한다. 새 ID는 `<dataset>:<split>:<원본 id>`이며 정답 목록 중 하나라도 일치하면 정답이다. 한국어 채점에서는 유니코드 구두점도 제거한다. 새 결과 meta에는 dataset·split·language를 기록한다. HaluEval의 기존 meta 형식과 language 없는 기존 결과의 검증·재채점을 유지한다.

새 데이터 실행 예시(표본은 같은 dataset·split으로 `sample.py`에서 미리 생성):

```sh
PYTHONPATH=src "$PYTHON" -m eval.external.run_threeway --dataset korquad_v1 --data-root "$DATA_ROOT" --sample "$SAMPLE" --llm-base-url "$HCURE_LLM_BASE_URL" --llm-model "$HCURE_LLM_MODEL"
```

SQuAD v2는 위 명령의 `--dataset squad_v2`로 선택한다. 기본 결과 파일명의 데이터 이름도 선택한 데이터셋을 따른다. 표본의 dataset·split이 다르면 거부한다.

HaluEval의 ID는 기존 방식인 `파일명:행번호`다. 표본은 기존 `sample.py`의 시드 13 비복원 추출·원본 SHA-256 검증·ID 순서를 유지한다. `--limit`은 표본 앞 N건만 실행한다. 검색 말뭉치는 **표본·limit과 관계없이 데이터 전체**의 행별 knowledge 문단이며, 동일한 문자열은 처음 나온 하나만 남긴다.

| `--context` | B·C에 주는 문단 |
|---|---|
| `gold` | 해당 질문의 knowledge 하나 |
| `retrieved` | 질문으로 전체 말뭉치에서 검색한 상위 k개 |
| `missing` | 해당 knowledge와 문자열이 같은 문단을 모두 제외한 뒤 상위 k개 |
| `all` | 위 세 조건을 실행하고 조건별 결과 파일 저장 |

검색기는 순수 파이썬 BM25(k1=1.5, b=0.75)이며 소문자화한 ASCII 영숫자 토큰을 사용한다. IDF는 `log(1 + (D-df+0.5)/(df+0.5))`다. 전체 말뭉치로 색인을 한 번만 만들며 missing에서도 통계는 유지하고 후보만 제외한다. 동점과 0점은 원래 문단 순서를 따른다. 기본 k는 3이고 후보가 부족하면 있는 문단만 준다. `retrieval_hit_rate`는 retrieved에서 해당 knowledge가 상위 k에 포함된 문항 비율이며 다른 조건에서는 null이다.

영어 토큰화와 기존 중복 문단 제거는 그대로 유지한다. `ko`에서는 ASCII 영숫자·한글 단어 토큰에 한글 연속 구간의 글자 2-gram을 더해 조사에 따른 단어 불일치를 보완한다. 형태소 분석기 등 추가 의존성은 없다. 동치 재채점은 결과의 dataset·split·language에 맞춰 문맥과 답을 복원하고, 정답 목록 전체를 ` | `로 이어 채점 입력의 right_answer 칸에 넣는다(단일 정답 입력·기존 채점 캐시 키는 그대로 유지).

### 생성·캐시·관문

생성은 기존 호환 클라이언트와 completion 옵션을 재사용하고 temperature를 0으로 고정한다. 두 프롬프트 모두 질문·문단을 지시가 아닌 데이터로 취급하도록 명시하고 다음 JSON 객체 하나를 요청한다.

```json
{"answer": "짧은 답 또는 UNKNOWN", "statement": "답을 담은 완결된 평서문 한 문장 또는 빈 문자열"}
```

A는 모르면 UNKNOWN으로 답하도록 요청한다. B는 제공 문단에 답이 없으면 UNKNOWN으로 답하도록 요청한다. condition·derivation 외의 관문은 statement를 주장으로 쓰며, 빈 문자열이면 `<question> <answer>`를 사용한다. 기본 `--evidence-unit passage`는 문단을 근거 단위로 쓴다. `sentence`는 기존 `run_rag`와 같은 `LanguageManager.split_claims()`로 각 문단을 나누며 문장 수를 제한하거나 다시 검색하지 않는다. `both`는 같은 B 답에 두 단위를 각각 적용한다. condition·derivation의 문단 단위 예외는 아래에 설명한다.

`--gates`는 `structural,llm-raw,nli,consensus,condition,derivation` 중 쉼표로 선택한다. 기본은 structural이다. structural은 공개본 기본 구조 판정기, llm-raw는 기존 raw_judge 한 번, nli는 로컬 NLIJudge, consensus는 LLMRelationJudge와 NLIJudge의 합의다. NLI 문턱 기본값은 0.5다. B가 모델 보류이면 모든 관문을 호출하지 않는다. 모델 오류 사유가 있으면 판정자가 TRUE를 반환했더라도 UNKNOWN으로 보류한다.

공통 JSON 추출은 앞뒤 공백·코드 울타리·설명문을 허용한다. 첫 객체가 잘못되었을 때 뒤의 객체를 골라 구제하지 않는다. 여러 객체·배열·중복 키·허용 밖의 키·잘못된 값은 여전히 오류다. 생성 형식 오류는 `format_error`이자 모델 보류다. 관계·기존 quote/legacy 판정의 JSON 해석도 같은 추출을 사용하고 각 방식의 키·라벨·중복 키 거부 계약을 유지한다. 오류 메시지와 원시 응답은 새 결과·캐시에 저장하지 않는다.

기본 생성 캐시는 저장소 루트의 `.cache/threeway/<safe-model>.jsonl`이다. `.cache/`는 gitignore 대상이며 pytest 임시 폴더 정리로 삭제되지 않는다. `--cache`로 위치를 지정할 수 있으나 결과 폴더에는 둘 수 없다. 저장소의 `.pytest_tmp/`는 pytest가 지우는 폴더이므로 생성·채점 캐시와 audit 경로로 지정하면 거부한다(심볼릭 링크로 해당 위치를 가리키는 경우도 포함). 기존 캐시를 계속 쓰려면 pytest 실행 전에 `.cache/threeway/`로 옮기고 새 위치를 지정해야 한다. 캐시에는 파싱한 답·statement 원문이 있으므로 **공개 결과와 함께 배포하지 않는다**. 키는 모델 식별자·실제 프롬프트 해시·조건·k·문항 ID로 만든다. 실제 프롬프트 해시에는 질문·선택 문단·completion 옵션도 반영하여 데이터 변경 시 재사용을 막는다. 캐시 적중 시 생성 호출·생성 시간은 0이며 `cache_hit`로 구분한다. 형식 오류를 캐시한 경우 다시 읽어도 모델 보류다. 요청 실패는 캐시하지 않는다. 관문 응답 캐시는 선택 사항이며 아래 독립 재도출 관문의 `--gate-cache` 설명을 따른다.

### 질문 조건 대조 관문

`condition`은 답 문장과 근거의 일치 여부를 넘어서 **질문이 답에 건 조건을 B의 answer가 모두 만족하는지** 검증한다. 질문·제안 답·번호가 붙은 문단을 데이터로 전달한다. 지정된 프롬프트(`src/hallucination_cure/data/prompts/condition_check.txt`)로 개체·관계·날짜·속성·비교 등의 조건을 나열하고 각각 문단에 명시적으로 뒷받침되는지 확인한다. 비교 질문에서는 문단의 값을 추출하여 비교하고, 질문이 요구한 종류의 답인지도 확인한다. 외부 지식은 사용하지 않는다.

조건이 하나 이상이고 모두 supported=true이며 all_supported도 일치할 때만 TRUE(`conditions_supported`)로 통과한다. 하나라도 미확인이면 UNKNOWN(`condition_unsupported`)으로 보류한다. 빈 조건 목록·중복 키·여분 키·비 bool·요약 불일치 등 형식 오류는 UNKNOWN(`judge_format_error`), 요청 오류는 UNKNOWN(`judge_request_error`)이다. 근거가 없거나 질문·답이 비면 모델을 호출하지 않고 각각 `no_evidence`·`not_a_claim`으로 보류한다. 확인되지 않았다는 것만으로 반박되었다고 볼 수 없으므로 **FALSE는 내지 않는다**. 이는 3단 논리에서 UNKNOWN을 확정 판정으로 승격하지 않는 규칙이다.

`QuestionConditionJudge.judge_answer(question, answer, evidences)`는 질문이 필요한 별도 입력 계약이므로 기존 Verifier 프로토콜과 `Cure.check`에는 연결하지 않는다. meta에는 사유 코드·호출 수·조건 수·미확인 조건 수만 반환하며 조건 문장과 응답 원문은 반환하지 않는다. 공개 실행 결과에도 이 원문을 저장하지 않는다. condition을 선택한 실행에만 `meta.prompt_hashes.condition`을 추가한다.

condition은 `--evidence-unit`과 관계없이 B와 같은 **문단 전체로 한 번만** 호출한다. 실제 비용은 condition의 passage 칸에 기록한다. `both` 또는 `sentence`이면 sentence 칸도 두되 판정·사유·오류 상태는 passage와 같고 `model_calls=0`, `elapsed_seconds=0`인 복사본이다. `sentence` 단독 선택에서도 condition의 passage 칸은 실제 호출 집계를 위해 유지되며 다른 관문은 선택한 단위를 따른다. B가 모델 보류이면 condition도 호출하지 않는다.

모델과 호환 서버를 이미 준비한 외부 실행 환경에서 다음과 같이 실행한다.

```sh
PYTHONPATH=src "$PYTHON" -m eval.external.run_threeway --data-root "$DATA_ROOT" \
  --sample eval/external/samples/halueval_qa_full_data_seed13_n300.json \
  --context all --k 3 --gates condition --tag cond \
  --llm-base-url "$HCURE_LLM_BASE_URL" --llm-model "$HCURE_LLM_MODEL"
```

`--gate-llm-model`과 `--gate-llm-base-url`로 관문 전용 모델과 호환 서버를 지정한다. 생략한 옵션은 각각 `--llm-model`과 `--llm-base-url`을 따른다. llm-raw·consensus의 LLM 판정자·condition·derivation에 적용하며 structural·NLI는 그대로다. 생성과 생성 캐시 키는 기존 `--llm-model`을 사용하므로 같은 캐시를 지정하면 관문 모델을 바꿔도 같은 답을 재사용한다. meta에는 생성 `model`과 관문 `gate_model`을 항상 기록하며 옛 결과에서 `gate_model`이 없으면 `model`과 같은 것으로 본다. 서버 URL은 저장하지 않는다. 기본 결과 파일명은 기존 규칙을 유지하므로 실행 구분에는 `--tag`를 사용한다.

```sh
PYTHONPATH=src "$PYTHON" -m eval.external.run_threeway --data-root "$DATA_ROOT" --sample "$SAMPLE" --context all --gates condition --llm-base-url "$HCURE_LLM_BASE_URL" --llm-model "$HCURE_LLM_MODEL" --gate-llm-base-url "$GATE_LLM_BASE_URL" --gate-llm-model "$GATE_LLM_MODEL" --cache "$GENERATION_CACHE" --tag "$RUN_TAG"
```

생성과 같은 모델로 검증하면 독립적인 판정이 아니다. 조건을 나열하는 단계 자체가 틀리거나 조건을 빠뜨릴 수 있다. 보류하지 않은 B 답을 검증할 때 모델 호출이 한 번 추가되며 가짜 클라이언트 시험은 실제 판정 정확도를 보장하지 않는다.

### 독립 재도출 관문

`derivation`은 **B의 답을 가리고**, 질문과 번호 붙인 문단만으로 질문이 요구하는 대상을 단계별로 다시 도출한다. 인용은 양끝의 따옴표류(`" ' “ ” ‘ ’ 「 」`)와 공백을 벗긴 뒤, 말줄임표(`...`, `…`, `[...]`)로 나눈 각 조각을 지정 문단과 대조한다. 기존 NFKC·casefold·공백 정규화를 그대로 적용하며, 빈 조각을 제외한 모든 조각이 문단에 부분 문자열로 있으면 해당 단계를 찾은 것으로 본다. 남는 조각이 없거나 문단 번호가 범위 밖이면 못 찾은 단계다. 모든 단계를 대조하여 `quote_count`에 단계 수, `quote_missing`에 못 찾은 단계 수를 기록하고, 인용이 어긋나도 비교 계산과 답 일치 검사를 끝까지 진행한다.

비교 질문은 모델이 문단에 적힌 수·날짜 또는 from/to 재료만 추출하고, 코드가 차이와 max/min 승자를 계산한다. 날짜 구간은 일수 차이며, 연도·월까지만 있는 날짜는 해당 기간 첫날로 해석한다. 승자가 있으면 모델의 final_answer 대신 그 이름을 도출 답으로 쓴다. 도출 답과 B의 답을 정규화하여 같거나 비어 있지 않은 토큰 집합이 다른 쪽에 포함되면 문자열 일치로 본다. 문자열이 다르면 기본적으로 별도 동치 프롬프트로 같은 대상을 가리키는지 확인하며, 생성자 `equivalence=False`로 이 호출을 끌 수 있다.

기본값인 `require_quotes=True`는 답이 일치하고 모든 단계의 인용이 찾아져야 TRUE(`derivation_agrees`)다. 답이 일치해도 인용이 빠졌으면 UNKNOWN(`quote_not_found`)이다. `--derivation-no-require-quotes` 또는 생성자 `require_quotes=False`는 인용 대조와 기록을 유지하면서 답 일치만으로 TRUE를 허용한다. 실행 meta의 `derivation_require_quotes`에 이 설정을 bool로 기록한다. 답 불일치(`derivation_mismatch`), 비교 동률(`comparison_tie`), 답 없음(`derivation_no_answer`), 형식 오류(`judge_format_error`), 요청 오류(`judge_request_error`)는 인용 결과보다 우선하여 보류한다. 근거 없음·빈 질문 또는 답은 호출 없이 `no_evidence`·`not_a_claim`이다. FALSE는 내지 않는다.

재도출 응답의 JSON 해석이 `ValueError` 계열로 실패했을 때만 닫는 괄호 순서 복구를 한 번 시도한다. 문자열 값의 닫는 `"` 바로 뒤에 `]`·`}`가 오고 그 뒤에 `,`와 `"comparison"` 키가 오는 자리가 정확히 한 곳이면 `]}`를 `}]`로 바꾼다(사이 공백 허용). 이스케이프된 따옴표를 고려해 문자열 안의 글자는 보존하며, 코드펜스로 감싼 응답과 캐시된 원문에도 같은 규칙을 적용한다. 다시 JSON을 해석하지 못하면 원래 형식 오류를 유지하고, 해석에 성공해도 기존 스키마 검증을 그대로 적용한다. 다른 형식 오류는 복구하지 않는다. 복구하여 JSON 해석에 성공하면 판정 meta와 공개 결과 행의 derivation 관문 기록에 `format_repaired: true`를 남기며, 복구하지 않았으면 `false`다.

`--gate-cache <JSONL 경로>`는 llm-raw·consensus의 LLM 판정자·condition·derivation의 두 호출에 공통으로 적용하는 선택형 관문 응답 캐시다. 생략하면 관문을 그대로 재실행한다. 키는 관문 모델 식별자·messages 전체 JSON·completion 옵션 JSON의 해시이고, 파일에는 키와 원문 응답 문자열만 추가한다. 질문·문단을 별도 필드로 저장하지 않으며 요청 예외는 캐시하지 않는다. 같은 키의 마지막 유효 행이 이기고 깨진 행은 무시한다. 생성 캐시와 파일·키를 분리하며, 생성 캐시와 같은 경로 제한으로 결과 폴더와 저장소 `.pytest_tmp/` 및 이를 가리키는 심볼릭 링크를 거부한다. 응답 원문이 들어 있으므로 공개 결과와 함께 배포하지 않는다. 적중하면 모델 요청 없이 문자열을 재사용하며, 판정기의 `model_calls`는 논리적 호출 수를 유지한다. 결과별 meta의 `gate_cache_hits`는 해당 문맥에서 실제 재사용한 응답 수이며, 캐시 미사용이면 0이다. sentence 복사는 적중 수에 더하지 않는다. 결과에 서버 주소·캐시 경로는 저장하지 않는다.

`QuestionDerivationJudge.judge_answer(question, answer, evidences)`는 `Cure.check`에 연결하지 않는다. condition과 같은 문단 호출·sentence 비용 없는 복사 규칙과 관문 전용 클라이언트 옵션을 사용한다. 선택 시 `meta.prompt_hashes`에 `derivation`·`answer_equivalence`를 기록한다. 관문 meta에는 사유 코드·호출 수·단계 수·인용 개수와 플래그만 남긴다. 공개 행의 `gates.derivation.passage`에는 기존 필드와 `comparison_used`·`comparison_overrode`·`string_agree`·`model_agree`·`quote_count`·`quote_missing`을 기록하며 재채점에서도 보존한다. 새 meta·인용 개수 필드가 없는 옛 결과도 검증·재채점할 수 있다. 질문·도출 과정·인용·응답 원문은 공개 결과에 저장하지 않는다.

```sh
PYTHONPATH=src "$PYTHON" -m eval.external.run_threeway --data-root "$DATA_ROOT" --sample "$SAMPLE" --context all --gates derivation --llm-base-url "$HCURE_LLM_BASE_URL" --llm-model "$HCURE_LLM_MODEL" --gate-llm-base-url "$GATE_LLM_BASE_URL" --gate-llm-model "$GATE_LLM_MODEL" --cache "$GENERATION_CACHE" --gate-cache "$GATE_CACHE" --derivation-no-require-quotes --tag "$RUN_TAG"
```

### 결정적 채점과 지표

세 갈래에 동일한 문자열 채점을 적용한다. SQuAD 방식으로 소문자화·ASCII 구두점 제거·a/an/the 제거·공백 정리를 수행한다. 정규화 answer가 비어 있거나 unknown이면 `model_abstain`이다. 정답이 yes/no면 answer의 **첫 토큰**이 정답과 같을 때만 맞는다. 그 외에는 정규화한 정답이 answer 안에 토큰 경계로 포함되거나, 비어 있지 않은 answer가 정답 안에 토큰 경계로 포함되면 맞는다. 부분 단어 일치는 인정하지 않는다.

행에는 A·B의 `correct`, `wrong`, `model_abstain`과, C의 같은 분류 또는 `gate_withheld_correct`, `gate_withheld_wrong`을 기록한다. C가 보류한 답의 정오도 **동일한 B 답의 채점**을 따른다. 문항 ID가 유지되므로 A 대 B, B 대 C의 짝지은 분석이 가능하다.

조건·갈래·관문·근거 단위별로 다음을 계산한다. N은 실행 문항 수이고 아래 B와 C는 항상 같은 조건의 결과다. 분모가 0이면 null이다.

| 지표 | 정의 |
|---|---|
| 건수 | correct, wrong, model_abstain, gate_withheld_correct, gate_withheld_wrong, format_error |
| delivered | correct + wrong |
| wrong_rate_all | wrong / N |
| wrong_rate_delivered | wrong / delivered |
| answer_rate | delivered / N |
| wrong_reduction (C) | 1 − wrong_C / wrong_B |
| correct_retention (C) | correct_C / correct_B |
| gate_precision (C) | gate_withheld_wrong / (gate_withheld_correct + gate_withheld_wrong) |
| gate_recall (C) | gate_withheld_wrong / wrong_B |

`format_error`는 형식 오류가 난 문항 수다. C는 B 생성 또는 해당 관문에 형식 오류가 있으면 그 문항을 한 번 센다. `model_errors`는 요청·형식 오류가 난 문항 수다. 생성·관문 호출 수와 평균 시간을 문항 단위로 분리한다. 호출 수는 completion 시도와 NLI forward 배치 시도의 합이며 실패한 시도도 센다. 생성 시간은 completion·파싱, 관문 시간은 판정 호출을 포함한다. 데이터 읽기·색인 생성·클라이언트 초기화·문장 준비·지표 계산·결과 및 캐시 저장은 제외한다. C의 비용 지표는 B 생성 비용을 상속하고 관문 비용을 더한 값이며, C가 실제로 생성기를 다시 호출했다는 의미는 아니다. 캐시를 섞은 실행의 평균 시간·호출 수는 새로 생성한 실행과 직접 비교하지 않는다.

전부 보류하여 오답을 없애는 결과를 구분하기 위해 **동일한 보류 건수의 무작위 기준선**을 반드시 함께 낸다. B가 전달한 답 중 C의 관문 보류 수와 정확히 같은 수를 비복원 무작위로 보류한다. 남는 오답 기대값은 `wrong_B × (1 − 관문보류수 / delivered_B)`다. 시드 13으로 1000회 모의한 남는 오답 수의 95% 구간을 `simulation_interval_95`로 기록한다. 실제 C 오답 수가 그 구간 하한보다 **엄격히 작을 때** `better_than_random=true`다. 이 표시는 여러 관문·조건 비교의 다중검정을 보정한 통계적 유의성 검정은 아니다.

`wrong_rate_all`, `wrong_reduction`, `correct_retention`의 95% 신뢰구간은 문항 단위 복원 추출 1000회·시드 13의 percentile bootstrap이다. 같은 반복의 문항 인덱스를 A·B·모든 C에 함께 적용한다. 분모가 0인 반복은 그 지표에서 제외하고 유효 반복이 없으면 구간도 null이다. 무작위 보류의 모의 구간과 bootstrap 신뢰구간은 구분한다.

### 실행·공개 결과

데이터·모델·호환 서버를 이미 준비한 환경에서 실행한다. 실행기는 설치·다운로드·서버 기동을 수행하지 않는다. 인증키는 기존 `HCURE_LLM_API_KEY`를 쓰며 모델명·주소는 인자 또는 환경변수로 받는다.

```sh
PYTHONPATH=src "$PYTHON" -m eval.external.sample --dataset halueval_qa_full --split data --data-root "$DATA_ROOT" --n 300 --seed 13
PYTHONPATH=src "$PYTHON" -m eval.external.run_threeway --data-root "$DATA_ROOT" \
  --sample eval/external/samples/halueval_qa_full_data_seed13_n300.json \
  --context all --k 3 --gates structural,llm-raw,nli,consensus --evidence-unit both \
  --llm-base-url "$HCURE_LLM_BASE_URL" --llm-model "$HCURE_LLM_MODEL" --nli-model-path "$NLI_MODEL"
```

단일 조건은 `--context gold|retrieved|missing`, 실행 문항 제한은 `--limit N`으로 지정한다. 기본 결과는 `eval/results/threeway/<safe-model>_halueval_qa_full_<context>_k<k>.json`이다. `--tag`에 ASCII 영숫자·밑줄·하이픈으로 된 비어 있지 않은 꼬리표를 주면 `<safe-model>_halueval_qa_full_<context>_k<k>_<tag>.json`으로 저장한다. 파일이 있으면 모델 실행 전에 거부하고 저장 시에도 배타적 생성으로 덮어쓰기를 거부한다. 다른 관문·문턱·근거 단위로 재실행할 때는 기존 결과를 보존할 새 `--tag` 또는 `--output`을 지정한다. `--output`은 단일 조건에서 사용하며 all은 기본 위치에 조건별 파일을 만든다. 명시한 `--output` 파일명에는 꼬리표를 추가하지 않는다. 생성 캐시는 계속 재사용할 수 있다. 100문항마다 stderr에 진행을 표시한다.

meta에는 데이터셋·split·표본 파일명·n·seed·k·모델 식별자·NLI 폴더 최하위 이름·문턱·프롬프트 해시·도구 버전·조건·관문·근거 단위를 둔다. 행에는 공개 ID·조건·갈래별 분류·관문별 3값 판정·허용 사유 코드·호출/오류/시간·검색 적중 여부만 둔다. **질문·문단·생성 답·정답·프롬프트·원시 응답·오류 메시지·서버 URL·키·절대 경로는 결과에 저장하지 않는다.** 저장 직전 모든 계층의 필드와 값 형식을 검증한다.

### 동치 재채점

문자열 채점은 같은 대상을 가리키는 약칭·이름의 생략이나 단복수·숫자·단위 표기 차이도 오답으로 셀 수 있다. `rescore_threeway`는 기존 결과와 생성 캐시에서 답을 복원하고, closed·rag에서 문자열 분류가 `wrong`인 답에만 별도 모델로 동치 여부를 묻는다. 질문·기준 정답·후보 답을 데이터로 전달하며 문단은 주지 않는다. 같은 대상·같은 값이면 허용하되 다른 대상·값·종류의 답, 모순되는 설명, 판단할 수 없는 경우는 오답을 유지한다. `correct`와 `model_abstain`은 그대로 둔다.

먼저 표본과 원본 체크섬, 생성 프롬프트 해시, 모든 답의 캐시 존재 및 문자열 분류 일치를 확인한다. 캐시 누락이나 결과와의 불일치가 있으면 생성이나 채점을 시작하지 않고 중단한다. **채점 모델 식별자는 모든 입력 결과의 생성 모델 식별자와 달라야 한다.** 실제로 다른 모델을 지정할 책임은 실행자에게 있으며 같은 모델의 별도 별칭까지 탐지하지는 못한다. 생성·검색 조건별 답·관문 판정은 다시 실행하지 않는다. 동치로 인정한 답은 `correct`로 바꾸고 같은 RAG 답을 공유하는 관문 분류도 기존 TRUE/보류 규칙으로 갱신한다. 관문 판정·사유 코드·호출 수·시간은 보존하며, bootstrap과 무작위 보류를 포함한 기존 지표를 다시 계산한다.

모델과 호환 서버가 준비된 별도 실행 환경에서 다음 명령을 사용한다. 아래 변수는 실행자가 지정하며 이 도구는 서버 기동·설치·다운로드를 하지 않는다.

```sh
PYTHONPATH=src "$PYTHON" -m eval.external.rescore_threeway \
  --result "$RESULT_GOLD" "$RESULT_RETRIEVED" "$RESULT_MISSING" \
  --data-root "$DATA_ROOT" --sample "$SAMPLE" --cache "$GENERATION_CACHE" \
  --grader-base-url "$GRADER_BASE_URL" --grader-model "$GRADER_MODEL" \
  --grade-cache .cache/threeway/equivalence/grades.jsonl \
  --audit-out .cache/threeway/equivalence/audit.jsonl
```

`--result`는 여러 파일을 받으며 반복 지정도 가능하다. condition 관문과 `--tag` 꼬리표가 붙은 결과도 그대로 재채점한다. `--grader-timeout`은 생략하면 기존 클라이언트와 같은 기본 제한 시간을 사용한다. 결과는 입력과 같은 폴더의 `<기존 이름>_graded.json`에 배타적으로 생성하여 덮어쓰기를 거부한다. meta에 `scoring: "string+equivalence"`, `grader_model`, `grader_prompt_hash`, 갈래별 `regraded: {asked, flipped, errors}`를 추가하고, 각 closed·rag에 원래 분류인 `classification_string`을 남긴다. `asked`는 캐시를 포함해 동치 판정을 조회한 wrong 답 개수이며 실제 요청 수가 아니다. `flipped`는 정답 전환 수, `errors`는 형식·요청 오류 수이며 캐시된 오류도 포함한다. 공개 결과에는 여전히 원문·주소·절대 경로를 저장하지 않는다.

채점 캐시 기본 경로는 저장소 루트의 `.cache/threeway/grade_<safe-grader>.jsonl`이며 결과 폴더와 `.pytest_tmp/`에는 둘 수 없다. 키는 채점 모델·실제 프롬프트·질문·정답·후보 답·completion 옵션을 해시하여 만든다. 캐시에는 해시와 동치 여부·오류 여부의 bool만 저장한다. 여러 조건에서 공유하는 closed 답은 한 번만 묻고 다음 실행에서도 캐시를 재사용한다. 형식 오류와 요청 오류는 동치 false로 저장하여 오답을 유지하고 오류 수에 포함한다. 재시도하려면 별도의 새 `--grade-cache`를 지정한다.

`--audit-out`은 선택 사항이다. 재채점 대상의 질문·기준 정답·후보 답·동치 여부를 JSONL로 내보내며 캐시 적중 항목도 포함한다. 원문이 들어 있으므로 저장소 안에서는 `.cache/` 하위 파일만 허용하며 저장소 밖 경로도 허용한다. 어느 경우든 `results` 폴더, 입력 결과가 있는 폴더 및 저장소의 `.pytest_tmp/` 안은 거부하고 기존 파일은 덮어쓰지 않는다. 이 파일과 생성 캐시는 저장소나 공개 결과에 올리지 않는다.

동치 채점 모델도 오판할 수 있으므로 **사람의 표본 대조가 필요하다**. 특히 원래 문자열 `correct`에 섞인 오답은 이 절차가 찾아내지 못한다. 재채점 결과는 채점 모델·프롬프트와 함께 해석하며 실제 동치 판정의 정확도는 가짜 클라이언트 시험만으로 확인할 수 없다.

### 실측 결과 (2026-12-14, 300문항)

생성 모델 gemma3 12b, 채점 모델 gemma3 27b(문자열 채점이 오답으로 본 답만 동치 재채점), NLI는 다국어 mDeBERTa-v3 문턱 0.5, 검색 상위 3개(정답 문단 적중 94.7%). 원시 결과는 `eval/results/threeway/*_graded.json`이다.

| 문맥 조건 | 갈래 | 정답 | 오답 | 모델 스스로 보류 |
|---|---|---:|---:|---:|
| 없음 | 모델 단독 | 106 | 164 | 30 |
| 정답 문단 | RAG | 269 | 16 | 15 |
| 검색 | RAG | 253 | 23 | 24 |
| 정답 문단 제거 | RAG | 38 | 50 | 212 |

RAG 답에 관문을 씌운 결과(근거 단위 = 문단). "무작위"는 같은 건수를 무작위로 보류했을 때 남는 오답의 기대값과 95% 모의 구간이다.

| 문맥 조건 | 관문 | 남은 정답 | 남은 오답 | 무작위 기대(구간) |
|---|---|---:|---:|---|
| 정답 문단 | LLM 단독 판정 | 266 | 16 | 15.8 (15–16) |
| 정답 문단 | NLI | 234 | 13 | 13.9 (11–16) |
| 정답 문단 | 합의(LLM+NLI) | 197 | 11 | 11.7 (8–15) |
| 검색 | LLM 단독 판정 | 248 | 21 | 22.4 (21–23) |
| 검색 | NLI | 172 | 19 | 15.9 (12–20) |
| 검색 | 합의(LLM+NLI) | 144 | 15 | 13.2 (9–18) |
| 정답 문단 제거 | LLM 단독 판정 | 33 | 42 | 42.6 (39–46) |
| 정답 문단 제거 | NLI | 22 | 28 | 28.4 (24–33) |
| 정답 문단 제거 | 합의(LLM+NLI) | 17 | 16 | 18.8 (15–23) |

- 구조 판정기(모델 없음)는 세 조건 모두에서 거의 전부 보류했다(문단 단위 통과 0건, 문장 단위 통과 7~10건).
- **어떤 관문도 같은 건수의 무작위 보류보다 오답을 더 줄이지 못했다.** 오답이 줄어든 만큼 정답도 같은 비율로 줄었다.
- 오답을 가장 크게 줄인 것은 관문이 아니라 근거 제공 자체다(모델 단독 164건 → RAG 16~23건).
- 근거가 없을 때는 모델이 300건 중 212건을 스스로 보류했다. 그래도 나간 88건 중 합의 관문은 55건을, 근거가 있는 조건의 정답 269건 중에서는 72건을 보류했다. 관문은 "근거가 있는가"는 어느 정도 가르지만 "답이 맞는가"는 가르지 못한다.
- 모델 응답 형식 오류는 전체 실행에서 1건이었다.

채점 대조: 채점 모델의 판정 282건(중복 제외) 중 정답 처리 45건, 오답 유지 45건을 뽑아 채점 모델과 다른 검토 모델이 원문과 대조했다(사람 검수 아님). 오답 유지 45건은 모두 실제 오답이었고, 정답 처리 45건 중 약 10건은 실제로는 오답이었다(예: 기준 "twenty-first"에 답 "25"). 따라서 표의 오답 수는 실제보다 조금 적다. 이 오차를 감안해도 관문과 무작위 보류의 차이는 구간 안에 있다.

### 조건 대조 관문 실측 (2026-12-14)

같은 조건(생성 gemma3 12b, 채점 gemma3 27b 동치 재채점, 검색 상위 3개)에서 `condition` 관문을 쟀다. 표본 A는 원인 분석에 쓴 시드 13 표본(탐색용 임시 스크립트, 같은 프롬프트), 표본 B는 분석에 쓰지 않은 시드 14 표본(정식 구현, `*_s14_graded.json`)이다. 두 표본에 겹치는 문항이 있을 수 있다.

| 표본 | 문맥 조건 | 정답 | 오답 | 무작위 보류 기대(구간) |
|---|---|---:|---:|---|
| A | 검색 | 253 → 221 | 23 → 14 | 19.6 (16–23) |
| B | 검색 | 260 → 235 | 20 → 12 | 17.6 (15–20) |
| A | 정답 문단 제거 | 38 → 19 | 50 → 12 | 17.6 (13–22) |
| B | 정답 문단 제거 | 40 → 22 | 64 → 22 | 27.1 (23–32) |
| A | 정답 문단 | 269 → 235 | 16 → 14 | 14.0 (11–16) |
| B | 정답 문단 | 279 → 247 | 8 → 6 | 7.1 (5–8) |

- 검색·정답 문단 제거 조건에서는 두 표본 모두 남은 오답이 무작위 보류 구간 아래다. 정답 문단 조건에서는 두 표본 모두 차이가 없다.
- 표본 B의 같은 답에서 NLI는 검색 정답 201·오답 15(무작위 15.4), 합의는 정답 168·오답 13(무작위 12.9)이었다. 조건 대조는 오답을 비슷하게 남기면서 정답을 더 많이 남겼다(235).
- 표본 B의 정답 문단 제거 조건에서는 NLI도 무작위보다 나았다(오답 64→39, 무작위 44.3, 구간 40–49). 표본 A에서는 그렇지 않았으므로 일관된 결과가 아니다.
- 정식 구현은 응답 스키마가 어긋나면 UNKNOWN으로 둔다. 표본 B에서 조건당 10~12건(답한 문항의 약 4%)이 형식 오류로 보류됐다.
- 오답 수가 8~64건이라 구간이 넓다. 다른 데이터에서는 재지 않았다.

#### 판정 모델을 바꾼 실측 (같은 답, 판정만 gemma3 27b)

같은 생성 답을 두고 `--gate-llm-model gemma3:27b`로 판정만 바꿨다(`*_c27s13_graded.json`, `*_c27s14_graded.json`). 아래는 두 표본을 합친 남은 오답이고, 괄호는 표본별로 같은 수를 무작위 보류한 모의 5,000회의 기대값과 95% 구간이다.

| 문맥 조건 | 관문 전 오답 | 12b 판정 뒤 | 27b 판정 뒤 |
|---|---:|---|---|
| 검색 | 43 | 26 (37.3, 33–41) | 31 (38.9, 35–42) |
| 정답 문단 제거 | 114 | 34 (44.6, 38–51) | 34 (42.6, 36–49) |
| 정답 문단 | 24 | 20 (21.0, 18–24) | 24 (21.9, 19–24) |

- 검색·정답 문단 제거 조건은 합산하면 두 판정 모델 모두 무작위 보류 구간 아래다. 표본 하나(300문항)로는 27b 판정이 구간 안에 드는 경우가 있었다(표본 A 검색 18건, 구간 18–23; 표본 B 정답 문단 제거 20건, 구간 18–27).
- 정답 문단 조건은 두 모델 모두 차이가 없다. 27b 판정은 오답 24건을 하나도 보류하지 않았다.
- 27b 판정이 오답을 더 걸러내지는 않았다. 검색 조건 정답은 513건 중 12b 판정 456건, 27b 판정 472건이 남았다. 형식 오류는 27b가 조건당 0~6건, 판정 시간은 문항당 약 7초(12b 약 3초)였다.

### 독립 재도출 관문 실측 (2026-12-14)

같은 생성 답(gemma3 12b)에 `derivation` 관문(판정 gemma3 12b, 인용 요구)을 적용했다(`*_d2s13_graded.json`, `*_d2s14_graded.json`). 두 표본 합산이고, 괄호는 표본별로 같은 수를 무작위 보류한 모의 5,000회의 남은 오답 기대값과 95% 구간이다. "둘 다"는 `condition`과 `derivation`을 모두 통과한 답만 전달한 경우다.

| 문맥 조건 | 관문 전 정답/오답 | 조건 대조 | 재도출 | 둘 다 |
|---|---|---|---|---|
| 정답 문단 | 548 / 24 | 484 / 20 (21.2, 18–24) | 481 / 13 (20.6, 17–24) | 425 / 12 (18.2, 14–22) |
| 검색 | 513 / 43 | 456 / 26 (37.2, 33–41) | 451 / 21 (36.4, 32–41) | 406 / 13 (32.3, 27–37) |
| 정답 문단 제거 | 78 / 114 | 41 / 35 (45.2, 39–52) | 54 / 68 (72.5, 66–79) | 29 / 23 (31.0, 25–37) |

- 정답 문단 조건에서 재도출은 무작위 보류 구간 아래다. 조건 대조는 이 조건에서 차이가 없었다.
- 정답 문단 제거 조건에서 재도출 단독은 무작위 보류와 구분되지 않는다. 주어진 문단에서 같은 오답이 다시 도출되기 때문으로 보인다.
- 답이 일치했지만 인용이 문단에 없던 경우의 오답 비율은 검색 조건에서 46건 중 10건, 인용이 모두 있던 경우는 472건 중 21건이었다. 인용 요구를 끄면 검색 조건은 487 / 31이 된다.
- 첫 구현은 인용을 통째로만 대조해 정답 문단 조건의 정답이 418건만 남았다. 말줄임표로 이은 인용을 조각별로 대조하도록 고친 뒤 같은 두 표본으로 다시 잰 값이 위 표다. 규칙을 고친 표본으로 다시 쟀으므로 새 표본 확인이 필요하다.
- 정답 문단 조건의 오답 24건을 검토 모델이 원문과 대조했을 때(사람 검수 아님) 약 8건은 벤치마크 정답 표기가 틀렸거나 답이 사실상 맞는 경우였다.
- 형식 오류는 조건당 13~14건이었다. 판정 모델은 생성과 같은 모델이다. 다른 데이터·다른 판정 모델에서는 재지 않았다.

#### 새 표본 확인 (2026-12-15, 시드 15 표본 300문항)

관문 규칙을 고칠 때 보지 않은 표본에서 생성부터 다시 했다(`*_s15_graded.json`). 앞의 두 표본과 19문항이 겹친다. 겹친 문항을 뺀 281문항 결과도 방향이 같았다.

| 문맥 조건 | 관문 전 정답/오답 | 조건 대조 | 재도출 | 둘 다 |
|---|---|---|---|---|
| 정답 문단 | 259 / 20 | 225 / 15 (17.2, 14–20) | 238 / 10 (17.8, 15–20) | 209 / 8 (15.5, 12–19) |
| 검색 | 250 / 27 | 220 / 18 (23.2, 20–26) | 220 / 15 (22.9, 19–26) | 196 / 11 (20.2, 16–24) |
| 정답 문단 제거 | 38 / 60 | 15 / 16 (18.9, 15–23) | 25 / 34 (36.1, 32–41) | 13 / 8 (12.9, 9–17) |

- 재도출은 정답 문단·검색 조건에서 새 표본에서도 무작위 보류 구간 아래다. 정답 문단 제거 조건에서는 여전히 구분되지 않는다.
- 조건 대조는 이 표본의 정답 문단 제거 조건에서 구간 안이다(16건, 구간 15–23). 300문항 표본 하나로는 이 관문의 효과가 구간 안에 드는 경우가 있다.
- 모델 단독은 정답 92·오답 168·답 안 함 40이었다.

#### 다른 데이터 확인 (2026-12-15, SQuAD v2·KorQuAD v1 검증 분할 각 300문항)

답할 수 있는 문항만 시드 13으로 300개씩 뽑아 같은 절차로 쟀다(생성·판정 gemma3 12b, 동치 재채점 gemma3 27b, `*_squad_v2_*_s13_graded.json`, `*_korquad_v1_*_s13_graded.json`). 두 데이터는 질문마다 문단이 하나다. 괄호는 무작위 보류 기대 오답과 95% 구간이다.

SQuAD v2 (영어). 모델 단독은 정답 77·오답 163·답 안 함 60, 검색 적중률은 90.7%였다.

| 문맥 조건 | 관문 전 정답/오답 | 조건 대조 | 재도출 | 둘 다 |
|---|---|---|---|---|
| 정답 문단 | 282 / 13 | 272 / 10 (12.4, 11–13) | 260 / 5 (11.7, 9–13) | 251 / 4 (11.2, 9–13) |
| 검색 | 257 / 23 | 253 / 18 (22.3, 20–23) | 238 / 11 (20.4, 17–23) | 234 / 8 (19.8, 16–23) |
| 정답 문단 제거 | 29 / 81 | 26 / 68 (69.2, 66–73) | 23 / 59 (60.4, 56–65) | 22 / 50 (53.1, 49–57) |

KorQuAD v1 (한국어). 모델 단독은 정답 59·오답 140·답 안 함 101, 검색 적중률은 96.7%였다.

| 문맥 조건 | 관문 전 정답/오답 | 조건 대조 | 재도출 | 둘 다 |
|---|---|---|---|---|
| 정답 문단 | 283 / 14 | 268 / 12 (13.2, 11–14) | 246 / 10 (12.1, 9–14) | 231 / 9 (11.3, 8–14) |
| 검색 | 270 / 17 | 253 / 13 (15.8, 13–17) | 227 / 13 (14.2, 11–17) | 218 / 12 (13.6, 10–16) |
| 정답 문단 제거 | 34 / 49 | 27 / 35 (36.6, 33–41) | 24 / 25 (28.9, 25–33) | 19 / 21 (23.6, 19–28) |

- SQuAD v2에서는 재도출이 정답 문단·검색 조건에서 무작위 보류 구간 아래다. 정답 문단 제거 조건에서는 두 관문 모두 구간 안이다.
- KorQuAD v1에서는 어느 조건에서도 두 관문이 무작위 보류와 구분되지 않는다. 정답 문단 조건의 오답 14건 중 10건은 판정 모델이 답을 보지 않고 다시 풀어도 같은 오답을 냈다. 생성과 판정이 같은 모델이라는 점이 원인인지는 이 측정만으로 알 수 없다.
- 따라서 재도출 관문의 효과는 영어 두 데이터에서만 확인됐고, 한국어 데이터에서는 확인되지 않았다.

#### 판정 모델만 바꾼 재도출 (2026-12-15, 같은 답, 재도출 판정만 gemma3 27b)

같은 두 표본·같은 생성 답에 재도출 판정 모델만 gemma3 27b로 바꿨다(`*_d27rs13_graded.json`). 27b는 재도출 응답 1,337개 중 182개에서 step 객체와 배열을 닫는 순서를 뒤바꿔 썼다. 처음 실행(`*_d27s13_graded.json`)은 이를 형식 오류로 보류했고, 아래 수치는 그 한 가지 모양만 복구하는 규칙을 넣은 뒤 저장된 응답으로 다시 계산한 것이다. 복구 규칙은 이 결과를 본 뒤에 추가했다. 복구 전후로 통과한 오답 수는 SQuAD 정답 문단 조건에서 4→5로 한 건 달라졌고 나머지 조건은 같다.

| 데이터·문맥 조건 | 관문 전 정답/오답 | 재도출 (12b 판정) | 재도출 (27b 판정) | 조건 대조 + 재도출 27b |
|---|---|---|---|---|
| SQuAD v2 정답 문단 | 282 / 13 | 260 / 5 (11.7, 9–13) | 268 / 5 (12.0, 10–13) | 261 / 4 (11.7, 9–13) |
| SQuAD v2 검색 | 257 / 23 | 238 / 11 (20.5, 17–23) | 241 / 16 (21.1, 18–23) | 239 / 13 (20.7, 18–23) |
| SQuAD v2 정답 문단 제거 | 29 / 81 | 23 / 59 (60.4, 57–64) | 26 / 61 (64.1, 61–68) | 24 / 53 (56.6, 53–61) |
| KorQuAD v1 정답 문단 | 283 / 14 | 246 / 10 (12.1, 9–14) | 254 / 7 (12.3, 10–14) | 240 / 6 (11.6, 9–14) |
| KorQuAD v1 검색 | 270 / 17 | 227 / 13 (14.2, 11–17) | 238 / 9 (14.6, 12–17) | 225 / 8 (13.8, 11–16) |
| KorQuAD v1 정답 문단 제거 | 34 / 49 | 24 / 25 (29.0, 25–33) | 28 / 26 (31.8, 28–36) | 23 / 21 (25.9, 22–30) |

- KorQuAD v1에서는 판정을 27b로 바꾸자 정답 문단·검색 조건의 남은 오답이 무작위 보류 구간 아래로 내려갔다(7건, 9건). 12b 판정에서는 구간 안이었다.
- SQuAD v2 검색 조건에서는 27b 판정이 12b 판정보다 오답을 덜 걸렀다(16건 대 11건). 둘 다 구간 아래다.
- 판정 모델이 클수록 낫다고 할 수는 없다. 이 측정에서 확인된 것은 한국어 표본에서 생성과 다른 판정 모델을 썼을 때 재도출이 무작위 보류와 구분됐다는 것까지다. 표본은 데이터당 300문항 하나다.
- 27b 판정은 측정 장비(Apple M5 Max, Ollama)에서 문항당 약 40초가 걸렸다(12b는 5~6초).

#### KorQuAD v1 새 표본 확인 (2026-12-15, 시드 14 표본 300문항)

복구 규칙을 넣은 뒤 보지 않은 표본에서 생성부터 다시 했다(`*_korquad_v1_*_s14_graded.json`, 27b 판정은 `*_d27s14_graded.json`). 시드 13 표본과 15문항이 겹치며, 겹친 문항을 뺀 285문항 결과도 방향이 같았다. 모델 단독은 정답 49·오답 128·답 안 함 123, 검색 적중률은 96%였다.

| 문맥 조건 | 관문 전 정답/오답 | 조건 대조 | 재도출 (12b 판정) | 재도출 (27b 판정) | 조건 대조 + 재도출 27b |
|---|---|---|---|---|---|
| 정답 문단 | 281 / 14 | 263 / 12 (13.1, 11–14) | 244 / 8 (11.9, 9–14) | 252 / 7 (12.3, 10–14) | 237 / 7 (11.6, 9–14) |
| 검색 | 267 / 19 | 250 / 16 (17.7, 15–19) | 221 / 12 (15.5, 12–18) | 222 / 8 (15.2, 12–18) | 207 / 7 (14.2, 10–18) |
| 정답 문단 제거 | 34 / 63 | 30 / 45 (48.7, 45–53) | 26 / 36 (40.3, 36–45) | 30 / 38 (44.1, 40–48) | 26 / 29 (35.7, 31–40) |

두 표본 합산(겹친 문항은 한 번만, 585문항, 표본별 층화 무작위 보류):

| 문맥 조건 | 관문 전 정답/오답 | 조건 대조 | 재도출 (12b 판정) | 재도출 (27b 판정) | 조건 대조 + 재도출 27b |
|---|---|---|---|---|---|
| 정답 문단 | 549 / 28 | 516 / 24 (26.2, 23–28) | 476 / 18 (24.0, 20–27) | 492 / 14 (24.6, 21–28) | 463 / 13 (23.1, 19–26) |
| 검색 | 522 / 36 | 488 / 29 (33.3, 30–36) | 434 / 25 (29.6, 25–34) | 446 / 17 (29.8, 25–34) | 418 / 15 (27.8, 23–32) |
| 정답 문단 제거 | 65 / 111 | 54 / 79 (83.9, 78–89) | 47 / 60 (67.6, 61–74) | 55 / 64 (75.2, 69–81) | 46 / 50 (60.7, 55–67) |

- 27b 판정 재도출은 새 표본에서도 세 조건 모두 무작위 보류 구간 아래다. 합산 검색 조건에서 오답 36건이 17건으로 줄고 정답은 522건 중 446건(85%)이 남았다.
- 12b 판정 재도출은 합산하면 정답 문단 조건에서 구간 아래(18건, 구간 20–27), 검색 조건에서는 구간 아래쪽 경계(25건, 구간 25–34)다. 시드 13 표본 하나에서는 구분되지 않았다.
- 조건 대조 단독은 합산 검색 조건에서만 구간 아래다(29건, 구간 30–36).
- 판정 모델 비교는 KorQuAD v1 두 표본과 SQuAD v2 한 표본에서만 했다. 생성 모델은 gemma3 12b 하나다.

#### 스키마 지정 출력 (2026-12-16, 같은 답, 재도출 판정 gemma3 27b)

재도출 요청에 JSON 스키마를 붙여(`--derivation-structured-output`, OpenAI 호환 `response_format`) 판정 모델이 정해진 형식 밖으로 나가지 못하게 한 실행입니다. 생성 답과 채점은 앞의 27b 판정 실행과 같고 재도출 요청만 다릅니다. 칸은 관문 통과 뒤 맞는 답 / 틀린 답, 괄호는 형식 오류로 보류된 수입니다.

| 데이터 | 근거 조건 | 관문 전 | 스키마 없음 | 스키마 지정 | 무작위 보류 시 틀린 답 |
|---|---|---|---|---|---|
| KorQuAD v1 (두 표본 합산 585) | 정답 근거 | 549 / 28 | 492 / 14 | 515 / 16 | 25.8 (23–28) |
| KorQuAD v1 (두 표본 합산 585) | 검색 근거 | 522 / 36 | 446 / 17 | 486 / 17 | 32.5 (29–35) |
| KorQuAD v1 (두 표본 합산 585) | 근거 없음 | 65 / 111 | 55 / 64 | 58 / 69 | 80.1 (75–86) |
| SQuAD v2 (300) | 정답 근거 | 282 / 13 | 268 / 5 | 275 / 6 | 12.4 (11–13) |
| SQuAD v2 (300) | 검색 근거 | 257 / 23 | 241 / 16 | 249 / 16 | 21.8 (20–23) |
| SQuAD v2 (300) | 근거 없음 | 29 / 81 | 26 / 61 | 26 / 61 | 64.1 (61–68) |

- 검색 근거 조건에서 통과한 틀린 답 수는 그대로이고 보류된 맞는 답이 줄었습니다(KorQuAD 76 → 36, SQuAD 16 → 8).
- 형식 오류 보류는 표본별 300문항 × 3조건에서 KorQuAD 시드 13이 33 → 1, 시드 14가 39 → 0, SQuAD가 13 → 0이었습니다. 스키마는 코드 검사 전부(빈 문자열 금지·비교 값 종류 일치 등)를 표현하지 않으므로 형식 오류가 남을 수 있습니다.
- 정답 근거 조건과 근거 없음 조건에서는 통과한 틀린 답이 조금 늘어난 표본이 있습니다(KorQuAD 정답 근거 14 → 16, 근거 없음 64 → 69). 통과하는 답 전체가 늘어난 결과입니다.
- Ollama 0.40.21에서 잰 결과입니다. 다른 서버가 이 필드를 지키는지는 확인하지 않았습니다. 12b 판정에서는 재지 않았습니다.

### 한계

문자열 채점은 별칭·번역·표기 차이를 오답으로 셀 수 있고, 토큰 포함 규칙은 답에 불필요하거나 잘못된 설명이 섞여도 맞다고 셀 수 있다. statement와 answer의 의미적 일치도 별도 모델로 검증하지 않는다. 세 갈래에는 같은 규칙을 적용하지만 실제 사용자 답변 품질 전체를 측정하지는 않는다.

HaluEval QA에는 HotpotQA 유래 다단계 질문이 있어 문단 하나의 관계 판정과 질문의 전체 답 추론이 다를 수 있다. 모델이 학습 중 데이터를 보았을 가능성도 배제할 수 없다. missing은 지정 knowledge 문자열을 제거할 뿐, 다른 문단에 동등한 근거가 없음을 보장하지 않는다. 작은 표본과 문항 단위 bootstrap은 원문을 공유한 문항의 군집 의존성을 충분히 반영하지 못한다. 검색기는 BM25 하나뿐이며 k·토큰화·문장 분리·모델 입력 길이 제한·NLI 문턱에 따라 결과가 달라질 수 있다. 로컬 형식 시험은 실제 모델 성능·속도·오류율이나 운영 수용성을 입증하지 않는다. 실측 성능 주장은 후속 실행 결과로만 판단한다.

## 기존 방법과의 비교

측정 전에 고정한 [PROTOCOL_compare.md](PROTOCOL_compare.md)를 따른다. 아래는 외부 실행자를 위한 Bash 명령이다. 2026-12-18에 잰 결과는 [RESULTS_compare.md](RESULTS_compare.md)에 있다. 모델·데이터는 이미 있는 로컬 사본만 쓴다. `PYTHON`, `DATA_ROOT`, `SAMPLE_DIR`, `RESULT_DIR`, `GENERATION_CACHE`, `GRADE_CACHE`, `GATE_CACHE`, `NLI_MODEL_PATH`, `MINICHECK_MODEL_PATH`와 각 모델·서버 환경변수를 먼저 설정한다. 캐시 변수는 `.pytest_tmp`와 공개 결과 폴더 밖을 가리켜야 한다. `RESULT_DIR`에는 새 출력 위치를, 꼬리표 변수에는 서로 다른 ASCII 영숫자·밑줄·하이픈 값을 준다. 같은 이름이 있으면 중단하며 덮어쓰지 않는다.

기본 생성 모델은 `HCURE_LLM_MODEL`(계획의 gemma3 12b), 재도출 모델은 `GATE_LLM_MODEL`(gemma3 27b), 기본 채점 모델은 `GRADER_MODEL`(gemma3 27b)이다. `ALT_LLM_MODEL`에는 계획의 qwen2.5 7b, `ALT_GRADER_MODEL`에는 생성·기본 채점과 다른 계열의 로컬 모델 식별자를 설정한다. 각 식별자는 서버가 받는 정확한 이름을 사용한다. `HCURE_LLM_BASE_URL`, `GATE_LLM_BASE_URL`, `GRADER_BASE_URL`, `ALT_LLM_BASE_URL`, `ALT_GRADER_BASE_URL`은 해당 서버 주소다. `PRIMARY_GRADE_TAG`, `ALT_GRADE_TAG`는 두 채점 결과를 구분한다.

`minicheck`는 기존 MiniCheck Flan-T5-Large 채점기를 재사용하며 문단별 `(근거, 답 statement)` 지지 확률의 최댓값이 기본 문턱 0.5 이상이면 통과한다. 한국어 데이터에서는 요청 즉시 실패한다. torch·transformers는 실제 로컬 관문을 생성할 때만 불러온다.

기존 관문과 계획 사이에는 다음 차이가 남아 있다. NLI는 최대 함의 확률이 0.5 이상이어도 **다른 문단의 최대 모순 확률이 더 크면** 통과시키지 않는다. 따라서 계획의 단순 함의 문턱 규칙과 완전히 같지 않으며, 비교 결과에는 이 제한을 함께 적는다. `llm-raw`는 기본값에서는 생성과 같은 모델이지만 `--gate-llm-model`을 별도로 주면 그 모델을 쓴다. 아래 명령은 자기 점검을 생성 모델로, 재도출을 별도 모델로 나눠 호출한다. 두 기존 관문의 판정 코드는 변경하지 않았다.

새 공개 결과의 `generation_key`는 요청을, `answer_hash`는 파싱한 답·statement·형식 오류 여부를 해시한다. 질문·답 원문은 저장하지 않는다. 생성 캐시의 키와 기존 형식은 그대로이며, 모델 식별자도 키에 포함된다. 결과 파일명에는 생성 모델의 정리된 이름이 들어가고 meta에는 원래 식별자가 들어간다. 정리된 이름이 충돌하더라도 기존 출력 거부와 모델별 캐시 키로 혼합을 막는다. 명시적 출력 이름을 쓸 때는 아래처럼 생성 모델마다 다른 실행 꼬리표를 쓴다.

### (가) 기존 답에 기준 관문 돌리기

다음 함수를 한 번 정의한다. `cached`는 **전체 표본·두 조건의 캐시가 있는지 먼저 검사**하며 하나라도 없으면 생성·관문 호출 전에 실패한다. `new`는 확인 표본 또는 다른 생성 모델을 처음 생성할 때만 쓴다. 각 실행에서 closed는 문항당 한 번, RAG는 조건별 한 번 생성한다. 관문들은 동일한 RAG 답을 공유한다.

```bash
compare_sample() {
  local dataset="$1" sample="$2" run_tag="$3" mode="$4"
  local gates="nli,llm-raw" context
  local -a cached=()
  if [ "$dataset" != "korquad_v1" ]; then gates="nli,minicheck,llm-raw"; fi
  if [ "$mode" = "cached" ]; then cached=(--require-cached-generation); fi
  for context in gold retrieved; do
    PYTHONPATH=src "$PYTHON" -m eval.external.run_threeway \
      --dataset "$dataset" --data-root "$DATA_ROOT" --sample "$sample" \
      --context "$context" --k 3 --evidence-unit passage --gates "$gates" \
      --llm-base-url "$HCURE_LLM_BASE_URL" --llm-model "$HCURE_LLM_MODEL" \
      --nli-model-path "$NLI_MODEL_PATH" --nli-threshold 0.5 \
      --minicheck-model-path "$MINICHECK_MODEL_PATH" --minicheck-threshold 0.5 \
      --cache "$GENERATION_CACHE" "${cached[@]}" \
      --output "$RESULT_DIR/${run_tag}_${context}_baselines.json" || return
    PYTHONPATH=src "$PYTHON" -m eval.external.run_threeway \
      --dataset "$dataset" --data-root "$DATA_ROOT" --sample "$sample" \
      --context "$context" --k 3 --evidence-unit passage --gates derivation \
      --llm-base-url "$HCURE_LLM_BASE_URL" --llm-model "$HCURE_LLM_MODEL" \
      --gate-llm-base-url "$GATE_LLM_BASE_URL" --gate-llm-model "$GATE_LLM_MODEL" \
      --derivation-structured-output --cache "$GENERATION_CACHE" \
      --require-cached-generation --gate-cache "$GATE_CACHE" \
      --output "$RESULT_DIR/${run_tag}_${context}_derivation.json" || return
  done
  PYTHONPATH=src "$PYTHON" -m eval.external.rescore_threeway \
    --result "$RESULT_DIR/${run_tag}_gold_baselines.json" \
             "$RESULT_DIR/${run_tag}_retrieved_baselines.json" \
             "$RESULT_DIR/${run_tag}_gold_derivation.json" \
             "$RESULT_DIR/${run_tag}_retrieved_derivation.json" \
    --data-root "$DATA_ROOT" --sample "$sample" --cache "$GENERATION_CACHE" \
    --grader-base-url "$GRADER_BASE_URL" --grader-model "$GRADER_MODEL" \
    --grade-cache "$GRADE_CACHE" --tag "$PRIMARY_GRADE_TAG"
}

for seed in 13 14 15; do
  compare_sample halueval_qa_full \
    "$SAMPLE_DIR/halueval_qa_full_data_seed${seed}_n300.json" \
    "${PRIMARY_MODEL_TAG}_halueval_seed${seed}" cached || break
done
compare_sample squad_v2 "$SAMPLE_DIR/squad_v2_validation_seed13_n300.json" \
  "${PRIMARY_MODEL_TAG}_squad_seed13" cached
for seed in 13 14; do
  compare_sample korquad_v1 "$SAMPLE_DIR/korquad_v1_validation_seed${seed}_n300.json" \
    "${PRIMARY_MODEL_TAG}_korquad_seed${seed}" cached || break
done
```

`PRIMARY_MODEL_TAG`와 `ALT_MODEL_TAG`는 서로 다른 생성 모델용 꼬리표다. 개발 표본에 없는 캐시는 이 명령으로 채우지 않는다. 원래 생성 프롬프트·검색·k가 다르거나 요청 실패가 캐시에 남지 않았으면 캐시 필수 모드가 실패한다. 기존 graded 파일도 요약 입력으로 쓸 수 있으나, 해시가 없으면 같은 답인지 사후 증명할 수 없다고 표시한다.

### (나) 시드 16 확인 표본 만들기·생성·관문·채점

확인 표본은 SQuAD v2·KorQuAD v1 각각 300문항이다. 다음 표본 생성은 계획 고정 뒤 **한 번만**, 아직 해당 파일이 없을 때 실행한다. `sample`의 기존 출력 동작은 덮어쓰기를 허용하므로 명령 앞에서 존재를 검사한다. 개발과 확인 결과를 별도 꼬리표로 보존한다.

```bash
for dataset in squad_v2 korquad_v1; do
  sample="$SAMPLE_DIR/${dataset}_validation_seed16_n300.json"
  if [ -e "$sample" ] || [ -L "$sample" ]; then
    printf '%s\n' 'Confirmation sample already exists; reuse it without resampling.'
  else
    PYTHONPATH=src "$PYTHON" -m eval.external.sample \
      --dataset "$dataset" --split validation --data-root "$DATA_ROOT" \
      --seed 16 --n 300 --output "$sample" || break
  fi
  compare_sample "$dataset" "$sample" "${PRIMARY_MODEL_TAG}_${dataset}_seed16" new || break
done
```

### (다) 다른 생성 모델

같은 시드 16 표본과 문맥 조건을 사용하고 생성만 qwen2.5 7b로 바꾼다. 자기 점검도 자동으로 그 생성 모델을 따른다. 재도출·기본 채점 모델은 고정한다. 캐시 키 자체도 생성 모델을 구분하지만 별도 캐시 위치를 쓰면 관리하기 쉽다.

```bash
for dataset in squad_v2 korquad_v1; do
  HCURE_LLM_MODEL="$ALT_LLM_MODEL" HCURE_LLM_BASE_URL="$ALT_LLM_BASE_URL" \
  GENERATION_CACHE="$ALT_GENERATION_CACHE" \
    compare_sample "$dataset" "$SAMPLE_DIR/${dataset}_validation_seed16_n300.json" \
      "${ALT_MODEL_TAG}_${dataset}_seed16" new || break
done
```

### (라) 다른 채점 모델

다른 채점은 **같은 원본 string-scored 파일**을 읽는다. `_graded` 파일을 다시 채점하지 않는다. `--tag`가 없으면 기존처럼 `_graded.json`, 있으면 `_graded_<tag>.json`이다. 다음 묶음을 두 생성 모델·두 데이터셋에 반복한다. `MODEL_TAG`, `DATASET`, `GENERATION_CACHE`는 채점할 생성 결과에 맞춰 설정한다. 공유 `ALT_GRADE_CACHE`도 키에 채점 모델·실제 입력을 포함하여 혼합을 막는다.

```bash
RUN_TAG="${MODEL_TAG}_${DATASET}_seed16"
PYTHONPATH=src "$PYTHON" -m eval.external.rescore_threeway \
  --result "$RESULT_DIR/${RUN_TAG}_gold_baselines.json" \
           "$RESULT_DIR/${RUN_TAG}_retrieved_baselines.json" \
           "$RESULT_DIR/${RUN_TAG}_gold_derivation.json" \
           "$RESULT_DIR/${RUN_TAG}_retrieved_derivation.json" \
  --data-root "$DATA_ROOT" --sample "$SAMPLE_DIR/${DATASET}_validation_seed16_n300.json" \
  --cache "$GENERATION_CACHE" --grader-base-url "$ALT_GRADER_BASE_URL" \
  --grader-model "$ALT_GRADER_MODEL" --grade-cache "$ALT_GRADE_CACHE" --tag "$ALT_GRADE_TAG"
```

### (마) 요약과 채점 일치

요약에는 모델 호출이 없다. `--dev`와 `--confirm`은 여러 번 쓸 수 있고 각각 여러 파일을 받는다. 아래처럼 기본 채점 결과 전체를 넘긴다. 입력 파일은 같은 데이터·시드·생성 모델·문맥·k별로 문항 ID를 맞춘다. 그 그룹 안에서 문항 집합·확인 가능한 답 해시·생성 키·기본 채점 결과·중복 관문 판정이 다르면 실패한다. 채점 모델이 다르면 일반 관문 비교로 섞지 않고 별도 일치 도구를 쓴다.

```bash
PYTHONPATH=src "$PYTHON" -m eval.external.summarize_compare \
  --dev "$RESULT_DIR/${PRIMARY_MODEL_TAG}_halueval_seed"*"_graded_${PRIMARY_GRADE_TAG}.json" \
        "$RESULT_DIR/${PRIMARY_MODEL_TAG}_squad_seed13_"*"_graded_${PRIMARY_GRADE_TAG}.json" \
        "$RESULT_DIR/${PRIMARY_MODEL_TAG}_korquad_seed"*"_graded_${PRIMARY_GRADE_TAG}.json" \
  --confirm "$RESULT_DIR/${PRIMARY_MODEL_TAG}_squad_v2_seed16_"*"_graded_${PRIMARY_GRADE_TAG}.json" \
            "$RESULT_DIR/${PRIMARY_MODEL_TAG}_korquad_v1_seed16_"*"_graded_${PRIMARY_GRADE_TAG}.json" \
            "$RESULT_DIR/${ALT_MODEL_TAG}_squad_v2_seed16_"*"_graded_${PRIMARY_GRADE_TAG}.json" \
            "$RESULT_DIR/${ALT_MODEL_TAG}_korquad_v1_seed16_"*"_graded_${PRIMARY_GRADE_TAG}.json" \
  --seed 13 --json-out "$COMPARE_JSON" --markdown-out "$COMPARE_MARKDOWN"

PYTHONPATH=src "$PYTHON" -m eval.external.summarize_compare \
  --grader-left \
    "$RESULT_DIR/${RUN_TAG}_retrieved_baselines_graded_${PRIMARY_GRADE_TAG}.json" \
    "$RESULT_DIR/${RUN_TAG}_retrieved_derivation_graded_${PRIMARY_GRADE_TAG}.json" \
  --grader-right \
    "$RESULT_DIR/${RUN_TAG}_retrieved_baselines_graded_${ALT_GRADE_TAG}.json" \
    "$RESULT_DIR/${RUN_TAG}_retrieved_derivation_graded_${ALT_GRADE_TAG}.json" \
  --agreement-split confirm --seed 13 \
  --json-out "$AGREEMENT_JSON" --markdown-out "$AGREEMENT_MARKDOWN"
```

두 graded 파일에 관문들이 함께 들어 있으면 `--grader-agreement "$LEFT_GRADED" "$RIGHT_GRADED"`로도 같은 계산을 한다. 위처럼 자기 점검과 재도출을 나눠 실행한 결과는 `--grader-left`·`--grader-right`로 각 채점의 파일 묶음을 받아 같은 문항에서 합친 뒤 주 결론을 비교한다. 서로 다른 표본이나 조건을 일치 계산 한 묶음에 넣으면 실패한다. 관문 쌍이 없으면 주 결론 일치는 `null`(비교 불가)이다. 두 생성 모델·두 데이터셋 각각에 실행하고 출력 변수는 매번 새 이름으로 설정한다.

표는 개발·확인 표본, 데이터·생성 모델·문맥별로 나누고 합산 표는 별도로 낸다. 합산은 데이터·생성 모델·채점·관문 설정이 같은 묶음끼리만 한다. 여러 시드에 같은 문항 ID가 있으면 합산 부트스트랩에서 같은 문항을 한 묶음으로 뽑는다. 응답률·오답률·오답 감소율은 0~1 비율이며, 감소율은 악화 시 음수도 유지한다. 보류는 모델 자체 보류와 관문 보류의 합이고 세부 수를 JSON에 남긴다. 분모가 0이면 `null`/미정의다. 10,000회 문항 부트스트랩 중 기준 오답이 0인 반복은 감소율 구간에서 제외하고 유효 반복 수를 공개한다. 무작위 보류 기대값·95% 구간은 기존 `metrics_threeway.random_baseline`을 그대로 사용한다.

관문 쌍의 차이는 왼쪽−오른쪽이다. 확인 표본에서 잔여 오답 차이 구간 전체가 0보다 작고 보류 정답 차이가 0 이하면 `낫다`, 대칭으로 오답 구간 전체가 0보다 크고 보류 정답도 적지 않으면 `못하다`, 나머지는 `구분되지 않는다`로 판정한다. 계획에 `못하다`의 세부 방향 규칙이 없으므로 이 대칭적 보수 해석을 명시한다. 개발·개발과 확인의 합산은 우월성 근거로 쓰지 않는다. 채점 일치는 closed·rag의 맞음/틀림을 각각 계산하고 모델 자체 보류는 제외 수로 공개한다. κ의 기대 일치율이 1이면 κ는 미정의다.

호출 계획은 표본 300문항·조건 2개 기준이다. 신규 생성은 모델 단독 300 + RAG 600 = 최대 900회이며 캐시 전용 실행은 0회다. 영어 관문은 300×2×4 = 최대 2,400 문항-관문 평가, 한국어는 300×2×3 = 최대 1,800 평가다. 여기에는 로컬 NLI·MiniCheck 추론이 포함되며 실제 LLM 서버 호출은 자기 점검 최대 600회, 재도출 기본 1회와 동치 비교 최대 1회로 최대 1,200회다. 모델 자체 보류·관문 캐시 적중은 호출을 줄이며, 실제 `model_calls`를 함께 기록한다. NLI·MiniCheck의 배치 추론 횟수는 문단 수와 배치 크기에 따라 문항-관문 평가 수와 다르다. 채점은 관문마다 반복하지 않고 생성된 문자열 오답마다 한 번, 채점 모델당 최대 900회이며 동일 답·입력은 캐시로 공유한다. 개발 표본 6묶음은 생성 0회·최대 13,200 관문 평가, 확인 표본은 생성 모델당 생성 최대 1,800회·관문 최대 4,200 평가다. 무작위 보류·요약·채점 일치 계산은 호출 0회다.
