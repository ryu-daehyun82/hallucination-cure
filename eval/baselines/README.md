# 진단 문항 기준 방법 비교

저장소 루트에서 실행한다. torch·transformers가 설치된 별도 실행 환경과 **이미 저장된 로컬 모델 폴더**가 필요하다. 모델·토크나이저는 `local_files_only=True`, `trust_remote_code=False`로 읽으며 내려받지 않는다. 모듈 import와 가짜 채점기 시험에는 두 패키지가 필요 없다.

```sh
python eval/baselines/run_baselines.py --model-type nli --model-path ./models/nli --dataset eval/datasets/probe_v1.jsonl --kb knowledge/base --name nli
python eval/baselines/run_baselines.py --model-type minicheck --model-path ./models/minicheck-flan-t5 --dataset eval/datasets/probe_v2.jsonl --kb knowledge/base --name minicheck
python eval/baselines/run_baselines.py --model-type nli --model-path ./models/nli --dataset eval/datasets/probe_v1.jsonl --kb knowledge/base --name nli --retrieval lexical --top-k 1
```

두 방법을 두 데이터셋(v1 36문항, v2 31문항)에 각각 실행한다. `--threshold` 기본값은 0.5, `--batch-size`는 32다. 장치는 MPS가 가능하면 MPS, 아니면 CPU이며 `--device mps|cpu`로 지정한다. 출력 기본값은 `all`일 때 기존의 `eval/results/baselines/<name>_<dataset>.json`, `lexical`일 때 `eval/results/baselines/<name>_lexical-k<k>_<dataset>.json`이다. 예를 들어 위 검색 명령은 `nli_lexical-k1_probe_v1.json`에 저장한다. `--output`으로 경로를 직접 지정할 수 있다. 이름을 생략하면 모델 폴더명을 쓴다. JSON에는 모델 경로의 마지막 폴더명만 저장하며, 표시 이름에는 경로 구분자를 허용하지 않는다.

근거 풀은 큐어 기본 KB(`knowledge/base`)다. `data`는 참, `negatives`는 거짓이다. 먼저 문항과 같은 언어의 근거를 후보로 고른다. 해당 언어가 없으면 전체 근거를 후보로 사용하고 `evidence_lang_fallback=true`를 기록한다. 이후 `--retrieval {all,lexical}`로 채점할 근거를 선택한다.

- `all`(기본값): 후보 전체를 기존 순서대로 채점한다. 기존 판정 동작과 파일명을 유지하며 `--top-k`는 무시한다. **무관한 근거에도 NLI가 높은 모순 확률을 줄 수 있다.** 전체 근거의 최댓값을 쓰면 주장 "불은 뜨겁다"와 근거 "얼음은 차갑다"처럼 관련 없는 쌍의 모순 점수가 최종 FALSE 판정을 좌우할 수 있다. 관련 근거를 먼저 찾는 실제 파이프라인과 비교할 때 이 방식은 NLI에 불리할 수 있다.
- `lexical`: 주장과 각 후보를 NFKC 정규화하고 casefold한 뒤 다시 NFKC 정규화하며 모든 공백을 제거한다. 문자 2-gram **집합**의 자카드 유사도(교집합 크기 / 합집합 크기)로 순위를 매긴다. 정규화 후 한 글자면 1-gram, 빈 문자열이면 빈 집합이며 합집합이 비어 있으면 유사도는 0이다. 한국어·영어·일본어에 같은 규칙을 쓰며 형태소 분석이나 불용어 처리는 하지 않는다. 참·거짓 근거를 한 풀에서 함께 정렬하고, 유사도가 같은 경우 근거 ID 오름차순으로 결정한다. `--top-k N`(기본값 1, 양의 정수)개까지 채점기에 넘기되 유사도 0인 근거는 제외한다. 선택된 근거가 없으면 채점기를 호출하지 않고 `S_T=S_F=0`, UNKNOWN으로 처리한다(문턱이 0일 때도 동일).

- NLI: `S_T=max(참 근거 entail)`, `S_F=max(참 근거 contra, 거짓 근거 entail)`. `config.id2label`에서 라벨을 읽으며 순서를 가정하지 않는다.
- MiniCheck: `S_T=max(참 근거 support)`, `S_F=max(거짓 근거 support)`.
- 비어 있는 점수 집합은 0, 근거 ID는 null이다. `max(S_T,S_F)<τ`면 UNKNOWN, 나머지는 `S_T>=S_F`면 TRUE, 아니면 FALSE다. 동점은 TRUE이며 최대 근거가 동점이면 처음 읽은 근거를 기록한다.

두 채점 방법 모두 검색 후 선택된 근거에 대해서만 점수를 집계한다. 참 근거가 선택되지 않으면 `S_T=0`이며, 거짓 근거가 없으면 거짓 근거의 지지 항은 0이다. 이때 NLI의 `S_F`에는 선택된 참 근거의 contra만 남고 MiniCheck의 `S_F`는 0이다.

채점은 `eval/run_eval.py:evaluate()`의 `accept`·`rule_min` 규칙과 같다. JSON에는 `meta.retrieval`·`meta.top_k`와 각 행의 `retrieved`를 추가한다. `retrieved`는 `{"id": "근거 ID", "similarity": 0.5}` 형태의 목록이며 `lexical`에서는 검색 순위 순서다. `all`에서는 기존 채점 순서로 전체 후보를 기록하고, 유사도는 진단용으로만 계산해 채점 여부에 영향을 주지 않는다. `meta.top_k`는 `all`에서도 옵션 값을 기록하지만 사용하지 않는다. 문항별 두 최대 점수·근거 ID·outcome·passed와 언어/범주별 집계도 저장한다. 재채점용 `rule_min`도 보존하며 원문에 없는 `accept`는 null로 표시한다. `threshold_sweep(saved_result["rows"])`는 저장된 점수만으로 0.5·0.6·0.7·0.8·0.9·0.95·0.99를 다시 채점하며 검색이나 모델 추론을 반복하지 않는다. 빈 검색 결과도 저장된 `retrieved=[]`로 확인해 UNKNOWN을 유지한다. coverage는 TRUE/FALSE 비율, risk는 그중 opposite 비율이며 판정이 없으면 null이다. UNKNOWN이 정답인 문항도 coverage의 분모에 포함된다.

MiniCheck 입력은 참조 `inference.py` 189·196–200행의 `predict: ` + 근거 + tokenizer EOS + 주장(최대 2048토큰)이다. 161–174행에 따라 decoder 입력은 0 한 토큰, 출력 토큰 3(미지지)·209(지지)의 로짓에만 softmax를 적용해 지지 확률을 쓴다. `minicheck.py` 28–40행에서 docs/claims의 순서를 확인했다. 한 문장 근거이므로 문서 조각내기는 생략한다.

한계: MiniCheck는 영어 모델이고 참 근거와의 **모순을 검출하지 못한다**. 참조와 호환되는 Flan-T5 체크포인트·토크나이저가 필요하다. NLI는 문턱과 확률 보정 상태에 영향을 받으며 `all`에서는 위의 무관한 근거에 대한 모순 오판 위험이 있다. `lexical`은 문자 겹침에 따른 검색이므로 의미가 같은 표현이나 번역을 놓칠 수 있고, 검색 자체의 정확성을 보장하지 않는다. 두 방법 모두 제공된 큐어 KB의 범위에 한정되며, 가짜 채점기 단위시험은 실제 모델의 성능이나 MPS 실행을 검증하지 않는다.
