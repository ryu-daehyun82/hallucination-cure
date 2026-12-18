# Hallucination Cure

[![CI](https://github.com/ryu-daehyun82/hallucination-cure/actions/workflows/ci.yml/badge.svg)](https://github.com/ryu-daehyun82/hallucination-cure/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[한국어](README.md) | **English**

> **사람이 규칙을 세우고, AI는 말을 돕는다.**  
> **사람과 AI는 함께하는 거야.**  
> **이건 하스토리다.**

A pluggable **TRUE / FALSE / UNKNOWN** gate for claims in LLM responses. Verdicts describe agreement with registered evidence. In strict output, UNKNOWN claims are presented as unverified. Author: **dany**.

## Installation and quick start

Python 3.10 or later. The runtime uses only the standard library.

```sh
python -m pip install .
hallucination-cure check --kb knowledge/base "Fire is cold"
# From the repository root, without installation:
PYTHONPATH=src .venv/bin/python examples/basic_usage.py
PYTHONPATH=src .venv/bin/python -m hallucination_cure check --kb knowledge/base --mode strict "Fire is cold"
```

```python
from hallucination_cure import Cure, JsonFactSource, Verdict, TruthGate

cure = Cure(sources=[JsonFactSource("knowledge/base")])
report = cure.check("Fire is cold. Today's weather is pleasant.")
assert report.claims[0].verdict is Verdict.FALSE
assert report.claims[0].correction == "Fire is hot"
print(report.render(mode="strict"))
# That is not true. Fire is hot. Unverified claim: Today's weather is pleasant.

annotation = report.render(mode="annotate")
assert annotation["text"] == report.text
print(annotation["annotated"])
print(report.counts)
print(report.to_dict())

safe_llm = cure.wrap(lambda prompt: "Fire is cold")
assert safe_llm("Respond").claims[0].is_false()
assert TruthGate(kb_path="knowledge/base").judge("Fire is hot").judgment is Verdict.TRUE
```

`Cure.wrap()` forwards arguments to a callable returning text, then returns a `Report`. `CallableLLM` adapts a callable accepting a messages list for the optional judge. `TruthGate` is a thin compatibility adapter with `judge`, `batch_judge`, `load_kb`, and `get_stats`; the old fuzzy threshold argument was removed.

## Architecture

```text
Text → LanguagePack: claims, spans, terms with roles/order, polarity, modality
     → VerifierChain → StructuralVerifier → optional LLMJudgeVerifier
                         ↑                         ↑
                   exact structure index      lexical postings → optional embedding rerank
                         └──── KnowledgeSource ────┘
     → Report → annotate / strict
Optional style signals → metadata only

src/hallucination_cure/
  types.py, config.py, cure.py, gate.py, registry.py, cli.py
  language/ sources/ verifiers/ retrieval/ llm/ output/ style/
  data/lang/ data/style/ data/prompts/ data/defaults.json
knowledge/base/     Original JSON facts
eval/              Probe dataset, evaluator, benchmark and raw measurements
tests/             Offline tests
examples/          Basic usage, fake callable, custom knowledge source
```

The structural verifier keeps one-character words, Korean particle roles and predicates, and English word order. Configured intensifiers and stopwords are omitted; negation markers contribute parity. Only an **identical structure key** yields a definite verdict. The result combines the evidence's registered truth value with the evidence and claim polarities. Conflicting evidence, non-assertions, missing language packs, and absent matches produce UNKNOWN. Retrieval scores never determine structural truth. Confidence is an agreement indicator, not a calibrated probability.

Evidence structures are indexed on the first verification, then looked up in a dictionary. Sources are snapshots. Recreate sources/verifiers after data changes, or call `StructuralVerifier.rebuild(sources)` after refreshing a source. Construct a new `LanguageManager` to reload language data.

`annotate` returns a dictionary containing the exact original `text`, claim results and a separate `annotated` copy. `strict` returns a string: TRUE spans stay unchanged, FALSE spans use a correction or a false-claim template, and UNKNOWN spans use an uncertainty template. Replacements retain the original terminal punctuation, or receive a language-pack terminator when absent. Spacing outside claim spans remains intact. No word-substitution rewriting is performed.

## Four extension points

These are Protocol contracts; inheritance is optional.

| Extension | Contract | Registration / lookup |
|---|---|---|
| Knowledge | `name`, `entries()`, `search(claim, k=5)` | `register_source` / `get_source` |
| Verification | `name`, `verify(claim, sources) -> ClaimResult` | `register_verifier` / `get_verifier` |
| Language | `code`, `split_claims`, `analyze -> Proposition`, `template(key)` | `register_language` / `get_language` |
| Model | `complete(messages, **opts) -> str` | `register_llm` / `get_llm` |

```python
from hallucination_cure import Cure, Evidence, IndexedSource, register_source, get_source

@register_source("notes")
class Notes(IndexedSource):
    name = "notes"
    def __init__(self):
        self._initialize([
            Evidence("n1", "Fire is hot", self.name, meta={"lang": "en"})
        ])

assert Cure([get_source("notes")()]).check("Fire is hot").claims[0].is_true()
```

`IndexedSource` provides lexical retrieval. IDs must be unique within a source and language. Inject verifiers with `Cure(..., verifiers=[...])`. A `VerifierChain` advances on UNKNOWN and stops on TRUE/FALSE. Language factories are registered by code, or supplied through `LanguageManager(packs=[pack])`. Language detection uses character-range patterns from the packs and falls back to the configured default.

An external package can declare:

```toml
[project.entry-points."hallucination_cure.plugins"]
my_plugin = "my_package:register"
```

Its zero-argument `register()` calls the registration functions. Call `load_plugins()` explicitly in the application before using those factories. Importing this package does not automatically execute external entry points. Metadata interfaces for Python 3.10 and later are supported.

`language/kiwi.py` supplies the optional `KiwiAnalyzer`. With `kiwipiepy` installed it consults morphological tokens while preserving configured equivalences; otherwise it falls back to data analysis. Attach it using `pack.analyzer = KiwiAnalyzer(pack)`, then pass the pack to `LanguageManager(packs=[pack])`. The default path requires no extra dependency.

## Knowledge format

`JsonFactSource(path)` reads either a file or a folder of JSON files and loads every language key. Entries in `data` are registered as true and entries in `negatives` as false. Legacy numeric `truth` fields can remain; the enclosing section defines the registration label.

```json
{
  "data": [
    {"id":"f1", "statement":{"ko":"불은 뜨겁다", "en":"Fire is hot"}, "truth":1.0}
  ],
  "negatives": [
    {"id":"n1", "statement":{"ko":"불은 차갑다", "en":"Fire is cold"},
     "truth":0.0, "contradicts":"f1"}
  ]
}
```

`contradicts` references a true entry in the same source. Corrections use direct ID lookup in the claim's language. If unavailable, the correction is `None`. Negating a true evidence sentence uses that sentence as the correction.

`TextFolderSource(path, glob="**/*.md|**/*.txt")` splits documents into sentences, each registered as true evidence. This registration does not establish that the documents are factually correct. Token and character-bigram posting lists supply lexical candidates.

## Configuration and data

Use `CureConfig.from_file("settings.json")` or `CureConfig.from_env()`. Environment variables override file values. Language/style paths are relative to the configuration file or absolute.

```json
{
  "default_language": "en",
  "output_mode": "annotate",
  "style_enabled": false,
  "judge_confirm": true,
  "judge_guard": "strict",
  "language_paths": {},
  "style_paths": {},
  "retrieval": {"k": 5, "token_weight": 1.0, "bigram_weight": 0.25},
  "thresholds": {"matched_confidence": 1.0, "judge_confidence": 1.0},
  "llm": {"timeout": 30}
}
```

To override/add a language, set `language_paths` to a JSON pack following the complete schema in `data/lang/en.json` or `ko.json`. Packs contain sentence/token rules, particle roles, endings, stems, negation, ignored words, modality patterns, `compound_markers`, `scope_markers`, `function_words`, templates, display symbols and detection patterns. `analyze()` exposes `Proposition.compound` as a boolean and `Proposition.scope` as a tuple. Scope is part of the structural key, so different scopes cannot match. Markers consumed as negation, such as `no`, are not counted again as scope. Defaults and weights are in `data/defaults.json`. Structural verification uses no similarity threshold.

Set `style_enabled=true` to load `data/style/*.json`; `style_paths` overrides or adds packs. Assertion, mitigation, hard-risk, miracle and authority-expression patterns produce signals and heuristic scores only. They never change verdicts or text and are not truth probabilities.

| Environment variable | Meaning |
|---|---|
| `HCURE_LLM_BASE_URL` | Chosen API base URL, including any required API prefix |
| `HCURE_LLM_MODEL` | Judge model; no default |
| `HCURE_LLM_API_KEY` | Authentication key, if required |
| `HCURE_LLM_TIMEOUT` | Timeout in seconds |
| `HCURE_EMBED_MODEL` | Optional embedding model; absent means lexical retrieval only |

Optional model wiring, which uses the network when invoked after configuring the environment:

```python
from hallucination_cure import (Cure, CureConfig, JsonFactSource, LanguageManager,
    StructuralVerifier, LLMJudgeVerifier, OpenAICompatClient)

config = CureConfig.from_env()
languages = LanguageManager(config)
client = OpenAICompatClient(config=config)
cure = Cure(
    [JsonFactSource("knowledge/base", languages=languages, config=config)],
    verifiers=[StructuralVerifier(languages, config), LLMJudgeVerifier(client, languages, config)],
    languages=languages, config=config,
)
```

The urllib client calls `/chat/completions` and `/embeddings`. Missing base URL or model configuration raises an explicit error. Zero candidates means no model call. Lexical retrieval also indexes content lemmas from the language pack, allowing “뜨거운 것은 불이다” to retrieve “불은 뜨겁다”. Retrieval scores never establish a verdict. Embeddings rerank lexical candidates only; failure keeps the lexical order.

The LLM judge defaults to `judge_guard="strict"`. Language-pack structure guards constrain decisions independently of model responses. Each condition below yields UNKNOWN with the listed reason. Pre-call guards run before retrieval and embedding reranking; post-call guards run after confirmation when confirmation is enabled.

| Stage | Abstention condition | Reason |
|---|---|---|
| Before calls | `modality != assert`: question, condition, quotation or reported speech | `non_assertion` |
| Before calls | `compound=true`: clauses joined by `-고`, `-지만`, `-며`, `그리고` / `and`, `but`, `or`, etc. | `compound_claim` |
| Before calls | Nonempty `scope`: `만`, `도`, `조차`, `마저`, `뿐` / `only`, `even`, `also`, subject determiners `all`, `every`, `some`, `no`, etc. | `scope_marker` |
| After calls | Claim and selected evidence have different content-lemma sets, ignoring roles/order and checking extra terms on either side | `term_mismatch` |
| After calls | Same content-lemma set, but both order/roles and negation parity differ | `double_transformation` |
| After calls | Same content order/roles, but different negation parity; even SUPPORTED is rejected, leaving ordinary polarity reversals to structural verification | `polarity_conflict` |

Use `CureConfig(judge_guard="off")` or `"judge_guard": "off"` in configuration to use the previous model judgment flow. Existing non-assertion rejection, response validation and confirmation policy remain in place. Disabling `judge_confirm` does not disable structure guards. The Korean pack normalizes `뜨거운` to `뜨겁` and handles the formal noun `것` and copula `이다`, so “뜨거운 것은 불이다” and “불은 뜨겁다” can reach model confirmation with identical content-lemma sets.

After guards and response validation pass, the LLM judge uses the following truth table. SUPPORTED and REFUTED describe the textual relationship, separately from the evidence's registered truth value.

| Registered evidence | First judgment | Conclusion |
|---|---|---|
| True (`truth=True`) | SUPPORTED | TRUE |
| True (`truth=True`) | REFUTED | FALSE |
| False (`truth=False`) | SUPPORTED | FALSE |
| False (`truth=False`) | REFUTED | UNKNOWN (`refuted_false_evidence_is_not_proof`) |

Confirmation is enabled by default (`judge_confirm=true`). A first-stage SUPPORTED or REFUTED response triggers a second call containing only the claim and the selected evidence. Both `same_subject` (including objects and other participants) and `same_property` must be JSON true. The second `relation` must be EQUIVALENT for SUPPORTED or CONTRADICTS for REFUTED before a TRUE/FALSE conclusion is allowed. Refuting false evidence still yields UNKNOWN even after a matching confirmation. NOT_ENOUGH_INFO, mismatches, malformed JSON/schema, invalid candidate IDs, call failures and timeouts yield UNKNOWN.

Prompts live in `data/prompts/judge.txt` and `data/prompts/confirm.txt`. The first prompt also explicitly requires NOT_ENOUGH_INFO for different subjects or targets. `reasons` records both raw responses (`judge_raw:`, `confirm_raw:`) and abstention reasons; a failed confirmation call records `confirm_error:`. Use `CureConfig(judge_confirm=False)` or `"judge_confirm": false` in a configuration file to skip the second call. False evidence + REFUTED still yields UNKNOWN. Confirmation cannot guarantee model comprehension; live model accuracy requires separate measurement.

## CLI, evaluation and measured results

```sh
PYTHONPATH=src .venv/bin/python -m hallucination_cure check --kb knowledge/base --lang en --mode strict "Fire is cold"
printf 'Fire is not hot' | PYTHONPATH=src .venv/bin/python -m hallucination_cure check --kb knowledge/base --json
PYTHONPATH=src .venv/bin/python -m hallucination_cure kb-stats --kb knowledge/base
python -m pytest -q
PYTHONPATH=src .venv/bin/python eval/run_eval.py --kb knowledge/base
PYTHONPATH=src .venv/bin/python eval/run_eval.py --kb knowledge/base --dataset eval/datasets/probe_v2.jsonl
PYTHONPATH=src .venv/bin/python eval/bench_speed.py --kb knowledge/base
```

The CLI also accepts `--config`. Evaluation prints and saves correct, withheld, and opposite/unsafe errors by category, model calls (`model_calls`: first-stage and confirmation attempts, including failures), guard abstentions (`guard_withheld`), and counts by reason (`guard_reasons`). These counts are zero in model-free runs. The default dataset is v1; select another with `--dataset`. Results go to `eval/results/<dataset stem>.json`; use `--output` to change the destination. Each row records `verifier`, `evidence_id`, `evidence_text`, `reasons`, and per-row `model_calls` and `guard_reasons`. Evidence fields are null for UNKNOWN without a matched candidate. When an `accept` list is present, only listed verdicts pass; even UNKNOWN outside that list counts as opposite. An accepted UNKNOWN different from `expect` counts as withheld. Rows without `accept` retain v1 scoring. `--judge` enables the environment-configured model.

### LLM judge measurements (2026-12-12)

Two local models served through Ollama's OpenAI-compatible endpoint, with the guard and confirmation step at their defaults (on). [Raw results](eval/results/judge/)

| Model | Dataset | Correct | Withheld | Opposite |
|---|---|---:|---:|---:|
| none | v1 (36 items) | 31 | 5 | 0 |
| gemma3:12b | v1 | 33 | 3 | 0 |
| gemma3:27b | v1 | 32 | 4 | 0 |
| none | v2 (31 items) | 20 | 11 | 0 |
| gemma3:12b | v2 | 21 | 10 | 0 |
| gemma3:27b | v2 | 21 | 10 | 0 |

Before the guard was added, the same models produced opposite verdicts on v2: 7 for 12b and 3 for 27b. Model answers alone could not keep the three-valued contract, so the structural guard is on by default. As a result the LLM judge resolves only one or two extra items, those with reordered roles. These are results on the author's 67-item diagnostic set, not a general accuracy estimate. These numbers are limited to that diagnostic set.

Local measurement on 2026-12-12, Python 3.11.17, macOS 27.2.1 arm64: the structural verifier answered all **31 exact probes correctly**, withheld **5 safe probes**, and produced **0 opposite errors**. These fixed diagnostic cases do not estimate general accuracy. [Raw probe results](eval/results/probe_v1.json)

The same model-free verifier returned accepted verdicts for **31/31 v2 adversarial probes**: 20 correct, 11 withheld, **0 opposite errors**. UNKNOWN totals 25, including expected UNKNOWN verdicts counted as correct. [Raw v2 results](eval/results/probe_v2.json)

Warm in-memory structural throughput, median of three 20,000-query rounds: **187,907 judgments/s** for the base KB's 54 language-specific entries and **231,845 judgments/s** for 20,000 synthetic English entries. One round including `Cure.check` sentence splitting measured **115,828** and **118,707 judgments/s**, respectively. Base queries rotate through true, false, unseen and negated claims. Synthetic queries vary subjects and mix exact hits, polarity reversals and absent subjects. Source loading, index construction, models and rendering are excluded; no input-result cache is used. The synthetic sentences are short and do not represent arbitrary documents. [Conditions and individual rounds](eval/results/speed.json)

### Three-way comparison on public datasets (2026-12-14/15)

For the same questions we compared the model's closed-book answer, the answer given evidence, and the evidence-based answer after a gate. Generation used gemma3 12b (local Ollama); scoring is string match followed by equivalence regrading with gemma3 27b. The table shows the retrieved-evidence condition (BM25 top-3 passages) as correct / wrong answers. Parentheses give the expected number of wrong answers left, with a 95% interval, when the same number of answers is withheld at random.

| Dataset | Items | Closed-book wrong | With evidence | + derivation gate (12b judge) | + derivation gate (27b judge) |
|---|---:|---:|---|---|---|
| HaluEval QA (English) | 900 (three samples, 19 items repeated) | 486 | 763 / 70 | 671 / 36 | not measured |
| SQuAD v2 (English) | 300 | 163 | 257 / 23 | 238 / 11 (20.5, 17–23) | 241 / 16 (21.1, 18–23) |
| KorQuAD v1 (Korean) | 585 | 263 | 522 / 36 | 434 / 25 (29.6, 25–34) | 446 / 17 (29.8, 25–34) |

- Providing evidence removed by far the most wrong answers.
- The derivation gate (an answer-blind re-derivation whose quotes are checked in code) removed more, while withholding 6–17% of correct answers. On the Korean set it was barely distinguishable from random withholding when the judge was the generating model (12b) and clearly better with a 27b judge. On SQuAD v2 the 27b judge filtered less than the 12b judge.
- Requesting the 27b judge output with a JSON schema (optional, measured 2026-12-16) left the number of wrong answers that pass unchanged and withheld fewer correct ones: KorQuAD v1 486 / 17, SQuAD v2 249 / 16.
- When the gold passage was not retrieved, the gates did not prevent wrong answers.
- One generation model and one to three 300-item samples per dataset; the results do not generalise to other models or data. Per-condition numbers, the condition gate, method and limitations are in [eval/external/README.md](eval/external/README.md) (Korean).

Since 0.3.0 the default LLM path is a consensus of independent relation judges (LLM + local NLI); the sections above that describe the guard-based judge refer to `judge_mode="legacy"`. See the Korean README and CHANGELOG for details.

### Paired comparison with existing methods (2026-12-18)

The derivation gate was compared with self-check (asking the generation model whether the evidence supports the answer), NLI (mDeBERTa-v3) and MiniCheck (Flan-T5-Large, English only) on the same questions and the same answers. The plan, thresholds and decision rule were fixed before measuring in [PROTOCOL_compare.md](eval/external/PROTOCOL_compare.md) (Korean), and conclusions use only a sample drawn afterwards (seed 16, 300 questions per dataset, retrieved context). Cells are correct / wrong answers.

| Method | KorQuAD v1 · gemma3 12b | SQuAD v2 · gemma3 12b | KorQuAD v1 · qwen2.5 7b | SQuAD v2 · qwen2.5 7b |
|---|---|---|---|---|
| Evidence provided | 278 / 13 | 247 / 17 | 247 / 19 | 221 / 29 |
| + derivation | 265 / 5 | 234 / 11 | 233 / 8 | 213 / 15 |
| + self-check | 261 / 13 | 246 / 17 | 181 / 13 | 199 / 26 |
| + MiniCheck | not measured | 239 / 14 | not measured | 217 / 25 |
| + NLI | 181 / 10 | 182 / 12 | 135 / 13 | 147 / 18 |

**What can be said**

- In all four cases the derivation gate left fewer wrong answers than withholding the same number of answers at random. Self-check and NLI were indistinguishable from random withholding in all four.
- The derivation gate was never judged worse than a baseline method.

**What cannot be said**

- **It cannot be said to be better than existing methods.** The pre-registered rule (95% interval of the difference in remaining wrong answers excludes zero, and no more correct answers withheld) was met in two of four cases against self-check and one of four against NLI.
- **It was never judged better than MiniCheck.** It left fewer wrong answers (3 and 10 fewer) but either withheld more correct answers or the interval included zero.
- The single "better than NLI" verdict became "indistinguishable" when the grading model was replaced with one from a different family. With only 13–29 wrong answers per sample, a few questions decide a verdict.
- Derivation makes one more call to a large model; NLI and MiniCheck are far lighter. Cost is not part of this comparison.
- Short extractive QA with two local quantized generation models only. The results do not generalise to other models or tasks.

Full tables, random-withholding intervals, grader agreement and limitations: [eval/external/RESULTS_compare.md](eval/external/RESULTS_compare.md) (Korean).

## Limitations

- Structural verification handles identical normalized structures. Paraphrases, relational inversions, complex negation scope, multiple clauses and context are unsupported or UNKNOWN. Simple sentence splitting has abbreviation, decimal and quotation-boundary limitations.
- Claims absent from the connected evidence cannot be verified. Incorrect evidence or overly broad language rules can cause errors. Test custom packs against representative cases.
- The LLM judge only resolves order, role and inflection differences between sentences with the same content lemmas. It does not infer synonyms or antonyms (`larger↔smaller`); those cases remain UNKNOWN. For example, “Whole is larger than part” versus “Part is smaller than whole” yields `term_mismatch`. Passing guards does not guarantee model comprehension.
- Annotate preserves the original verbatim, including any unverified assertions. Present the verdict list with it, or expose strict rendering when uncertain assertions must be qualified.
- Embedding reranking was not verified against a real server. Kiwi was unavailable.

## Related Projects

| Repository | Role |
|---|---|
| [`hallucination-cure-lite`](https://github.com/ryu-daehyun82/hallucination-cure-lite) | Lightweight rule-based bilingual Korean/English assertion blocker and tone softener without LLM calls |
| [`llm-safety-guard`](https://github.com/ryu-daehyun82/llm-safety-guard) | Multi-layer LLM safety guards, constitution policy engine, WriteGate and Context Trust Gate |
| [`aica-orchestrator`](https://github.com/ryu-daehyun82/aica-orchestrator) | Signed-permit, budget-bounded AI execution governance and hybrid routing kernel |
| [`dev-verify-core`](https://github.com/ryu-daehyun82/dev-verify-core) | Hash-bound verification core engine for snapshots, oracles and observed runs |

MIT License. Copyright (c) 2025 dany.
