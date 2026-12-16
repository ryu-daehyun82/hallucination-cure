"""A per-item KnowledgeSource and timing through Cure's public interfaces only."""

from time import perf_counter

from hallucination_cure import (Cure, CureConfig, Evidence, LanguageManager,
                                LLMJudgeVerifier, LLMRelationJudge, StructuralVerifier)


class MemoryEvidenceSource:
    name = "external_item"

    def __init__(self, sentences, lang):
        self.evidence = tuple(Evidence(f"sentence:{i}", text, self.name, truth=True,
                                       meta={"lang": lang}) for i, text in enumerate(sentences))

    def entries(self):
        return iter(self.evidence)

    def search(self, claim, k=5):
        # StructuralVerifier uses entries(), not retrieval. No lexical index is needed.
        return [item for item in self.evidence if item.meta["lang"] == claim.lang][:max(k, 0)]


class TimedStructuralVerifier(StructuralVerifier):
    def __init__(self, languages, config):
        super().__init__(languages=languages, config=config)
        self.index_seconds = 0.0

    def rebuild(self, sources):
        start = perf_counter()
        super().rebuild(sources)
        self.index_seconds += perf_counter() - start


def make_cure(row):
    # Explicit defaults avoid environment-dependent LLM/embedding/plugin configuration.
    config = CureConfig()
    languages = LanguageManager(config)
    verifier = TimedStructuralVerifier(languages, config)
    return Cure(sources=[MemoryEvidenceSource(row["evidence"], row["lang"])],
                config=config, languages=languages, verifiers=[verifier]), verifier


def make_llm_cure(row, client, *, judge_guard="strict", judge_confirm=True,
                  judge_mode="consensus", refute_confirm=True, nli_model_path=None,
                  nli_threshold=.5, nli_judge=None):
    # Only the supplied client is enabled; ambient embedding/plugin settings are ignored.
    config = CureConfig(judge_guard=judge_guard, judge_confirm=judge_confirm,
                        judge_mode=judge_mode, refute_confirm=refute_confirm,
                        nli_model_path=nli_model_path, nli_threshold=nli_threshold)
    languages = LanguageManager(config)
    structural = TimedStructuralVerifier(languages, config)
    judges = [LLMRelationJudge(client, config), nli_judge] if nli_judge is not None else None
    judge = LLMJudgeVerifier(client, languages=languages, config=config, judges=judges)
    cure = Cure(sources=[MemoryEvidenceSource(row["evidence"], row["lang"])],
                config=config, languages=languages, verifiers=[structural, judge])
    return cure, structural, judge


def merge_verdicts(verdicts):
    verdicts = list(verdicts)
    if any(value not in {"TRUE", "FALSE", "UNKNOWN"} for value in verdicts):
        raise ValueError("Invalid Cure claim verdict")
    if "FALSE" in verdicts:
        return "FALSE"
    if verdicts and all(value == "TRUE" for value in verdicts):
        return "TRUE"
    return "UNKNOWN"
