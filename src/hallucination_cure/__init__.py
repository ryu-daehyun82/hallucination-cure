"""Evidence-bound three-valued verification. Author: dany."""
from .config import CureConfig, read_data
from .types import Claim, ClaimResult, Evidence, Proposition, Report, Verdict
from .language import Analyzer, DataLanguagePack, LanguageManager, LanguagePack, detect_language
from .sources import IndexedSource, JsonFactSource, KnowledgeSource, TextFolderSource
from .llm import CallableLLM, LLMClient, OpenAICompatClient
from .verifiers import LLMJudgeVerifier, StructuralVerifier, Verifier, VerifierChain
from .cure import Cure, wrap
from .gate import Judgment, MatchResult, TruthGate
from .output import OutputFilter
from .style import StyleSignalDetector
from .registry import (get_language, get_llm, get_source, get_verifier, load_plugins,
                       register_language, register_llm, register_source, register_verifier)

__version__ = "0.2.0"
__author__ = "dany"

register_source("json", JsonFactSource)
register_source("text", TextFolderSource)
register_verifier("structural", StructuralVerifier)
register_verifier("llm_judge", LLMJudgeVerifier)
register_llm("openai_compat", OpenAICompatClient)
register_llm("callable", CallableLLM)
for _filename in read_data("defaults.json")["language_files"]:
    _data = read_data("lang/" + _filename)
    register_language(_data["code"], lambda data=_data: DataLanguagePack(data))

__all__ = ["Cure", "CureConfig", "wrap", "TruthGate", "Verdict", "Claim", "Evidence",
           "ClaimResult", "Report", "Proposition", "JsonFactSource", "TextFolderSource",
           "KnowledgeSource", "IndexedSource", "LanguagePack", "DataLanguagePack", "LanguageManager",
           "Analyzer", "detect_language", "Verifier", "StructuralVerifier", "LLMJudgeVerifier",
           "VerifierChain", "LLMClient", "CallableLLM", "OpenAICompatClient", "OutputFilter",
           "StyleSignalDetector", "Judgment", "MatchResult", "register_source", "register_verifier",
           "register_language", "register_llm", "get_source", "get_verifier", "get_language",
           "get_llm", "load_plugins"]
