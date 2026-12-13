"""Pair scorers. Importing this module never imports torch or transformers."""

from pathlib import Path
from typing import Callable, Mapping, Protocol


class Scorer(Protocol):
    def score(self, pairs: list[tuple[str, str]]) -> list[dict]: ...


class FakeScorer:
    """Use a (premise, hypothesis) callable or a table keyed by that pair."""

    device = "cpu"
    versions = {"torch": None, "transformers": None}

    def __init__(self, scores: Callable[[str, str], dict] | Mapping[tuple[str, str], dict]):
        self.scores = scores

    def score(self, pairs):
        return [dict(self.scores(*pair) if callable(self.scores) else self.scores[pair])
                for pair in pairs]


def nli_label_indices(id2label):
    """Reject ambiguous/generic labels instead of assuming a checkpoint's order."""
    aliases = {"entail": "entail", "entailment": "entail", "neutral": "neutral",
               "contra": "contra", "contradiction": "contra"}
    indices = {}
    try:
        for index, label in id2label.items():
            canonical = aliases[str(label).strip().casefold()]
            if canonical in indices:
                raise ValueError("Duplicate NLI label")
            indices[canonical] = int(index)
        if set(indices) != {"entail", "neutral", "contra"} or set(indices.values()) != {0, 1, 2}:
            raise ValueError("Expected exactly three NLI labels")
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("Cannot map config.id2label to entail/neutral/contra") from exc
    return indices


def minicheck_input(premise, hypothesis, eos_token):
    """Reference inference.py:189,196: prefix + doc + tokenizer EOS + claim."""
    if not eos_token:
        raise ValueError("MiniCheck tokenizer must define eos_token")
    return "predict: " + eos_token.join([premise, hypothesis])


class _LocalScorer:
    def __init__(self, model_path, device, batch_size, model_class):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        path = Path(model_path).expanduser()
        if not path.is_dir():
            raise ValueError("model_path must be an existing local directory")
        # Only executed when an actual local model is explicitly constructed.
        try:
            import torch
            import transformers
        except ImportError as exc:
            raise RuntimeError("Local model execution requires torch and transformers") from exc
        mps = getattr(torch.backends, "mps", None)
        mps_available = mps is not None and mps.is_available()
        device = device or ("mps" if mps_available else "cpu")
        if device not in {"mps", "cpu"} or (device == "mps" and not mps_available):
            raise ValueError("device must be cpu or an available mps device")
        self.torch, self.device, self.batch_size = torch, device, batch_size
        self.versions = {"torch": torch.__version__, "transformers": transformers.__version__}
        local_options = {"local_files_only": True, "trust_remote_code": False}
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(str(path.resolve()), **local_options)
        self.model = getattr(transformers, model_class).from_pretrained(str(path.resolve()), **local_options)
        self.model.to(device)
        self.model.eval()

    def _batches(self, pairs):
        for start in range(0, len(pairs), self.batch_size):
            yield pairs[start:start + self.batch_size]

    def _to_device(self, inputs):
        return {key: value.to(self.device) for key, value in inputs.items()}


class NLIScorer(_LocalScorer):
    def __init__(self, model_path, device=None, batch_size=32):
        super().__init__(model_path, device, batch_size, "AutoModelForSequenceClassification")
        self.indices = nli_label_indices(self.model.config.id2label)

    def score(self, pairs):
        scores = []
        for batch in self._batches(pairs):
            premises, hypotheses = zip(*batch)
            inputs = self.tokenizer(list(premises), list(hypotheses), padding=True,
                                    truncation=True, return_tensors="pt")
            with self.torch.no_grad():
                logits = self.model(**self._to_device(inputs)).logits
                probabilities = logits.softmax(dim=-1).cpu().tolist()
            scores.extend({label: row[index] for label, index in self.indices.items()}
                          for row in probabilities)
        return scores


class MiniCheckScorer(_LocalScorer):
    def __init__(self, model_path, device=None, batch_size=32):
        super().__init__(model_path, device, batch_size, "AutoModelForSeq2SeqLM")
        if self.model.config.model_type != "t5":
            raise ValueError("MiniCheck requires the reference-compatible Flan-T5 checkpoint")
        minicheck_input("", "", self.tokenizer.eos_token)

    def score(self, pairs):
        scores = []
        for batch in self._batches(pairs):
            texts = [minicheck_input(premise, hypothesis, self.tokenizer.eos_token)
                     for premise, hypothesis in batch]
            inputs = self._to_device(self.tokenizer(texts, max_length=2048, truncation=True,
                                                    padding=True, return_tensors="pt"))
            with self.torch.no_grad():
                # Reference inference.py:161-173: one zero decoder token; binary softmax.
                decoder = self.torch.zeros((inputs["input_ids"].size(0), 1),
                                           dtype=self.torch.long, device=self.device)
                logits = self.model(input_ids=inputs["input_ids"],
                                    attention_mask=inputs["attention_mask"],
                                    decoder_input_ids=decoder).logits.squeeze(1)
                probabilities = logits[:, [3, 209]].cpu().softmax(dim=-1).tolist()
            scores.extend({"support": row[1]} for row in probabilities)
        return scores
