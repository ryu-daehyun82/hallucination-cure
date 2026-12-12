"""Standard-library transport. Endpoints and models come from configuration."""
import json
from urllib.request import Request, urlopen

from ..config import CureConfig


class OpenAICompatClient:
    def __init__(self, base_url=None, model=None, api_key=None, timeout=None, config=None):
        config = config or CureConfig.from_env()
        self.base_url = base_url or config.llm.get("base_url")
        self.model = model or config.llm.get("model")
        self.api_key = api_key if api_key is not None else config.llm.get("api_key")
        self.timeout = timeout if timeout is not None else config.llm["timeout"]
        if not self.base_url:
            raise ValueError("LLM base_url is required (HCURE_LLM_BASE_URL)")
        if not self.model:
            raise ValueError("LLM model is required (HCURE_LLM_MODEL)")

    def _post(self, endpoint, payload):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        request = Request(self.base_url.rstrip("/") + "/" + endpoint,
                          data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def complete(self, messages, **opts):
        payload = dict(opts)
        payload.update(model=self.model, messages=list(messages))
        response = self._post("chat/completions", payload)
        return response["choices"][0]["message"]["content"]

    def embed(self, texts, model=None, **opts):
        if not model:
            raise ValueError("An embedding model is required")
        payload = dict(opts)
        payload.update(model=model, input=list(texts))
        response = self._post("embeddings", payload)
        data = sorted(response["data"], key=lambda item: item["index"])
        if [row["index"] for row in data] != list(range(len(texts))):
            raise ValueError("Invalid embedding response indexes")
        return [row["embedding"] for row in data]
