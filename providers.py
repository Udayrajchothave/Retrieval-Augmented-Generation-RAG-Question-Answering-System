"""Fixed provider endpoints. API keys only enter request headers."""

import os
from dataclasses import dataclass, field
from functools import lru_cache

import httpx

MODELS = {
    "Gemini": "gemini-3.6-flash",
    "Groq": "openai/gpt-oss-20b",
    "OpenAI": "gpt-5.4-mini",
    "Ollama": os.getenv("STRATA_LLM", "llama3.2:3b"),
}
BASE = {
    "Gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "OpenAI": "https://api.openai.com/v1",
    "Groq": "https://api.groq.com/openai/v1",
}
EMBEDDERS = {
    "Gemini": "gemini-embedding-2",
    "OpenAI": "text-embedding-3-small",
    "Local": "BAAI/bge-base-en-v1.5",
    "Ollama": "nomic-embed-text",
}
COLLECTIONS = {
    "Gemini": "gemini_embedding_2_v1",
    "OpenAI": "openai_small_v1",
    "Local": "bge_base_v1",
    "Ollama": "nomic_v1",
}


class DocumentError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class Config:
    provider: str = "Ollama"
    model: str = MODELS["Ollama"]
    embedder: str = "Ollama"
    key: str = field(default="", repr=False)
    embedding_key: str = field(default="", repr=False)

    @property
    def collection(self):
        return COLLECTIONS[self.embedder]


def automatic_config(provider, key=""):
    """Choose the chat model and its compatible embedder for the selected provider."""
    source = "Local" if provider == "Groq" else provider
    return Config(provider, MODELS[provider], source, key)


def post(provider, url, key, body, google=False):
    if not key or not key.isascii() or any(ord(c) < 33 or ord(c) > 126 for c in key):
        raise DocumentError(401, f"Enter a valid {provider} API key.")
    headers = {"x-goog-api-key": key} if google else {"Authorization": "Bearer " + key}
    try:
        r = httpx.post(
            url,
            json=body,
            headers=headers,
            timeout=120,
            trust_env=False,
            follow_redirects=False,
        )
        r.raise_for_status()
        data = r.json()
        if not isinstance(data, dict):
            raise TypeError()
        return data
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        hint = {
            400: "Check the model, key and input length.",
            401: "Check the API key.",
            402: "Check credits and billing.",
            403: "Check the key and model access.",
            404: "The configured model is unavailable. Check account access or contact the app maintainer.",
            429: "Rate limit or quota reached. Check usage and retry later.",
        }.get(code, "Request failed. Check provider status.")
        if code == 404 and provider == "Groq":
            hint = "The configured Groq model may be unavailable. Check your account access or ask the app maintainer to update the default."
        if code == 429:
            try:
                error = exc.response.json().get("error", {})
                if isinstance(error, dict) and (
                    error.get("code") in ("insufficient_quota", "credit_balance_exhausted")
                    or error.get("type") == "insufficient_quota"
                ):
                    hint = "API quota or credits exhausted. Check API billing; retrying alone will not help."
            except (ValueError, AttributeError):
                pass
        raise DocumentError(code, f"{provider} ({code}) · {hint}") from None
    except (httpx.HTTPError, ValueError, TypeError):
        raise DocumentError(
            502,
            f"{provider} unavailable or returned invalid data. Check your connection.",
        ) from None


def chat(cfg, messages):
    body = {
        "model": cfg.model,
        "messages": messages,
        ("max_tokens" if cfg.provider == "Gemini" else "max_completion_tokens"): 2048,
    }
    if cfg.provider == "Groq" and cfg.model in ("openai/gpt-oss-20b", "openai/gpt-oss-120b"):
        body["reasoning_effort"] = "low"
    data = post(cfg.provider, BASE[cfg.provider] + "/chat/completions", cfg.key, body)
    try:
        answer = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        if (
            not isinstance(answer, str)
            or not answer.strip()
            or not isinstance(usage, dict)
        ):
            raise ValueError()
        return {
            "message": {"content": answer},
            "model": data.get("model") or cfg.model,
            "prompt_eval_count": usage.get("prompt_tokens"),
            "eval_count": usage.get("completion_tokens"),
            "total": usage.get("total_tokens"),
        }
    except (KeyError, IndexError, TypeError, ValueError):
        raise DocumentError(
            502,
            f"{cfg.provider} returned no text. Check model compatibility or output limits.",
        ) from None


@lru_cache(maxsize=1)
def local_model():
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=EMBEDDERS["Local"])


def embeddings(cfg, texts, task):
    source = cfg.embedder
    model = EMBEDDERS[source]
    if source == "Local":
        try:
            encoder = local_model()
            if task == "query":
                texts = [
                    "Represent this sentence for searching relevant passages: " + s
                    for s in texts
                ]
            return [v.tolist() for v in encoder.embed(texts)]
        except Exception:  # noqa: BLE001 - normalize model loader and ONNX runtime failures
            raise DocumentError(
                503,
                "The local search model could not load. Check your internet connection for the first-run download and try again.",
            ) from None
    key = cfg.key if source == cfg.provider else cfg.embedding_key
    try:
        if source == "OpenAI":
            data = post(
                source,
                BASE[source] + "/embeddings",
                key,
                {
                    "model": model,
                    "input": texts,
                    "dimensions": 768,
                    "encoding_format": "float",
                },
            )
            rows = sorted(data["data"], key=lambda r: r["index"])
            if [r["index"] for r in rows] != list(range(len(texts))):
                raise KeyError()
            return [row["embedding"] for row in rows]
        if source == "Gemini":
            prefix = (
                "task: question answering | query: "
                if task == "query"
                else "title: none | text: "
            )
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:embedContent"
            return [
                post(
                    source,
                    url,
                    key,
                    {
                        "content": {"parts": [{"text": prefix + t}]},
                        "outputDimensionality": 768,
                    },
                    google=True,
                )["embedding"]["values"]
                for t in texts
            ]
    except (KeyError, IndexError, TypeError):
        raise DocumentError(502, f"Invalid {source} embedding response.") from None
    raise DocumentError(400, "Unsupported embedding model.")
