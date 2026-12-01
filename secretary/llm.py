from __future__ import annotations

import json
import uuid
from typing import Any

import requests

_SESSION_ID = str(uuid.uuid4())


class LLMError(RuntimeError):
    pass


# Backward-compatible alias
OllamaError = LLMError


def _provider(config: dict[str, Any], purpose: str = "chat") -> str:
    if purpose == "embedding":
        p = str(config.get("embedding_provider") or config.get("llm_provider") or "ollama").lower()
    else:
        p = str(config.get("llm_provider") or "ollama").lower()
    return p if p in {"ollama", "openai"} else "ollama"


def _base_url(config: dict[str, Any]) -> str:
    return str(config.get("ollama_url") or "http://127.0.0.1:11434").rstrip("/")


def _headers(config: dict[str, Any]) -> dict[str, str]:
    headers = {"Content-Type": "application/json", "User-Agent": "ai-secretary/1.0"}
    key = str(config.get("llm_api_key") or "").strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    base = _base_url(config)
    if "opencode.ai/inference" in base:
        headers["x-opencode-session"] = _SESSION_ID
    return headers


def _post_json(url: str, payload: dict[str, Any], timeout: float, headers: dict[str, str], provider: str) -> dict[str, Any]:
    try:
        response = requests.post(url, json=payload, timeout=timeout, headers=headers)
    except requests.RequestException as exc:
        raise LLMError(f"{provider} недоступен по адресу {url}: {exc}") from exc
    if response.status_code >= 400:
        raise LLMError(f"{provider} вернул ошибку {response.status_code}: {response.text[:800]}")
    try:
        data = response.json()
    except ValueError as exc:
        raise LLMError(f"{provider} вернул некорректный ответ") from exc
    return data if isinstance(data, dict) else {"value": data}


def list_models(config: dict[str, Any], timeout: float = 5) -> list[str]:
    provider = _provider(config)
    if provider == "openai":
        try:
            data = _post_json_get(_base_url(config) + "/v1/models", timeout, _headers(config), "OpenAI-compatible")
        except LLMError:
            # many free endpoints don't support /v1/models; don't break UI
            return []
        items = data.get("data", []) if isinstance(data, dict) else []
        return sorted(str(m.get("id")) for m in items if isinstance(m, dict) and m.get("id"))
    try:
        response = requests.get(_base_url(config) + "/api/tags", timeout=timeout)
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise LLMError(f"Ollama недоступен: {exc}") from exc
    models = data.get("models", []) if isinstance(data, dict) else []
    return sorted(str(model.get("name")) for model in models if model.get("name"))


def _post_json_get(url: str, timeout: float, headers: dict[str, str], provider: str) -> dict[str, Any]:
    try:
        response = requests.get(url, timeout=timeout, headers=headers)
    except requests.RequestException as exc:
        raise LLMError(f"{provider} недоступен по адресу {url}: {exc}") from exc
    if response.status_code >= 400:
        raise LLMError(f"{provider} вернул ошибку {response.status_code}: {response.text[:800]}")
    try:
        data = response.json()
    except ValueError as exc:
        raise LLMError(f"{provider} вернул некорректный ответ") from exc
    return data if isinstance(data, dict) else {"value": data}


def _extract_openai_content(data: dict[str, Any]) -> str:
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, str):
            return content.strip()
        # some providers return list parts
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, dict) and isinstance(p.get("text"), str):
                    parts.append(p["text"])
                elif isinstance(p, str):
                    parts.append(p)
            return "".join(parts).strip()
    raise LLMError("OpenAI-compatible API вернул пустой ответ")


def ollama_chat(
    config: dict[str, Any],
    messages: list[dict[str, str]],
    json_mode: bool = False,
    timeout: float | None = None,
    keep_alive: str | int | None = None,
    model: str | None = None,
) -> str:
    provider = _provider(config, "chat")
    timeout = timeout or float(config.get("llm_timeout_seconds", 900))
    model_name = model or config["llm_model"]
    if provider == "openai":
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": 0.2,
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        data = _post_json(_base_url(config) + "/v1/chat/completions", payload, timeout, _headers(config), "OpenAI-compatible")
        content = _extract_openai_content(data)
        if not content:
            raise LLMError("OpenAI-compatible API вернул пустой ответ")
        return content

    payload = {
        "model": model_name,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_ctx": int(config.get("llm_num_ctx", 16384)),
        },
    }
    if json_mode:
        payload["format"] = "json"
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive
    data = _post_json(_base_url(config) + "/api/chat", payload, timeout, {}, "Ollama")
    message = data.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not content or not str(content).strip():
        raise LLMError("Ollama вернул пустой ответ")
    return str(content).strip()


def ollama_embed(config: dict[str, Any], text: str, timeout: float = 180) -> list[float]:
    model = config.get("embedding_model") or ""
    if not model:
        raise LLMError("Модель эмбеддингов не настроена")
    provider = _provider(config, "embedding")
    if provider == "openai":
        payload = {"model": model, "input": text}
        data = _post_json(_base_url(config) + "/v1/embeddings", payload, timeout, _headers(config), "OpenAI-compatible")
        items = data.get("data")
        if isinstance(items, list) and items and isinstance(items[0], dict) and isinstance(items[0].get("embedding"), list):
            return [float(v) for v in items[0]["embedding"]]
        raise LLMError("OpenAI-compatible API не вернул эмбеддинг")

    try:
        data = _post_json(_base_url(config) + "/api/embed", {"model": model, "input": text}, timeout, {}, "Ollama")
        embeddings = data.get("embeddings")
        if isinstance(embeddings, list) and embeddings and isinstance(embeddings[0], list):
            return [float(value) for value in embeddings[0]]
    except LLMError:
        pass
    data = _post_json(_base_url(config) + "/api/embeddings", {"model": model, "prompt": text}, timeout, {}, "Ollama")
    embedding = data.get("embedding")
    if not isinstance(embedding, list):
        raise LLMError("Ollama не вернул эмбеддинг")
    return [float(value) for value in embedding]
