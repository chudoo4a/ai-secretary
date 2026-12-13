from __future__ import annotations

import json
import re
import uuid
from typing import Any

import requests

from .config import DEFAULTS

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


def _base_url(config: dict[str, Any], purpose: str = "chat") -> str:
    if purpose == "embedding":
        url = str(config.get("embedding_url") or "").strip()
        if url:
            return url.rstrip("/")
        # Backward compat: old configs used shared ollama_url.
        return str(config.get("ollama_url") or "http://127.0.0.1:11434").rstrip("/")
    return str(config.get("ollama_url") or "http://127.0.0.1:11434").rstrip("/")


def _headers(config: dict[str, Any], purpose: str = "chat") -> dict[str, str]:
    headers = {"Content-Type": "application/json", "User-Agent": "ai-secretary/1.0"}
    if purpose == "embedding":
        # Для локальных Ollama-эмбеддингов ключ не нужен и не должен утекать.
        provider = _provider(config, purpose="embedding")
        key = str(config.get("embedding_api_key") or "").strip()
        if provider == "ollama" and not key:
            key = ""
        elif not key:
            # Явного embedding_api_key нет — не переиспользуем chat key на чужой endpoint.
            key = ""
    else:
        key = str(config.get("llm_api_key") or "").strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    base = _base_url(config, purpose=purpose)
    if "opencode.ai/inference" in base and purpose != "embedding":
        headers["x-opencode-session"] = _SESSION_ID
    return headers


def _sanitize_provider_error(text: str, limit: int = 300) -> str:
    t = str(text or "")
    t = re.sub(r"Bearer\s+[A-Za-z0-9._\-]+", "Bearer ***", t, flags=re.IGNORECASE)
    t = re.sub(r"(api[_-]?key|token|password)\s*[:=]\s*[^\s,;]+", r"\1=***", t, flags=re.IGNORECASE)
    t = t.replace("\n", " ").strip()
    return t[:limit]


def _post_json(url: str, payload: dict[str, Any], timeout: float, headers: dict[str, str], provider: str) -> dict[str, Any]:
    try:
        response = requests.post(url, json=payload, timeout=timeout, headers=headers)
    except requests.RequestException as exc:
        raise LLMError(f"{provider} недоступен по адресу {url}: {exc}") from exc
    if response.status_code >= 400:
        raise LLMError(f"{provider} вернул ошибку {response.status_code}: {_sanitize_provider_error(response.text)}")
    try:
        data = response.json()
    except ValueError as exc:
        raise LLMError(f"{provider} вернул некорректный ответ") from exc
    return data if isinstance(data, dict) else {"value": data}


def list_model_info(config: dict[str, Any], timeout: float = 8) -> list[dict[str, Any]]:
    provider = _provider(config)
    result: list[dict[str, Any]] = []
    if provider == "openai":
        try:
            data = _post_json_get(_base_url(config) + "/v1/models", timeout, _headers(config), "OpenAI-compatible")
        except LLMError as exc:
            raise
        items = data.get("data", []) if isinstance(data, dict) else []
        for m in items:
            if not isinstance(m, dict) or not m.get("id"):
                continue
            cost = m.get("cost", {})
            text = cost.get("text", {}) if isinstance(cost, dict) else {}
            inp = text.get("input", {}) if isinstance(text, dict) else {}
            out = text.get("output", {}) if isinstance(text, dict) else {}
            in_price = inp.get("price") if isinstance(inp, dict) else None
            out_price = out.get("price") if isinstance(out, dict) else None
            free = in_price == 0 and out_price == 0
            result.append(
                {
                    "id": str(m.get("id")),
                    "name": str(m.get("name") or m.get("id")),
                    "type": str(m.get("type") or "chat"),
                    "free": bool(free),
                    "input_price": in_price,
                    "output_price": out_price,
                }
            )
        return sorted(result, key=lambda x: (not x["free"], x["id"]))
    try:
        response = requests.get(_base_url(config) + "/api/tags", timeout=timeout)
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise LLMError(f"Ollama недоступен: {exc}") from exc
    models = data.get("models", []) if isinstance(data, dict) else []
    for m in models:
        if isinstance(m, dict) and m.get("name"):
            result.append({"id": str(m["name"]), "name": str(m["name"]), "type": "chat", "free": True, "input_price": 0, "output_price": 0})
    return sorted(result, key=lambda x: x["id"])


def list_models(config: dict[str, Any], timeout: float = 5) -> list[str]:
    return [m["id"] for m in list_model_info(config, timeout=timeout)]


def _post_json_get(url: str, timeout: float, headers: dict[str, str], provider: str) -> dict[str, Any]:
    try:
        response = requests.get(url, timeout=timeout, headers=headers)
    except requests.RequestException as exc:
        raise LLMError(f"{provider} недоступен по адресу {url}: {exc}") from exc
    if response.status_code >= 400:
        raise LLMError(f"{provider} вернул ошибку {response.status_code}: {_sanitize_provider_error(response.text)}")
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
            # Лимит слоёв на GPU — ограничивает пик VRAM (см. llm_num_gpu в конфиге).
            "num_gpu": int(config.get("llm_num_gpu", DEFAULTS["llm_num_gpu"])),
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
        data = _post_json(_base_url(config, "embedding") + "/v1/embeddings", payload, timeout, _headers(config, "embedding"), "OpenAI-compatible")
        items = data.get("data")
        if isinstance(items, list) and items and isinstance(items[0], dict) and isinstance(items[0].get("embedding"), list):
            return [float(v) for v in items[0]["embedding"]]
        raise LLMError("OpenAI-compatible API не вернул эмбеддинг")

    options = {
        "num_gpu": int(config.get("llm_num_gpu", DEFAULTS.get("llm_num_gpu", 0))),
    }
    keep_alive = config.get("llm_keep_alive")
    try:
        payload: dict[str, Any] = {"model": model, "input": text, "options": options}
        if keep_alive is not None and str(keep_alive).strip() != "":
            payload["keep_alive"] = keep_alive
        data = _post_json(_base_url(config, "embedding") + "/api/embed", payload, timeout, _headers(config, "embedding"), "Ollama")
        embeddings = data.get("embeddings")
        if isinstance(embeddings, list) and embeddings and isinstance(embeddings[0], list):
            return [float(value) for value in embeddings[0]]
    except LLMError:
        pass
    payload2: dict[str, Any] = {"model": model, "prompt": text, "options": options}
    if keep_alive is not None and str(keep_alive).strip() != "":
        payload2["keep_alive"] = keep_alive
    data = _post_json(_base_url(config, "embedding") + "/api/embeddings", payload2, timeout, _headers(config, "embedding"), "Ollama")
    embedding = data.get("embedding")
    if not isinstance(embedding, list):
        raise LLMError("Ollama не вернул эмбеддинг")
    return [float(value) for value in embedding]
