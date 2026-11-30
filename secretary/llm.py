from __future__ import annotations

from typing import Any

import requests


class OllamaError(RuntimeError):
    pass


def _url(config: dict[str, Any], path: str) -> str:
    return config["ollama_url"].rstrip("/") + path


def _post(
    config: dict[str, Any], path: str, payload: dict[str, Any], timeout: float
) -> dict[str, Any]:
    try:
        response = requests.post(_url(config, path), json=payload, timeout=timeout)
    except requests.RequestException as exc:
        raise OllamaError(f"Ollama недоступен по адресу {config['ollama_url']}: {exc}") from exc
    if response.status_code >= 400:
        raise OllamaError(f"Ollama вернул ошибку {response.status_code}: {response.text[:800]}")
    try:
        data = response.json()
    except ValueError as exc:
        raise OllamaError("Ollama вернул некорректный ответ") from exc
    return data if isinstance(data, dict) else {"value": data}


def list_models(config: dict[str, Any], timeout: float = 5) -> list[str]:
    try:
        response = requests.get(_url(config, "/api/tags"), timeout=timeout)
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise OllamaError(f"Ollama недоступен: {exc}") from exc
    models = data.get("models", []) if isinstance(data, dict) else []
    return sorted(str(model.get("name")) for model in models if model.get("name"))


def ollama_chat(
    config: dict[str, Any],
    messages: list[dict[str, str]],
    json_mode: bool = False,
    timeout: float | None = None,
    keep_alive: str | int | None = None,
    model: str | None = None,
) -> str:
    payload: dict[str, Any] = {
        "model": model or config["llm_model"],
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
    data = _post(
        config,
        "/api/chat",
        payload,
        timeout or float(config.get("llm_timeout_seconds", 900)),
    )
    message = data.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not content or not str(content).strip():
        raise OllamaError("Ollama вернул пустой ответ")
    return str(content).strip()


def ollama_embed(config: dict[str, Any], text: str, timeout: float = 180) -> list[float]:
    model = config.get("embedding_model") or ""
    if not model:
        raise OllamaError("Модель эмбеддингов не настроена")
    try:
        data = _post(
            config,
            "/api/embed",
            {"model": model, "input": text},
            timeout,
        )
        embeddings = data.get("embeddings")
        if isinstance(embeddings, list) and embeddings and isinstance(embeddings[0], list):
            return [float(value) for value in embeddings[0]]
    except OllamaError:
        pass
    data = _post(
        config,
        "/api/embeddings",
        {"model": model, "prompt": text},
        timeout,
    )
    embedding = data.get("embedding")
    if not isinstance(embedding, list):
        raise OllamaError("Ollama не вернул эмбеддинг")
    return [float(value) for value in embedding]
