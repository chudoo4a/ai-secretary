from __future__ import annotations

import fcntl
import json
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterator

from .utils import (
    PASSWORD_PREFIX,
    atomic_write_text,
    ensure_private_dir,
    hash_password,
    secure_chmod,
)

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.json"
LOCK_PATH = ROOT / ".config.lock"

PATH_KEYS = ("watch_dir", "library_dir", "reports_dir", "models_dir", "db_path")

DEFAULTS: dict[str, Any] = {
    "watch_dir": str(ROOT / "inbox"),
    "library_dir": str(ROOT / "library"),
    "reports_dir": str(ROOT / "reports"),
    "models_dir": str(ROOT / "models"),
    "db_path": str(ROOT / "secretary.db"),
    "language": "ru",
    "whisper_model": "medium",
    "whisper_device": "auto",
    "whisper_compute_type": "int8_float16",
    "diarization_enabled": False,
    "diarization_device": "auto",
    "diarization_allow_cuda_wsl": False,
    "diarization_cuda_memory_fraction": 0.6,
    "diarization_cuda_window_seconds": 120,
    "diarization_inline_timeout_seconds": 900,
    "hf_token": "",
    "ollama_url": "http://127.0.0.1:11434",
    "llm_provider": "ollama",
    "llm_api_key": "",
    "llm_model": "qwen2.5-coder:7b",
    "chat_model": "qwen2.5:3b",
    "embedding_model": "",
    "embedding_provider": "ollama",
    "embedding_url": "",
    "embedding_api_key": "",
    "llm_num_ctx": 16384,
    "llm_num_gpu": 22,
    "llm_timeout_seconds": 900,
    "summary_chunk_chars": 16000,
    "chunk_chars": 1400,
    "chat_context_chunks": 8,
    "report_context_chunks": 20,
    "worker_poll_seconds": 10,
    "file_stability_seconds": 20,
    "process_timeout_seconds": 7200,
    "process_stage_timeout_seconds": 900,
    "process_hard_timeout_seconds": 7200,
    "process_max_attempts": 2,
    "diarization_max_seconds": 1800,
    "glossary_enabled": True,
    "glossary_apply_in_prompt": True,
    "project_rules": [],
    "extensions": [
        ".mp4",
        ".mkv",
        ".mov",
        ".avi",
        ".webm",
        ".wav",
        ".mp3",
        ".m4a",
        ".ogg",
        ".flac",
    ],
    "ui_password": "",
}


class ConfigError(ValueError):
    pass


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def _as_int(value: Any, key: str, minimum: int, maximum: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"«{key}» должно быть целым числом") from exc
    if number < minimum or number > maximum:
        raise ConfigError(f"«{key}» должно быть от {minimum} до {maximum}")
    return number


def _as_bool(value: Any, key: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on", "да"}:
            return True
        if normalized in {"0", "false", "no", "off", "нет", ""}:
            return False
    raise ConfigError(f"«{key}» должно быть логическим значением")


def _as_text(value: Any, key: str, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"«{key}» должно быть строкой")
    text = value.strip()
    if not text and not allow_empty:
        raise ConfigError(f"«{key}» не может быть пустым")
    return text


def _resolve_path(value: Any, key: str) -> str:
    text = _as_text(value, key)
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return str(path.resolve())


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise ConfigError("Настройки должны быть JSON-объектом")
    result = deepcopy(config)
    for key in PATH_KEYS:
        result[key] = _resolve_path(result.get(key), key)
    db_path = Path(result["db_path"])
    if db_path.exists() and db_path.is_dir():
        raise ConfigError("«db_path» указывает на каталог, нужен файл SQLite")
    for key in ("watch_dir", "library_dir", "reports_dir", "models_dir"):
        path = Path(result[key])
        if path.exists() and not path.is_dir():
            raise ConfigError(f"«{key}» должен быть каталогом")

    result["language"] = _as_text(result.get("language"), "language", allow_empty=True)
    result["whisper_model"] = _as_text(result.get("whisper_model"), "whisper_model")
    result["whisper_device"] = _as_text(result.get("whisper_device"), "whisper_device")
    if result["whisper_device"] not in {"auto", "cuda", "cpu"}:
        raise ConfigError("«whisper_device» должен быть auto, cuda или cpu")
    result["whisper_compute_type"] = _as_text(
        result.get("whisper_compute_type"), "whisper_compute_type"
    )
    result["ollama_url"] = _as_text(result.get("ollama_url"), "ollama_url").rstrip("/")
    if not result["ollama_url"].startswith(("http://", "https://")):
        raise ConfigError("«ollama_url» должен начинаться с http:// или https://")
    result["llm_provider"] = _as_text(result.get("llm_provider") or "ollama", "llm_provider").lower()
    if result["llm_provider"] not in {"ollama", "openai"}:
        raise ConfigError("«llm_provider» должен быть ollama или openai")
    result["llm_api_key"] = _as_text(result.get("llm_api_key"), "llm_api_key", allow_empty=True)
    result["llm_model"] = _as_text(result.get("llm_model"), "llm_model")
    result["chat_model"] = _as_text(
        result.get("chat_model") or result["llm_model"], "chat_model"
    )
    result["embedding_model"] = _as_text(
        result.get("embedding_model"), "embedding_model", allow_empty=True
    )
    result["embedding_provider"] = _as_text(
        result.get("embedding_provider") or result["llm_provider"] or "ollama",
        "embedding_provider",
    ).lower()
    if result["embedding_provider"] not in {"ollama", "openai"}:
        raise ConfigError("«embedding_provider» должен быть ollama или openai")
    result["hf_token"] = _as_text(result.get("hf_token"), "hf_token", allow_empty=True)
    result["ui_password"] = _as_text(
        result.get("ui_password"), "ui_password", allow_empty=True
    )
    result["diarization_enabled"] = _as_bool(
        result.get("diarization_enabled"), "diarization_enabled"
    )
    result["diarization_device"] = _as_text(
        result.get("diarization_device") or "auto", "diarization_device"
    ).lower()
    if result["diarization_device"] not in {"auto", "cpu", "cuda"}:
        raise ConfigError("«diarization_device» должен быть auto, cpu или cuda")
    result["diarization_allow_cuda_wsl"] = _as_bool(
        result.get("diarization_allow_cuda_wsl"), "diarization_allow_cuda_wsl"
    )
    try:
        result["diarization_cuda_memory_fraction"] = float(result.get("diarization_cuda_memory_fraction", 0.6))
    except Exception:
        result["diarization_cuda_memory_fraction"] = 0.6
    result["diarization_cuda_memory_fraction"] = min(max(result["diarization_cuda_memory_fraction"], 0.2), 0.95)
    result["diarization_cuda_window_seconds"] = _as_int(
        result.get("diarization_cuda_window_seconds"), "diarization_cuda_window_seconds", 60, 600
    )
    result["diarization_inline_timeout_seconds"] = _as_int(
        result.get("diarization_inline_timeout_seconds"), "diarization_inline_timeout_seconds", 60, 7200
    )
    result["glossary_enabled"] = _as_bool(result.get("glossary_enabled"), "glossary_enabled")
    result["glossary_apply_in_prompt"] = _as_bool(
        result.get("glossary_apply_in_prompt"), "glossary_apply_in_prompt"
    )
    result["llm_num_ctx"] = _as_int(result.get("llm_num_ctx"), "llm_num_ctx", 512, 1048576)
    # Слои модели, отдаваемые в GPU Ollama. Ограничивает пик VRAM: полный offload
    # qwen2.5:7b (32 слоя) на карте 6 ГБ даёт пик ~5.3 ГБ и провоцирует зависания
    # dxg в WSL; замеры при llm_num_ctx=16384: 24 слоя — ~4.7 ГБ, 22 — ~4.4 ГБ,
    # 20 — ~4.0 ГБ, 0 — CPU без расхода VRAM. Цена лимита: генерация ~17 ток/с
    # вместо ~35 и −7% на prefill.
    result["llm_num_gpu"] = _as_int(result.get("llm_num_gpu"), "llm_num_gpu", 0, 1000)
    result["llm_timeout_seconds"] = _as_int(
        result.get("llm_timeout_seconds"), "llm_timeout_seconds", 10, 86400
    )
    result["summary_chunk_chars"] = _as_int(
        result.get("summary_chunk_chars"), "summary_chunk_chars", 500, 200000
    )
    result["chunk_chars"] = _as_int(result.get("chunk_chars"), "chunk_chars", 200, 20000)
    result["chat_context_chunks"] = _as_int(
        result.get("chat_context_chunks"), "chat_context_chunks", 1, 200
    )
    result["report_context_chunks"] = _as_int(
        result.get("report_context_chunks"), "report_context_chunks", 1, 500
    )
    result["worker_poll_seconds"] = _as_int(
        result.get("worker_poll_seconds"), "worker_poll_seconds", 1, 3600
    )
    result["file_stability_seconds"] = _as_int(
        result.get("file_stability_seconds"), "file_stability_seconds", 0, 3600
    )
    result["process_timeout_seconds"] = _as_int(
        result.get("process_timeout_seconds"), "process_timeout_seconds", 60, 86400
    )
    result["process_stage_timeout_seconds"] = _as_int(
        result.get("process_stage_timeout_seconds"), "process_stage_timeout_seconds", 60, 86400
    )
    result["process_hard_timeout_seconds"] = _as_int(
        result.get("process_hard_timeout_seconds"), "process_hard_timeout_seconds", 60, 86400
    )
    result["process_max_attempts"] = _as_int(
        result.get("process_max_attempts"), "process_max_attempts", 1, 5
    )
    result["diarization_max_seconds"] = _as_int(
        result.get("diarization_max_seconds"), "diarization_max_seconds", 60, 86400
    )

    extensions = result.get("extensions")
    if not isinstance(extensions, (list, tuple)) or not extensions:
        raise ConfigError("«extensions» должен быть непустым списком")
    normalized: list[str] = []
    for item in extensions:
        if not isinstance(item, str) or not item.strip():
            raise ConfigError("в «extensions» должны быть строки с расширениями")
        value = item.strip().lower()
        if not value.startswith("."):
            value = "." + value
        normalized.append(value)
    result["extensions"] = sorted(set(normalized))
    raw_rules = result.get("project_rules", [])
    if not isinstance(raw_rules, list):
        raise ConfigError("«project_rules» должен быть списком")
    rules: list[dict[str, str]] = []
    for idx, item in enumerate(raw_rules):
        if not isinstance(item, dict):
            raise ConfigError(f"«project_rules[{idx}]» должен быть объектом")
        name = _as_text(item.get("name"), f"project_rules[{idx}].name", allow_empty=False)
        pattern = _as_text(item.get("pattern"), f"project_rules[{idx}].pattern", allow_empty=False)
        rules.append({"name": name, "pattern": pattern})
    # dedupe by casefolded name+pattern, keep order
    seen: set[tuple[str, str]] = set()
    deduped: list[dict[str, str]] = []
    for r in rules:
        k = (r["name"].casefold(), r["pattern"].casefold())
        if k in seen:
            continue
        seen.add(k)
        deduped.append(r)
    result["project_rules"] = deduped
    return result


def load_config() -> dict[str, Any]:
    if not CONFIG_PATH.exists():
        return validate_config(deepcopy(DEFAULTS))
    secure_chmod(CONFIG_PATH, 0o600)
    try:
        raw = CONFIG_PATH.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"Не удалось прочитать {CONFIG_PATH}: {exc}") from exc
    try:
        loaded = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"Файл {CONFIG_PATH} повреждён. Исправьте его или восстановите из "
            f"{CONFIG_PATH.name}.bak"
        ) from exc
    if not isinstance(loaded, dict):
        raise ConfigError(f"Файл {CONFIG_PATH} должен содержать JSON-объект")
    return validate_config(_merge(DEFAULTS, loaded))


def ensure_dirs(config: dict[str, Any]) -> None:
    validated = validate_config(config)
    watch_dir = Path(validated["watch_dir"])
    watch_dir.mkdir(parents=True, exist_ok=True)
    for key in ("library_dir", "reports_dir", "models_dir"):
        ensure_private_dir(Path(validated[key]))
    Path(validated["db_path"]).parent.mkdir(parents=True, exist_ok=True)
    logs_dir = ensure_private_dir(ROOT / "logs")
    for log_file in logs_dir.glob("*.log"):
        secure_chmod(log_file, 0o600)


@contextmanager
def _config_lock() -> Iterator[None]:
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    handle = LOCK_PATH.open("a+", encoding="utf-8")
    secure_chmod(LOCK_PATH, 0o600)
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def save_config(updates: dict[str, Any]) -> dict[str, Any]:
    with _config_lock():
        current = load_config()
        merged = validate_config(_merge(current, updates))
        if merged["ui_password"] and not merged["ui_password"].startswith(
            f"{PASSWORD_PREFIX}$"
        ):
            merged["ui_password"] = hash_password(merged["ui_password"])
        ensure_dirs(merged)
        if CONFIG_PATH.exists():
            backup = CONFIG_PATH.with_name(CONFIG_PATH.name + ".bak")
            previous = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(previous, dict):
                # Секреты не дублируем в backup; hash пароля UI сохраняем, чтобы
                # восстановление backup не отключало защиту.
                for key in ("hf_token", "llm_api_key", "embedding_api_key"):
                    previous[key] = ""
            atomic_write_text(
                backup,
                json.dumps(previous, ensure_ascii=False, indent=2) + "\n",
                0o600,
            )
        atomic_write_text(
            CONFIG_PATH,
            json.dumps(merged, ensure_ascii=False, indent=2) + "\n",
            0o600,
        )
        return merged
