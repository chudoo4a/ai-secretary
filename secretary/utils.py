from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import tempfile
from datetime import date, datetime
from pathlib import Path
from typing import Any


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="microseconds")

PASSWORD_PREFIX = "pbkdf2_sha256"
PASSWORD_ITERATIONS = 260000


def secure_chmod(path: Path, mode: int) -> None:
    try:
        Path(path).chmod(mode)
    except OSError:
        pass


def ensure_private_dir(path: Path, mode: int = 0o700) -> Path:
    directory = Path(path).expanduser()
    existed = directory.exists()
    directory.mkdir(parents=True, exist_ok=True)
    # Не менять права существующих каталогов (могут быть общими/настроенными вручную).
    if not existed:
        secure_chmod(directory, mode)
    return directory


def atomic_write_text(path: Path, text: str, mode: int = 0o600) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{target.name}.", dir=str(target.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, target)
        directory_descriptor = os.open(str(target.parent), os.O_DIRECTORY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return target


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PASSWORD_ITERATIONS
    )
    return "$".join(
        (
            PASSWORD_PREFIX,
            str(PASSWORD_ITERATIONS),
            base64.b64encode(salt).decode("ascii"),
            base64.b64encode(digest).decode("ascii"),
        )
    )


def verify_password(password: str, stored: str) -> bool:
    if not stored:
        return False
    if not stored.startswith(f"{PASSWORD_PREFIX}$"):
        return hmac.compare_digest(
            password.encode("utf-8"), str(stored).encode("utf-8")
        )
    try:
        _prefix, iterations, salt_text, digest_text = stored.split("$", 3)
        salt = base64.b64decode(salt_text.encode("ascii"))
        expected = base64.b64decode(digest_text.encode("ascii"))
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, int(iterations)
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


def auth_fingerprint(password: str) -> str:
    return hashlib.sha256(str(password).encode("utf-8")).hexdigest()[:16]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(path: Path, size: int, mtime_ns: int) -> str:
    raw = f"{path.resolve()}|{size}|{mtime_ns}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()


def format_ts(seconds: float | int | None) -> str:
    if seconds is None:
        return "00:00"
    total = max(0, int(float(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def slugify(value: str, limit: int = 80) -> str:
    cleaned = re.sub(r"[^\w\s-]", " ", value, flags=re.UNICODE)
    cleaned = re.sub(r"[\s_-]+", "_", cleaned, flags=re.UNICODE).strip("_")
    return (cleaned or "meeting")[:limit]


def split_text(text: str, max_chars: int) -> list[str]:
    if max_chars <= 0:
        return [text]
    lines = text.splitlines(keepends=True)
    parts: list[str] = []
    current = ""
    for line in lines:
        if len(line) > max_chars:
            if current:
                parts.append(current)
                current = ""
            for offset in range(0, len(line), max_chars):
                parts.append(line[offset : offset + max_chars])
            continue
        if current and len(current) + len(line) > max_chars:
            parts.append(current)
            current = line
        else:
            current += line
    if current:
        parts.append(current)
    return [part for part in parts if part.strip()] or [text]


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
        return value if isinstance(value, dict) else {"summary": value}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                value = json.loads(match.group(0))
                return value if isinstance(value, dict) else {"summary": value}
            except json.JSONDecodeError:
                pass
    return {"summary": text.strip()}


def as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, str):
        parts = [part.strip() for part in re.split(r"\n+", value) if part.strip()]
        return parts or [value.strip()]
    return [value]


def item_to_text(value: Any) -> str:
    if isinstance(value, dict):
        parts: list[str] = []
        for key, item in value.items():
            if item is None or item == "":
                continue
            if isinstance(item, (list, tuple)):
                item = ", ".join(str(entry) for entry in item)
            parts.append(f"{key}: {item}")
        return "; ".join(parts)
    return str(value).strip()


def normalize_summary(data: dict[str, Any]) -> dict[str, Any]:
    brief = (
        data.get("краткое_содержание")
        or data.get("краткое содержание")
        or data.get("summary")
        or data.get("итог")
        or ""
    )
    topics = as_list(data.get("ключевые_темы") or data.get("темы") or data.get("topics"))
    decisions = as_list(data.get("решения") or data.get("decisions"))
    tasks = as_list(data.get("задачи") or data.get("tasks"))
    risks = as_list(data.get("риски") or data.get("risks"))
    participants = as_list(data.get("участники") or data.get("participants"))
    questions = as_list(data.get("открытые_вопросы") or data.get("вопросы") or data.get("questions"))

    lines: list[str] = []
    if brief:
        lines.extend(["## Краткое содержание", item_to_text(brief), ""])
    if topics:
        lines.append("## Ключевые темы")
        lines.extend(f"- {item_to_text(item)}" for item in topics)
        lines.append("")
    if decisions:
        lines.append("## Решения")
        lines.extend(f"- {item_to_text(item)}" for item in decisions)
        lines.append("")
    if tasks:
        lines.append("## Задачи")
        lines.extend(f"- {item_to_text(item)}" for item in tasks)
        lines.append("")
    if risks:
        lines.append("## Риски")
        lines.extend(f"- {item_to_text(item)}" for item in risks)
        lines.append("")
    if participants:
        lines.append("## Участники")
        lines.extend(f"- {item_to_text(item)}" for item in participants)
        lines.append("")
    if questions:
        lines.append("## Открытые вопросы")
        lines.extend(f"- {item_to_text(item)}" for item in questions)
        lines.append("")

    markdown = "\n".join(lines).strip()
    if not markdown and brief:
        markdown = item_to_text(brief)

    return {
        "markdown": markdown,
        "decisions": [item_to_text(item) for item in decisions],
        "tasks": [item_to_text(item) for item in tasks],
        "participants": [item_to_text(item) for item in participants],
    }


def parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return datetime.strptime(value[:10], "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


def today_iso() -> str:
    return date.today().isoformat()


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def status_label(status: str) -> str:
    mapping = {
        "queued": "В очереди",
        "processing": "Обрабатывается",
        "done": "Готово",
        "error": "Ошибка",
        "duplicate": "Дубль",
        "needs_diarization": "Ожидает диаризацию",
    }
    return mapping.get(status, status)
