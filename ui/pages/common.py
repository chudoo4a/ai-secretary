from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from secretary.utils import format_ts, status_label


def meetings_frame(meetings: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for meeting in meetings:
        rows.append(
            {
                "ID": meeting["id"],
                "Дата": meeting.get("meeting_date") or "",
                "Название": meeting.get("title") or meeting["file_name"],
                "Статус": status_label(meeting["status"]),
                "Длительность": format_ts(meeting.get("duration_sec")),
                "Ошибка": (meeting.get("error") or "")[:120],
            }
        )
    return pd.DataFrame(rows)


def inbox_count(config: dict[str, Any]) -> int:
    path = Path(config["watch_dir"]).expanduser()
    if not path.exists():
        return 0
    extensions = {str(item).lower() for item in config.get("extensions", [])}
    count = 0
    try:
        entries = list(path.iterdir())
    except OSError:
        return 0
    for item in entries:
        if item.is_file() and not item.is_symlink() and item.suffix.lower() in extensions and not item.name.startswith("."):
            count += 1
    return count


def meeting_label(meeting: dict[str, Any]) -> str:
    status = meeting["status"]
    badge = {"queued": "очередь", "processing": "в работе", "error": "ошибка"}.get(status, status)
    if status == "done" and int(meeting.get("needs_diarization") or 0) in (1, 2):
        badge = "диаризация"
    name = meeting.get("title") or meeting["file_name"]
    date = meeting.get("meeting_date") or ""
    return f"#{meeting['id']} · {date} · {name} · {badge}"


def transcript_markdown(segments: list[dict[str, Any]], mapping: dict[str, str]) -> str:
    lines = []
    for segment in segments:
        speaker = segment.get("speaker") or ""
        speaker = mapping.get(speaker, speaker)
        start = format_ts(segment.get("start_sec"))
        if speaker:
            lines.append(f"**[{start}] {speaker}:** {segment.get('text', '')}")
        else:
            lines.append(f"**[{start}]** {segment.get('text', '')}")
    return "\n\n".join(lines)


def transcript_plain(segments: list[dict[str, Any]], mapping: dict[str, str]) -> str:
    lines = []
    for segment in segments:
        speaker = segment.get("speaker") or ""
        speaker = mapping.get(speaker, speaker)
        start = format_ts(segment.get("start_sec"))
        prefix = f"[{start}] {speaker}: " if speaker else f"[{start}] "
        lines.append(prefix + str(segment.get("text", "")))
    return "\n".join(lines)


def markdown_content(meeting: dict[str, Any]) -> str:
    path = meeting.get("markdown_path")
    if path and Path(path).exists():
        try:
            return Path(path).read_text(encoding="utf-8")
        except OSError:
            pass
    return str(meeting.get("summary") or "")


_MD_INLINE = (
    (re.compile(r"!\[([^\]]*)\]\([^)]*\)"), r"\1"),
    (re.compile(r"\[([^\]]+)\]\([^)]*\)"), r"\1"),
    (re.compile(r"\*\*([^*]+)\*\*"), r"\1"),
    (re.compile(r"__([^_]+)__"), r"\1"),
    (re.compile(r"`([^`]+)`"), r"\1"),
    (re.compile(r"(?<!\w)\*([^*\n]+)\*(?!\w)"), r"\1"),
    (re.compile(r"(?<!\w)_([^_\n]+)_(?!\w)"), r"\1"),
    (re.compile(r"~~([^~]+)~~"), r"\1"),
)


def markdown_to_plain(markdown: str) -> str:
    text = str(markdown or "")
    text = re.sub(r"^\s*---\s*\n.*?\n---\s*\n", "", text, count=1, flags=re.S)
    for pattern, repl in _MD_INLINE:
        text = pattern.sub(repl, text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.M)
    text = re.sub(r"^\s*>\s?", "", text, flags=re.M)
    text = re.sub(r"^\s*[-*+]\s+", "• ", text, flags=re.M)
    text = re.sub(r"^\s*([-*_])\1{2,}\s*$", "", text, flags=re.M)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def summary_txt(meeting: dict[str, Any]) -> str:
    return markdown_to_plain(markdown_content(meeting))


def summary_pdf(markdown: str, title: str = "Конспект") -> bytes:
    from secretary.report_export import markdown_to_pdf_bytes

    return markdown_to_pdf_bytes(markdown, title or "Конспект")
