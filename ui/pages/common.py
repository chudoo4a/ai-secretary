from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from secretary.utils import format_ts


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


_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n|\Z)", re.S)
_FRONTMATTER_LINE_RE = re.compile(r"[A-Za-z_][\w-]*\s*:")


def strip_frontmatter(text: str) -> str:
    """Снять YAML-frontmatter, если блок похож на него (строки key: value).

    Горизонтальные разделители '---' в теле документа не трогаем.
    """
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return text
    lines = [ln for ln in match.group(1).split("\n") if ln.strip()]
    if lines and all(_FRONTMATTER_LINE_RE.match(ln) for ln in lines):
        return text[match.end():]
    return text


def markdown_to_plain(markdown: str) -> str:
    text = strip_frontmatter(str(markdown or ""))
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

    return markdown_to_pdf_bytes(strip_frontmatter(str(markdown or "")), title or "Конспект")
