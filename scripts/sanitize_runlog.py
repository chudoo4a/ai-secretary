#!/usr/bin/env python3
"""Sanitize diagnostic run logs before publishing.

Replaces absolute paths/usernames and obvious file names in JSONL/text logs.
Usage:
  python3 scripts/sanitize_runlog.py input.jsonl > output.jsonl
  python3 scripts/sanitize_runlog.py --text input.log > output.log
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

PATH_RE = re.compile(r"(/home/[^/\s]+|[A-Z]:\\\\[^\s\"']+)")
MEDIA_RE = re.compile(r"([A-Za-z0-9_\-А-Яа-яЁё .()\[\]]+\.(?:mp4|mkv|wav|mp3|m4a|webm|mov))")


def sanitize_text(text: str) -> str:
    text = PATH_RE.sub("<path>", text)
    text = MEDIA_RE.sub("<media>", text)
    return text


def sanitize_jsonl_line(line: str) -> str:
    line = line.rstrip("\n")
    if not line.strip():
        return line
    try:
        obj = json.loads(line)
    except Exception:
        return sanitize_text(line)
    def walk(v):
        if isinstance(v, str):
            return sanitize_text(v)
        if isinstance(v, list):
            return [walk(x) for x in v]
        if isinstance(v, dict):
            return {k: walk(val) for k, val in v.items()}
        return v
    return json.dumps(walk(obj), ensure_ascii=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--text", action="store_true", help="Treat input as plain text")
    args = ap.parse_args()
    data = Path(args.input).read_text(encoding="utf-8", errors="ignore")
    if args.text:
        print(sanitize_text(data), end="")
    else:
        for line in data.splitlines():
            print(sanitize_jsonl_line(line))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
