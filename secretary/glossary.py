from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GlossaryRule:
    term_id: int | None
    canonical: str
    alias: str
    description: str = ""
    project_id: int | None = None


@dataclass
class GlossaryHit:
    term_id: int | None
    canonical: str
    alias: str
    count: int


def _normalize_alias(value: Any) -> str:
    return " ".join(str(value or "").split()).strip()


def _alias_inside_canonical(alias: str, canonical: str) -> bool:
    """Алиас встречается в каноническом названии целым словом?"""
    if alias.casefold() not in canonical.casefold():
        return False
    return re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", canonical, re.IGNORECASE) is not None


def build_rules(terms: list[dict[str, Any]], *, min_alias_len: int = 2) -> list[GlossaryRule]:
    """Compile-safe rule metadata from glossary term rows.

    Rules are sorted by alias length desc so longer phrases win in alternation.
    Aliases equal to their canonical (casefold) are skipped, as are aliases that
    occur as a whole word inside ANY canonical of the rule set: such an alias would
    re-match the text it just produced and multiply on every re-application
    (non-idempotent, e.g. canonical "РТК Ключ" with alias "ртк").
    """
    enabled_terms = [t for t in (terms or []) if t and int(t.get("enabled", 1))]
    canonicals: list[str] = []
    for term in enabled_terms:
        canonical = _normalize_alias(term.get("canonical"))
        if canonical:
            canonicals.append(canonical)

    raw: list[GlossaryRule] = []
    seen: set[tuple[str, str]] = set()  # (alias_casefold, canonical_casefold)
    for term in enabled_terms:
        canonical = _normalize_alias(term.get("canonical"))
        if not canonical:
            continue
        canonical_key = canonical.casefold()
        aliases = term.get("aliases") or []
        if isinstance(aliases, str):
            # defensive: allow JSON/string list forms
            aliases = [a for a in re.split(r"[\n,]+", aliases) if a.strip()]
        for alias_raw in aliases:
            alias = _normalize_alias(alias_raw)
            if len(alias) < min_alias_len:
                continue
            alias_key = alias.casefold()
            if alias_key == canonical_key:
                continue
            if any(_alias_inside_canonical(alias, c) for c in canonicals):
                continue
            key = (alias_key, canonical_key)
            if key in seen:
                continue
            seen.add(key)
            raw.append(
                GlossaryRule(
                    term_id=int(term["id"]) if term.get("id") is not None else None,
                    canonical=canonical,
                    alias=alias,
                    description=str(term.get("description") or "").strip(),
                    project_id=int(term["project_id"]) if term.get("project_id") is not None else None,
                )
            )
    raw.sort(key=lambda r: (-len(r.alias), r.alias.casefold(), r.canonical.casefold()))
    return raw


def _compile_pattern(rules: list[GlossaryRule]) -> re.Pattern[str] | None:
    if not rules:
        return None
    # Longer aliases first (rules already sorted). Python re is leftmost: at one
    # position the earlier (longer) alternative wins, but an earlier-starting short
    # alias still shadows a longer one starting later — documented limitation.
    # \w is Unicode-aware in Python 3, so boundaries cover any alphabet.
    parts = [re.escape(r.alias) for r in rules]
    pattern = r"(?<!\w)(?:" + "|".join(parts) + r")(?!\w)"
    return re.compile(pattern, re.IGNORECASE)


def rules_hash(rules: list[GlossaryRule]) -> str:
    """Стабильный хэш набора правил для аудита применений."""
    payload = [
        {"id": r.term_id, "canonical": r.canonical, "alias": r.alias, "desc": r.description, "project_id": r.project_id}
        for r in rules
    ]
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _replacement_map(rules: list[GlossaryRule]) -> dict[str, GlossaryRule]:
    # casefolded alias -> rule (first wins, i.e. longest/most specific due to sort)
    mapping: dict[str, GlossaryRule] = {}
    for rule in rules:
        key = rule.alias.casefold()
        if key not in mapping:
            mapping[key] = rule
    return mapping


def _substitute(
    text: str,
    pattern: re.Pattern[str],
    mapping: dict[str, GlossaryRule],
    counts: dict[tuple[int | None, str, str], GlossaryHit],
) -> tuple[str, int]:
    """Один проход замены; replaced-текст не пере-матчится (идемпотентно)."""
    repls = 0

    def _repl(match: re.Match[str]) -> str:
        nonlocal repls
        rule = mapping.get(match.group(0).casefold())
        if rule is None:
            return match.group(0)
        agg_key = (rule.term_id, rule.canonical, rule.alias)
        hit = counts.get(agg_key)
        if hit is None:
            counts[agg_key] = GlossaryHit(rule.term_id, rule.canonical, rule.alias, 1)
        else:
            hit.count += 1
        repls += 1
        return rule.canonical

    return pattern.sub(_repl, text), repls


def _sorted_hits(counts: dict[tuple[int | None, str, str], GlossaryHit]) -> list[GlossaryHit]:
    return sorted(counts.values(), key=lambda h: (-h.count, h.canonical.casefold(), h.alias.casefold()))


def apply_glossary_text(text: str, rules: list[GlossaryRule]) -> tuple[str, list[GlossaryHit], int]:
    """Replace alias occurrences with canonical.

    Returns (new_text, hits, replacements_total).
    """
    if not text or not rules:
        return text, [], 0
    pattern = _compile_pattern(rules)
    if pattern is None:
        return text, [], 0
    counts: dict[tuple[int | None, str, str], GlossaryHit] = {}
    new_text, total = _substitute(text, pattern, _replacement_map(rules), counts)
    return new_text, _sorted_hits(counts), total


def apply_glossary_to_segments(
    segments: list[dict[str, Any]],
    rules: list[GlossaryRule],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Normalize segment text, preserving the original in ``text_raw``.

    Returns (new_segments, stats). Исходный текст пишется в text_raw при первой
    правке — это позволяет повторно применять справочник к сырому ASR-тексту и
    откатывать замены.
    """
    if not segments or not rules:
        return list(segments or []), {"replacements": 0, "segments_changed": 0, "hits": []}

    pattern = _compile_pattern(rules)
    if pattern is None:
        return list(segments), {"replacements": 0, "segments_changed": 0, "hits": []}
    mapping = _replacement_map(rules)
    counts: dict[tuple[int | None, str, str], GlossaryHit] = {}
    changed_segments = 0
    total = 0
    out: list[dict[str, Any]] = []
    for seg in segments:
        text = str(seg.get("text") or "")
        if not text:
            out.append(dict(seg))
            continue

        new_text, seg_repls = _substitute(text, pattern, mapping, counts)
        if seg_repls > 0 and new_text != text:
            new_seg = dict(seg)
            # Сырой текст: сохраняем самый первый вариант (повторные прогоны не затирают его).
            if not new_seg.get("text_raw"):
                new_seg["text_raw"] = text
            new_seg["text"] = new_text
            out.append(new_seg)
            changed_segments += 1
            total += seg_repls
        else:
            out.append(dict(seg))
    return out, {
        "replacements": total,
        "segments_changed": changed_segments,
        "hits": [hit.__dict__ for hit in _sorted_hits(counts)],
    }


def glossary_prompt_block(terms: list[dict[str, Any]], *, max_items: int = 200, max_chars: int = 4000) -> str:
    """Build a compact glossary block for LLM prompts.

    Only enabled terms with a canonical name are included. Лимит по символам
    обязателен: блок вычитывается из бюджета контекста (part_limit), иначе большой
    справочник дробит транскрипт на мелкие фрагменты.
    """
    lines: list[str] = []
    used = 0
    for term in terms or []:
        if not term or not int(term.get("enabled", 1)):
            continue
        canonical = _normalize_alias(term.get("canonical"))
        if not canonical:
            continue
        description = _normalize_alias(term.get("description"))
        aliases = [_normalize_alias(a) for a in (term.get("aliases") or []) if _normalize_alias(a)]
        # dedupe aliases case-insensitively, keep order
        seen: set[str] = set()
        aliases_clean: list[str] = []
        canon_key = canonical.casefold()
        for alias in aliases:
            key = alias.casefold()
            if key == canon_key or key in seen:
                continue
            seen.add(key)
            aliases_clean.append(alias)
        part = f"- {canonical}"
        if description:
            part += f": {description}"
        if aliases_clean:
            part += f" (варианты ASR: {', '.join(aliases_clean[:8])})"
        if used + len(part) + 1 > max_chars:
            break
        lines.append(part)
        used += len(part) + 1
        if len(lines) >= max_items:
            break
    if not lines:
        return ""
    return "Словарь терминов (используй каноническое написание):\n" + "\n".join(lines)
