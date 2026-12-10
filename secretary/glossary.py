from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# "Word" chars for boundary checks: Latin, Cyrillic, digits, underscore.
_WORD_CHAR = r"0-9A-Za-zА-Яа-яЁё_"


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


def build_rules(terms: list[dict[str, Any]], *, min_alias_len: int = 2) -> list[GlossaryRule]:
    """Compile-safe rule metadata from glossary term rows.

    Rules are sorted by alias length desc so longer phrases win in alternation.
    Aliases equal to their canonical (casefold) are skipped.
    """
    raw: list[GlossaryRule] = []
    seen: set[tuple[str, str]] = set()  # (alias_casefold, canonical_casefold)
    for term in terms or []:
        if not term or not int(term.get("enabled", 1)):
            continue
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
    # Longer aliases first (rules already sorted). Left-to-right alternation in Python
    # means earlier alternatives are preferred at same position; combined with explicit
    # length ordering this makes "веб си фронт" win over "веб си".
    parts = [re.escape(r.alias) for r in rules]
    pattern = r"(?<![" + _WORD_CHAR + r"])(?:" + "|".join(parts) + r")(?![" + _WORD_CHAR + r"])"
    return re.compile(pattern, re.IGNORECASE)


def _replacement_map(rules: list[GlossaryRule]) -> dict[str, GlossaryRule]:
    # casefolded alias -> rule (first wins, i.e. longest/most specific due to sort)
    mapping: dict[str, GlossaryRule] = {}
    for rule in rules:
        key = rule.alias.casefold()
        if key not in mapping:
            mapping[key] = rule
    return mapping


def apply_glossary_text(text: str, rules: list[GlossaryRule]) -> tuple[str, list[GlossaryHit], int]:
    """Replace alias occurrences with canonical.

    Returns (new_text, hits, replacements_total).
    Single-pass replacement: replaced text is not re-matched by other rules.
    """
    if not text or not rules:
        return text, [], 0
    pattern = _compile_pattern(rules)
    if pattern is None:
        return text, [], 0
    mapping = _replacement_map(rules)
    counts: dict[tuple[int | None, str, str], GlossaryHit] = {}

    def _repl(match: re.Match[str]) -> str:
        alias_key = match.group(0).casefold()
        rule = mapping.get(alias_key)
        if rule is None:
            return match.group(0)
        key = (rule.term_id, rule.canonical, match.group(0))
        # Aggregate by canonical+actual matched alias form? better by canonical+rule.alias
        agg_key = (rule.term_id, rule.canonical, rule.alias)
        hit = counts.get(agg_key)
        if hit is None:
            counts[agg_key] = GlossaryHit(rule.term_id, rule.canonical, rule.alias, 1)
        else:
            hit.count += 1
        return rule.canonical

    new_text = pattern.sub(_repl, text)
    hits = sorted(counts.values(), key=lambda h: (-h.count, h.canonical.casefold(), h.alias.casefold()))
    total = sum(h.count for h in hits)
    return new_text, hits, total


def apply_glossary_to_segments(
    segments: list[dict[str, Any]],
    rules: list[GlossaryRule],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Normalize segment text in-place-copy style.

    Returns (new_segments, stats).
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

        seg_repls = 0

        def _repl(match: re.Match[str]) -> str:
            nonlocal seg_repls
            alias_key = match.group(0).casefold()
            rule = mapping.get(alias_key)
            if rule is None:
                return match.group(0)
            agg_key = (rule.term_id, rule.canonical, rule.alias)
            hit = counts.get(agg_key)
            if hit is None:
                counts[agg_key] = GlossaryHit(rule.term_id, rule.canonical, rule.alias, 1)
            else:
                hit.count += 1
            seg_repls += 1
            return rule.canonical

        new_text = pattern.sub(_repl, text)
        if seg_repls > 0 and new_text != text:
            new_seg = dict(seg)
            new_seg["text"] = new_text
            out.append(new_seg)
            changed_segments += 1
            total += seg_repls
        else:
            out.append(dict(seg))
    hits = sorted(counts.values(), key=lambda h: (-h.count, h.canonical.casefold(), h.alias.casefold()))
    return out, {
        "replacements": total,
        "segments_changed": changed_segments,
        "hits": [hit.__dict__ for hit in hits],
    }


def glossary_prompt_block(terms: list[dict[str, Any]], *, max_items: int = 200) -> str:
    """Build a compact glossary block for LLM prompts.

    Only enabled terms with a canonical name are included.
    """
    lines: list[str] = []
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
        lines.append(part)
        if len(lines) >= max_items:
            break
    if not lines:
        return ""
    return "Словарь терминов (используй каноническое написание):\n" + "\n".join(lines)
