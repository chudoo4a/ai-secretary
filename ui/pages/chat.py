from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import streamlit as st

from secretary import db, llm
from secretary.pipeline import SYSTEM_PROMPT
from secretary.ui_utils import clamped_int
from secretary.utils import format_ts


def semantic_chunks(
    config: dict[str, Any], query: str, limit: int, date_from: str | None, date_to: str | None
) -> list[dict[str, Any]]:
    model = config.get("embedding_model") or ""
    if not model:
        return []
    try:
        query_vector = llm.ollama_embed(config, query)
    except Exception:
        return []
    # R20: не смешивать векторы от другой embedding-модели.
    try:
        from secretary.pipeline import embeddings_compatible
        if not embeddings_compatible(config):
            return []
    except Exception:
        return []
    rows = db.get_chunks_with_embeddings(
        config, limit=20000, date_from=date_from, date_to=date_to
    )
    import numpy as np

    query_array = np.asarray(query_vector, dtype=float)
    query_norm = float(np.linalg.norm(query_array))
    if query_norm == 0:
        return []
    scored: list[tuple[float, dict[str, Any]]] = []
    for row in rows:
        try:
            vector = np.asarray(json.loads(row["embedding"]), dtype=float)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
        if vector.shape != query_array.shape:
            continue
        denominator = query_norm * float(np.linalg.norm(vector))
        if denominator == 0:
            continue
        scored.append((float(np.dot(query_array, vector) / denominator), row))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [row for _, row in scored[:limit]]


def search_context(
    config: dict[str, Any],
    query: str,
    limit: int,
    date_from: str | None = None,
    date_to: str | None = None,
) -> list[dict[str, Any]]:
    if not query.strip():
        return db.get_chunks_for_period(config, date_from, date_to, limit=limit)
    # N10: объединяем lexical + semantic до финального LIMIT, чтобы точные совпадения не терялись.
    lexical = db.search_chunks(
        config, query, limit=limit, date_from=date_from, date_to=date_to
    )
    semantic = semantic_chunks(config, query, limit, date_from, date_to)
    chunks: list[dict[str, Any]] = []
    seen: set[Any] = set()
    # lexical first (точные/FTS), затем semantic, затем период как fallback
    for chunk in [*lexical, *semantic]:
        cid = chunk.get("id")
        if cid in seen:
            continue
        chunks.append(chunk)
        seen.add(cid)
        if len(chunks) >= limit:
            return chunks[:limit]
    if len(chunks) < limit:
        for chunk in db.get_chunks_for_period(config, date_from, date_to, limit=limit):
            cid = chunk.get("id")
            if cid in seen:
                continue
            chunks.append(chunk)
            seen.add(cid)
            if len(chunks) >= limit:
                break
    return chunks[:limit]


def context_block_with_chunks(
    chunks: list[dict[str, Any]], max_chars: int | None = None
) -> tuple[str, list[dict[str, Any]]]:
    parts: list[str] = []
    included: list[dict[str, Any]] = []
    total = 0
    for index, chunk in enumerate(chunks, start=1):
        speaker = chunk.get("speaker") or "не определён"
        part = (
            f"[{index}] Встреча: {chunk['title']} | Дата: {chunk.get('meeting_date') or '—'} | "
            f"Фрагмент: {format_ts(chunk['start_sec'])}–{format_ts(chunk['end_sec'])} | "
            f"Спикер: {speaker}\n{chunk['text']}"
        )
        if max_chars is not None and total + len(part) > max_chars and included:
            break
        parts.append(part)
        included.append(chunk)
        total += len(part) + 2
        if max_chars is not None and total > max_chars:
            break
    return "\n\n".join(parts), included


def context_block(
    chunks: list[dict[str, Any]], max_chars: int | None = None
) -> str:
    text, _ = context_block_with_chunks(chunks, max_chars)
    return text


def source_details(chunk: dict[str, Any]) -> str:
    return (
        f"{chunk['title']} · {chunk.get('meeting_date') or '—'} · "
        f"{format_ts(chunk['start_sec'])}–{format_ts(chunk['end_sec'])}"
    )


def source_caption(chunk: dict[str, Any], index: int) -> str:
    return f"[{index}] {source_details(chunk)}"




def render_chat(config: dict[str, Any]) -> None:
    st.title("Чат по библиотеке")
    st.caption(
        "Ответы строятся только по сохранённым расшифровкам. "
        "Источники показываются под каждым ответом."
    )
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = db.list_chat_messages(config)
    if st.button("Очистить историю"):
        db.clear_chat_messages(config)
        st.session_state.chat_messages = []
        st.rerun()
    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            sources = message.get("sources") or []
            if sources:
                with st.expander("Источники"):
                    for index, source in enumerate(sources, start=1):
                        st.caption(source_caption(source, index))
                        st.text(source.get("text", "")[:1200])
    prompt = st.chat_input("Спросите по встречам")
    if not prompt:
        return
    db.add_chat_message(config, "user", prompt)
    st.session_state.chat_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Ищу по библиотеке и формулирую ответ"):
            chunks = search_context(
                config, prompt, int(config.get("chat_context_chunks", 8))
            )
            included: list[dict[str, Any]] = []
            if not chunks:
                answer = "В библиотеке не нашлось подходящих фрагментов. Уточните запрос."
            else:
                instruction = (
                    "Ответь на вопрос по-русски, опираясь только на фрагменты ниже. "
                    "Если в них нет ответа, скажи об этом. Не выдумывай. "
                    "Ссылайся на источники в формате [1], [2]."
                )
                ctx, included = context_block_with_chunks(chunks, int(config.get('llm_num_ctx', 16384)) * 2)
                try:
                    answer = llm.ollama_chat(
                        config,
                        [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {
                                "role": "user",
                                "content": f"{instruction}\n\nВопрос: {prompt}\n\n"
                                f"Фрагменты:\n{ctx}",
                            },
                        ],
                        model=config.get("chat_model") or config["llm_model"],
                        keep_alive="30m",
                    )
                except Exception as exc:
                    answer = f"Не удалось получить ответ от Ollama: {exc}"
            st.markdown(answer)
            if included:
                with st.expander("Источники"):
                    for index, chunk in enumerate(included, start=1):
                        st.caption(source_caption(chunk, index))
                        st.text(chunk["text"][:1200])
    stored_sources = [
        {
            "title": c.get("title"),
            "meeting_date": c.get("meeting_date"),
            "start_sec": c.get("start_sec"),
            "end_sec": c.get("end_sec"),
            "text": str(c.get("text", ""))[:1200],
        }
        for c in included
    ]
    db.add_chat_message(config, "assistant", answer, stored_sources)
    st.session_state.chat_messages.append(
        {"role": "assistant", "content": answer, "sources": stored_sources}
    )
    st.rerun()


REPORT_INSTRUCTIONS = {
    "Отчёт": (
        "Составь аналитический отчёт: цель, ключевые факты, принятые решения, "
        "задачи и ответственные, риски, выводы."
    ),
    "Инструкция": (
        "Составь пошаговую инструкцию на основе материалов: область применения, "
        "подготовка, порядок действий, проверка результата, типовые ошибки."
    ),
    "Сводка за период": (
        "Составь сводку: главные темы, решения, задачи, риски и открытые вопросы "
        "за указанный период."
    ),
}


