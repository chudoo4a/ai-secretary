from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any
import os

import streamlit as st

from secretary import db, pipeline
from secretary.config import ConfigError, load_config, save_config
from secretary.utils import atomic_write_text, format_ts, parse_date, secure_chmod, slugify, status_label
from secretary.ui_utils import human_size, read_json
from .common import markdown_content, summary_pdf, summary_txt, transcript_plain


def _project_rules_text(rules: list[dict[str, Any]]) -> str:
    lines = []
    for r in rules or []:
        name = str(r.get("name") or "").strip()
        pattern = str(r.get("pattern") or "").strip()
        if name and pattern:
            lines.append(f"{name} | {pattern}")
    return "\n".join(lines)


def _parse_project_rules_text(text: str) -> list[dict[str, str]]:
    rules: list[dict[str, str]] = []
    for i, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "|" in line:
            name, pattern = line.split("|", 1)
        elif ";" in line:
            name, pattern = line.split(";", 1)
        else:
            raise ConfigError(f"Строка {i}: формат «Проект | подстрока»")
        name = name.strip()
        pattern = pattern.strip()
        if not name or not pattern:
            raise ConfigError(f"Строка {i}: нужны проект и подстрока")
        rules.append({"name": name, "pattern": pattern})
    return rules


def _get_library_meetings(config: dict[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
    query = st.session_state.get("library_query", "").strip()
    project_filter = st.session_state.get("library_project_filter", "Все проекты")
    project_arg = None
    if project_filter == "Без проекта":
        project_arg = ""
    elif project_filter != "Все проекты":
        project_arg = project_filter
    if query:
        meetings = db.find_meetings(config, query, limit=200)
        if project_arg is not None:
            meetings = [m for m in meetings if (m.get("project") or "") == project_arg]
    else:
        meetings = db.list_meetings(config, project=project_arg, limit=500)
    return meetings, project_arg


def render_library_tree_sidebar(config: dict[str, Any]) -> None:
    meetings, _ = _get_library_meetings(config)
    st.sidebar.divider()
    st.sidebar.subheader("Проекты")
    if not meetings:
        st.sidebar.caption("Встречи не найдены.")
        return
    grouped: dict[str, list[dict[str, Any]]] = {}
    for m in meetings:
        key = (m.get("project") or "").strip() or "Без проекта"
        grouped.setdefault(key, []).append(m)
    ordered_keys = sorted([k for k in grouped.keys() if k != "Без проекта"], key=str.casefold)
    if "Без проекта" in grouped:
        ordered_keys.append("Без проекта")
    lookup = {int(m["id"]): m for m in meetings}
    if "library_selected_id" not in st.session_state or int(st.session_state["library_selected_id"]) not in lookup:
        st.session_state["library_selected_id"] = int(meetings[0]["id"])
    selected_id = int(st.session_state["library_selected_id"])
    for project_key in ordered_keys:
        items = grouped[project_key]
        with st.sidebar.expander(f"📁 {project_key} ({len(items)})", expanded=False):
            months: dict[str, list[dict[str, Any]]] = {}
            for m in items:
                month = (m.get("meeting_date") or "без даты")[:7]
                months.setdefault(month, []).append(m)
            for month in sorted(months.keys(), reverse=True):
                month_items = months[month]
                mk = f"lib_month_open::{project_key}::{month}"
                is_open = bool(st.session_state.get(mk, False))
                mlabel = f"{'▾' if is_open else '▸'} 🗓 {month} ({len(month_items)})"
                if st.button(mlabel, key=f"tree_month_{project_key}_{month}", use_container_width=True):
                    st.session_state[mk] = not is_open
                    st.rerun()
                if is_open:
                    for m in month_items:
                        mid = int(m["id"])
                        title = m.get("title") or m["file_name"]
                        prefix = "▶ " if mid == selected_id else "  • "
                        if st.button(f"{prefix}{title}", key=f"tree_meeting_{mid}", use_container_width=True):
                            st.session_state["library_selected_id"] = mid
                            st.rerun()


@st.cache_data(show_spinner=False, max_entries=64)
def _cached_summary_pdf(
    meeting_id: int,
    updated_at: str,
    content: str,
    title: str,
) -> bytes:
    return summary_pdf(content, title)


def render_library(config: dict[str, Any]) -> None:
    st.title("Библиотека встреч")
    st.text_input(
        "Поиск по названиям и расшифровкам",
        placeholder="Например: бюджет, сроки, интеграция",
        key="library_query",
    )

    with st.expander("Проекты / ветки встреч", expanded=False):
        st.caption("Правила авто-размещения: если в названии/имени файла есть подстрока — встреча попадает в проект. Ручной проект у встречи имеет приоритет.")
        rules_text = st.text_area(
            "Правила (по одному на строку: Проект | подстрока)",
            value=_project_rules_text(config.get("project_rules", [])),
            height=120,
            key="project_rules_text",
            help="Пример: SSO | Эксплуатация SSO",
        )
        c1, c2 = st.columns(2)
        if c1.button("Сохранить правила", key="save_project_rules"):
            try:
                rules = _parse_project_rules_text(rules_text)
                save_config({"project_rules": rules})
                updated = db.apply_project_rules(load_config())
                st.success(f"Правила сохранены. Авто-проект обновлён у {updated} встреч.")
                st.rerun()
            except (ConfigError, OSError) as exc:
                st.error(f"Не удалось сохранить правила: {exc}")
        if c2.button("Применить правила сейчас", key="apply_project_rules"):
            updated = db.apply_project_rules(config)
            st.success(f"Авто-проект обновлён у {updated} встреч.")
            st.rerun()

    projects = db.list_projects(config)
    options = ["Все проекты", "Без проекта", *projects]
    if st.session_state.get("library_project_filter") not in options:
        st.session_state["library_project_filter"] = "Все проекты"
    st.selectbox("Проект", options, key="library_project_filter")

    query = st.session_state.get("library_query", "").strip()
    project_filter = st.session_state.get("library_project_filter", "Все проекты")
    project_arg = None
    if project_filter == "Без проекта":
        project_arg = ""
    elif project_filter != "Все проекты":
        project_arg = project_filter

    if query:
        meetings = db.find_meetings(config, query, limit=200, project=project_arg)
        chunks = db.search_chunks(config, query, limit=12)
        if project_arg is not None:
            allowed = {m["id"] for m in meetings}
            chunks = [c for c in chunks if c.get("meeting_id") in allowed]
        if chunks:
            with st.expander("Найденные фрагменты", expanded=False):
                for chunk in chunks:
                    st.markdown(
                        f"**{chunk['title']}** · {format_ts(chunk['start_sec'])}–"
                        f"{format_ts(chunk['end_sec'])}  \n{chunk['snippet']}"
                    )
    else:
        meetings = db.list_meetings(config, project=project_arg, limit=500)

    if not meetings:
        st.info("Встречи не найдены.")
        return

    lookup = {int(m["id"]): m for m in meetings}
    if "library_selected_id" not in st.session_state or int(st.session_state["library_selected_id"]) not in lookup:
        st.session_state["library_selected_id"] = int(meetings[0]["id"])
    selected_id = int(st.session_state["library_selected_id"])

    meeting = db.get_meeting(config, selected_id)
    if meeting is None:
        st.error("Встреча не найдена")
        return
    segments = db.get_segments(config, selected_id)
    mapping = read_json(meeting.get("speaker_names"), {})
    st.subheader(meeting.get("title") or meeting["file_name"])
    st.caption(
        f"Дата: {meeting.get('meeting_date') or '—'} · "
        f"Длительность: {format_ts(meeting.get('duration_sec'))} · "
        f"Статус: {status_label(meeting['status'])} · "
        f"Файл: {meeting['file_name']}"
    )
    if meeting.get("error"):
        st.warning(meeting["error"])
    tabs = st.tabs(["Конспект", "Расшифровка", "Метаданные", "Файл"])
    with tabs[0]:
        if meeting.get("summary"):
            st.markdown(meeting["summary"])
        else:
            st.info("Конспект ещё не сформирован.")
        content = markdown_content(meeting)
        if content:
            base = f"meeting_{meeting['id']}"
            c_md, c_txt, c_pdf = st.columns(3)
            c_md.download_button(
                "Скачать Markdown",
                content,
                file_name=f"{base}.md",
                mime="text/markdown",
                key=f"download_summary_{meeting['id']}",
                use_container_width=True,
            )
            c_txt.download_button(
                "Скачать TXT",
                summary_txt(meeting),
                file_name=f"{base}.txt",
                mime="text/plain",
                key=f"download_summary_txt_{meeting['id']}",
                use_container_width=True,
            )
            try:
                pdf_bytes = _cached_summary_pdf(
                    int(meeting["id"]),
                    str(meeting.get("updated_at") or ""),
                    content,
                    str(meeting.get("title") or meeting["file_name"]),
                )
            except Exception as exc:
                pdf_bytes = None
                st.caption(f"PDF недоступен: {exc}")
            if pdf_bytes:
                c_pdf.download_button(
                    "Скачать PDF",
                    pdf_bytes,
                    file_name=f"{base}.pdf",
                    mime="application/pdf",
                    key=f"download_summary_pdf_{meeting['id']}",
                    use_container_width=True,
                )
    with tabs[1]:
        if segments:
            plain = transcript_plain(segments, mapping)
            st.text_area(
                "Расшифровка",
                value=plain,
                height=600,
                disabled=True,
                key=f"transcript_{meeting['id']}",
            )
            st.download_button(
                "Скачать расшифровку",
                plain,
                file_name=f"transcript_{meeting['id']}.txt",
                mime="text/plain",
                key=f"download_transcript_{meeting['id']}",
            )
        else:
            st.info("Расшифровки пока нет.")
    with tabs[2]:
        with st.form(f"metadata_{meeting['id']}"):
            title = st.text_input(
                "Название", value=meeting.get("title") or meeting["file_name"]
            )
            project = st.text_input("Проект / ветка", value=meeting.get("project") or "", help="Ручной проект имеет приоритет над авто-правилами.")
            date_value = parse_date(meeting.get("meeting_date")) or date.today()
            meeting_date = st.date_input("Дата встречи", value=date_value)
            participants = st.text_area(
                "Участники (через запятую или по строкам)",
                value="\n".join(read_json(meeting.get("participants"), [])),
                height=120,
            )
            speakers = sorted(
                {
                    (segment.get("speaker") or "").strip()
                    for segment in segments
                    if (segment.get("speaker") or "").strip()
                }
            )
            speaker_inputs: dict[str, str] = {}
            if speakers:
                st.caption("Сопоставьте найденных спикеров с именами участников")
                for speaker in speakers:
                    speaker_inputs[speaker] = st.text_input(
                        speaker,
                        value=mapping.get(speaker, ""),
                        key=f"speaker_{meeting['id']}_{speaker}",
                    )
            saved = st.form_submit_button("Сохранить изменения")
            if saved:
                manual_names = [item.strip() for item in participants.replace(",", "\n").splitlines() if item.strip()]
                prev_llm = read_json(meeting.get("participants_llm"), []) or read_json(meeting.get("participants"), [])
                participants_manual = 1 if manual_names != prev_llm else int(meeting.get("participants_manual") or 0)
                update = {
                    "title": title.strip() or meeting["file_name"],
                    "project": project.strip(),
                    "project_manual": 1 if project.strip() != (meeting.get("project") or "").strip() else int(meeting.get("project_manual") or 0),
                    "meeting_date": meeting_date.isoformat(),
                    "participants": manual_names,
                    "participants_manual": participants_manual,
                    "speaker_names": {
                        speaker: name.strip()
                        for speaker, name in speaker_inputs.items()
                        if name.strip()
                    },
                }
                ok = db.update_metadata(
                    config,
                    meeting["id"],
                    title=update["title"],
                    meeting_date=update["meeting_date"],
                    participants=update["participants"],
                    speaker_names=update["speaker_names"],
                    project=update["project"],
                    project_manual=bool(update["project_manual"]),
                    participants_manual=bool(update["participants_manual"]),
                    expected_updated_at=meeting.get("updated_at"),
                )
                if ok:
                    try:
                        from secretary.pipeline import write_markdown
                        write_markdown(config, meeting["id"], status_override="done")
                    except Exception:
                        pass
                    st.success("Метаданные сохранены")
                else:
                    st.error("Метаданные изменились в другой задаче. Обновите страницу.")
                st.rerun()
        if not speakers:
            st.caption(
                "Для автоматического разделения спикеров нужен HF-токен и пакет pyannote.audio."
            )
    with tabs[3]:
        c1, c2 = st.columns(2)
        c1.write(f"Исходный файл: `{meeting['source_path']}`")
        c1.write(f"Размер: {human_size(meeting.get('file_size'))}")
        c1.write(f"Хеш: `{meeting.get('file_hash') or '—'}`")
        c2.write(f"Markdown: `{meeting.get('markdown_path') or '—'}`")
        c2.write(f"Создано: {meeting.get('created_at')}")
        c2.write(f"Завершено: {meeting.get('finished_at') or '—'}`")
        pending = bool(meeting.get("needs_resummary"))
        pending_diar = bool(meeting.get("needs_diarization"))
        if pending:
            st.caption("Для этой встречи уже запланирована пересборка конспекта.")
        if pending_diar:
            st.caption("Для этой встречи запланирована диаризация спикеров.")
        cols_act = st.columns(2)
        if meeting["status"] == "done" and cols_act[0].button(
            "Пересобрать конспект",
            disabled=pending or pending_diar,
            key=f"resummary_{meeting['id']}",
        ):
            if db.set_needs_resummary(config, meeting["id"]):
                st.success("Задача на пересборку конспекта добавлена")
                st.rerun()
            else:
                st.info("Пересборка уже запланирована")
        if meeting["status"] == "done" and cols_act[1].button(
            "Разделить спикеров",
            disabled=pending or pending_diar,
            key=f"diarize_{meeting['id']}",
        ):
            if db.set_needs_diarization(config, meeting["id"]):
                st.success("Диаризация поставлена в очередь")
                st.rerun()
            else:
                st.info("Диаризация уже запланирована")
        confirm = st.checkbox(
            "Подтверждаю повторную расшифровку файла",
            key=f"confirm_retry_{meeting['id']}",
        )
        if st.button(
            "Обработать заново",
            disabled=not confirm or pending or pending_diar,
            key=f"retry_full_{meeting['id']}",
        ):
            if db.set_retry(config, meeting["id"]):
                st.success("Встреча возвращена в очередь")
                st.rerun()
            else:
                st.error("Эту встречу сейчас нельзя вернуть в очередь")


