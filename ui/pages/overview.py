from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from secretary import db
from secretary.ui_utils import human_size
from secretary.utils import status_label

from .common import inbox_count, meetings_frame


def render_overview(config: dict[str, Any]) -> None:
    st.title("Обзор")
    stats = db.stats(config)
    recent = db.list_meetings(config, limit=8)
    inbox = inbox_count(config)
    columns = st.columns(5)
    columns[0].metric("В очереди", stats.get("queued", 0))
    columns[1].metric("В работе", stats.get("processing", 0))
    columns[2].metric("Готово", stats.get("done", 0))
    columns[3].metric("Ошибки", stats.get("error", 0))
    columns[4].metric("Файлов в папке", inbox)

    with st.container(border=True):
        left, right = st.columns([2, 3])
        left.write("**Папка записей**")
        left.code(config["watch_dir"])
        right.write("**Модели**")
        right.caption(
            f"Whisper: {config['whisper_model']} · LLM: {config['llm_model']} · "
            f"Эмбеддинги: {config.get('embedding_model') or 'выключены'}"
        )
        if not Path(config["watch_dir"]).expanduser().exists():
            st.warning("Папка записей не существует. Проверьте путь в настройках.")
        elif inbox == 0 and stats.get("queued", 0) == 0:
            st.info(
                "Положите аудио или видео в папку записей. "
                "Обработчик сам заметит новые файлы."
            )

    st.subheader("Последние встречи")
    if recent:
        for m in recent:
            mid = int(m["id"])
            title = m.get("title") or m["file_name"]
            status = status_label(str(m.get("status") or ""))
            date = m.get("meeting_date") or "—"
            c1, c2, c3 = st.columns([5, 2, 1])
            with c1:
                st.caption(f"{date} · {status}")
                if st.button(title, key=f"overview_open_{mid}", use_container_width=True):
                    st.session_state["library_selected_id"] = mid
                    st.session_state["pending_nav_page"] = "Библиотека"
                    st.rerun()
            c2.write(m.get("project") or "—")
            c3.write(human_size(int(m.get("file_size") or 0)))
    else:
        st.caption("Пока нет обработанных встреч.")

    with st.expander("Как это работает"):
        st.markdown(
            "1. Запись попадает в папку входящих файлов.\n"
            "2. Обработчик ставит файл в очередь, делает расшифровку, выделяет спикеров и строит конспект.\n"
            "3. Результат сохраняется в локальную библиотеку и Markdown-файл.\n"
            "4. В чате и отчётах можно искать по уже готовым материалам."
        )
