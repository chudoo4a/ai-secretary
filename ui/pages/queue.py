from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

from secretary import db
from secretary.ui_utils import human_size
from secretary.utils import format_ts, status_label
from secretary.worker_service import is_worker_running


@st.fragment(run_every=2)
def _queue_live(config: dict[str, Any]) -> None:
    status = db.worker_status(config)
    running = is_worker_running(status)
    progress = int(status.get("progress") or 0)
    stage = status.get("stage") or status.get("state") or ""
    active_id = status.get("meeting_id")
    last_done_id = status.get("last_done_id")
    prev_done = st.session_state.get("last_seen_done_id")
    if last_done_id and last_done_id != prev_done:
        st.session_state["last_seen_done_id"] = last_done_id
        name = status.get("last_done_name") or f"#{last_done_id}"
        st.toast(f"Обработка завершена: {name}", icon="✅")

    with st.container(border=True):
        st.write(f"**Статус воркера:** {'работает' if running else 'остановлен'}")
        st.write(f"**Текущий этап:** {stage or '—'}")
        st.progress(progress / 100.0 if progress else 0.0, text=f"{progress}%")
        hb = status.get("heartbeat")
        progress_at = status.get("progress_at")
        active_meeting = None
        if active_id and str(active_id).isdigit():
            active_meeting = db.get_meeting(config, int(active_id))
            if active_meeting:
                st.caption(f"Текущая встреча: #{active_id} · {active_meeting.get('title') or active_meeting['file_name']}")
            else:
                st.caption(f"Текущая встреча: #{active_id}")
        try:
            now = datetime.now().astimezone()
            age = int((now - datetime.fromisoformat(progress_at)).total_seconds()) if progress_at else None
            hb_age = int((now - datetime.fromisoformat(hb)).total_seconds()) if hb else None
        except Exception:
            age = hb_age = None
        is_active = bool(active_meeting and active_meeting.get("status") in {"queued", "processing"})
        if is_active:
            details = []
            if stage: details.append(f"Действие: {stage}")
            if age is not None: details.append(f"прогресс обновлён {age}с назад")
            if hb_age is not None: details.append(f"heartbeat {hb_age}с назад")
            if details:
                if age is not None and age > 120 and hb_age is not None and hb_age <= 30:
                    st.info(" · ".join(details) + " · worker жив, этап может быть долгим (CPU diarization)")
                elif age is not None and age > 120 and (hb_age is None or hb_age > 30):
                    st.warning(" · ".join(details) + " · возможна зависшая задача")
                else:
                    st.caption(" · ".join(details))
        elif stage and stage not in {"Ожидание", "Запуск"}:
            st.caption(f"Последнее состояние: {stage}")

    meetings = db.list_meetings(
        config, statuses=["queued", "processing", "error", "duplicate"], limit=200
    )
    done_recent = db.list_meetings(config, statuses=["done"], limit=200)
    done_with_errors = [m for m in done_recent if m.get("error")]
    diarization_queue = [m for m in done_recent if int(m.get("needs_diarization") or 0) in (1, 2)]
    resummary_queue = [m for m in done_recent if int(m.get("needs_resummary") or 0) in (1, 2)]
    if not meetings and not done_with_errors and not diarization_queue and not resummary_queue:
        st.success("Очередь пуста, ошибок нет.")
        return
    for meeting in meetings:
        title = meeting.get("title") or meeting["file_name"]
        current = str(meeting["id"]) == str(active_id)
        header = f"#{meeting['id']} · {title} · {status_label(meeting['status'])}"
        if current and stage:
            header += f" · {stage}"
        with st.expander(header, expanded=current or meeting["status"] == "error"):
            st.write(f"Файл: `{meeting['source_path']}`")
            st.write(f"Размер: {human_size(meeting.get('file_size'))}")
            st.write(f"Добавлено: {meeting.get('created_at')}")
            if current:
                st.progress(progress / 100.0 if progress else 0.0, text=f"{stage} — {progress}%")
                st.caption(f"Сейчас выполняется: {stage or 'обработка'}")
            if meeting.get("error"):
                st.error(meeting["error"])
            if meeting["status"] in {"error", "duplicate"}:
                label = (
                    "Обработать как отдельную встречу"
                    if meeting["status"] == "duplicate"
                    else "Повторить обработку"
                )
                if st.button(label, key=f"retry_{meeting['id']}"):
                    if db.set_retry(config, meeting["id"]):
                        st.success("Задача возвращена в очередь")
                        st.rerun()
                    else:
                        st.error("Эту задачу сейчас нельзя вернуть в очередь")
    if diarization_queue:
        st.subheader("Диаризация спикеров")
        for meeting in diarization_queue:
            title = meeting.get("title") or meeting["file_name"]
            current = str(meeting["id"]) == str(active_id)
            dstate = "Выполняется" if int(meeting.get("needs_diarization") or 0) == 2 else "В очереди"
            header = f"#{meeting['id']} · {title} · {dstate}"
            if current and stage:
                header += f" · {stage}"
            with st.expander(header, expanded=current):
                st.write(f"Файл: `{meeting['source_path']}`")
                st.write(f"Длительность: {format_ts(meeting.get('duration_sec') or 0)}")
                if current:
                    st.progress(progress / 100.0 if progress else 0.0, text=f"{stage} — {progress}%")
                    st.info(f"Сейчас выполняется: {stage or 'диаризация'}")
                elif int(meeting.get("needs_diarization") or 0) == 1:
                    st.caption("Ожидает запуск диаризации воркером.")
                err = meeting.get("error") or ""
                if err.startswith("Диаризация не выполнена"):
                    st.error(err)

    if resummary_queue:
        st.subheader("Пересборка конспектов")
        for meeting in resummary_queue:
            title = meeting.get("title") or meeting["file_name"]
            current = str(meeting["id"]) == str(active_id)
            rstate = "Выполняется" if int(meeting.get("needs_resummary") or 0) == 2 else "В очереди"
            header = f"#{meeting['id']} · {title} · {rstate}"
            if current and stage:
                header += f" · {stage}"
            with st.expander(header, expanded=current):
                st.write(f"Файл: `{meeting['source_path']}`")
                if current:
                    st.progress(progress / 100.0 if progress else 0.0, text=f"{stage} — {progress}%")
                err = meeting.get("error") or ""
                if err.startswith("Конспект не пересобран"):
                    st.error(err)

    if done_with_errors:
        st.subheader("Готово, но есть замечания")
        for meeting in done_with_errors:
            with st.expander(f"#{meeting['id']} · {meeting.get('title') or meeting['file_name']}"):
                st.warning(meeting["error"])
                cols = st.columns(2)
                if cols[0].button(
                    "Пересобрать конспект",
                    key=f"resummary_queue_{meeting['id']}",
                    disabled=int(meeting.get("needs_diarization") or 0) != 0,
                ):
                    if meeting["status"] != "done":
                        st.error("Сначала завершите обработку встречи")
                    elif db.set_needs_resummary(config, meeting["id"]):
                        st.success("Конспект будет пересобран")
                        st.rerun()
                    else:
                        st.info("Пересборка уже запланирована")
                if cols[1].button("Разделить спикеров", key=f"diarize_queue_{meeting['id']}"):
                    if db.set_needs_diarization(config, meeting["id"]):
                        st.success("Диаризация поставлена в очередь")
                        st.rerun()
                    else:
                        st.info("Диаризация уже запланирована или недоступна")




def render_queue(config: dict[str, Any]) -> None:
    st.title("Очередь обработки")
    st.caption(
        "Новые файлы в папке обнаруживаются автоматически. "
        "Если обработчик остановлен, запустите его в боковой панели."
    )
    _queue_live(config)


