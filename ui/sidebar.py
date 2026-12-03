from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

from secretary import db, llm
from secretary.worker_service import is_worker_running, start_worker, stop_worker, worker_age
from secretary.utils import auth_fingerprint, verify_password

PAGES = ["Обзор", "Очередь", "Библиотека", "Спикеры", "Чат", "Отчёты", "Настройки"]

IMPROVEMENT_PLAN = [
    {"id": "P1-1", "priority": "P1", "status": "done", "title": "merge_speakers: dead return + контракт", "area": "db/merge"},
    {"id": "P1-2", "priority": "P1", "status": "done", "title": "test_review_fixes: хвостовые тесты в классе", "area": "tests"},
    {"id": "P1-3", "priority": "P1", "status": "done", "title": "reports delete: проверка пути внутри reports_dir", "area": "app/security"},
    {"id": "P1-4", "priority": "P1", "status": "done", "title": "merge_speakers: логирование file remap ошибок", "area": "db/merge"},
    {"id": "P2-1", "priority": "P2", "status": "done", "title": "Token-guarded writes + stale_task_ignored + guarded_task_update helper", "area": "db/pipeline/worker"},
    {"id": "P2-2", "priority": "P2", "status": "done", "title": "Startup reconcile DB↔markdown/artifacts + markdown repair", "area": "worker/db"},
    {"id": "P2-3", "priority": "P2", "status": "done", "title": "Единый worker lifecycle authority", "area": "app/run/worker"},
    {"id": "P3-1", "priority": "P3", "status": "done", "title": "Декомпозиция app.py на services/ui (bootstrap+pages+services)", "area": "app"},
    {"id": "P3-2", "priority": "P3", "status": "done", "title": "Observability rate-limit heavy metrics (schema partial)", "area": "monitoring"},
    {"id": "P3-3", "priority": "P3", "status": "done", "title": "Стандартизировать timestamps и сузить data-path exceptions", "area": "repo"},
]


def _render_plan_sidebar() -> None:
    with st.sidebar.expander("План доработок (сводный)", expanded=True):
        done = sum(1 for x in IMPROVEMENT_PLAN if x["status"] == "done")
        total = len(IMPROVEMENT_PLAN)
        st.caption(f"Выполнено: {done}/{total}")
        st.progress(done / total if total else 1.0)
        for item in IMPROVEMENT_PLAN:
            mark = "✅" if item["status"] == "done" else "⏳" if item["status"] == "in_progress" else "⬜"
            st.write(f"{mark} **{item['id']}** [{item['priority']}] {item['title']}")
            st.caption(item["area"])


def check_password(config: dict[str, Any]) -> None:
    expected = auth_fingerprint(str(config.get("ui_password") or ""))
    if st.session_state.get("auth_fingerprint") != expected:
        st.session_state.pop("authenticated", None)
    if not config.get("ui_password"):
        return
    if st.session_state.get("authenticated"):
        return
    st.title("ИИ-секретарь")
    st.caption("Введите пароль для доступа к библиотеке встреч")
    password = st.text_input("Пароль", type="password")
    if st.button("Войти", type="primary"):
        if verify_password(password, str(config["ui_password"])):
            st.session_state.authenticated = True
            st.session_state.auth_fingerprint = expected
            st.rerun()
        else:
            st.error("Неверный пароль")
    st.stop()


def connected_models(config: dict[str, Any]) -> tuple[list[str], str | None]:
    try:
        return llm.list_models(config), None
    except llm.OllamaError as exc:
        return [], str(exc)


def render_sidebar(config: dict[str, Any]) -> str:
    from .pages.library import render_library_tree_sidebar

    st.sidebar.title("ИИ-секретарь")
    if "nav_page" not in st.session_state or st.session_state["nav_page"] not in PAGES:
        st.session_state["nav_page"] = PAGES[0]
    page = st.sidebar.radio("Раздел", PAGES, key="nav_page", label_visibility="collapsed")
    _render_plan_sidebar()
    stats = db.stats(config)
    if page in ("Обзор", "Очередь"):
        status = db.worker_status(config)
        running = is_worker_running(status)
        st.sidebar.divider()
        if running:
            st.sidebar.success(f"Обработчик: {status.get('state') or 'работает'}")
        else:
            st.sidebar.warning("Обработчик не запущен")
        progress_at = status.get("progress_at")
        hb = status.get("heartbeat")
        active_id = status.get("meeting_id")
        active_meeting = db.get_meeting(config, int(active_id)) if str(active_id or "").isdigit() else None
        is_active = bool(active_meeting and active_meeting.get("status") in {"queued", "processing"})
        if running and is_active and progress_at:
            try:
                now = datetime.now().astimezone()
                age = (now - datetime.fromisoformat(progress_at)).total_seconds()
                hb_age = (now - datetime.fromisoformat(hb)).total_seconds() if hb else None
                if age > 120 and hb_age is not None and hb_age <= 30:
                    st.sidebar.info(f"Этап без смены процента {int(age)}с, worker жив (heartbeat {int(hb_age)}с)")
                elif age > 120:
                    st.sidebar.warning(f"Нет обновления прогресса {int(age)}с — возможна зависшая задача")
            except Exception:
                pass
        if status.get("last_scan"):
            st.sidebar.caption(f"Последнее сканирование: {status['last_scan'][11:19]}")
        drift = db.kv_get(config, "last_scan_drift")
        if drift:
            try:
                d = json.loads(drift)
                st.sidebar.warning(f"Конфликт сканирования: {Path(str(d.get('path',''))).name} ({d.get('reason','drift')}, #{d.get('meeting_id','?')})")
            except Exception:
                st.sidebar.warning("Обнаружен конфликт сканирования файла")
        if running:
            if st.sidebar.button("Остановить обработчик", width="stretch"):
                ok, message = stop_worker()
                (st.sidebar.info if ok else st.sidebar.error)(message)
                st.rerun()
        else:
            if st.sidebar.button("Запустить обработчик", width="stretch"):
                ok, message = start_worker()
                (st.sidebar.success if ok else st.sidebar.error)(message)
                st.rerun()
        st.sidebar.caption(
            f"В очереди: {stats.get('queued', 0)} · В работе: {stats.get('processing', 0)} · Ошибок: {stats.get('error', 0)}"
        )
        st.sidebar.caption(f"Папка записей: {config['watch_dir']}")
        if st.sidebar.button("Обновить", width="stretch"):
            st.rerun()
    elif page != "Библиотека":
        st.sidebar.divider()
        st.sidebar.caption(
            f"В очереди: {stats.get('queued', 0)} · В работе: {stats.get('processing', 0)} · Ошибок: {stats.get('error', 0)}"
        )
        if st.sidebar.button("Обновить", width="stretch"):
            st.rerun()
    if page == "Библиотека":
        render_library_tree_sidebar(config)
    return page
