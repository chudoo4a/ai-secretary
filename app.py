from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from secretary import db, llm, pipeline, report_export
from secretary.config import (
    ROOT,
    ConfigError,
    ensure_dirs,
    load_config,
    save_config,
)
from secretary.utils import (
    atomic_write_text,
    auth_fingerprint,
    ensure_private_dir,
    format_ts,
    hash_password,
    parse_date,
    secure_chmod,
    slugify,
    status_label,
    verify_password,
)

os.umask(0o077)
st.set_page_config(page_title="ИИ-секретарь", layout="wide")

PAGES = ["Обзор", "Очередь", "Библиотека", "Спикеры", "Чат", "Отчёты", "Настройки"]


def human_size(size: int | float | None) -> str:
    if not size:
        return "0 Б"
    value = float(size)
    for unit in ("Б", "КБ", "МБ", "ГБ", "ТБ"):
        if value < 1024 or unit == "ТБ":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} ТБ"


def read_json(value: str | None, fallback: Any) -> Any:
    try:
        return json.loads(value or "")
    except (json.JSONDecodeError, TypeError):
        return fallback


def clamped_int(value: Any, low: int, high: int, default: int) -> int:
    try:
        return min(max(int(value), low), high)
    except (TypeError, ValueError):
        return default


def module_present(name: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def worker_age(status: dict[str, Any]) -> float | None:
    heartbeat = status.get("heartbeat")
    if not heartbeat:
        return None
    try:
        moment = datetime.fromisoformat(heartbeat)
    except (TypeError, ValueError):
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=datetime.now().astimezone().tzinfo)
    return (datetime.now().astimezone() - moment).total_seconds()


def pid_is_worker(pid: int) -> bool:
    try:
        parts = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    return any(b"worker.py" in part for part in parts)


def worker_lock_active() -> bool:
    lock_path = ROOT / ".worker.lock"
    if not lock_path.exists():
        return False
    try:
        import fcntl
        with lock_path.open("a+", encoding="utf-8") as fh:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                return False
            except OSError:
                return True
    except Exception:
        return True


def is_worker_running(status: dict[str, Any]) -> bool:
    age = worker_age(status)
    hb_ok = age is not None and age < 30 and status.get("state") not in ("", "Остановлен")
    pid = status.get("pid")
    try:
        pid_i = int(pid) if pid else 0
    except Exception:
        pid_i = 0
    pid_ok = pid_i > 0 and pid_is_worker(pid_i)
    return hb_ok and pid_ok


def start_worker() -> tuple[bool, str]:
    status = db.worker_status(load_config())
    if is_worker_running(status) or worker_lock_active():
        return False, "Обработчик уже работает"
    log_path = ROOT / "logs" / "worker.log"
    ensure_private_dir(log_path.parent)
    handle = log_path.open("ab", buffering=0)
    try:
        process = subprocess.Popen(
            [sys.executable, str(ROOT / "worker.py")],
            cwd=str(ROOT),
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=handle,
            start_new_session=True,
        )
    finally:
        handle.close()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if is_worker_running(db.worker_status(load_config())):
            return True, "Обработчик запущен"
        if process.poll() is not None:
            break
        time.sleep(0.5)
    return False, "Обработчик не запустился, смотрите logs/worker.log"


def stop_worker() -> tuple[bool, str]:
    status = db.worker_status(load_config())
    pid_value = status.get("pid")
    if not pid_value:
        return False, "PID обработчика неизвестен"
    try:
        pid = int(pid_value)
    except (TypeError, ValueError):
        return False, "Некорректный PID обработчика"
    if not pid_is_worker(pid):
        return False, "Процесс обработчика не найден"
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return False, "Процесс обработчика уже завершился"
    except PermissionError:
        return False, "Недостаточно прав для остановки обработчика"
    except OSError as exc:
        return False, f"Не удалось остановить обработчик: {exc}"
    return True, "Остановка после текущей задачи"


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


IMPROVEMENT_PLAN = [
    {"id": "P1-1", "priority": "P1", "status": "done", "title": "merge_speakers: dead return + контракт", "area": "db/merge"},
    {"id": "P1-2", "priority": "P1", "status": "done", "title": "test_review_fixes: хвостовые тесты в классе", "area": "tests"},
    {"id": "P1-3", "priority": "P1", "status": "done", "title": "reports delete: проверка пути внутри reports_dir", "area": "app/security"},
    {"id": "P1-4", "priority": "P1", "status": "done", "title": "merge_speakers: логирование file remap ошибок", "area": "db/merge"},
    {"id": "P2-1", "priority": "P2", "status": "done", "title": "Token-guarded writes + stale_task_ignored + guarded_task_update helper", "area": "db/pipeline/worker"},
    {"id": "P2-2", "priority": "P2", "status": "done", "title": "Startup reconcile DB↔markdown/artifacts + markdown repair", "area": "worker/db"},
    {"id": "P2-3", "priority": "P2", "status": "done", "title": "Единый worker lifecycle authority", "area": "app/run/worker"},
    {"id": "P3-1", "priority": "P3", "status": "planned", "title": "Декомпозиция app.py на services/ui (отложено, план готов)", "area": "app"},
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


def render_sidebar(config: dict[str, Any]) -> str:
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
            f"В очереди: {stats.get('queued', 0)} · "
            f"В работе: {stats.get('processing', 0)} · "
            f"Ошибок: {stats.get('error', 0)}"
        )
        st.sidebar.caption(f"Папка записей: {config['watch_dir']}")
        if st.sidebar.button("Обновить", width="stretch"):
            st.rerun()
    elif page != "Библиотека":
        st.sidebar.divider()
        st.sidebar.caption(
            f"В очереди: {stats.get('queued', 0)} · "
            f"В работе: {stats.get('processing', 0)} · "
            f"Ошибок: {stats.get('error', 0)}"
        )
        if st.sidebar.button("Обновить", width="stretch"):
            st.rerun()
    if page == "Библиотека":
        _render_library_tree_sidebar(config)
    return page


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
        if (
            item.is_file()
            and not item.is_symlink()
            and item.suffix.lower() in extensions
            and not item.name.startswith(".")
        ):
            count += 1
    return count


def render_overview(config: dict[str, Any]) -> None:
    st.title("Обзор")
    if not (ROOT / "config.json").exists():
        st.info(
            "Перед началом укажите папку, куда TrueConf складывает записи, "
            "в разделе «Настройки»."
        )
    stats = db.stats(config)
    columns = st.columns(5)
    columns[0].metric("Всего встреч", stats.get("total", 0))
    columns[1].metric("Готово", stats.get("done", 0))
    columns[2].metric("В очереди", stats.get("queued", 0) + stats.get("processing", 0))
    columns[3].metric("Ошибки", stats.get("error", 0))
    columns[4].metric("Файлов в папке", inbox_count(config))
    status = db.worker_status(config)
    running = is_worker_running(status)
    with st.container(border=True):
        left, right = st.columns([2, 3])
        if running:
            left.success(f"Обработчик работает: {status.get('state') or 'без состояния'}")
        else:
            left.warning("Обработчик не запущен. Записи не будут обрабатываться автоматически.")
        right.caption(
            f"Последняя активность: {status.get('heartbeat') or 'нет'} · "
            f"PID: {status.get('pid') or '—'}"
        )
        if not running:
            if st.button("Запустить обработчик", type="primary"):
                ok, message = start_worker()
                (st.success if ok else st.error)(message)
                st.rerun()
    models, error = connected_models(config)
    with st.container(border=True):
        st.subheader("Модели")
        provider = config.get("llm_provider", "ollama")
        if error:
            st.error(error)
        else:
            if provider == "ollama":
                st.write("Ollama доступна. Установленные модели: " + ", ".join(models))
                for key, label in (("llm_model", "конспектов"), ("chat_model", "чата")):
                    model = config.get(key) or config["llm_model"]
                    if model and models and model not in models:
                        st.warning(f"Модель для {label} «{model}» не установлена в Ollama. Выполните: ollama pull {model}")
            else:
                st.write(f"Провайдер: OpenAI-compatible ({config.get('ollama_url')}).")
                if models:
                    st.caption("Доступные модели: " + ", ".join(models[:20]))
            if config.get("embedding_model") and config.get("embedding_provider", "ollama") == "ollama" and models and config["embedding_model"] not in models:
                st.warning(f"Модель эмбеддингов «{config['embedding_model']}» не установлена в Ollama.")
        st.caption(
            f"Whisper: {config['whisper_model']} · устройство: {config['whisper_device']} · "
            f"язык: {config['language'] or 'авто'} · LLM: {provider}"
        )
    st.subheader("Последние встречи")
    recent = db.list_meetings(config, limit=12)
    if recent:
        event = st.dataframe(
            meetings_frame(recent),
            width="stretch",
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key="overview_recent",
        )
        rows = (event.selection or {}).get("rows", []) if event else []
        if rows:
            idx = int(rows[0])
            if 0 <= idx < len(recent):
                st.session_state["library_selected_id"] = int(recent[idx]["id"])
                st.session_state["nav_page_pending"] = "Библиотека"
                st.rerun()
    else:
        st.info("Пока нет обработанных встреч.")
    with st.expander("Как это работает"):
        st.markdown(
            "1. TrueConf складывает записи в папку.\n"
            "2. Обработчик замечает новый файл, ждёт окончания записи и запускает распознавание.\n"
            "3. Whisper создаёт расшифровку, Ollama — конспект с решениями и задачами.\n"
            "4. Встреча появляется в библиотеке, по ней можно искать и задавать вопросы.\n"
            "5. В разделе «Отчёты» можно собрать отчёт или инструкцию по накопленным данным."
        )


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
                if cols[0].button("Пересобрать конспект", key=f"resummary_queue_{meeting['id']}"):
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


def meeting_label(meeting: dict[str, Any]) -> str:
    project = (meeting.get("project") or "").strip()
    base = (
        f"{meeting.get('meeting_date') or 'без даты'} · "
        f"{meeting.get('title') or meeting['file_name']} · "
        f"{status_label(meeting['status'])}"
    )
    return f"[{project}] {base}" if project else base


def transcript_markdown(segments: list[dict[str, Any]], mapping: dict[str, str]) -> str:
    lines: list[str] = []
    for segment in segments:
        speaker = segment.get("speaker") or ""
        display = mapping.get(speaker, speaker)
        start = segment.get("start", segment.get("start_sec", 0))
        prefix = f"`{format_ts(start)}`"
        if display:
            lines.append(f"**{display}** {prefix}  \n{segment['text']}")
        else:
            lines.append(f"{prefix}  \n{segment['text']}")
    return "\n\n".join(lines)


def transcript_plain(segments: list[dict[str, Any]], mapping: dict[str, str]) -> str:
    lines: list[str] = []
    for segment in segments:
        speaker = segment.get("speaker") or ""
        display = mapping.get(speaker, speaker)
        start = segment.get("start", segment.get("start_sec", 0))
        prefix = f"[{format_ts(start)}]"
        lines.append(f"{prefix} {display + ': ' if display else ''}{segment['text']}")
    return "\n".join(lines)


def markdown_content(meeting: dict[str, Any]) -> str:
    path = meeting.get("markdown_path")
    if path and Path(path).exists():
        try:
            return Path(path).read_text(encoding="utf-8")
        except OSError:
            pass
    return meeting.get("summary") or ""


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


def _render_library_tree_sidebar(config: dict[str, Any]) -> None:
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
        meetings = db.find_meetings(config, query, limit=200)
        if project_arg is not None:
            meetings = [m for m in meetings if (m.get("project") or "") == project_arg]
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
            st.download_button(
                "Скачать Markdown",
                content,
                file_name=f"meeting_{meeting['id']}.md",
                mime="text/markdown",
                key=f"download_summary_{meeting['id']}",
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
            disabled=pending,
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
            disabled=not confirm or pending,
            key=f"retry_full_{meeting['id']}",
        ):
            if db.set_retry(config, meeting["id"]):
                st.success("Встреча возвращена в очередь")
                st.rerun()
            else:
                st.error("Эту встречу сейчас нельзя вернуть в очередь")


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
    chunks = semantic_chunks(config, query, limit, date_from, date_to)
    seen = {chunk["id"] for chunk in chunks}
    lexical = db.search_chunks(
        config, query, limit=limit, date_from=date_from, date_to=date_to
    )
    for chunk in lexical:
        if chunk["id"] not in seen:
            chunks.append(chunk)
            seen.add(chunk["id"])
    if len(chunks) < limit:
        for chunk in db.get_chunks_for_period(config, date_from, date_to, limit=limit):
            if chunk["id"] not in seen:
                chunks.append(chunk)
                seen.add(chunk["id"])
            if len(chunks) >= limit:
                break
    return chunks[:limit]


def context_block(
    chunks: list[dict[str, Any]], max_chars: int | None = None
) -> str:
    parts: list[str] = []
    total = 0
    for index, chunk in enumerate(chunks, start=1):
        speaker = chunk.get("speaker") or "не определён"
        part = (
            f"[{index}] Встреча: {chunk['title']} | Дата: {chunk.get('meeting_date') or '—'} | "
            f"Фрагмент: {format_ts(chunk['start_sec'])}–{format_ts(chunk['end_sec'])} | "
            f"Спикер: {speaker}\n{chunk['text']}"
        )
        if max_chars is not None and total + len(part) > max_chars:
            break
        parts.append(part)
        total += len(part) + 2
    return "\n\n".join(parts)


def source_details(chunk: dict[str, Any]) -> str:
    return (
        f"{chunk['title']} · {chunk.get('meeting_date') or '—'} · "
        f"{format_ts(chunk['start_sec'])}–{format_ts(chunk['end_sec'])}"
    )


def source_caption(chunk: dict[str, Any], index: int) -> str:
    return f"[{index}] {source_details(chunk)}"


def _safe_speaker_sample_path(config: dict[str, Any], file_path: str) -> Path | None:
    root = db.speaker_samples_dir(config).resolve()
    try:
        path = Path(file_path).expanduser().resolve()
    except OSError:
        return None
    if path.is_relative_to(root):
        return path
    return None


def _save_speaker_sample(config: dict[str, Any], speaker_id: int, upload) -> None:
    samples_dir = db.speaker_samples_dir(config)
    suffix = Path(upload.name).suffix.lower() or ".wav"
    safe = slugify(Path(upload.name).stem) or "sample"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = samples_dir / f"speaker_{speaker_id}_{stamp}_{safe}{suffix}"
    data = upload.getvalue()
    max_bytes = 50 * 1024 * 1024
    if len(data) > max_bytes:
        raise ValueError("Файл образца слишком большой (лимит 50 МБ)")
    target.write_bytes(data)
    os.chmod(target, 0o600)
    mime = upload.type or ""
    try:
        db.add_speaker_sample(config, speaker_id, upload.name, str(target), mime, None)
    except Exception:
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def render_speakers(config: dict[str, Any]) -> None:
    st.title("Спикеры")
    st.caption(
        "Каталог спикеров и образцов голоса. При обработке с диаризацией система сопоставляет голоса с образцами; "
        "если голос не распознан, создаёт нового спикера и прикрепляет образец — проверьте и переименуйте его."
    )

    with st.expander("Добавить спикера", expanded=False):
        with st.form("add_speaker_form", clear_on_submit=True):
            full_name = st.text_input("ФИО*")
            position = st.text_input("Должность")
            project = st.text_input("Проект")
            subordinates = st.text_area("Подчиненные", height=80)
            notes = st.text_area("Заметки", height=80)
            submitted = st.form_submit_button("Сохранить спикера", type="primary")
        if submitted:
            if not full_name.strip():
                st.error("Укажите ФИО")
            else:
                db.create_speaker(config, full_name, position, project, subordinates, notes)
                st.success("Спикер добавлен")
                st.rerun()

    speakers = db.list_speakers(config)
    unknown = [s for s in speakers if str(s.get("full_name") or "").strip().lower().startswith("новый спикер")]
    head_l, head_r = st.columns([3, 1])
    head_l.caption(f"Всего спикеров: {len(speakers)} · неизвестных: {len(unknown)}")
    if head_r.button("Удалить всех неизвестных", type="secondary", disabled=not unknown, use_container_width=True):
        removed_speakers = 0
        removed_files = 0
        for s in unknown:
            paths = db.delete_speaker(config, int(s["id"]))
            removed_speakers += 1
            for p in paths:
                spath = _safe_speaker_sample_path(config, p)
                if spath is None:
                    continue
                try:
                    spath.unlink(missing_ok=True)
                    removed_files += 1
                except OSError:
                    pass
        st.success(f"Удалено неизвестных спикеров: {removed_speakers}, файлов: {removed_files}")
        st.rerun()
    if not speakers:
        st.info("Пока нет спикеров. Добавьте первого выше.")
        return

    for speaker in speakers:
        sid = int(speaker["id"])
        title = f"{speaker['full_name']}"
        if speaker.get("position"):
            title += f" · {speaker['position']}"
        title += f" · образцов: {speaker.get('sample_count', 0)}"
        with st.expander(title, expanded=False):
            with st.form(f"edit_speaker_{sid}"):
                full_name = st.text_input("ФИО*", value=speaker.get("full_name") or "", key=f"fn_{sid}")
                position = st.text_input("Должность", value=speaker.get("position") or "", key=f"pos_{sid}")
                project = st.text_input("Проект", value=speaker.get("project") or "", key=f"pr_{sid}")
                subordinates = st.text_area("Подчиненные", value=speaker.get("subordinates") or "", height=80, key=f"sub_{sid}")
                notes = st.text_area("Заметки", value=speaker.get("notes") or "", height=80, key=f"note_{sid}")
                c1, c2 = st.columns(2)
                save = c1.form_submit_button("Сохранить", type="primary")
                delete = c2.form_submit_button("Удалить спикера")
            if save:
                if not full_name.strip():
                    st.error("ФИО не может быть пустым")
                else:
                    db.update_speaker(config, sid, full_name, position, project, subordinates, notes)
                    st.success("Сохранено")
                    st.rerun()
            if delete:
                paths = db.delete_speaker(config, sid)
                removed = 0
                for p in paths:
                    spath = _safe_speaker_sample_path(config, p)
                    if spath is None:
                        continue
                    try:
                        spath.unlink(missing_ok=True)
                        removed += 1
                    except OSError:
                        pass
                st.success(f"Спикер удалён, файлов удалено: {removed}")
                st.rerun()

            st.subheader("Объединение")
            merge_targets = [s2 for s2 in speakers if int(s2["id"]) != sid and not str(s2.get("full_name") or "").strip().lower().startswith("новый спикер")]
            if not merge_targets:
                st.caption("Нет спикеров с вручную указанным ФИО для объединения.")
            else:
                opts = {int(s2["id"]): f"{s2['full_name']}" + (f" · {s2.get('project')}" if s2.get('project') else "") for s2 in merge_targets}
                target_id = st.selectbox("Объединить с существующим спикером", options=list(opts.keys()), format_func=lambda x: opts.get(int(x), str(x)), key=f"merge_target_{sid}")
                st.caption("Образцы голоса будут перенесены в выбранный профиль, текущий спикер будет удалён.")
                if st.button("Объединить спикеров", key=f"merge_btn_{sid}", type="secondary"):
                    try:
                        res = db.merge_speakers(config, sid, int(target_id))
                        st.success(f"Объединено: перенесено образцов {res['moved_samples']} в «{res['target_name']}»")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

            st.subheader("Образцы голоса")
            uploads = st.file_uploader(
                "Добавить образцы (wav/mp3/m4a/ogg/flac/webm)",
                type=["wav", "mp3", "m4a", "ogg", "flac", "webm", "mp4"],
                accept_multiple_files=True,
                key=f"upload_{sid}",
            )
            if uploads and st.button("Загрузить образцы", key=f"upload_btn_{sid}"):
                errors: list[str] = []
                saved = 0
                for up in uploads:
                    try:
                        _save_speaker_sample(config, sid, up)
                        saved += 1
                    except Exception as exc:
                        errors.append(f"{up.name}: {exc}")
                if saved:
                    st.success(f"Загружено образцов: {saved}")
                for err in errors:
                    st.error(err)
                if saved:
                    st.rerun()

            samples = db.list_speaker_samples(config, sid)
            if not samples:
                st.caption("Образцов пока нет.")
            for sample in samples:
                spath = _safe_speaker_sample_path(config, str(sample.get("file_path") or ""))
                cols = st.columns([4, 1])
                with cols[0]:
                    st.write(f"**{sample['file_name']}**")
                    if spath is None:
                        st.warning("Файл образца вне каталога образцов и не будет воспроизведён")
                    elif spath.exists():
                        try:
                            st.audio(spath.read_bytes())
                        except Exception as exc:
                            st.warning(f"Не удалось воспроизвести: {exc}")
                    else:
                        st.warning("Файл образца не найден на диске")
                with cols[1]:
                    if st.button("Удалить", key=f"del_sample_{sample['id']}"):
                        fpath = db.delete_speaker_sample(config, int(sample["id"]))
                        if fpath:
                            safe_path = _safe_speaker_sample_path(config, fpath)
                            if safe_path is not None:
                                try:
                                    safe_path.unlink(missing_ok=True)
                                except OSError:
                                    pass
                        st.rerun()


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
            if not chunks:
                answer = "В библиотеке не нашлось подходящих фрагментов. Уточните запрос."
            else:
                instruction = (
                    "Ответь на вопрос по-русски, опираясь только на фрагменты ниже. "
                    "Если в них нет ответа, скажи об этом. Не выдумывай. "
                    "Ссылайся на источники в формате [1], [2]."
                )
                try:
                    answer = llm.ollama_chat(
                        config,
                        [
                            {"role": "system", "content": pipeline.SYSTEM_PROMPT},
                            {
                                "role": "user",
                                "content": f"{instruction}\n\nВопрос: {prompt}\n\n"
                                f"Фрагменты:\n{context_block(chunks, int(config.get('llm_num_ctx', 16384)) * 2)}",
                            },
                        ],
                        model=config.get("chat_model") or config["llm_model"],
                        keep_alive="30m",
                    )
                except Exception as exc:
                    answer = f"Не удалось получить ответ от Ollama: {exc}"
            st.markdown(answer)
            if chunks:
                with st.expander("Источники"):
                    for index, chunk in enumerate(chunks, start=1):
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
        for c in (chunks or [])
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


def render_reports(config: dict[str, Any]) -> None:
    st.title("Отчёты и инструкции")
    default_from = date.today() - timedelta(days=30)
    with st.form("report_form"):
        kind = st.selectbox("Тип документа", list(REPORT_INSTRUCTIONS))
        topic = st.text_input(
            "Тема или вопрос",
            placeholder="Например: статус интеграции, бюджет проекта, регламент запуска",
        )
        columns = st.columns(2)
        date_from = columns[0].date_input("С даты", value=default_from)
        date_to = columns[1].date_input("По дату", value=date.today())
        source_count = st.slider(
            "Сколько фрагментов использовать",
            5,
            60,
            int(config.get("report_context_chunks", 20)),
        )
        submitted = st.form_submit_button("Сформировать", type="primary")
    if submitted:
        if date_from > date_to:
            st.error("Дата начала позже даты окончания")
        else:
            status_box = st.status("Формирование документа…", expanded=True)
            progress = st.progress(0, text="Подготовка")
            try:
                status_box.write("1/5 · Подготовка запроса и параметров периода")
                progress.progress(10, text="Подготовка запроса")
                instruction = REPORT_INSTRUCTIONS[kind]
                topic_text = topic.strip() or "все материалы за период"
                period = f"{date_from.isoformat()} — {date_to.isoformat()}"
                status_box.write(f"2/5 · Поиск релевантных фрагментов за {period}")
                progress.progress(30, text="Поиск фрагментов в библиотеке")
                chunks = search_context(
                    config,
                    topic.strip(),
                    source_count,
                    date_from.isoformat(),
                    date_to.isoformat(),
                )
                status_box.write(f"Найдено фрагментов: {len(chunks)}")
                if not chunks:
                    progress.progress(100, text="Материалы не найдены")
                    status_box.update(label="Материалы не найдены", state="error")
                    st.error("Не нашлось материалов за выбранный период.")
                else:
                    status_box.write("3/5 · Сборка контекста и промпта для модели")
                    progress.progress(55, text="Подготовка контекста")
                    prompt = (
                        f"{instruction}\n"
                        f"Тема: {topic_text}.\n"
                        "Опирайся только на фрагменты, не выдумывай. "
                        "Ссылайся на источники по ходу текста в формате [1], [2]. "
                        "Не добавляй отдельный раздел источников. Пиши по-русски, в Markdown."
                    )
                    ctx = context_block(chunks, int(config.get("llm_num_ctx", 16384)) * 2)
                    status_box.write(f"4/5 · Генерация документа моделью `{config.get('llm_model')}`")
                    progress.progress(75, text="Генерация документа LLM")
                    content = llm.ollama_chat(
                        config,
                        [
                            {"role": "system", "content": pipeline.SYSTEM_PROMPT},
                            {
                                "role": "user",
                                "content": f"{prompt}\n\nМатериалы:\n{ctx}",
                            },
                        ],
                        timeout=float(config.get("llm_timeout_seconds", 900)),
                    )
                    status_box.write("5/5 · Добавление источников и сохранение файлов")
                    progress.progress(85, text="Сохранение документа")
                    sources = "\n".join(
                        f"{index}. {source_details(chunk)}"
                        for index, chunk in enumerate(chunks, start=1)
                    )
                    content = content.rstrip() + f"\n\n## Источники\n{sources}\n"
                    title = f"{kind}: {topic_text}"
                    reports_dir = ensure_private_dir(
                        Path(config["reports_dir"]).expanduser()
                    )
                    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
                    base = f"{stamp}_{slugify(title)}"
                    md_path = reports_dir / f"{base}.md"
                    docx_path = reports_dir / f"{base}.docx"
                    pdf_path = reports_dir / f"{base}.pdf"
                    atomic_write_text(md_path, content, 0o600)
                    report_id = db.insert_report(
                        config, title, kind, period, content, str(md_path), None, None
                    )
                    export_errors = []
                    docx_bytes = None
                    pdf_bytes = None
                    try:
                        docx_bytes = report_export.markdown_to_docx_bytes(content, title)
                        docx_path.write_bytes(docx_bytes); secure_chmod(docx_path, 0o600)
                        db.update_report_paths(config, report_id, path_docx=str(docx_path))
                    except Exception as exc:
                        export_errors.append(f"DOCX: {exc}")
                        try: db.update_report_export_status(config, report_id, docx_status="error", export_error=f"DOCX: {exc}")
                        except Exception: pass
                    try:
                        pdf_bytes = report_export.markdown_to_pdf_bytes(content, title)
                        pdf_path.write_bytes(pdf_bytes); secure_chmod(pdf_path, 0o600)
                        db.update_report_paths(config, report_id, path_pdf=str(pdf_path))
                    except Exception as exc:
                        export_errors.append(f"PDF: {exc}")
                        try: db.update_report_export_status(config, report_id, pdf_status="error", export_error=f"PDF: {exc}")
                        except Exception: pass
                    progress.progress(100, text="Готово")
                    status_box.update(label=f"Документ сохранён (ID {report_id})", state="complete")
                    st.success(f"Документ сохранён, ID {report_id}")
                    if export_errors:
                        st.warning("Текст отчёта сохранён, но часть экспортов не создана: " + "; ".join(export_errors))
                    st.markdown(content)
                    c1, c2, c3 = st.columns(3)
                    if docx_bytes is None and docx_path.exists():
                        docx_bytes = docx_path.read_bytes()
                    if pdf_bytes is None and pdf_path.exists():
                        pdf_bytes = pdf_path.read_bytes()
                    if docx_bytes is not None:
                        c1.download_button("Скачать Word (.docx)", docx_bytes, file_name=docx_path.name, mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document", key=f"dl_docx_{report_id}")
                    else:
                        c1.caption("DOCX недоступен")
                    if pdf_bytes is not None:
                        c2.download_button("Скачать PDF", pdf_bytes, file_name=pdf_path.name, mime="application/pdf", key=f"dl_pdf_{report_id}")
                    else:
                        c2.caption("PDF недоступен")
                    c3.download_button("Скачать Markdown", content, file_name=md_path.name, mime="text/markdown", key=f"dl_md_{report_id}")
            except Exception as exc:
                progress.progress(100, text="Ошибка")
                status_box.update(label="Ошибка формирования", state="error")
                st.error(f"Не удалось сформировать документ: {exc}")
    st.divider()
    st.subheader("Сохранённые документы")
    reports = db.list_reports(config, limit=50)
    if not reports:
        st.info("Сохранённых документов пока нет.")
        return
    for item in reports:
        rid = int(item["id"])
        label = f"{item.get('created_at','')[:16]} · {item.get('title') or rid}"
        row_l, row_r = st.columns([6, 1])
        with row_r:
            if st.button("Удалить", key=f"del_report_{rid}", use_container_width=True):
                paths = db.delete_report(config, rid)
                reports_root = Path(config.get("reports_dir") or (ROOT / "reports")).expanduser().resolve()
                for k in ("path", "path_docx", "path_pdf"):
                    p = (paths or {}).get(k)
                    if not p:
                        continue
                    try:
                        pth = Path(str(p)).expanduser().resolve()
                    except Exception:
                        continue
                    if not pth.is_relative_to(reports_root):
                        continue
                    try:
                        pth.unlink(missing_ok=True)
                    except OSError as exc:
                        st.warning(f"Не удалось удалить файл отчёта {pth.name}: {exc}")
                st.success(f"Отчёт {rid} удалён")
                st.rerun()
        with row_l:
            with st.expander(label, expanded=False):
                report = db.get_report(config, rid)
                if report is None:
                    st.warning("Отчёт не найден")
                    continue
                st.caption(f"Период: {report.get('period') or '—'} · {report['created_at']} · DOCX: {report.get('docx_status','?')} · PDF: {report.get('pdf_status','?')}")
                if str(report.get('export_error') or '').strip():
                    st.warning(str(report.get('export_error'))[:500])
                st.markdown(report["content"])
                c1, c2, c3, c4 = st.columns(4)
                title = report.get("title") or f"report_{rid}"
                reports_root = Path(config.get("reports_dir") or (ROOT / "reports")).expanduser().resolve()
                def _safe_report_path(raw: Any) -> Path | None:
                    if not raw:
                        return None
                    try:
                        pth = Path(str(raw)).expanduser().resolve()
                    except Exception:
                        return None
                    return pth if pth.is_relative_to(reports_root) else None
                docx_p = _safe_report_path(report.get("path_docx"))
                pdf_p = _safe_report_path(report.get("path_pdf"))
                md_p = _safe_report_path(report.get("path"))
                if docx_p and docx_p.exists():
                    docx_bytes = docx_p.read_bytes(); docx_name = docx_p.name
                else:
                    try:
                        docx_bytes = report_export.markdown_to_docx_bytes(report["content"], title); docx_name = f"report_{rid}.docx"
                    except Exception:
                        docx_bytes, docx_name = None, f"report_{rid}.docx"
                if pdf_p and pdf_p.exists():
                    pdf_bytes = pdf_p.read_bytes(); pdf_name = pdf_p.name
                else:
                    try:
                        pdf_bytes = report_export.markdown_to_pdf_bytes(report["content"], title); pdf_name = f"report_{rid}.pdf"
                    except Exception:
                        pdf_bytes, pdf_name = None, f"report_{rid}.pdf"
                if docx_bytes is not None:
                    c1.download_button("Скачать Word (.docx)", docx_bytes, file_name=docx_name, mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document", key=f"saved_docx_{rid}")
                else:
                    c1.caption("DOCX недоступен")
                if pdf_bytes is not None:
                    c2.download_button("Скачать PDF", pdf_bytes, file_name=pdf_name, mime="application/pdf", key=f"saved_pdf_{rid}")
                else:
                    c2.caption("PDF недоступен")
                c3.download_button("Скачать Markdown", report["content"], file_name=(md_p.name if md_p else f"report_{rid}.md"), mime="text/markdown", key=f"saved_md_{rid}")
                if c4.button("Переделать экспорт", key=f"reexp_{rid}"):
                    errs=[]
                    try:
                        b=report_export.markdown_to_docx_bytes(report["content"], title)
                        pth=Path(config['reports_dir']).expanduser()/docx_name; atomic_write_text(Path(str(pth)+'.tmp'),'',0o600) if False else None
                        pth.write_bytes(b); secure_chmod(pth,0o600)
                        db.update_report_paths(config, rid, path_docx=str(pth))
                    except Exception as exc:
                        db.update_report_export_status(config, rid, docx_status='error', export_error=f"DOCX: {exc}"); errs.append(str(exc))
                    try:
                        b=report_export.markdown_to_pdf_bytes(report["content"], title)
                        pth=Path(config['reports_dir']).expanduser()/pdf_name; pth.write_bytes(b); secure_chmod(pth,0o600)
                        db.update_report_paths(config, rid, path_pdf=str(pth))
                    except Exception as exc:
                        db.update_report_export_status(config, rid, pdf_status='error', export_error=f"PDF: {exc}"); errs.append(str(exc))
                    if errs: st.warning('; '.join(errs))
                    else: st.success('Экспорт обновлён')
                    st.rerun()


def render_settings(config: dict[str, Any]) -> None:
    st.title("Настройки")
    models, model_error = connected_models(config)
    if model_error:
        st.error(model_error)
    with st.form("settings_form"):
        st.subheader("Папки")
        watch_dir = st.text_input(
            "Папка с записями TrueConf",
            value=config["watch_dir"],
            help="Откуда worker берёт новые аудио/видео файлы. Для Windows в WSL указывайте /mnt/c/...",
        )
        library_dir = st.text_input(
            "Папка библиотеки Markdown",
            value=config["library_dir"],
            help="Куда сохраняются Markdown-карточки встреч и образцы спикеров.",
        )
        reports_dir = st.text_input(
            "Папка отчётов",
            value=config["reports_dir"],
            help="Куда сохраняются сгенерированные отчёты и инструкции.",
        )
        db_path = st.text_input(
            "Файл базы SQLite",
            value=config["db_path"],
            disabled=True,
            help="Главная БД встреч, очереди, чата и спикеров. Меняйте только при остановленном приложении через config.json.",
        )
        models_dir = st.text_input(
            "Папка моделей Whisper",
            value=config["models_dir"],
            help="Локальный кэш моделей распознавания речи; ускоряет повторные запуски.",
        )
        st.subheader("Распознавание")
        language = st.text_input(
            "Язык (пусто — автоопределение)",
            value=config.get("language", "ru"),
            help="Код языка для Whisper, например ru/en. Пусто — автоопределение, но фиксированный язык обычно стабильнее.",
        )
        whisper_model = st.text_input(
            "Модель Whisper",
            value=config["whisper_model"],
            help="Качество/скорость распознавания: tiny/base/small быстрее; medium баланс; large-v3 точнее, но требует больше VRAM/RAM.",
        )
        whisper_device = st.selectbox(
            "Устройство",
            ["auto", "cuda", "cpu"],
            index=["auto", "cuda", "cpu"].index(config.get("whisper_device", "auto"))
            if config.get("whisper_device", "auto") in ["auto", "cuda", "cpu"]
            else 0,
            help="auto — выбрать GPU при наличии; cuda — принудительно GPU; cpu — надёжнее на слабой/занятой VRAM, но медленнее.",
        )
        whisper_compute_type = st.text_input(
            "Тип вычислений",
            value=config.get("whisper_compute_type", "int8_float16"),
            help="Точность вычислений Whisper: int8_float16 экономит VRAM на GPU; int8 для CPU; float16/auto — точнее/тяжелее.",
        )
        diarization_enabled = st.checkbox(
            "Разделять спикеров (pyannote)",
            value=bool(config.get("diarization_enabled")),
            help="Включает определение голосовых сегментов SPEAKER_00/01/... Требует pyannote, torch, HF-токен и доступ к модели.",
        )
        diarization_device = st.selectbox(
            "Устройство diarization",
            ["auto", "cpu", "cuda"],
            index=["auto","cpu","cuda"].index(str(config.get("diarization_device","auto")).lower()) if str(config.get("diarization_device","auto")).lower() in ["auto","cpu","cuda"] else 0,
            help="auto: CPU в WSL (безопасно), CUDA вне WSL при наличии GPU. CUDA в WSL по умолчанию блокируется из-за риска hard hang dxg/GPU.",
        )
        diarization_allow_cuda_wsl = st.checkbox(
            "Разрешить CUDA diarization в WSL (опасно)",
            value=bool(config.get("diarization_allow_cuda_wsl", False)),
            help="Опасный режим. Может полностью зависнуть WSL/ОС через dxg/NVIDIA. Включайте только при необходимости.",
        )
        c1,c2 = st.columns(2)
        diarization_cuda_memory_fraction = c1.number_input("CUDA memory fraction (diarization)", min_value=0.2, max_value=0.95, value=float(config.get("diarization_cuda_memory_fraction", 0.6)), step=0.05, help="Доля VRAM для CUDA diarization. Ниже — безопаснее, но медленнее/возможны ошибки.")
        diarization_cuda_window_seconds = c2.number_input("Окно CUDA diarization, сек", min_value=60, max_value=600, value=int(config.get("diarization_cuda_window_seconds", 120)), step=30, help="Размер окна diarization на GPU. Меньше — меньше риск OOM/hang, больше — лучше склейка спикеров.")
        hf_token_set = bool(config.get("hf_token"))
        hf_token = st.text_input(
            "Новый HF-токен для pyannote",
            value="",
            type="password",
            placeholder="установлен" if hf_token_set else "не задан",
            help="Токен Hugging Face для загрузки pyannote-моделей. Пустое поле не меняет сохранённый токен.",
        )
        clear_hf_token = st.checkbox(
            "Удалить сохранённый HF-токен",
            value=False,
            help="Снимает сохранённый токен из config.json; diarization после этого работать не будет.",
        )
        st.subheader("LLM / Модели")
        llm_provider = st.selectbox(
            "Провайдер LLM",
            ["ollama", "openai"],
            index=["ollama", "openai"].index(config.get("llm_provider", "ollama"))
            if config.get("llm_provider", "ollama") in ["ollama", "openai"] else 0,
            help="ollama — локально; openai — любой OpenAI-compatible API (OpenRouter, Groq, Together, LM Studio и др., включая бесплатные модели/лимиты провайдера).",
        )
        ollama_url = st.text_input(
            "Base URL API",
            value=config["ollama_url"],
            help="Для Ollama: http://127.0.0.1:11434. Для OpenAI-compatible: base URL, например https://openrouter.ai/api или https://api.groq.com/openai",
        )
        llm_api_key_set = bool(str(config.get("llm_api_key") or "").strip())
        llm_api_key = st.text_input(
            "Новый API key (OpenAI-compatible)",
            value="",
            type="password",
            placeholder="установлен" if llm_api_key_set else "не задан",
            help="Для внешних OpenAI-compatible провайдеров. Пусто — не менять. Для Ollama обычно не нужен.",
        )
        clear_llm_api_key = st.checkbox("Удалить сохранённый API key", value=False)
        model_info: list[dict[str, Any]] = []
        models_error = None
        same_endpoint = (str(config.get("ollama_url") or "").rstrip("/") == ollama_url.strip().rstrip("/"))
        probe_key = llm_api_key.strip() or (config.get("llm_api_key", "") if same_endpoint else "")
        try:
            model_info = llm.list_model_info(
                {**config, "llm_provider": llm_provider, "ollama_url": ollama_url.strip(), "llm_api_key": probe_key},
                timeout=8,
            )
        except Exception as exc:
            model_info = []
            models_error = str(exc)
        if models_error:
            st.warning(f"Не удалось загрузить каталог моделей: {models_error}. Можно ввести ID модели вручную.")
        free_ids = [m["id"] for m in model_info if m.get("free") and m.get("type") == "chat"]
        all_ids = [m["id"] for m in model_info if m.get("type") in ("chat", "")]
        show_free_only = st.checkbox("Показывать только бесплатные модели (по цене API)", value=bool(free_ids), help="Фильтр по metadata цены из /v1/models. Бесплатность/доступность всё равно зависит от провайдера, региона и аккаунта.")
        options = free_ids if show_free_only and free_ids else (all_ids or models)
        def _model_label(mid: str) -> str:
            m = next((x for x in model_info if x["id"] == mid), None)
            if not m:
                return mid
            tag = "free" if m.get("free") else "paid"
            return f"{mid} · {tag}"

        current_summary = config.get("llm_model") or ""
        current_chat = config.get("chat_model") or current_summary
        summary_options = list(dict.fromkeys(([current_summary] if current_summary else []) + options))
        chat_options = list(dict.fromkeys(([current_chat] if current_chat else []) + options))
        allow_manual = models_error is not None or not summary_options
        if summary_options and not allow_manual:
            llm_model = st.selectbox("Модель для конспектов", summary_options, index=summary_options.index(current_summary) if current_summary in summary_options else 0, format_func=_model_label)
        else:
            llm_model = st.text_input("Модель для конспектов", value=current_summary)
        if chat_options and not allow_manual:
            chat_model = st.selectbox("Модель для чата", chat_options, index=chat_options.index(current_chat) if current_chat in chat_options else 0, format_func=_model_label)
        else:
            chat_model = st.text_input("Модель для чата", value=current_chat)
        if model_info:
            free_count = len(free_ids)
            st.caption(f"Моделей от API: {len(model_info)} · бесплатных по цене: {free_count}. Для OpenCode Go некоторые free-модели требуют Contributor/регион/opt-in.")
        embedding_provider = st.selectbox(
            "Провайдер эмбеддингов",
            ["ollama", "openai"],
            index=["ollama", "openai"].index(config.get("embedding_provider", "ollama"))
            if config.get("embedding_provider", "ollama") in ["ollama", "openai"] else 0,
            help="Для семантического поиска. Можно оставить локальный ollama даже при внешнем LLM.",
        )
        embedding_model = st.text_input(
            "Модель эмбеддингов (пусто — поиск только по словам)",
            value=config.get("embedding_model", ""),
            help="ID модели эмбеддингов выбранного провайдера. Пусто — отключить векторный поиск.",
        )
        st.caption("⚠️ При внешнем провайдере расшифровки/фрагменты встреч отправляются во внешний API. Используйте это осознанно.")
        llm_num_ctx = st.number_input(
            "Контекст модели, токенов",
            min_value=512,
            max_value=1048576,
            step=1024,
            value=clamped_int(config.get("llm_num_ctx"), 512, 1048576, 8192),
            help=(
                "Размер контекстного окна Ollama. Больше — больше текста в запросе, но выше расход RAM/VRAM и задержка. "
                "Рекомендации: 4096 — 6–8 ГБ; 8192 — баланс 8–12 ГБ (рекомендуется); "
                "16384 — 16+ ГБ; 32768+ — только при достаточной памяти."
            ),
        )
        llm_timeout = st.number_input(
            "Таймаут запроса к Ollama, секунд",
            min_value=10,
            max_value=86400,
            step=60,
            value=clamped_int(config.get("llm_timeout_seconds"), 10, 86400, 900),
            help="Максимальное время ожидания ответа Ollama. Увеличивайте для больших конспектов/медленных моделей.",
        )
        st.subheader("Обработка")
        summary_chunk_chars = st.number_input(
            "Размер фрагмента для конспекта, символов",
            min_value=500,
            max_value=200000,
            step=1000,
            value=clamped_int(config.get("summary_chunk_chars"), 500, 200000, 16000),
            help="На сколько символов делить транскрипт перед суммаризацией. Больше — меньше запросов, но выше риск не влезть в контекст.",
        )
        chunk_chars = st.number_input(
            "Размер фрагмента для поиска, символов",
            min_value=200,
            max_value=20000,
            step=100,
            value=clamped_int(config.get("chunk_chars"), 200, 20000, 1400),
            help="Размер поисковых чанков в БД. Меньше — точнее ссылки, больше — больше контекста на чанк.",
        )
        chat_context_chunks = st.number_input(
            "Фрагментов в чате",
            min_value=1,
            max_value=200,
            value=clamped_int(config.get("chat_context_chunks"), 1, 200, 8),
            help="Сколько найденных фрагментов передавать в чат. Больше — больше контекста, но медленнее и выше риск шума.",
        )
        report_context_chunks = st.number_input(
            "Фрагментов в отчёте",
            min_value=1,
            max_value=500,
            value=clamped_int(config.get("report_context_chunks"), 1, 500, 20),
            help="Сколько фрагментов использовать для отчёта/сводки. Больше — шире охват, но дольше генерация.",
        )
        poll_seconds = st.number_input(
            "Интервал сканирования, секунд",
            min_value=1,
            max_value=3600,
            value=clamped_int(config.get("worker_poll_seconds"), 1, 3600, 10),
            help="Как часто worker проверяет папку входящих файлов при отсутствии новых задач.",
        )
        stability_seconds = st.number_input(
            "Ждать стабильности файла, секунд",
            min_value=0,
            max_value=3600,
            value=clamped_int(config.get("file_stability_seconds"), 0, 3600, 20),
            help="Защита от обработки ещё записываемого файла: файл берётся в работу только после паузы без изменений размера/mtime.",
        )
        process_timeout_seconds = st.number_input(
            "Таймаут обработки встречи, секунд",
            min_value=60,
            max_value=86400,
            step=60,
            value=clamped_int(config.get("process_timeout_seconds"), 60, 86400, 7200),
            help="Защита от зависаний: если обработка одной встречи превышает таймаут, воркер помечает её ошибкой и переходит к следующей.",
        )
        diarization_max_seconds = st.number_input(
            "Макс. длительность для диаризации, секунд",
            min_value=60,
            max_value=86400,
            step=60,
            value=clamped_int(config.get("diarization_max_seconds"), 60, 86400, 1800),
            help="Для длинных записей диаризация часто тяжёлая/OOM. Если длительность больше лимита — диаризация пропускается, транскрипт и конспект сохраняются.",
        )
        st.subheader("Доступ")
        password_set = bool(config.get("ui_password"))
        ui_password = st.text_input(
            "Новый пароль на веб-интерфейс",
            value="",
            type="password",
            placeholder="установлен" if password_set else "без пароля",
            help="Устанавливает/меняет пароль входа в Streamlit UI. Пустое поле не меняет текущий пароль.",
        )
        disable_password = st.checkbox(
            "Отключить пароль",
            value=False,
            help="Удаляет защиту паролем. Используйте только в доверенной локальной среде.",
        )
        saved = st.form_submit_button("Сохранить настройки", type="primary")
        if saved:
            raw_db_path = db_path.strip()
            new_db_path = (
                str(Path(raw_db_path).expanduser().resolve()) if raw_db_path else ""
            )
            if (
                new_db_path
                and new_db_path != config["db_path"]
                and is_worker_running(db.worker_status(config))
            ):
                st.error(
                    "Остановите обработчик перед сменой файла базы данных. "
                    "Иначе часть данных попадёт в старую базу, часть — в новую."
                )
            else:
                updates = {
                    "watch_dir": watch_dir.strip(),
                    "library_dir": library_dir.strip(),
                    "reports_dir": reports_dir.strip(),
                    "db_path": raw_db_path,
                    "models_dir": models_dir.strip(),
                    "language": language.strip(),
                    "whisper_model": whisper_model.strip(),
                    "whisper_device": whisper_device,
                    "whisper_compute_type": whisper_compute_type.strip(),
                    "diarization_enabled": bool(diarization_enabled),
                    "diarization_device": diarization_device,
                    "diarization_allow_cuda_wsl": bool(diarization_allow_cuda_wsl),
                    "diarization_cuda_memory_fraction": float(diarization_cuda_memory_fraction),
                    "diarization_cuda_window_seconds": int(diarization_cuda_window_seconds),
                    "ollama_url": ollama_url.strip(),
                    "llm_provider": llm_provider,
                    "llm_model": llm_model.strip(),
                    "chat_model": chat_model.strip(),
                    "embedding_model": embedding_model.strip(),
                    "embedding_provider": embedding_provider,
                    "llm_num_ctx": int(llm_num_ctx),
                    "llm_timeout_seconds": int(llm_timeout),
                    "summary_chunk_chars": int(summary_chunk_chars),
                    "chunk_chars": int(chunk_chars),
                    "chat_context_chunks": int(chat_context_chunks),
                    "report_context_chunks": int(report_context_chunks),
                    "worker_poll_seconds": int(poll_seconds),
                    "file_stability_seconds": int(stability_seconds),
                    "process_timeout_seconds": int(process_timeout_seconds),
                    "diarization_max_seconds": int(diarization_max_seconds),
                }
                if disable_password:
                    updates["ui_password"] = ""
                elif ui_password.strip():
                    updates["ui_password"] = hash_password(ui_password)
                if clear_hf_token:
                    updates["hf_token"] = ""
                elif hf_token.strip():
                    updates["hf_token"] = hf_token.strip()
                if clear_llm_api_key:
                    updates["llm_api_key"] = ""
                elif llm_api_key.strip():
                    updates["llm_api_key"] = llm_api_key.strip()
                try:
                    save_config(updates)
                except (ConfigError, OSError) as exc:
                    st.error(f"Настройки не сохранены: {exc}")
                else:
                    st.success(
                        "Настройки сохранены. Перезапустите обработчик, "
                        "чтобы применить изменения."
                    )
                    st.rerun()
    st.divider()
    st.subheader("Проверка окружения")
    checks = {
        "faster-whisper": "faster_whisper",
        "PyAV (чтение аудио)": "av",
        "pyannote.audio (спикеры)": "pyannote.audio",
        "Streamlit": "streamlit",
        "pandas": "pandas",
    }
    rows = []
    for label, module in checks.items():
        rows.append(
            {
                "Компонент": label,
                "Установлен": "да" if module_present(module) else "нет",
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    status = db.worker_status(config)
    st.write(
        f"Обработчик: {'работает' if is_worker_running(status) else 'остановлен'} · "
        f"PID: {status.get('pid') or '—'} · "
        f"Последняя активность: {status.get('heartbeat') or '—'}"
    )
    st.caption(
        "Если включена диаризация, установите pyannote.audio и torch, "
        "примите условия модели pyannote/speaker-diarization-3.1 на Hugging Face "
        "и укажите токен."
    )
    st.caption(
        "Для семантического поиска установите модель эмбеддингов, например: "
        "ollama pull bge-m3, и укажите её в настройках. "
        "Эмбеддинги считаются при обработке новых записей."
    )

try:
    config = load_config()
    ensure_dirs(config)
    db.init_db(config)
except (ConfigError, OSError, RuntimeError) as exc:
    st.error(f"Не удалось запустить приложение: {exc}")
    st.stop()
check_password(config)
pending = st.session_state.pop("nav_page_pending", None)
if pending in PAGES:
    st.session_state["nav_page"] = pending
page = render_sidebar(config)
if page == "Обзор":
    render_overview(config)
elif page == "Очередь":
    render_queue(config)
elif page == "Библиотека":
    render_library(config)
elif page == "Спикеры":
    render_speakers(config)
elif page == "Чат":
    render_chat(config)
elif page == "Отчёты":
    render_reports(config)
elif page == "Настройки":
    render_settings(config)
