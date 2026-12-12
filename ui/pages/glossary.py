from __future__ import annotations

from typing import Any

import streamlit as st

from secretary import db
from secretary.pipeline import apply_glossary_to_meeting

GLOBAL_KEY = "__global__"


def _flash(kind: str, text: str) -> None:
    """Сообщение на следующий рендер: st.success + st.rerun() стирает вывод."""
    st.session_state.setdefault("glossary_flash", []).append((kind, text))


def _show_flash() -> None:
    for kind, text in st.session_state.pop("glossary_flash", []):
        getattr(st, kind, st.info)(text)


def _aliases_to_text(aliases: Any) -> str:
    if isinstance(aliases, str):
        return aliases
    return ", ".join(str(a) for a in (aliases or []))


def _parse_aliases(text: str) -> list[str]:
    return [part.strip() for part in text.replace("\n", ",").split(",") if part.strip()]


def _render_term_form(
    config: dict[str, Any],
    *,
    form_key: str,
    project_id: int | None,
    term: dict[str, Any] | None = None,
) -> None:
    """Форма создания/редактирования термина. term=None — создание."""
    is_edit = term is not None
    tid = int(term["id"]) if is_edit else None
    with st.form(form_key, clear_on_submit=not is_edit):
        canonical = st.text_input(
            "Каноническое написание*",
            value=(term or {}).get("canonical") or "",
            help="Как слово должно выглядеть в расшифровке и конспекте. Например: WC-front",
        )
        description = st.text_input(
            "Описание",
            value=(term or {}).get("description") or "",
            help="Что это такое на самом деле. Не попадает в текст расшифровки, только в конспект/UI.",
        )
        aliases_raw = st.text_input(
            "Варианты распознавания*",
            value=_aliases_to_text((term or {}).get("aliases")),
            help="Через запятую: как ASR может это записать. Например: висифронт, веб си фронт",
        )
        enabled = st.checkbox("Включён", value=bool(int((term or {}).get("enabled", 1)))
                             if is_edit else True)
        col_save, col_del = st.columns([2, 1])
        submitted = col_save.form_submit_button("Сохранить", type="primary")
        deleted = False
        if is_edit:
            deleted = col_del.form_submit_button("Удалить")

    if deleted and tid is not None:
        db.delete_glossary_term(config, tid)
        _flash("success", "Термин удалён")
        st.rerun()

    if not submitted:
        return
    if not canonical.strip():
        st.error("Укажите каноническое написание")
        return
    aliases = _parse_aliases(aliases_raw)
    if not aliases:
        st.error("Укажите хотя бы один вариант распознавания через запятую")
        return
    short = [a for a in aliases if len(a) < 2]
    if short:
        st.error(f"Слишком короткие варианты (минимум 2 символа): {', '.join(short)}")
        return
    try:
        if is_edit and tid is not None:
            db.update_glossary_term(
                config, tid, canonical, aliases=aliases,
                description=description, project_id=project_id, enabled=enabled,
            )
            _flash("success", "Термин обновлён")
        else:
            db.create_glossary_term(
                config, canonical, aliases=aliases,
                description=description, project_id=project_id, enabled=enabled,
            )
            _flash("success", "Термин добавлен")
    except Exception as exc:
        st.error(f"Не удалось сохранить: {exc}")
        return
    st.rerun()


def _render_terms(config: dict[str, Any], project_id: int | None) -> None:
    terms = db.list_glossary_terms(config, project_id=project_id)
    if not terms:
        st.caption("Терминов пока нет.")
    for term in terms:
        status = "" if int(term.get("enabled", 1)) else " · выключен"
        with st.expander(f"{term['canonical']}{status}", expanded=False):
            _render_term_form(
                config,
                form_key=f"term_{int(term['id'])}",
                project_id=project_id,
                term=term,
            )


def _preview_lines(config: dict[str, Any], meeting_ids: list[int]) -> list[str]:
    """Dry-run: что и где будет заменено, без записи в БД."""
    lines: list[str] = []
    for mid in meeting_ids:
        try:
            res = apply_glossary_to_meeting(config, mid, dry_run=True)
        except Exception as exc:
            lines.append(f"#{mid}: ошибка предпросмотра — {exc}")
            continue
        if not res.get("changed"):
            lines.append(f"#{mid}: {res.get('reason') or 'без изменений'}")
            continue
        lines.append(
            f"#{mid}: замен {res.get('replacements')} в {res.get('segments_changed')} сегментах"
        )
        for ex in res.get("examples") or []:
            lines.append(f"   • …{str(ex['before'])[-80:]}\n     → …{str(ex['after'])[-80:]}")
    return lines


def _render_backfill(config: dict[str, Any]) -> None:
    st.subheader("Применить к уже обработанным встречам")
    st.caption(
        "Перепишет сохранённую расшифровку по справочнику (от исходного ASR-текста) и "
        "пересоберёт транскрипт, чанки, поиск и markdown. Распознавание заново не запускается."
    )
    meetings = db.list_meetings(config, statuses=["done"])
    if not meetings:
        st.info("Готовых встреч нет.")
        return
    if len(meetings) >= 500:
        st.caption("⚠️ Показаны только 500 последних встреч.")
    options = {
        f"#{m['id']} · {m.get('meeting_date') or (m.get('created_at') or '')[:10]} · {m.get('title') or m.get('file_name') or ''}": int(m["id"])
        for m in meetings
    }
    selected = st.multiselect("Встречи", options=list(options.keys()))
    selected_ids = [options[label] for label in selected]
    rebuild = st.checkbox(
        "Поставить встречи на пересборку конспекта",
        value=False,
        help="Конспект LLM не пересобирается сразу — воркер сделает это в очереди.",
    )

    preview = st.session_state.get("glossary_preview")
    if preview:
        with st.expander(f"Предпросмотр ({len(preview)} пунктов)", expanded=True):
            for line in preview:
                st.markdown(f"- {line}" if not line.startswith("   ") else f"- {line}")
        if st.button("Очистить предпросмотр"):
            st.session_state.pop("glossary_preview", None)
            st.rerun()

    col_preview, col_apply = st.columns(2)
    if col_preview.button("Предпросмотр", disabled=not selected):
        st.session_state["glossary_preview"] = _preview_lines(config, selected_ids)
        st.rerun()

    confirmed = col_apply.checkbox(
        "Подтверждаю изменение расшифровок",
        value=False,
        disabled=not selected,
        help="Исходный ASR-текст сохраняется в segments.text_raw, но текущий текст будет переписан.",
    )
    if st.button(
        "Поставить в очередь", type="primary", disabled=not selected or not confirmed,
        help="Создаёт фоновые задания для воркера. Воркера запустите отдельно (./run.sh once / worker).",
    ):
        enq = db.enqueue_glossary_backfill(config, selected_ids, rebuild_summary=rebuild)
        created = enq.get("created_job_ids") or []
        skipped = enq.get("skipped") or []
        if created:
            _flash("success", f"Поставлено в очередь заданий: {len(created)} (job ids: {', '.join(map(str, created[:10]))}{'…' if len(created)>10 else ''})")
        if skipped:
            _flash("warning", "Пропущено:\n\n" + "\n".join(f"#{s['meeting_id']}: {s['reason']}" for s in skipped))
        st.session_state.pop("glossary_preview", None)
        st.rerun()

    # Статус заданий
    jobs = db.list_glossary_backfill_jobs(config, limit=20)
    if jobs:
        with st.expander(f"Задания backfill (последние {len(jobs)})", expanded=False):
            for j in jobs:
                stats = j.get("stats") or {}
                title = j.get("title") or j.get("file_name") or ""
                line = f"#{j['id']} · meeting #{j['meeting_id']} · {j.get('status')} · {title}"
                if stats.get("replacements") is not None:
                    line += f" · замен: {stats.get('replacements')}"
                if j.get("error"):
                    line += f" · ошибка: {j['error'][:120]}"
                st.write(line)


def render_glossary(config: dict[str, Any]) -> None:
    st.title("Справочник терминов")
    st.caption(
        "Словарь доменных сокращений и названий. При обработке файла система находит "
        "варианты распознавания (например «висифронт») и подставляет каноническое "
        "написание («WC-front») в расшифровку, поиск и конспект."
    )
    _show_flash()

    if not bool(config.get("glossary_enabled", True)):
        st.warning("Справочник выключен в настройках (`glossary_enabled`).")

    col_a, col_b = st.columns([3, 1])
    col_a.caption(
        f"Проектов: {len(db.list_glossary_projects(config))} · "
        f"Терминов всего: {len(db.list_all_glossary_terms(config))}"
    )
    if col_b.button("Обновить", width="stretch"):
        st.rerun()

    # --- Общие термины (для всех встреч) ---
    with st.expander("Общие (применяются ко всем встречам)", expanded=False):
        _render_terms(config, None)
        _render_term_form(config, form_key="term_global_new", project_id=None)

    # --- Проекты ---
    st.subheader("Проекты")
    with st.expander("Добавить проект", expanded=False):
        with st.form("add_project_form", clear_on_submit=True):
            name = st.text_input("Название проекта*", help="Например: SSO или РТК Ключ")
            description = st.text_input("Описание")
            submitted = st.form_submit_button("Создать проект", type="primary")
        if submitted:
            if not name.strip():
                st.error("Укажите название")
            else:
                try:
                    db.create_glossary_project(config, name, description)
                    _flash("success", "Проект создан")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Не удалось создать: {exc}")

    projects = db.list_glossary_projects(config)
    if not projects:
        st.info("Проектов нет. Термины проекта привязываются к полю «Проект» встречи.")

    for project in projects:
        pid = int(project["id"])
        with st.expander(
            f"{project['name']} · терминов: {project.get('term_count', 0)}",
            expanded=False,
        ):
            with st.form(f"edit_project_{pid}"):
                pname = st.text_input("Название*", value=project.get("name") or "", key=f"pn_{pid}")
                pdesc = st.text_input("Описание", value=project.get("description") or "", key=f"pd_{pid}")
                c1, c2 = st.columns([2, 1])
                saved = c1.form_submit_button("Сохранить", type="primary")
                deleted = c2.form_submit_button("Удалить")
            if deleted:
                db.delete_glossary_project(config, pid)
                _flash("success", "Проект и его термины удалены")
                st.rerun()
            if saved:
                if not pname.strip():
                    st.error("Укажите название")
                else:
                    try:
                        db.update_glossary_project(config, pid, pname, pdesc)
                        _flash("success", "Проект обновлён")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Не удалось сохранить: {exc}")

            st.markdown("**Термины**")
            _render_terms(config, pid)
            _render_term_form(config, form_key=f"term_new_{pid}", project_id=pid)

    st.divider()
    _render_backfill(config)
