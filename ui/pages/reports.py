from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import streamlit as st

from secretary import db, llm, pipeline, report_export, report_service
from secretary.config import ROOT
from secretary.ui_utils import clamped_int
from secretary.utils import atomic_write_text, ensure_private_dir, format_ts, secure_chmod, slugify

from .chat import REPORT_INSTRUCTIONS, context_block_with_chunks, search_context, source_details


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
                raw_chunks = search_context(
                    config,
                    topic.strip(),
                    max(source_count * 3, source_count),
                    date_from.isoformat(),
                    date_to.isoformat(),
                )
                # R13: балансируем контекст по встречам, чтобы отчёт не состоял из одной встречи.
                by_meeting: dict[Any, list[dict[str, Any]]] = {}
                order: list[Any] = []
                for c in raw_chunks:
                    mid = c.get("meeting_id")
                    if mid not in by_meeting:
                        by_meeting[mid] = []
                        order.append(mid)
                    by_meeting[mid].append(c)
                chunks = []
                idx = 0
                while len(chunks) < source_count and order:
                    progressed = False
                    for mid in order:
                        bucket = by_meeting[mid]
                        if idx < len(bucket):
                            chunks.append(bucket[idx])
                            progressed = True
                            if len(chunks) >= source_count:
                                break
                    if not progressed:
                        break
                    idx += 1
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
                    ctx, included = context_block_with_chunks(chunks, int(config.get("llm_num_ctx", 16384)) * 2)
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
                        for index, chunk in enumerate(included, start=1)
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
                report_row = db.get_report(config, rid)
                if report_row is None:
                    st.warning("Отчёт уже удалён")
                    st.rerun()
                root = report_service.reports_root(config, ROOT)
                errs = report_service.delete_report_files(report_row, root)
                if errs:
                    for err in errs:
                        st.warning(f"Не удалось удалить файл отчёта {err}")
                    st.error("Отчёт не удалён из базы, потому что не все файлы удалось удалить.")
                else:
                    db.delete_report(config, rid)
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
                root = report_service.reports_root(config, ROOT)
                docx_p = report_service.safe_report_path(report.get("path_docx"), root)
                pdf_p = report_service.safe_report_path(report.get("path_pdf"), root)
                md_p = report_service.safe_report_path(report.get("path"), root)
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


