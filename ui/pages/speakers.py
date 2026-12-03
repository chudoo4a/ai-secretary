from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from secretary import db
from secretary.speaker_service import safe_speaker_sample_path as _safe_speaker_sample_path, save_speaker_sample as _save_speaker_sample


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


