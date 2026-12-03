# P3-1: Декомпозиция `app.py`

## Цель
Разделить 1888-строчный `app.py` на тонкий bootstrap + UI pages + services без изменения поведения.

## Карта текущих областей
- **Bootstrap/config/auth**: imports, `st.set_page_config`, `check_password`, `load_config/ensure_dirs/init_db`, `main()`.
- **Shared helpers**: `human_size`, `read_json`, `clamped_int`, `module_present`, `worker_age`.
- **Worker service/UI control**: `is_worker_running`, `pid_is_worker`, `worker_lock_active`, `start_worker`, `stop_worker`, worker status in sidebar.
- **Sidebar/navigation**: `IMPROVEMENT_PLAN`, `_render_plan_sidebar`, `render_sidebar`, `_render_library_tree_sidebar`.
- **Overview**: `meetings_frame`, `render_overview`.
- **Queue**: `render_queue`.
- **Library**: `render_library`, meeting detail/edit/resummary/diarize/delete flows.
- **Speakers**: `render_speakers`, sample upload/path safety/merge.
- **Chat**: `render_chat`.
- **Reports**: `render_reports`, export/delete path safety.
- **Settings**: `render_settings`.

## Session/state keys (основные)
- `auth_fingerprint`, `authenticated`
- `nav_page`, `lib_selected`, `lib_show_deleted`
- worker/report/chat transient widget keys (`del_report_*`, `confirm_delete_*`, form keys)

## Этапы
1. Карта/инвентаризация (этот документ). 
2. Shared pure helpers -> `secretary/ui_utils.py`.
3. Services -> `secretary/worker_service.py`, `secretary/report_service.py`, `secretary/speaker_service.py`.
4. Pages -> `ui/pages/*.py`, `app.py` bootstrap+routing.
5. Контракты/typing/docs session keys.
6. Smoke/regression tests.
7. Cleanup.

## Риски
- Streamlit widget keys/state regressions.
- Импортные циклы.
- Небольшие расхождения в path validation/worker lifecycle.

## Правила
- Механический рефакторинг, без изменения поведения.
- Один этап = один коммит.
- После этапа: `compileall`, `unittest discover -s tests -v`, `bash -n run.sh setup.sh`.
