from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from secretary import db, llm
from secretary.config import ConfigError, save_config
from secretary.ui_utils import clamped_int, module_present
from secretary.utils import hash_password
from secretary.worker_service import is_worker_running
from ui.sidebar import connected_models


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
        embedding_url = st.text_input(
            "URL сервера эмбеддингов (пусто — как URL LLM)",
            value=config.get("embedding_url", ""),
            help="Отдельный endpoint для эмбеддингов. Для локального Ollama оставьте пустым или укажите тот же URL. Позволяет не отправлять текст встреч на внешний chat-endpoint.",
        )
        embedding_api_key = st.text_input(
            "Новый API key эмбеддингов (OpenAI-compatible)",
            value="",
            type="password",
            placeholder="установлен" if str(config.get("embedding_api_key") or "").strip() else "не задан",
            help="Отдельный ключ для embedding endpoint. Пусто — не менять. Для Ollama обычно не нужен.",
        )
        clear_embedding_api_key = st.checkbox("Удалить сохранённый embedding API key", value=False)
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
        llm_num_gpu = st.number_input(
            "Слоёв модели на GPU (0 — полностью на CPU)",
            min_value=0,
            max_value=1000,
            step=1,
            value=clamped_int(config.get("llm_num_gpu"), 0, 1000, 22),
            help=(
                "Ограничивает пик VRAM Ollama: меньше слоёв — ниже память и риск зависаний GPU в WSL, "
                "но медленнее генерация. Замеры для qwen2.5:7b на карте 6 ГБ (num_ctx=16384): "
                "32 — ~5.3 ГБ (опасно), 24 — ~4.7 ГБ, 22 — ~4.4 ГБ, 20 — ~4.0 ГБ, 0 — CPU без VRAM."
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
                    "embedding_url": embedding_url.strip(),
                    "llm_num_ctx": int(llm_num_ctx),
                    "llm_num_gpu": int(llm_num_gpu),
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
                endpoint_changed = (str(config.get("ollama_url") or "").rstrip("/") != ollama_url.strip().rstrip("/"))
                emb_endpoint_changed = (str(config.get("embedding_url") or config.get("ollama_url") or "").rstrip("/") != (embedding_url.strip() or ollama_url.strip()).rstrip("/"))
                if clear_llm_api_key or (endpoint_changed and not llm_api_key.strip()):
                    # Не переносим старый API key на другой endpoint (P0/R01).
                    updates["llm_api_key"] = ""
                elif llm_api_key.strip():
                    updates["llm_api_key"] = llm_api_key.strip()
                if clear_embedding_api_key or (emb_endpoint_changed and not embedding_api_key.strip()):
                    updates["embedding_api_key"] = ""
                elif embedding_api_key.strip():
                    updates["embedding_api_key"] = embedding_api_key.strip()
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
    st.divider()
    st.subheader("Переиндексация эмбеддингов")
    st.caption("Нужна после смены модели/endpoint эмбеддингов. Старые несовместимые векторы не используются в поиске.")
    if st.button("Пересчитать эмбеддинги для готовых встреч", key="reindex_embeddings_btn"):
        try:
            from secretary import pipeline
            progress = st.progress(0, text="Старт...")
            status_box = st.empty()
            def _cb(i, total, msg):
                pct = int((i / max(total, 1)) * 100)
                progress.progress(min(100, pct), text=msg)
            stats = pipeline.reindex_embeddings(load_config(), progress_cb=_cb)
            progress.progress(100, text="Готово")
            status_box.success(f"Готово: встреч обработано {stats['meetings']}, чанков {stats['chunks']}, обновлено {stats['embedded']}, ошибок {stats['errors']}, пропущено {stats['skipped']}")
        except Exception as exc:
            st.error(f"Не удалось переиндексировать: {exc}")
