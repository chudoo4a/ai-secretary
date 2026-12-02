# Review backlog

Зафиксировано после ревью `review-4f4c38f.md` и исправлений на `main` (актуальный HEAD на момент фиксации: `248b85a`, затем `9f262ac` запушен). Вернуться к этим пунктам при следующем ревью.

## Частично исправлено

- **P1: отчёт теряется при сбое DOCX/PDF** — текст/MD и запись в БД сохраняются до экспорта; ошибки DOCX/PDF не удаляют отчёт, пути дозаписываются через `db.update_report_paths`. Осталось: явный статус export state / фоновая дозапись экспортов, лучший UX для “доделать экспорт”.
- **P1: консистентность имён спикеров в transcript/chunks/summary** — в основных pipeline-путях имена применяются до сохранения chunks/embeddings/summary. Осталось: e2e-регресс на реальный meeting и проверка всех старых артефактов/пересборок.
- **P1: stale metadata overwrite** — добавлен `expected_updated_at` optimistic concurrency в `update_metadata` и UI. Осталось: единая version-политика для всех write-paths (worker/pipeline/другие UI-действия), явный конфликт-UX.
- **P1: каталог моделей/утечка старого API key** — при ошибке каталога показывается warning и разрешён ручной ввод model ID; старый key не отправляется на другой endpoint. Осталось: ограничение конфигурации — общий `ollama_url`/base URL для LLM и embeddings; при необходимости разделить endpoint’ы.

## Открыто

- **P1: после сбоя markdown/export в diarization состояние не восстанавливается** — нужна idempotent publish: artifacts+markdown+flags согласованно, pending publish/recovery, чтобы не оставлять `needs_diarization=0` при незавершённой публикации.
- **Архитектурный долг** — task state machine/registry, разбиение `db.py`, более надёжный markdown→PDF renderer, per-task worker status/аудит, централизованный publish/persistence слой.

## Mitigation/исправлено (этап 4, 2026-12-02)

- **Attempt/owner token (schema v12)**: `processing_token/resummary_token/diarization_token` при claim; проверка токена в `finish/fail/mark_duplicate/finish_resummary/replace_meeting_artifacts`; stale task не перезаписывает новую попытку. Worker/pipeline передают token; fallback/requeue очищают token.
- **Hash drift guard**: scanner/pipeline сверяют `file_hash` при same-path/same-size/mtime drift; не silent enqueue.
- **Inline diarization hard-hang mitigation**: в processing path inline diarization по умолчанию отложена в очередь для CUDA; CPU inline diarization выполняется в отдельном spawn subprocess с timeout; при timeout блокируется CUDA diarization safety flag. **Ограничение**: WSL/dxg hard hang не может быть гарантированно устранён из userspace.
- **Export status**: reports schema v11 (`docx_status/pdf_status/export_error/updated_at`) + UI retry.

## Уже исправлено в этой серии

- P0: ручные имена спикеров теряются при повторной диаризации (schema v9 `speaker_names_manual`, merge manual>auto).
- P1: chunked diarization склеивает разных спикеров в одном окне (no same-window centroid reuse + тест).
- P1: `run_once` оставляет post-diarization resummary; UI не показывает resummary queue.
- P1: отчёт терялся из истории при сбое DOCX/PDF (текст сохраняется до экспорта).
- P1: нельзя ввести model ID при недоступном каталоге; риск утечки старого key при смене endpoint.
