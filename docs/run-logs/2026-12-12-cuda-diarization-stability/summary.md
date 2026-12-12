# Прогон CUDA-диаризации (стабильность) — 2026-12-12

Артефакты прогона для сравнения скорости/стабильности (мысли/данные на будущее).

## Контекст
- Ветка: `refactor/p3-1-app-decomposition`
- Код: pipeline reuse (один pyannote pipeline на процесс/устройство) + CUDA diarization в отдельном subprocess worker + per-window timeout + CPU fallback оставшихся окон при timeout/hang.
- Настройки: `diarization_device=cuda`, `diarization_allow_cuda_wsl=true`, окно 90с, `diarization_cuda_memory_fraction=0.5`, `llm_num_gpu=22`.
- Среда: WSL2, NVIDIA GeForce GTX 1660 Ti (6GB), driver WSL/dxg.
- Логи: `run_once_manual.log.txt` (очищен от NUL), `gpu_watch.log.txt` (nvidia-smi 5с, очищен от NUL), `metrics_extract.jsonl` (фильтр событий прогона).

## Результат
| Встреча | Аудио | Окна | Итог | Инференс diarization (CUDA) |
|---|---:|---:|---|---|
| #4 `2026-12-01_11-29-22_Conference_Комната для конференций.mp4` | 1153с | 13/13 | done | 86.2с total, avg 6.63с/окно, min 4.8, max 21.1 (прогрев) |
| #9 `2026-12-08_10-31-54_Conference_Аварийная РТК Ключ.mp4` | 3119с | 35/35 | done (ранее hang окно 31/35) | 205.1с total, avg 5.86с/окно, min 3.2, max 34.9 |
| #10 `2026-12-09_11-00-28_Conference_Эксплуатация SSO.mp4` | 1257с | 14/14 | done (ранее hang окно 7/14) | 53.6с total, avg 3.83с/окно, min 3.7, max 4.3 |

- Hang/timeout/fallback: **0**.
- VRAM diarization: ~3400MB/6144MB. Temp diarization: ~64–70°C (util 89–97%).
- Resummary (Ollama) пик: ~4312–4314MB, 80–81°C, 100% util.

## Наблюдения
- Предыдущие прогоны на тех же/похожих файлах давали hard-hang CUDA/WSL (dxg) на окнах 9/13, 31/35, 7/14; в этом прогоне все окна завершились.
- В dmesg всё ещё видны `dxgkio_is_feature_enabled: Ioctl failed: -75` во время активности, но hard-hang не воспроизвёлся.
- Вывод: ускорение/стабильность улучшены (reuse pipeline + изоляция в subprocess), но WSL/dxg риск не снят полностью; watchdog+CPU fallback оставлен как страховка.

## Известный побочный момент
- Первый запуск после правки упал на `NameError: name 'time'` в subprocess worker (исправлено, перезапуск). Это видно в `run_once_manual.log.txt`.
