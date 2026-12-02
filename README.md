# AI Secretary

Локальный бесплатный секретарь для записей деловых встреч: следит за папкой,
расшифровывает аудио/видео, формирует конспект через Ollama, складывает результат
в Markdown-библиотеку и позволяет искать по встречам, общаться с ними и делать отчёты.

## Возможности

- Streamlit-интерфейс: обзор, очередь, библиотека, чат, отчёты, настройки.
- Папка входящих файлов с ожиданием стабильности и защитой от дублей.
- Расшифровка через faster-whisper на GPU или CPU.
- Опциональная диаризация через pyannote.audio.
- Конспект через локальную Ollama.
- SQLite + FTS5 для поиска, опциональные эмбеддинги для семантического поиска.
- Отчёты за период и Markdown-файлы встреч.
- Каталог спикеров: ФИО, должность, проект, подчиненные, голосовые образцы с прослушиванием (автосопоставление по голосу пока не включено).

## Требования

- Linux или WSL.
- Python 3.12 и [uv](https://docs.astral.sh/uv/).
- Ollama с моделью, например `qwen2.5-coder:7b` или `qwen2.5:3b`.
- Для GPU: NVIDIA-драйвер и совместимые CUDA-библиотеки.
- Для диаризации: `pyannote.audio`, `torch`, HF-токен и принятые условия модели.

## Установка

```bash
./setup.sh
ollama pull qwen2.5-coder:7b
```

`ffmpeg` не требуется: аудио читается через PyAV.

## Диаризация

Для определения говорящих:

```bash
uv pip install --python .venv/bin/python -r requirements-optional.txt
```

Затем примите условия моделей `pyannote/speaker-diarization-3.1` и
`pyannote/segmentation-3.0` на Hugging Face, создайте read-токен и укажите его
в «Настройках» приложения. Включите «Разделять спикеров (pyannote)».

## Запуск

```bash
./run.sh
```

Интерфейс: http://127.0.0.1:8501

Полезные команды:

```bash
./run.sh once      # один проход по папке и очереди
./run.sh migrate   # проверить схему базы
./run.sh stop      # остановить фоновый обработчик
```

## Проверка

```bash
.venv/bin/python -m compileall -q app.py worker.py secretary tests
.venv/bin/python -m unittest discover -s tests -v
bash -n run.sh setup.sh
```

## Данные и безопасность

В Git не попадают:

- `config.json` и `config.json.bak` — настройки и секреты;
- `secretary.db` — база встреч;
- `inbox/`, `library/`, `reports/`, `logs/`, `models/`, `.venv/`;
- рабочие lock-файлы и кэши.

Пароль веб-интерфейса хранится как PBKDF2-хеш. Файлы конфигурации, база,
Markdown и отчёты создаются с приватными правами. Исходные записи автоматически
не удаляются.

## Ограничения

- Интеграция с TrueConf идёт через папку с файлами, без API и экспорта чата.
- Реальный путь TrueConf и реальные записи нужно проверить отдельно.
- По умолчанию используется `medium` как компромисс качества и нагрузки;
  `large-v3` требует достаточной видеопамяти, на слабом GPU используйте `tiny`
  или `small`.
- Диаризация не входит в базовую установку.
- Отчёты и чат используют только сохранённые расшифровки и конспекты.

## Проверка

```bash
.venv/bin/python -m compileall -q app.py worker.py secretary tests
.venv/bin/python -m unittest discover -s tests -v
bash -n run.sh setup.sh
```

Текущее покрытие автотестов (50 тестов):

- `tests/test_core.py` — утилиты, конфиг, сканер/очередь, транскрипция/FTS/Markdown, отчёты, retry/resummary guards, интеграция `process_meeting`.
- `tests/test_app.py` — smoke AppTest: обзор, очередь, библиотека, спикеры, настройки, отображение готовой встречи.
- `tests/test_worker.py` — lock contention, PID, guarded, `process_queue`, `run_once`, `run_migrate`.
- `tests/test_pipeline_llm.py` — `decode_audio`, `assign_speakers/build_chunks`, diarize env restore/mock, ошибки Ollama chat/embed.
- `tests/test_db_extra.py` — `init_db` идемпотентность/конкурентность, `worker_status/kv`, `recover_processing`, фильтры дат/статусов, CRUD спикеров/образцов.

## Структура

- `app.py` — Streamlit-интерфейс.
- `worker.py` — фоновый обработчик и heartbeat.
- `secretary/` — конфиг, база, сканер, пайплайн, Ollama, утилиты.
- `tests/` — unit- и интеграционные проверки.
- `run.sh`, `setup.sh` — запуск и установка.
- `AGENTS.md` — правила разработки и ревью.


## Diarization safety (WSL/GPU)

- В WSL CUDA diarization по умолчанию **не** используется автоматически; явный CUDA в WSL блокируется без `diarization_allow_cuda_wsl=true`.
- После inflight/crash/hang CUDA diarization ставится persisted safety block (`diarization_cuda_blocked`) до ручной проверки.
- В processing path CUDA diarization по умолчанию откладывается в отдельную очередь; inline diarization запускается в отдельном subprocess с timeout.
- **Ограничение**: hard hang WSL/dxg/GPU драйвера не может быть гарантированно устранён из userspace. Для максимальной безопасности используйте CPU diarization.
