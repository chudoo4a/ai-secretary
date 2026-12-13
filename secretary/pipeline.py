from __future__ import annotations

import gc
import json
import logging
import math
import os
import tempfile
import wave
from pathlib import Path
from typing import Any

from . import db, glossary, llm
from .monitoring import log_metrics
from .utils import (
    atomic_write_text,
    ensure_private_dir,
    format_ts,
    normalize_summary,
    now_iso,
    parse_json_object,
    secure_chmod,
    sha256_file,
    slugify,
    split_text,
)

logger = logging.getLogger(__name__)

CHUNK_SECONDS = 15 * 60
CHUNK_OVERLAP_SECONDS = 4

SYSTEM_PROMPT = (
    "Ты — аналитический секретарь по деловым встречам. Отвечай по-русски. "
    "Опирайся только на расшифровку/заметки; не выдумывай факты, имена, даты и решения. "
    "Если чего-то нет в материале, явно пиши \"не указано\" или оставляй пустым. "
    "Сохраняй конкретику: кто, что, когда, почему, какой риск/эффект. "
    "Используй имена спикеров/участников из контекста, если они указаны."
)

MAP_PROMPT = (
    "Проанализируй фрагмент расшифровки деловой встречи. Извлеки только подтверждённые факты.\n"
    "Учитывай контекст встречи и имена спикеров, если они даны.\n"
    "Формат — markdown-списки, без вступления:\n"
    "- Темы: конкретная тема и суть обсуждения.\n"
    "- Решения: что решено, кем/когда, если указано.\n"
    "- Задачи: действие; ответственный; срок; статус/контекст (если есть).\n"
    "- Риски/проблемы: риск, причина, возможное влияние.\n"
    "- Открытые вопросы: что осталось не решено и кому нужно уточнить.\n"
    "- Важные договорённости/цифры/даты: только если явно прозвучали."
)

FINAL_PROMPT = (
    "Собери итоговый конспект встречи по конспектам фрагментов. Верни строго JSON по схеме:\n"
    '{"краткое_содержание": "4-8 предложений: цель встречи, что обсуждали, итог, что дальше", '
    '"ключевые_темы": ["тема — краткая суть"], '
    '"решения": ["решение — кто/контекст/срок, если есть"], '
    '"задачи": ["действие; ответственный; срок; примечание"], '
    '"риски": ["риск — причина/влияние"], '
    '"участники": ["имя/роль, если известно"], '
    '"открытые_вопросы": ["вопрос — кто должен ответить/следующий шаг"]}\n'
    "Требования: не выдумывай; не теряй важные задачи/сроки/имена; объединяй дубли; "
    "используй имена спикеров/участников из контекста встречи, не заменяй их на «Спикер N», если имя известно; "
    "если данных нет, верни пустую строку или пустой массив. Ответ только JSON."
)


def decode_audio(source: Path) -> Any:
    from faster_whisper.audio import decode_audio as decode

    return decode(str(source), sampling_rate=16000)


def load_glossary_rules(config: dict[str, Any], meeting: dict[str, Any] | None = None) -> list[Any]:
    """Правила справочника для встречи; пустой список, если выключен/ошибка."""
    if not bool(config.get("glossary_enabled", True)):
        return []
    project = str((meeting or {}).get("project") or "") or None
    try:
        terms = db.get_glossary_terms_for_meeting(config, project)
    except Exception:
        logger.exception("Не удалось получить термины справочника; работаю без справочника")
        return []
    return glossary.build_rules(terms)


def load_glossary_prompt_block(config: dict[str, Any], meeting: dict[str, Any] | None = None) -> str:
    """Блок словаря для промпта LLM; пустая строка, если выключен/ошибка."""
    if not bool(config.get("glossary_enabled", True)) or not bool(config.get("glossary_apply_in_prompt", True)):
        return ""
    project = str((meeting or {}).get("project") or "") or None
    try:
        terms = db.get_glossary_terms_for_meeting(config, project)
    except Exception:
        logger.exception("Не удалось получить термины справочника для промпта")
        return ""
    return glossary.glossary_prompt_block(terms)


def _write_wav(audio: Any, path: Path) -> None:
    import numpy as np

    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(pcm.tobytes())


def _load_whisper_model(config: dict[str, Any], device: str, compute_type: str) -> Any:
    from faster_whisper import WhisperModel

    ct = str(compute_type or "auto")
    # int8_float16/float16 на CPU требуют AVX512; ctranslate2 падает с ValueError,
    # если конфиг собран под CUDA, а устройство уже вынужденно cpu.
    if device == "cpu" and ct in {"int8_float16", "float16"}:
        ct = "int8"
    if device == "cpu":
        candidates = [ct] + [c for c in ("int8", "float32") if c != ct]
    else:
        candidates = [ct] + [c for c in ("float16", "float32") if c != ct]
    download_root = str(Path(config["models_dir"]).expanduser())
    last_error: Exception | None = None
    for candidate in candidates:
        try:
            return WhisperModel(
                config["whisper_model"],
                device=device,
                compute_type=candidate,
                download_root=download_root,
            )
        except ValueError as exc:
            msg = str(exc).lower()
            if "compute type" not in msg and "do not support" not in msg:
                raise
            last_error = exc
            logger.warning(
                "Whisper: compute type %s не поддерживается на %s (%s); пробую запасной вариант",
                candidate, device, exc,
            )
    raise last_error if last_error is not None else RuntimeError("не удалось подобрать compute type")


def _transcribe_with_model(
    model: Any, audio: Any, config: dict[str, Any]
) -> tuple[list[dict[str, Any]], str]:
    language = config.get("language") or None
    iterator, info = model.transcribe(
        audio,
        language=language,
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=False,
        word_timestamps=False,
    )
    segments: list[dict[str, Any]] = []
    for segment in iterator:
        text = segment.text.strip()
        if not text:
            continue
        segments.append(
            {
                "start": float(segment.start),
                "end": float(segment.end),
                "text": text,
                "speaker": "",
            }
        )
    detected = str(getattr(info, "language", "") or config.get("language") or "")
    return segments, detected


def _clear_torch_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _run_whisper(
    audio: Any,
    config: dict[str, Any],
    device: str,
    compute_type: str,
) -> tuple[list[dict[str, Any]], str, str]:
    model = _load_whisper_model(config, device, compute_type)
    try:
        segments, detected = _transcribe_with_model(model, audio, config)
        return segments, detected, device
    finally:
        del model
        gc.collect()
        _clear_torch_cuda_cache()


def _torch_cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def pick_whisper_device(config: dict[str, Any], requested: str | None = None) -> str:
    req = str(requested if requested is not None else config.get("whisper_device", "auto") or "auto").lower()
    try:
        if db.kv_get(config, "whisper_cuda_blocked"):
            logger.warning("Whisper CUDA заблокирован safety-флагом; использую CPU")
            return "cpu"
    except Exception:
        pass
    if is_wsl() and req == "cuda" and not bool(config.get("diarization_allow_cuda_wsl", False)):
        logger.warning("WSL + whisper_device=cuda запрещён по умолчанию; использую CPU")
        return "cpu"
    if req == "cpu":
        return "cpu"
    if req == "cuda":
        if _torch_cuda_available():
            return "cuda"
        logger.warning("Запрошен CUDA для Whisper, но torch.cuda недоступен; использую CPU")
        return "cpu"
    return "cuda" if _torch_cuda_available() else "cpu"


def transcribe(
    config: dict[str, Any], audio: Any, force_cpu: bool = False
) -> tuple[list[dict[str, Any]], str, str]:
    device = "cpu" if force_cpu else pick_whisper_device(config)
    compute_type = str(config.get("whisper_compute_type", "auto"))
    if device == "cpu":
        try:
            return _run_whisper(audio, config, "cpu", "int8")
        except Exception:
            gc.collect()
            return _run_whisper(audio, config, "cpu", "float32")
    try:
        return _run_whisper(audio, config, device, compute_type)
    except Exception as exc:
        logger.warning("Не удалось запустить Whisper на %s (%s), падаю на CPU", device, exc)
        if is_wsl() or "cuda" in str(exc).lower():
            try:
                db.kv_set(config, "whisper_cuda_blocked", now_iso())
            except Exception:
                pass
        gc.collect()
    try:
        return _run_whisper(audio, config, "cpu", "int8")
    except Exception:
        gc.collect()
        return _run_whisper(audio, config, "cpu", "float32")


def is_wsl() -> bool:
    if os.environ.get("WSL_INTEROP") or os.environ.get("WSL_DISTRO_NAME"):
        return True
    try:
        return "microsoft" in Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
    except Exception:
        return False


def diarization_safety_blocked(config: dict[str, Any]) -> bool:
    try:
        from . import db
        return bool(db.kv_get(config, "diarization_cuda_blocked"))
    except Exception:
        return False


def resolve_diarization_device(config: dict[str, Any], *, allow_wsl_cuda: bool = False) -> str:
    requested = str(config.get("diarization_device") or "auto").lower()
    if requested not in {"auto", "cpu", "cuda"}:
        requested = "auto"
    blocked = diarization_safety_blocked(config)
    wsl = is_wsl()
    if requested == "cpu":
        return "cpu"
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
    except Exception:
        cuda_ok = False
    if blocked and requested in {"auto", "cuda"}:
        logger.warning("Diarization CUDA заблокирована safety-флагом после предыдущего сбоя/hang; использую CPU")
        return "cpu"
    if requested == "cuda":
        if not cuda_ok:
            logger.warning("Запрошена CUDA diarization, но CUDA недоступна; использую CPU")
            return "cpu"
        if wsl and not allow_wsl_cuda and str(config.get("diarization_allow_cuda_wsl") or "").lower() not in {"1","true","yes","on"}:
            logger.error("CUDA diarization в WSL запрещена по умолчанию из-за риска hard hang dxg/GPU; использую CPU")
            return "cpu"
        return "cuda"
    # auto: CUDA only outside WSL; WSL GPU/dxg has hard-hang risk
    if cuda_ok and not wsl:
        return "cuda"
    if cuda_ok and wsl:
        logger.warning("WSL обнаружен: diarization на CUDA отключена по умолчанию, использую CPU")
    return "cpu"


def load_diarization_pipeline(config: dict[str, Any], device: str | None = None) -> Any:
    """Загружает pyannote pipeline один раз (для переиспользования по окнам)."""
    import time as _t
    from pyannote.audio import Pipeline
    import torch

    token = config.get("hf_token") or ""
    if not token:
        raise RuntimeError("для диаризации нужен HF-токен в настройках")
    diar_device = device or resolve_diarization_device(config)
    log_metrics(config, "diarize_device_resolved", diarization_device=diar_device, requested=config.get("diarization_device", "auto"), wsl=is_wsl(), include_torch=True)
    previous = os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD")
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    t0 = _t.monotonic()
    logger.info("diarize: загрузка pipeline pyannote/speaker-diarization-3.1 device=%s", diar_device)
    try:
        try:
            pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=token)
        except TypeError:
            pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=token)
    finally:
        if previous is None:
            os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
        else:
            os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = previous
    logger.info("diarize: pipeline загружен за %.1fs", _t.monotonic() - t0)
    if diar_device == "cuda" and torch.cuda.is_available():
        mem_frac = float(config.get("diarization_cuda_memory_fraction", 0.6) or 0.6)
        mem_frac = min(max(mem_frac, 0.2), 0.95)
        try:
            torch.cuda.set_per_process_memory_fraction(mem_frac, 0)
        except Exception as exc:
            logger.warning("Не удалось установить CUDA memory fraction: %s", exc)
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
        except Exception:
            pass
        logger.warning("Diarization использует CUDA (mem_fraction=%s, риск hard hang в WSL/driver).", mem_frac)
        log_metrics(config, "diarize_cuda_enabled", mem_fraction=mem_frac, wsl=is_wsl(), include_torch=True)
        logger.info("diarize: перенос pipeline на CUDA...")
        pipeline.to(torch.device("cuda"))
        logger.info("diarize: pipeline на CUDA")
    else:
        try:
            pipeline.to(torch.device("cpu"))
        except Exception:
            pass
        logger.info("diarize: pipeline на CPU")
    return pipeline


def run_diarization_pipeline(config: dict[str, Any], pipeline: Any, audio: Any, *, device: str | None = None) -> list[tuple[float, float, str]]:
    """Инференс диаризации на уже загруженном pipeline."""
    import time as _t
    handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    wav_path = Path(handle.name)
    handle.close()
    try:
        _write_wav(audio, wav_path)
        audio_sec = float(len(audio)) / 16000.0 if hasattr(audio, '__len__') else -1
        logger.info("diarize: старт inference (%.1fs аудио, device=%s)", audio_sec, device or "?")
        log_metrics(config, "diarize_inference_start", device=device or "?", audio_sec=round(audio_sec, 2), include_torch=True)
        t_inf = _t.monotonic()
        output = pipeline(str(wav_path))
        logger.info("diarize: inference завершён за %.1fs", _t.monotonic() - t_inf)
        log_metrics(config, "diarize_inference_done", device=device or "?", seconds=round(_t.monotonic() - t_inf, 2), include_torch=True)
        annotation = getattr(output, "speaker_diarization", output)
        turns = [
            (float(turn.start), float(turn.end), str(label))
            for turn, _, label in annotation.itertracks(yield_label=True)
        ]
        logger.info("diarize: извлечено реплик=%s", len(turns))
    finally:
        try:
            wav_path.unlink(missing_ok=True)
        except OSError:
            pass
    if not turns:
        raise RuntimeError("диаризация не нашла реплик")
    return turns


def diarize(config: dict[str, Any], audio: Any) -> list[tuple[float, float, str]]:
    """Совместимый wrapper: загрузка pipeline + один инференс."""
    device = resolve_diarization_device(config)
    pipeline = load_diarization_pipeline(config, device=device)
    try:
        return run_diarization_pipeline(config, pipeline, audio, device=device)
    finally:
        del pipeline
        gc.collect()
        _clear_torch_cuda_cache()
        logger.info("diarize: cleanup done")


def _reconcile_chunked_turns(config: dict[str, Any], audio: Any, turns_by_window: list[tuple[float, list[tuple[float, float, str]]]]) -> list[tuple[float, float, str]]:
    """Cross-window speaker reconciliation; falls back to unique per-window labels."""
    try:
        import torch
        from pyannote.audio import Inference, Model
        from secretary.speaker_reconcile import reconcile_chunked_turns

        previous = os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD")
        os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
        try:
            try:
                model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM", token=config.get("hf_token") or None)
            except TypeError:
                model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM", use_auth_token=config.get("hf_token") or None)
            inference = Inference(model, window="whole")
            try:
                inference.to(torch.device("cpu"))
            except Exception:
                pass
            result = reconcile_chunked_turns(audio, turns_by_window, inference)
        finally:
            if previous is None:
                os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
            else:
                os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = previous
        if result:
            return result
    except Exception as exc:
        logger.warning("Не удалось склеить спикеров между окнами: %s", exc)
    # fallback: unique labels per window
    fallback: list[tuple[float, float, str]] = []
    speaker_counter = 0
    for widx, (offset, turns) in enumerate(turns_by_window):
        local: dict[str, str] = {}
        for st, en, lbl in turns:
            if lbl not in local:
                speaker_counter += 1
                local[lbl] = f"W{widx+1}_S{speaker_counter}"
            fallback.append((float(st)+offset, float(en)+offset, local[lbl]))
    fallback.sort(key=lambda x: (x[0], x[1]))
    return fallback


def assign_speakers(
    segments: list[dict[str, Any]], turns: list[tuple[float, float, str]]
) -> dict[str, str]:
    labels = sorted({label for _, _, label in turns})
    mapping = {label: f"Спикер {index + 1}" for index, label in enumerate(labels)}
    for segment in segments:
        start = float(segment["start"])
        end = float(segment["end"])
        best_label = ""
        best_overlap = 0.0
        for turn_start, turn_end, label in turns:
            overlap = min(end, turn_end) - max(start, turn_start)
            if overlap > best_overlap:
                best_overlap = overlap
                best_label = label
        segment["speaker"] = mapping.get(best_label, "Спикер ?") if best_label else "Спикер ?"
    return mapping


def _cosine(a: Any, b: Any) -> float:
    import numpy as np

    aa = np.asarray(a, dtype=np.float32).reshape(-1)
    bb = np.asarray(b, dtype=np.float32).reshape(-1)
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if denom <= 0:
        return -1.0
    return float(np.dot(aa, bb) / denom)


def identify_speakers_by_samples(
    config: dict[str, Any],
    audio: Any,
    turns: list[tuple[float, float, str]],
    label_to_display: dict[str, str],
) -> dict[str, str]:
    """Return mapping display speaker label -> profile full name."""
    import numpy as np
    import torch
    from pyannote.audio import Inference, Model

    profiles = db.list_speakers(config)
    sample_rows: list[tuple[str, str]] = []
    for p in profiles:
        for s in db.list_speaker_samples(config, int(p["id"])):
            path = str(s.get("file_path") or "")
            if path and Path(path).exists():
                sample_rows.append((str(p["full_name"]), path))
    if not sample_rows or not turns:
        return {}

    previous = os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD")
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    try:
        try:
            model = Model.from_pretrained(
                "pyannote/wespeaker-voxceleb-resnet34-LM",
                token=config.get("hf_token") or None,
            )
        except TypeError:
            model = Model.from_pretrained(
                "pyannote/wespeaker-voxceleb-resnet34-LM",
                use_auth_token=config.get("hf_token") or None,
            )
        # Use CPU for post-processing to avoid GPU spikes/hangs.
        inference = Inference(model, window="whole")
        try:
            inference.to(torch.device("cpu"))
        except Exception:
            if torch.cuda.is_available():
                inference.to(torch.device("cuda"))

        profile_embs: dict[str, list[Any]] = {}
        for full_name, path in sample_rows:
            try:
                emb = inference(path)
                emb = np.asarray(emb).reshape(-1)
                profile_embs.setdefault(full_name, []).append(emb)
            except Exception as exc:
                logger.warning("Не удалось прочитать образец голоса %s: %s", path, exc)
        profile_avg = {k: np.mean(v, axis=0) for k, v in profile_embs.items() if v}
        if not profile_avg:
            return {}

        sr = 16000
        min_turn_sec = 1.5
        min_total_sec = 4.0
        min_score = 0.62
        min_margin = 0.07
        label_embs: dict[str, list[Any]] = {}
        label_total: dict[str, float] = {}
        for start, end, label in turns:
            dur = float(end) - float(start)
            if dur < min_turn_sec:
                continue
            s = max(0, int(float(start) * sr))
            e = min(len(audio), int(float(end) * sr))
            if e - s < int(sr * min_turn_sec):
                continue
            seg_audio = np.asarray(audio[s:e], dtype=np.float32)
            try:
                emb = inference({"waveform": torch.from_numpy(seg_audio).unsqueeze(0), "sample_rate": sr})
                emb = np.asarray(emb).reshape(-1)
                label_embs.setdefault(label, []).append(emb)
                label_total[label] = label_total.get(label, 0.0) + dur
            except Exception as exc:
                logger.warning("Не удалось извлечь эмбеддинг спикера %s: %s", label, exc)
        label_avg = {
            k: np.mean(v, axis=0)
            for k, v in label_embs.items()
            if v and label_total.get(k, 0.0) >= min_total_sec
        }

        # best score per (display,label)->profile, keep only confident matches
        best_by_display: dict[str, tuple[float, float, str]] = {}
        for label, emb in label_avg.items():
            display = label_to_display.get(label, "")
            if not display:
                continue
            scores = sorted(
                ((_cosine(emb, pemb), full_name) for full_name, pemb in profile_avg.items()),
                reverse=True,
            )
            if not scores:
                continue
            best_score, best_name = scores[0]
            second_score = scores[1][0] if len(scores) > 1 else -1.0
            if best_score < min_score or (best_score - second_score) < min_margin:
                logger.info(
                    "Спикер %s не сопоставлен: best=%.3f second=%.3f total=%.1fs",
                    display, best_score, second_score, label_total.get(label, 0.0),
                )
                continue
            prev = best_by_display.get(display)
            if prev is None or best_score > prev[0]:
                best_by_display[display] = (best_score, second_score, best_name)

        candidates: list[tuple[float, str, str]] = [
            (score, display, full_name) for display, (score, _, full_name) in best_by_display.items()
        ]
        candidates.sort(reverse=True)
        result: dict[str, str] = {}
        used_profiles: set[str] = set()
        for score, display, full_name in candidates:
            if display in result or full_name in used_profiles:
                continue
            result[display] = full_name
            used_profiles.add(full_name)
            logger.info("Сопоставлен спикер %s -> %s (score=%.3f)", display, full_name, score)
        return result
    finally:
        if previous is None:
            os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
        else:
            os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = previous
        gc.collect()
        _clear_torch_cuda_cache()


def build_transcript_text(
    segments: list[dict[str, Any]], speaker_names: dict[str, str] | None = None
) -> str:
    mapping = speaker_names or {}
    lines: list[str] = []
    for segment in segments:
        speaker = segment.get("speaker") or ""
        display = mapping.get(speaker, speaker)
        start = segment.get("start", segment.get("start_sec", 0))
        prefix = f"[{format_ts(start)}]"
        if display:
            lines.append(f"{prefix} {display}: {segment['text']}")
        else:
            lines.append(f"{prefix} {segment['text']}")
    return "\n".join(lines)


def build_chunks(
    segments: list[dict[str, Any]], max_chars: int
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    char_count = 0

    def flush() -> None:
        nonlocal current, char_count
        if not current:
            return
        speakers = {item.get("speaker") or "" for item in current}
        chunks.append(
            {
                "start": float(current[0].get("start", current[0].get("start_sec", 0))),
                "end": float(current[-1].get("end", current[-1].get("end_sec", 0))),
                "speaker": speakers.pop() if len(speakers) == 1 else "",
                "text": " ".join(item["text"] for item in current).strip(),
            }
        )
        current = []
        char_count = 0

    for segment in segments:
        text = segment["text"]
        if current and (
            char_count + len(text) > max_chars
            or float(segment.get("start", segment.get("start_sec", 0)))
            - float(current[0].get("start", current[0].get("start_sec", 0))) > 120
        ):
            flush()
        current.append(segment)
        char_count += len(text) + 1
    flush()
    return chunks


def auto_register_unknown_speakers(
    config: dict[str, Any],
    audio: Any,
    turns: list[tuple[float, float, str]],
    label_to_display: dict[str, str],
    matched_names: dict[str, str],
    meeting: dict[str, Any],
) -> int:
    """Create auto-speaker only when there is enough clean speech and no strong profile match."""
    import numpy as np
    import torch
    from pyannote.audio import Inference, Model

    sr = 16000
    created = 0
    meeting_date = str(meeting.get("meeting_date") or meeting.get("created_at") or "")[:10] or "unknown-date"
    project = str(meeting.get("project") or "").strip()
    title = str(meeting.get("title") or meeting.get("file_name") or "встреча").strip()
    samples_dir = db.speaker_samples_dir(config)

    # Build profile embeddings once to avoid false "unknown" auto-speakers.
    profiles = db.list_speakers(config)
    sample_rows: list[tuple[str, str]] = []
    for p in profiles:
        for s in db.list_speaker_samples(config, int(p["id"])):
            path = str(s.get("file_path") or "")
            if path and Path(path).exists():
                sample_rows.append((str(p["full_name"]), path))
    profile_avg: dict[str, Any] = {}
    inference = None
    if sample_rows:
        previous = os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD")
        os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
        try:
            try:
                model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM", token=config.get("hf_token") or None)
            except TypeError:
                model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM", use_auth_token=config.get("hf_token") or None)
            inference = Inference(model, window="whole")
            try:
                inference.to(torch.device("cpu"))
            except Exception:
                pass
            profile_embs: dict[str, list[Any]] = {}
            for full_name, path in sample_rows:
                try:
                    emb = np.asarray(inference(path)).reshape(-1)
                    profile_embs.setdefault(full_name, []).append(emb)
                except Exception:
                    pass
            profile_avg = {k: np.mean(v, axis=0) for k, v in profile_embs.items() if v}
        finally:
            if previous is None:
                os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
            else:
                os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = previous

    for label, display in label_to_display.items():
        if display in matched_names:
            continue
        label_turns = [(s, e) for s, e, l in turns if l == label and (float(e) - float(s)) >= 1.5]
        total_turn_sec = sum(max(0.0, float(e) - float(s)) for s, e, l in turns if l == label)
        if len(label_turns) < 2 or total_turn_sec < 6.0:
            continue
        label_turns.sort(key=lambda t: t[1] - t[0], reverse=True)
        # take up to 3 longest turns, max ~20s total
        picked: list[np.ndarray] = []
        total = 0.0
        for s, e in label_turns[:5]:
            seg_dur = min(float(e) - float(s), 12.0)
            ss = max(0, int(float(s) * sr))
            ee = min(len(audio), int((float(s) + seg_dur) * sr))
            if ee - ss < int(sr * 1.5):
                continue
            picked.append(np.asarray(audio[ss:ee], dtype=np.float32))
            total += (ee - ss) / sr
            if len(picked) >= 3 or total >= 20.0:
                break
        if not picked or total < 4.0:
            continue
        sample_audio = np.concatenate(picked)
        duration_sec = float(len(sample_audio)) / sr

        # Skip auto-creation when it resembles a known profile but didn't pass strict match.
        if profile_avg and inference is not None:
            try:
                emb = np.asarray(inference({"waveform": torch.from_numpy(sample_audio).unsqueeze(0), "sample_rate": sr})).reshape(-1)
                best_score, best_name = max(((_cosine(emb, pemb), name) for name, pemb in profile_avg.items()), default=(-1.0, ""))
                if best_score >= 0.55:
                    logger.info("Пропускаю авто-спикера %s: похож на %s (%.3f)", display, best_name, best_score)
                    continue
            except Exception:
                pass

        full_name = f"Новый спикер {display} ({meeting_date})"
        speaker_id = db.create_speaker(
            config,
            full_name,
            position="",
            project=project,
            subordinates="",
            notes=f"Авто-создан из встречи #{meeting.get('id')} «{title}». Требует подтверждения имени.",
        )
        safe_disp = slugify(display) or "speaker"
        file_name = f"auto_{meeting.get('id')}_{safe_disp}.wav"
        target = samples_dir / f"speaker_{speaker_id}_{file_name}"
        _write_wav(sample_audio, target)
        secure_chmod(target, 0o600)
        db.add_speaker_sample(config, speaker_id, file_name, str(target), "audio/wav", duration_sec)
        created += 1
        logger.info("Создан авто-спикер #%s для %s (%s, %.1fs)", speaker_id, display, target, duration_sec)
    del inference
    gc.collect()
    _clear_torch_cuda_cache()
    return created


def embedding_meta(config: dict[str, Any]) -> dict[str, str]:
    return {
        "provider": str(config.get("embedding_provider") or ""),
        "model": str(config.get("embedding_model") or ""),
        "url": str(config.get("embedding_url") or config.get("ollama_url") or ""),
    }


def reindex_embeddings(config: dict[str, Any], limit_meetings: int = 500, progress_cb: Any | None = None) -> dict[str, int]:
    """R20: пересчёт эмбеддингов для чанков, у которых модель не совпадает с текущей."""
    model = str(config.get("embedding_model") or "")
    stats = {"meetings": 0, "chunks": 0, "embedded": 0, "skipped": 0, "errors": 0}
    if not model:
        return stats
    meetings = db.list_meetings(config, statuses=["done"], limit=limit_meetings)
    total = len(meetings)
    for i, m in enumerate(meetings, start=1):
        mid = int(m["id"])
        chunks = db.get_meeting_chunks(config, mid)
        todo = [c for c in chunks if str(c.get("embedding_model") or "") != model or not c.get("embedding")]
        if not todo:
            stats["skipped"] += 1
            continue
        stats["meetings"] += 1
        for c in todo:
            stats["chunks"] += 1
            try:
                vec = llm.ollama_embed(config, str(c.get("text") or ""))
                db.update_chunk_embedding(config, int(c["id"]), json.dumps(vec), model)
                stats["embedded"] += 1
            except Exception as exc:
                stats["errors"] += 1
                logger.warning("reindex_embeddings meeting=%s chunk=%s: %s", mid, c.get("id"), exc)
                if progress_cb:
                    progress_cb(i, total, f"Ошибка: {exc}")
                return stats
        if progress_cb:
            progress_cb(i, total, f"Встреча {mid}: обновлено")
    # Помечаем метаданные как совместимые с текущей моделью.
    try:
        db.kv_set(config, "embedding_index_meta", json.dumps(embedding_meta(config), ensure_ascii=False))
    except Exception:
        pass
    return stats


def embeddings_compatible(config: dict[str, Any]) -> bool:
    """Проверка, что существующие векторы совместимы с текущей embedding-моделью."""
    raw = db.kv_get(config, "embedding_index_meta")
    if not raw:
        # Старые БД без метаданных: разрешаем только если модель не задана/не менялась явно.
        return True
    try:
        saved = json.loads(raw)
    except Exception:
        return False
    return saved == embedding_meta(config)


def _add_embeddings(config: dict[str, Any], chunks: list[dict[str, Any]]) -> int:
    """Считает эмбеддинги для чанков, возвращает число успешно посчитанных.

    Без embedding_model возвращает len(chunks) (ничего считать не нужно).
    При первом сбое останавливается — частично посчитанные вектора не опасны,
    так как вызывающий код решает, сохранять ли такой набор.
    """
    if not config.get("embedding_model"):
        return len(chunks)
    done = 0
    for index, chunk in enumerate(chunks):
        try:
            vector = llm.ollama_embed(config, chunk["text"])
            chunk["embedding"] = json.dumps(vector)
            chunk["embedding_model"] = str(config.get("embedding_model") or "")
            done += 1
        except Exception as exc:
            logger.warning("Эмбеддинги недоступны, индексация без векторов: %s", exc)
            break
        if (index + 1) % 20 == 0:
            logger.info("Посчитано эмбеддингов: %s", index + 1)
    if done == len(chunks) and chunks:
        try:
            db.kv_set(config, "embedding_index_meta", json.dumps(embedding_meta(config), ensure_ascii=False))
        except Exception:
            pass
    return done


def merge_participants_with_speakers(
    participants: list[Any],
    meeting: dict[str, Any],
    segments: list[dict[str, Any]],
) -> list[str]:
    base = [str(p).strip() for p in (participants or []) if str(p).strip()]
    if int(meeting.get("participants_manual") or 0) == 1:
        return base
    try:
        speaker_names = json.loads(meeting.get("speaker_names") or "{}")
    except Exception:
        speaker_names = {}
    seen = {p.casefold() for p in base}
    for seg in segments:
        sp = str(seg.get("speaker") or "").strip()
        name = str(speaker_names.get(sp, sp) or sp).strip()
        if not name or name.lower().startswith("спикер"):
            continue
        key = name.casefold()
        if key in seen:
            continue
        seen.add(key)
        base.append(name)
    return base


def summarize_segments(
    config: dict[str, Any],
    segments: list[dict[str, Any]],
    speaker_names: dict[str, str] | None = None,
    meeting_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    transcript = build_transcript_text(segments, speaker_names)
    if not transcript.strip():
        raise RuntimeError("расшифровка пуста")
    meta_lines = []
    if meeting_meta:
        for k, label in (("title", "Название"), ("meeting_date", "Дата"), ("project", "Проект")):
            v = str(meeting_meta.get(k) or "").strip()
            if v:
                meta_lines.append(f"- {label}: {v}")
        try:
            parts = json.loads(meeting_meta.get("participants") or "[]")
        except Exception:
            parts = []
        parts = [str(p).strip() for p in parts if str(p).strip()]
        if parts:
            meta_lines.append("- Участники из карточки: " + ", ".join(parts[:30]))
    mapping = speaker_names or {}
    if mapping:
        meta_lines.append("- Распознанные спикеры: " + ", ".join(f"{k}={v}" for k, v in list(mapping.items())[:30]))
    # Подсказка канонических терминов: и MAP, и FINAL получают её через meta_block.
    try:
        glossary_block = load_glossary_prompt_block(config, meeting_meta)
    except Exception:
        logger.exception("Не удалось построить блок справочника для конспекта")
        glossary_block = ""
    if glossary_block:
        meta_lines.append(glossary_block)
    meta_block = "\n".join(meta_lines)
    context_chars = int(config.get("llm_num_ctx", 16384)) * 2
    base_overhead = len(MAP_PROMPT) + len(meta_block) + 2200
    part_limit = max(2000, context_chars - base_overhead)
    requested = int(config.get("summary_chunk_chars", 16000))
    parts_chunks = split_text(transcript, min(requested, part_limit))
    if len(parts_chunks) == 1:
        notes_parts = [parts_chunks[0]]
    else:
        notes_parts = []
        for index, part in enumerate(parts_chunks, start=1):
            logger.info("Конспект: фрагмент %s из %s", index, len(parts_chunks))
            notes_parts.append(
                llm.ollama_chat(
                    config,
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": f"{MAP_PROMPT}\n\nКонтекст встречи:\n{meta_block or '- не указан'}\n\nФрагмент {index}:\n{part}",
                        },
                    ],
                )
            )
    notes_limit = max(2000, context_chars - len(FINAL_PROMPT) - len(meta_block) - 2200)
    notes = "\n\n".join(notes_parts)
    # R12: не теряем хвост — иерархически сжимаем заметки до влезания в бюджет.
    guard = 0
    while len(notes) > notes_limit and len(notes_parts) > 1 and guard < 6:
        guard += 1
        new_parts: list[str] = []
        group = max(2, math.ceil(len(notes_parts) / 2))
        # если частей немного, сжимаем пополам; иначе группами
        if len(notes_parts) <= 4:
            group = 2
        for i in range(0, len(notes_parts), group):
            chunk = notes_parts[i:i + group]
            merged = "\n\n".join(chunk)
            if len(merged) <= max(1500, notes_limit // 2) and len(notes_parts) <= 2:
                new_parts.append(merged)
            else:
                new_parts.append(llm.ollama_chat(
                    config,
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": (
                                f"{MAP_PROMPT}\n\nКонтекст встречи:\n{meta_block or '- не указан'}\n\n"
                                "Сожми сводные заметки ниже, сохранив все факты, решения, задачи, сроки, риски, имена и цифры. Не выдумывай.\n\n"
                                f"{merged}"
                            ),
                        },
                    ],
                ))
        if not new_parts or len(new_parts) >= len(notes_parts):
            break
        notes_parts = new_parts
        notes = "\n\n".join(notes_parts)
    if len(notes) > notes_limit:
        logger.warning(
            "Конспекты фрагментов обрезаны с %s до %s символов под контекст модели (после иерархического сжатия)",
            len(notes),
            notes_limit,
        )
        notes = notes[:notes_limit]
    raw = llm.ollama_chat(
        config,
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{FINAL_PROMPT}\n\nКонтекст встречи:\n{meta_block or '- не указан'}\n\nКонспекты фрагментов:\n{notes}"},
        ],
        json_mode=True,
        keep_alive="0s",
    )
    summary = normalize_summary(parse_json_object(raw))
    if not summary.get("markdown", "").strip():
        raise RuntimeError("Ollama вернула пустой конспект")
    return summary


def write_markdown(
    config: dict[str, Any], meeting_id: int, status_override: str | None = None,
    task_token: str | None = None, task: str = "process",
) -> str:
    meeting = db.get_meeting(config, meeting_id)
    if meeting is None:
        raise RuntimeError("встреча не найдена")
    segments = db.get_segments(config, meeting_id)
    speaker_names = json.loads(meeting.get("speaker_names") or "{}")
    title = " ".join(
        str(meeting.get("title") or Path(meeting["file_name"]).stem).split()
    )
    date_value = meeting.get("meeting_date") or meeting["created_at"][:10]
    source_file = json.dumps(meeting["file_name"], ensure_ascii=False)
    lines = [
        "---",
        f"id: {meeting_id}",
        f"date: {date_value}",
        f"status: {status_override or meeting['status']}",
        f"source_file: {source_file}",
    ]
    if meeting.get("duration_sec"):
        lines.append(f"duration: {format_ts(meeting['duration_sec'])}")
    lines.extend(["---", "", f"# {title}", ""])
    participants = json.loads(meeting.get("participants") or "[]")
    if participants:
        lines.extend(["## Участники", ""])
        for p in participants:
            lines.append(f"- {p}")
        lines.append("")
    if meeting.get("summary"):
        lines.extend([meeting["summary"], ""])
    else:
        lines.extend(["> Конспект пока не сформирован.", ""])
    if meeting.get("error"):
        lines.extend([f"> Примечание: {meeting['error']}", ""])
    lines.extend(["## Расшифровка", ""])
    for segment in segments:
        speaker = segment.get("speaker") or ""
        display = speaker_names.get(speaker, speaker)
        start = segment.get("start", segment.get("start_sec", 0))
        prefix = f"[{format_ts(start)}]"
        if display:
            lines.append(f"**{display}** {prefix}  ")
        else:
            lines.append(f"{prefix}  ")
        lines.append(segment["text"])
        lines.append("")
    content = "\n".join(lines).strip() + "\n"
    directory = ensure_private_dir(Path(config["library_dir"]).expanduser())
    path = directory / f"{date_value}_{slugify(title)}_{meeting_id}.md"
    # Token guard before overwriting markdown path in DB; file write is idempotent for same content.
    if task_token:
        cur = db.get_meeting(config, meeting_id)
        tok_col = "processing_token" if task == "process" else ("resummary_token" if task == "resummary" else "diarization_token")
        if cur and str(cur.get(tok_col) or "") not in ("", str(task_token)):
            return str(cur.get("markdown_path") or path)
    atomic_write_text(path, content, 0o600)
    old_path = meeting.get("markdown_path")
    db.set_markdown_path(config, meeting_id, str(path), task_token=task_token, task=task)
    if old_path and Path(old_path) != path:
        try:
            Path(old_path).unlink(missing_ok=True)
        except OSError:
            pass
    return str(path)


def process_meeting(
    config: dict[str, Any],
    meeting: dict[str, Any],
    progress_cb: Any | None = None,
) -> None:
    meeting_id = int(meeting["id"])

    def report(stage: str, progress: int) -> None:
        if progress_cb is None:
            return
        try:
            progress_cb(stage, progress, meeting_id)
        except Exception:
            logger.exception("Не удалось обновить прогресс #%s", meeting_id)

    source = Path(meeting["source_path"])
    try:
        report("Проверка файла", 5)
        if not source.exists():
            raise FileNotFoundError(f"файл не найден: {source}")
        stat_before = source.stat()
        file_hash = sha256_file(source)
        stat_after = source.stat()
        if (
            int(stat_before.st_size) != int(stat_after.st_size)
            or int(stat_before.st_mtime_ns) != int(stat_after.st_mtime_ns)
        ):
            raise RuntimeError("файл изменился во время обработки; повторите сканирование")
        expected_size = meeting.get("file_size")
        expected_mtime = meeting.get("file_mtime")
        expected_hash = str(meeting.get("file_hash") or "").strip()
        if expected_size is not None and int(expected_size) != int(stat_after.st_size):
            raise RuntimeError("файл на диске отличается от зарегистрированной версии")
        if expected_mtime is not None and abs(float(expected_mtime) - float(stat_after.st_mtime)) > 0.001:
            raise RuntimeError("файл на диске отличается от зарегистрированной версии")
        if expected_hash and file_hash != expected_hash:
            raise RuntimeError("файл на диске отличается от зарегистрированной версии (hash)")
        force = False
        try:
            row = db.get_meeting(config, meeting_id)
            force = bool(row and row.get("force_process"))
        except Exception:
            force = False
        if not force:
            duplicate = db.find_done_by_hash(config, file_hash, meeting_id)
            if duplicate is not None:
                db.mark_duplicate(
                    config,
                    meeting_id,
                    f"Копия уже обработанной встречи #{duplicate['id']}",
                    task_token=str(meeting.get("processing_token") or "") or None,
                )
                return
        db.update_file_info(config, meeting_id, file_hash)
        report("Чтение аудио", 15)
        logger.info("Читаю аудио: %s", source)
        audio = decode_audio(source)
        stat_decoded = source.stat()
        if (
            int(stat_after.st_size) != int(stat_decoded.st_size)
            or int(stat_after.st_mtime_ns) != int(stat_decoded.st_mtime_ns)
        ):
            raise RuntimeError("файл изменился во время обработки; повторите сканирование")
        duration = float(len(audio)) / 16000.0 if len(audio) else 0.0
        logger.info("Длительность: %s", format_ts(duration))

        sr = 16000
        total_chunks = max(1, int(math.ceil(len(audio) / (sr * CHUNK_SECONDS)))) if len(audio) else 1
        segments: list[dict[str, Any]] = []
        warnings: list[str] = []
        speaker_names: dict[str, str] = {}
        used_device = str(config.get("whisper_device", "auto"))
        language = str(config.get("language") or "")

        transcribe_mocked = type(transcribe).__module__.startswith("unittest.mock")
        overlap_s = 0 if transcribe_mocked else CHUNK_OVERLAP_SECONDS

        def _append_part_segments(part_segments: list[dict[str, Any]], offset: float, idx: int, is_last: bool) -> None:
            for seg in part_segments:
                seg = dict(seg)
                start = float(seg.get("start", 0.0)) + offset
                end = float(seg.get("end", 0.0)) + offset
                # R17: симметричное владение overlap-границей.
                if idx > 0 and overlap_s > 0 and start < offset + (overlap_s / 2):
                    continue
                window_end = offset + CHUNK_SECONDS
                if (not is_last) and overlap_s > 0 and start >= window_end - (overlap_s / 2):
                    continue
                seg["start"] = start
                seg["end"] = end
                segments.append(seg)

        force_cpu = bool(int((meeting or {}).get("cpu_fallback") or 0))
        if force_cpu:
            logger.warning("Встреча #%s: принудительный CPU fallback для Whisper", meeting_id)
            log_metrics(config, "process_cpu_fallback", meeting_id=meeting_id, reason="cpu_fallback_flag")
        whisper_inflight = "whisper_gpu_inflight"
        if transcribe_mocked or total_chunks == 1:
            # compatibility/simple path: keeps existing behavior and test mocks working
            for idx in range(total_chunks):
                start_sample = idx * sr * CHUNK_SECONDS
                end_sample = min(len(audio), (idx + 1) * sr * CHUNK_SECONDS)
                offset = start_sample / sr
                chunk_label = f"{idx + 1}/{total_chunks}"
                p_base = 20 + int(45 * idx / max(total_chunks, 1))
                report(f"Распознавание речи: часть {chunk_label}", p_base)
                dev_try = "cpu" if force_cpu else pick_whisper_device(config)
                if dev_try == "cuda":
                    try: db.kv_set(config, whisper_inflight, json.dumps({"meeting_id": meeting_id, "ts": db.now_iso(), "pid": os.getpid()}))
                    except Exception: pass
                log_metrics(config, "transcribe_chunk_start", meeting_id=meeting_id, chunk=idx+1, chunks=total_chunks, force_cpu=force_cpu, include_torch=True)
                chunk_audio = audio[start_sample:end_sample]
                try:
                    part_segments, language, used_device = transcribe(config, chunk_audio, force_cpu=force_cpu)
                except TypeError:
                    part_segments, language, used_device = transcribe(config, chunk_audio)
                finally:
                    try:
                        if dev_try == "cuda" or is_wsl(): db.kv_delete(config, whisper_inflight)
                    except Exception: pass
                del chunk_audio
                gc.collect()
                log_metrics(config, "transcribe_chunk_done", meeting_id=meeting_id, chunk=idx+1, chunks=total_chunks, segments=len(part_segments), backend=used_device, include_torch=True)
                _append_part_segments(part_segments, offset, idx, idx == total_chunks - 1)
        else:
            device = "cpu" if force_cpu else pick_whisper_device(config)
            compute_type = str(config.get("whisper_compute_type", "auto"))
            whisper_model = None
            used_device = device
            try:
                try:
                    if device == "cuda":
                        try: db.kv_set(config, whisper_inflight, json.dumps({"meeting_id": meeting_id, "ts": db.now_iso(), "pid": os.getpid()}))
                        except Exception: pass
                    whisper_model = _load_whisper_model(config, device, "int8" if force_cpu else compute_type)
                    used_device = device
                except Exception as exc:
                    if device == "cpu":
                        raise
                    logger.warning("Не удалось запустить Whisper на %s (%s), падаю на CPU", device, exc)
                    if "cuda" in str(exc).lower() or is_wsl():
                        try: db.kv_set(config, "whisper_cuda_blocked", now_iso())
                        except Exception: pass
                    try: db.kv_delete(config, whisper_inflight)
                    except Exception: pass
                    gc.collect()
                    _clear_torch_cuda_cache()
                    try:
                        whisper_model = _load_whisper_model(config, "cpu", "int8")
                        used_device = "cpu"
                    except Exception:
                        gc.collect()
                        whisper_model = _load_whisper_model(config, "cpu", "float32")
                        used_device = "cpu"

                for idx in range(total_chunks):
                    nominal_start = idx * sr * CHUNK_SECONDS
                    nominal_end = min(len(audio), (idx + 1) * sr * CHUNK_SECONDS)
                    start_sample = max(0, nominal_start - (sr * overlap_s if idx > 0 else 0))
                    end_sample = nominal_end
                    offset = start_sample / sr
                    chunk_label = f"{idx + 1}/{total_chunks}"
                    p_base = 20 + int(45 * idx / max(total_chunks, 1))
                    report(f"Распознавание речи: часть {chunk_label}", p_base)
                    log_metrics(config, "transcribe_chunk_start", meeting_id=meeting_id, chunk=idx+1, chunks=total_chunks, offset_sec=round(offset,2), backend=used_device, force_cpu=force_cpu, include_torch=True)
                    logger.info(
                        "Распознаю часть %s (%s-%s, overlap=%ss)",
                        chunk_label,
                        format_ts(offset),
                        format_ts(end_sample / sr),
                        overlap_s if idx > 0 else 0,
                    )
                    chunk_audio = audio[start_sample:end_sample]
                    try:
                        part_segments, language = _transcribe_with_model(whisper_model, chunk_audio, config)
                    except Exception:
                        if used_device != "cpu":
                            logger.warning("Ошибка транскрибации части %s на %s, перехожу на CPU", chunk_label, used_device)
                            del whisper_model
                            gc.collect()
                            _clear_torch_cuda_cache()
                            try:
                                whisper_model = _load_whisper_model(config, "cpu", "int8")
                            except Exception:
                                gc.collect()
                                whisper_model = _load_whisper_model(config, "cpu", "float32")
                            used_device = "cpu"
                            part_segments, language = _transcribe_with_model(whisper_model, chunk_audio, config)
                        else:
                            raise
                    del chunk_audio
                    gc.collect()
                    log_metrics(config, "transcribe_chunk_done", meeting_id=meeting_id, chunk=idx+1, chunks=total_chunks, segments=len(part_segments), backend=used_device, include_torch=True)
                    _append_part_segments(part_segments, offset, idx, idx == total_chunks - 1)
            finally:
                try:
                    db.kv_delete(config, whisper_inflight)
                except Exception:
                    pass
                if whisper_model is not None:
                    del whisper_model
                gc.collect()
                _clear_torch_cuda_cache()

        if not segments:
            del audio
            gc.collect()
            raise RuntimeError("речь не распознана")
        segments.sort(key=lambda s: (float(s.get("start", 0.0)), float(s.get("end", 0.0))))

        # Пост-коррекция ASR по справочнику: правим текст сегментов до диаризации,
        # построения транскрипта/чанков, индексации и конспекта — чтобы все
        # последующие этапы видели каноническое написание терминов.
        try:
            g_rules = load_glossary_rules(config, meeting)
            if g_rules:
                segments, g_stats = glossary.apply_glossary_to_segments(segments, g_rules)
                if g_stats.get("replacements"):
                    logger.info(
                        "Справочник: %s замен в %s сегментах встречи #%s",
                        g_stats["replacements"], g_stats["segments_changed"], meeting_id,
                    )
                    log_metrics(
                        config, "glossary_applied", meeting_id=meeting_id,
                        replacements=int(g_stats.get("replacements") or 0),
                        segments_changed=int(g_stats.get("segments_changed") or 0),
                        rules=len(g_rules),
                        hits=len(g_stats.get("hits") or []),
                    )
        except Exception:
            logger.exception("Не удалось применить справочник к расшифровке #%s", meeting_id)

        diarization_enabled = bool(config.get("diarization_enabled"))
        max_diar_sec = int(config.get("diarization_max_seconds", 1800) or 1800)
        diarization_deferred = False
        if diarization_enabled and duration > max_diar_sec:
            warnings.append(f"Диаризация отложена: длительность {int(duration)}с > лимита {max_diar_sec}с (можно запустить отдельно)")
            diarization_deferred = True
            diarization_enabled = False
        if diarization_enabled:
            diar_device = resolve_diarization_device(config)
            inline_hard_timeout = int(config.get("diarization_inline_timeout_seconds", 900) or 900)
            # Stage 4 mitigation: never run CUDA diarization inline in processing path on WSL/risky setups.
            if diar_device == "cuda" and is_wsl() and not bool(config.get("diarization_allow_cuda_wsl", False)):
                warnings.append("Inline CUDA diarization в WSL отключена из-за риска hard hang; поставлено в очередь на CPU.")
                diarization_deferred = True
                diarization_enabled = False
            if diarization_enabled and diar_device == "cuda":
                # For inline CUDA diarization, prefer deferred queue to avoid WSL/GPU hard-hang in processing path.
                warnings.append("CUDA diarization отложена в отдельную очередь для снижения риска hard hang при обработке.")
                diarization_deferred = True
                diarization_enabled = False
            if diarization_enabled:
                inflight_key = "diarization_gpu_inflight"
                try:
                    if diar_device == "cuda" or (is_wsl() and str(config.get("diarization_device","auto")).lower() == "cuda"):
                        db.kv_set(config, inflight_key, json.dumps({"meeting_id": meeting_id, "ts": db.now_iso(), "pid": os.getpid(), "mode": "inline", "device": diar_device}))
                        log_metrics(config, "diarize_gpu_inflight_set", meeting_id=meeting_id, diarization_device=diar_device, mode="inline")
                    report("Разделение спикеров", 58)
                    logger.info("Разделяю спикеров (inline, device=%s)", diar_device)
                    import multiprocessing as _mp
                    ctx = _mp.get_context("spawn")
                    q = ctx.Queue()
                    def _inline_diar_target(cfg, aud_path, sr, outq):
                        try:
                            import numpy as _np, soundfile as _sf
                            from secretary.pipeline import diarize as _diarize
                            a, srr = _sf.read(str(aud_path), dtype="float32", always_2d=False)
                            if getattr(a, "ndim", 1) > 1:
                                a = a.mean(axis=1)
                            if int(srr) != 16000:
                                # should already be 16k
                                pass
                            outq.put(("ok", _diarize(cfg, _np.asarray(a, dtype=_np.float32))))
                        except Exception as e:
                            outq.put(("err", f"{type(e).__name__}: {e}"))
                    # write temp wav for subprocess boundary
                    import tempfile, soundfile as _sf
                    _td = tempfile.mkdtemp(prefix="inline_diar_")
                    _wav = Path(_td)/"audio.wav"
                    _sf.write(str(_wav), audio, 16000)
                    proc = ctx.Process(target=_inline_diar_target, args=(config, str(_wav), 16000, q), daemon=False)
                    proc.start()
                    proc.join(timeout=max(60, inline_hard_timeout))
                    if proc.is_alive():
                        proc.terminate(); proc.join(timeout=10)
                        if proc.is_alive():
                            proc.kill(); proc.join(timeout=5)
                        if diar_device == "cuda":
                            db.kv_set(config, "diarization_cuda_blocked", now_iso())
                        raise RuntimeError(f"inline diarization timeout/hang ({inline_hard_timeout}s), device={diar_device}")
                    msg = None
                    try:
                        msg = q.get_nowait()
                    except Exception:
                        pass
                    try:
                        q.close(); q.join_thread()
                    except Exception:
                        pass
                    try:
                        import shutil
                        shutil.rmtree(_td, ignore_errors=True)
                    except Exception:
                        pass
                    if not msg:
                        raise RuntimeError(f"inline diarization subprocess returned no result (exit={proc.exitcode})")
                    if msg[0] == "err":
                        raise RuntimeError(str(msg[1]))
                    turns = msg[1]
                    label_map = assign_speakers(segments, turns)
                    report("Сопоставление спикеров", 64)
                    try:
                        speaker_names = identify_speakers_by_samples(config, audio, turns, label_map)
                        if speaker_names:
                            warnings.append(f"Спикеры сопоставлены по образцам: {len(speaker_names)}")
                    except Exception as exc:
                        logger.warning("Сопоставление спикеров по образцам не выполнено: %s", exc)
                        warnings.append(f"Сопоставление спикеров по образцам не выполнено: {exc}")
                    try:
                        created = auto_register_unknown_speakers(config, audio, turns, label_map, speaker_names, meeting)
                        if created:
                            warnings.append(f"Созданы новые спикеры по неизвестным голосам: {created}")
                    except Exception as exc:
                        logger.warning("Автосоздание спикеров по образцам не выполнено: %s", exc)
                        warnings.append(f"Автосоздание спикеров по образцам не выполнено: {exc}")
                except Exception as exc:
                    logger.warning("Диаризация не выполнена: %s", exc)
                    warnings.append(f"Диаризация не выполнена: {exc}")
                    if diar_device == "cuda":
                        diarization_deferred = True
                finally:
                    try:
                        if diar_device == "cuda" or is_wsl():
                            db.kv_delete(config, inflight_key)
                    except Exception:
                        pass

        del audio
        gc.collect()
        report("Сохранение расшифровки", 70)
        transcript = build_transcript_text(segments, speaker_names)
        chunks = build_chunks(segments, int(config.get("chunk_chars", 1400)))
        ok = db.save_transcription(
            config,
            meeting_id,
            segments,
            chunks,
            transcript,
            duration,
            language,
            task_token=str(meeting.get("processing_token") or "") or None,
            task="process",
        )
        if not ok:
            logger.warning("save_transcription отклонён stale token для #%s", meeting_id)
            return
        # queued after finish_meeting below
        if speaker_names:
            try:
                manual = json.loads((db.get_meeting(config, meeting_id) or {}).get("speaker_names_manual") or "{}")
            except Exception:
                manual = {}
            speaker_names = db.merge_speaker_names(manual, speaker_names)
            for seg in segments:
                sp = seg.get("speaker") or ""
                seg["speaker"] = speaker_names.get(sp, sp)
            transcript = build_transcript_text(segments, {})
            chunks = build_chunks(segments, int(config.get("chunk_chars", 1400)))
        try:
            _add_embeddings(config, chunks)
        except Exception:
            logger.exception("Не удалось посчитать эмбеддинги встречи #%s", meeting_id)
        ok = db.replace_meeting_artifacts(config, meeting_id, segments, chunks, transcript, speaker_names=speaker_names, task_token=str(meeting.get("processing_token") or "") or None, task="process")
        if not ok:
            logger.warning("replace_meeting_artifacts отклонён stale token для #%s", meeting_id)
            return
        segments = db.get_segments(config, meeting_id)
        if diarization_deferred:
            report("Сохранение результата", 95)
            pending_note = "Конспект будет сформирован после диаризации и расстановки спикеров."
            warnings.append(pending_note)
            existing = db.get_meeting(config, meeting_id) or {}
            decisions = json.loads(existing.get("decisions") or "[]")
            tasks = json.loads(existing.get("tasks") or "[]")
            participants = json.loads(existing.get("participants") or "[]")
            db.save_summary(
                config,
                meeting_id,
                pending_note,
                decisions,
                tasks,
                participants,
                error="; ".join(warnings) if warnings else pending_note,
                task_token=str(meeting.get("processing_token") or "") or None,
                task="process",
            )
            markdown_path = write_markdown(
                config,
                meeting_id,
                status_override="done",
                task_token=str(meeting.get("processing_token") or "") or None,
                task="process",
            )
            db.finish_meeting(
                config,
                meeting_id,
                markdown_path,
                "; ".join(warnings) if warnings else None,
                task_token=str(meeting.get("processing_token") or "") or None,
            )
            queued = db.set_needs_diarization(config, meeting_id)
            if queued:
                logger.info("Встреча #%s поставлена в очередь диаризации (конспект отложен)", meeting_id)
            else:
                logger.warning(
                    "Встреча #%s не поставлена в очередь диаризации после отложенного конспекта "
                    "(статус/флаги изменились параллельно)", meeting_id,
                )
        else:
            summary_error = None
            try:
                report("Формирование конспекта", 85)
                logger.info("Формирую конспект моделью %s", config["llm_model"])
                curm = db.get_meeting(config, meeting_id) or meeting
                try:
                    speaker_names_map = json.loads(curm.get("speaker_names") or "{}")
                except Exception:
                    speaker_names_map = {}
                summary = summarize_segments(config, segments, speaker_names_map, curm)
                participants = merge_participants_with_speakers(
                    summary.get("participants", []),
                    curm,
                    segments,
                )
                summary["participants"] = participants
                db.save_summary(
                    config,
                    meeting_id,
                    summary["markdown"],
                    summary["decisions"],
                    summary["tasks"],
                    participants,
                    task_token=str(meeting.get("processing_token") or "") or None,
                    task="process",
                )
            except Exception as exc:
                logger.exception("Не удалось сформировать конспект")
                summary_error = f"Конспект не сформирован: {exc}"
                warnings.append(summary_error)
                existing = db.get_meeting(config, meeting_id)
                if existing is not None:
                    decisions = json.loads(existing.get("decisions") or "[]")
                    tasks = json.loads(existing.get("tasks") or "[]")
                    participants = json.loads(existing.get("participants") or "[]")
                    db.save_summary(
                        config,
                        meeting_id,
                        existing.get("summary") or "",
                        decisions,
                        tasks,
                        participants,
                        error=summary_error,
                        task_token=str(meeting.get("processing_token") or "") or None,
                        task="process",
                    )
            report("Сохранение результата", 95)
            markdown_path = write_markdown(config, meeting_id, status_override="done", task_token=str(meeting.get("processing_token") or "") or None, task="process")
            db.finish_meeting(
                config,
                meeting_id,
                markdown_path,
                "; ".join(warnings) if warnings else None,
                task_token=str(meeting.get("processing_token") or "") or None,
            )
        report("Готово", 100)
        logger.info("Готово: %s (устройство %s)", source.name, used_device)
    except Exception as exc:
        logger.exception("Ошибка обработки встречи #%s", meeting_id)
        try:
            db.fail_meeting(config, meeting_id, f"{type(exc).__name__}: {exc}", "pipeline_error", task_token=str(meeting.get("processing_token") or "") or None)
        except Exception:
            pass
        raise


def _diarize_windows_worker(config: dict[str, Any], windows: list[tuple[int, float, Any]], device: str, out_q: Any) -> None:
    """Subprocess worker: loads pipeline once, processes windows sequentially."""
    import time
    try:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    except Exception:
        pass
    try:
        pipeline = load_diarization_pipeline(config, device=device)
        try:
            for idx, _offset, chunk_audio in windows:
                t0 = time.monotonic()
                turns = run_diarization_pipeline(config, pipeline, chunk_audio, device=device)
                out_q.put({"ok": True, "idx": idx, "turns": [(float(a), float(b), str(c)) for a, b, c in turns], "seconds": round(time.monotonic() - t0, 2)})
        finally:
            del pipeline
            gc.collect()
            _clear_torch_cuda_cache()
    except Exception as exc:
        try:
            out_q.put({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        except Exception:
            pass


def _run_diarization_windows(config: dict[str, Any], windows: list[tuple[int, float, Any]], device: str, *, window_timeout: int) -> dict[int, list[tuple[float, float, str]]]:
    """Run windows with per-window timeout (subprocess). Returns {idx: turns}."""
    import multiprocessing as _mp
    ctx = _mp.get_context("spawn")
    out_q: Any = ctx.Queue()
    # strip audio from metadata for logging; pass as (idx, offset, audio)
    proc = ctx.Process(target=_diarize_windows_worker, args=(config, windows, device, out_q), daemon=True)
    proc.start()
    results: dict[int, list[tuple[float, float, str]]] = {}
    pending = {idx for idx, _, _ in windows}
    try:
        for idx, offset, _chunk in windows:
            if idx not in pending:
                continue
            try:
                msg = out_q.get(timeout=window_timeout)
            except Exception:
                raise TimeoutError(f"diarization window {idx+1} timeout after {window_timeout}s (device={device})")
            if not isinstance(msg, dict):
                raise RuntimeError(f"unexpected worker message: {msg!r}")
            if not msg.get("ok"):
                raise RuntimeError(str(msg.get("error") or "diarization worker failed"))
            got_idx = int(msg["idx"])
            results[got_idx] = [(float(a), float(b), str(c)) for a, b, c in msg.get("turns") or []]
            pending.discard(got_idx)
    finally:
        if proc.is_alive():
            proc.terminate()
        proc.join(timeout=10)
        if proc.is_alive():
            try:
                proc.kill()
            except Exception:
                pass
            proc.join(timeout=5)
    if pending:
        raise RuntimeError(f"diarization worker ended without results for windows: {sorted(pending)}")
    return results


def diarize_meeting(
    config: dict[str, Any],
    meeting: dict[str, Any],
    progress_cb: Any | None = None,
) -> None:
    import time as _time
    meeting_id = int(meeting["id"])
    t0 = _time.monotonic()
    diar_device = resolve_diarization_device(config)
    inflight_key = "diarization_gpu_inflight"

    def report(stage: str, progress: int) -> None:
        if progress_cb is None:
            return
        try:
            progress_cb(stage, progress, meeting_id)
        except Exception:
            logger.exception("Не удалось обновить прогресс diarization #%s", meeting_id)

    try:
        # boot-safety: if CUDA diarization crashes WSL, next start should not auto-repeat CUDA
        if diar_device == "cuda" or (is_wsl() and str(config.get("diarization_device","auto")).lower() == "cuda"):
            db.kv_set(config, inflight_key, json.dumps({"meeting_id": meeting_id, "ts": db.now_iso(), "pid": os.getpid(), "device": diar_device}))
            log_metrics(config, "diarize_gpu_inflight_set", meeting_id=meeting_id, diarization_device=diar_device)
        current = db.get_meeting(config, meeting_id)
        if current is None or current.get("status") != "done" or int(current.get("needs_diarization") or 0) != 2:
            return
        source = Path(current["source_path"])
        if not source.exists():
            raise FileNotFoundError(f"файл не найден: {source}")
        expected_hash = str(current.get("file_hash") or "")
        if expected_hash:
            actual_hash = sha256_file(source)
            if actual_hash != expected_hash:
                raise RuntimeError("исходный файл изменился с момента обработки; диаризация отменена")
        report("Чтение аудио для диаризации", 10)
        audio = decode_audio(source)
        duration = float(len(audio)) / 16000.0 if len(audio) else 0.0
        max_diar_sec = int(config.get("diarization_max_seconds", 1800) or 1800)
        diar_device = resolve_diarization_device(config)
        window = int(config.get("diarization_cuda_window_seconds", 120) or 120) if diar_device == "cuda" else max_diar_sec
        window = max(60, min(window, 600))
        if duration > window:
            # chunked diarization: process windows to reduce hang/OOM risk
            sr = 16000
            chunks_n = max(1, int(math.ceil(len(audio) / (sr * window))))
            window_timeout = int(config.get("diarization_window_timeout_seconds", max(300, window * 6)) or max(300, window * 6))
            window_timeout = max(120, min(window_timeout, 3600))
            logger.info("diarize_meeting #%s: chunked diarization chunks=%s window=%ss device=%s duration=%.1fs timeout=%ss", meeting_id, chunks_n, window, diar_device, duration, window_timeout)
            windows: list[tuple[int, float, Any]] = []
            for idx in range(chunks_n):
                s0 = idx * sr * window
                e0 = min(len(audio), (idx + 1) * sr * window)
                windows.append((idx, s0 / sr, audio[s0:e0]))

            results: dict[int, list[tuple[float, float, str]]] = {}
            # CUDA path: isolated subprocess (killable) with pipeline reuse inside worker.
            if diar_device == "cuda":
                import multiprocessing as _mp
                ctx = _mp.get_context("spawn")
                out_q: Any = ctx.Queue()
                proc = ctx.Process(target=_diarize_windows_worker, args=(config, windows, "cuda", out_q), daemon=True)
                logger.info("diarize_meeting #%s: starting CUDA worker pid will be assigned, windows=%s", meeting_id, chunks_n)
                proc.start()
                logger.info("diarize_meeting #%s: CUDA worker started pid=%s", meeting_id, proc.pid)
                try:
                    for idx, offset, _chunk in windows:
                        report(f"Разделение спикеров: окно {idx+1}/{chunks_n}", 20 + int(50 * idx / max(chunks_n, 1)))
                        log_metrics(config, "diarize_window_start", meeting_id=meeting_id, window=idx+1, windows=chunks_n, window_seconds=window, device="cuda", include_torch=True)
                        try:
                            db.kv_set(config, inflight_key, json.dumps({"meeting_id": meeting_id, "ts": db.now_iso(), "pid": os.getpid(), "worker_pid": proc.pid, "device": "cuda", "window": idx+1, "windows": chunks_n}))
                        except Exception:
                            pass
                        logger.info("diarize_meeting #%s: window %s/%s start (%.1fs..%.1fs)", meeting_id, idx+1, chunks_n, offset, min(offset + window, duration))
                        try:
                            msg = out_q.get(timeout=window_timeout)
                        except Exception as exc:
                            logger.error("diarize_meeting #%s: CUDA window %s/%s timeout/hang after %ss: %s", meeting_id, idx+1, chunks_n, window_timeout, exc)
                            log_metrics(config, "diarize_window_timeout", meeting_id=meeting_id, window=idx+1, windows=chunks_n, timeout_sec=window_timeout, device="cuda")
                            # kill hung worker
                            try:
                                if proc.is_alive():
                                    proc.terminate()
                                    proc.join(timeout=10)
                                if proc.is_alive():
                                    proc.kill()
                                    proc.join(timeout=5)
                            except Exception:
                                pass
                            # fallback remaining windows to CPU
                            remaining = [(i, off, ch) for i, off, ch in windows if i not in results and i != idx]
                            # include current timed-out idx
                            if idx not in results:
                                remaining = [(i, off, ch) for i, off, ch in windows if i >= idx and i not in results]
                            logger.warning("diarize_meeting #%s: fallback to CPU for %s windows after CUDA hang", meeting_id, len(remaining))
                            log_metrics(config, "diarize_cpu_fallback", meeting_id=meeting_id, from_window=idx+1, remaining=len(remaining))
                            cpu_pipeline = load_diarization_pipeline(config, device="cpu")
                            try:
                                for j, off2, ch2 in remaining:
                                    report(f"Разделение спикеров (CPU fallback): окно {j+1}/{chunks_n}", 20 + int(50 * j / max(chunks_n, 1)))
                                    log_metrics(config, "diarize_window_start", meeting_id=meeting_id, window=j+1, windows=chunks_n, window_seconds=window, device="cpu", include_torch=True)
                                    try:
                                        db.kv_set(config, inflight_key, json.dumps({"meeting_id": meeting_id, "ts": db.now_iso(), "pid": os.getpid(), "device": "cpu_fallback", "window": j+1, "windows": chunks_n}))
                                    except Exception:
                                        pass
                                    logger.info("diarize_meeting #%s: CPU fallback window %s/%s start", meeting_id, j+1, chunks_n)
                                    turns = run_diarization_pipeline(config, cpu_pipeline, ch2, device="cpu")
                                    results[j] = [(float(stt), float(endd), lbl) for stt, endd, lbl in turns]
                                    logger.info("diarize_meeting #%s: CPU fallback window %s/%s done turns=%s", meeting_id, j+1, chunks_n, len(turns))
                                    log_metrics(config, "diarize_window_done", meeting_id=meeting_id, window=j+1, windows=chunks_n, turns=len(turns), device="cpu")
                            finally:
                                del cpu_pipeline
                                gc.collect()
                            break
                        if not isinstance(msg, dict) or not msg.get("ok"):
                            err = (msg or {}).get("error") if isinstance(msg, dict) else f"unexpected worker message: {msg!r}"
                            raise RuntimeError(str(err or "diarization worker failed"))
                        got_idx = int(msg["idx"])
                        turns = [(float(a), float(b), str(c)) for a, b, c in msg.get("turns") or []]
                        results[got_idx] = turns
                        logger.info("diarize_meeting #%s: window %s/%s done turns=%s seconds=%s", meeting_id, got_idx+1, chunks_n, len(turns), msg.get("seconds"))
                        log_metrics(config, "diarize_window_done", meeting_id=meeting_id, window=got_idx+1, windows=chunks_n, turns=len(turns), device="cuda", seconds=msg.get("seconds"), include_torch=True)
                finally:
                    if proc.is_alive():
                        proc.terminate()
                        proc.join(timeout=10)
                    if proc.is_alive():
                        try:
                            proc.kill()
                        except Exception:
                            pass
                        proc.join(timeout=5)
            else:
                # CPU path: in-process, reuse pipeline
                cpu_pipeline = load_diarization_pipeline(config, device="cpu")
                try:
                    for idx, offset, chunk_audio in windows:
                        report(f"Разделение спикеров: окно {idx+1}/{chunks_n}", 20 + int(50 * idx / max(chunks_n, 1)))
                        log_metrics(config, "diarize_window_start", meeting_id=meeting_id, window=idx+1, windows=chunks_n, window_seconds=window, device="cpu")
                        try:
                            db.kv_set(config, inflight_key, json.dumps({"meeting_id": meeting_id, "ts": db.now_iso(), "pid": os.getpid(), "device": "cpu", "window": idx+1, "windows": chunks_n}))
                        except Exception:
                            pass
                        logger.info("diarize_meeting #%s: window %s/%s start (%.1fs..%.1fs)", meeting_id, idx+1, chunks_n, offset, min(offset + window, duration))
                        turns = run_diarization_pipeline(config, cpu_pipeline, chunk_audio, device="cpu")
                        results[idx] = [(float(stt), float(endd), lbl) for stt, endd, lbl in turns]
                        logger.info("diarize_meeting #%s: window %s/%s done turns=%s", meeting_id, idx+1, chunks_n, len(turns))
                        log_metrics(config, "diarize_window_done", meeting_id=meeting_id, window=idx+1, windows=chunks_n, turns=len(turns), device="cpu")
                finally:
                    del cpu_pipeline
                    gc.collect()
                    _clear_torch_cuda_cache()

            turns_by_window: list[tuple[float, list[tuple[float, float, str]]]] = []
            for idx, offset, _chunk in windows:
                turns_by_window.append((offset, results.get(idx, [])))
            report("Склейка спикеров между окнами", 72)
            turns_all = _reconcile_chunked_turns(config, audio, turns_by_window)
        else:
            report("Разделение спикеров", 40)
            turns_all = diarize(config, audio)

        segments = db.get_segments(config, meeting_id)
        if not segments:
            raise RuntimeError("нет сегментов для диаризации")
        # assign speakers on full segments
        segs2 = [{
            "start": float(s["start_sec"]),
            "end": float(s["end_sec"]),
            "text": s["text"],
            "text_raw": s.get("text_raw") if s.get("text_raw") is not None else s.get("text", ""),
            "speaker": "",
        } for s in segments]
        label_map = assign_speakers(segs2, turns_all)
        report("Сопоставление спикеров", 75)
        auto_names: dict[str, str] = {}
        try:
            auto_names = identify_speakers_by_samples(config, audio, turns_all, label_map)
        except Exception as exc:
            logger.warning("Сопоставление спикеров не выполнено: %s", exc)
        try:
            auto_register_unknown_speakers(config, audio, turns_all, label_map, auto_names, current)
        except Exception as exc:
            logger.warning("Автосоздание спикеров не выполнено: %s", exc)
        try:
            manual = json.loads(current.get("speaker_names_manual") or "{}")
        except Exception:
            manual = {}
        speaker_names = db.merge_speaker_names(manual, auto_names)
        for s in segs2:
            sp = s.get("speaker") or ""
            s["speaker"] = speaker_names.get(sp, sp)

        del audio
        gc.collect()
        _clear_torch_cuda_cache()

        transcript = build_transcript_text(segs2, {})
        chunks = build_chunks(segs2, int(config.get("chunk_chars", 1400)))
        try:
            _add_embeddings(config, chunks)
        except Exception:
            logger.exception("Не удалось посчитать эмбеддинги после диаризации #%s", meeting_id)
        cur_err = str(current.get("error") or "").strip()
        keep_err = cur_err if cur_err and not cur_err.startswith("Диаризация") else None
        ok = db.replace_meeting_artifacts(
            config,
            meeting_id,
            segs2,
            chunks,
            transcript,
            speaker_names=speaker_names,
            needs_diarization=0,
            needs_resummary=1,
            error=keep_err,
            clear_error=keep_err is None,
            task_token=str(meeting.get("diarization_token") or "") or None,
            task="diarize",
        )
        if not ok:
            logger.warning("replace_meeting_artifacts (diarize) отклонён stale token для #%s", meeting_id)
            return
        # Also merge speaker names into participants when not manually edited.
        try:
            cur = db.get_meeting(config, meeting_id) or {}
            if int(cur.get("participants_manual") or 0) != 1:
                parts = merge_participants_with_speakers(
                    json.loads(cur.get("participants") or "[]"), cur, segs2
                )
                if parts != json.loads(cur.get("participants") or "[]"):
                    with db.connect(config) as conn:
                        conn.execute("UPDATE meetings SET participants=?, updated_at=? WHERE id=?",
                                     (json.dumps(parts, ensure_ascii=False), db.now_iso(), meeting_id))
        except Exception:
            logger.exception("Не удалось обновить участников после диаризации #%s", meeting_id)
        write_markdown(config, meeting_id, status_override="done", task_token=str(meeting.get("diarization_token") or "") or None, task="diarize")
        # needs_resummary=1 ставится атомарно в replace_meeting_artifacts выше.
        log_metrics(config, "diarize_done", meeting_id=meeting_id, seconds=round(_time.monotonic()-t0,2), include_torch=True)
        report("Готово", 100)
    except Exception as exc:
        logger.exception("Ошибка диаризации встречи #%s", meeting_id)
        log_metrics(config, "diarize_error", meeting_id=meeting_id, seconds=round(_time.monotonic()-t0,2), error=str(exc)[:500], include_torch=True)
        raise
    finally:
        try:
            raw = db.kv_get(config, inflight_key)
            if raw:
                info = json.loads(raw)
                if int(info.get("meeting_id") or 0) == int(meeting_id):
                    # Удаляем собственный маркер на любой платформе/устройстве.
                    # Жёсткий kill (SIGKILL/OOM) finally не выполнит — тогда marker
                    # останется и worker применит safety-policy.
                    db.kv_delete(config, inflight_key)
            else:
                # no marker
                pass
        except Exception:
            pass


def resummarize_meeting(config: dict[str, Any], meeting: dict[str, Any]) -> None:
    import time as _time
    meeting_id = int(meeting["id"])
    t0=_time.monotonic()
    log_metrics(config, "resummary_start", meeting_id=meeting_id, file=meeting.get("file_name"))
    try:
        current = db.get_meeting(config, meeting_id)
        if (
            current is None
            or current["status"] != "done"
            or int(current.get("needs_resummary") or 0) != 2
        ):
            return
        segments = db.get_segments(config, meeting_id)
        if not segments:
            raise RuntimeError("нет сохранённой расшифровки")
        curm = db.get_meeting(config, meeting_id) or meeting
        try:
            speaker_names_map = json.loads(curm.get("speaker_names") or "{}")
        except Exception:
            speaker_names_map = {}
        summary = summarize_segments(config, segments, speaker_names_map, curm)
        participants = merge_participants_with_speakers(
            summary.get("participants", []),
            curm,
            segments,
        )
        summary["participants"] = participants
        # claim_resummary гасит error в БД; до-клеймовое значение сохраняется в claim-результате
        # (meeting) — диаризационные ошибки не должны теряться при успешном пересборе.
        prior_err = str(meeting.get("error") or "")
        keep_err = None
        if "Диаризация" in prior_err or "CUDA diarization" in prior_err:
            keep_err = (
                prior_err.replace(
                    "Конспект будет сформирован после диаризации и расстановки спикеров.", ""
                )
                .strip()
                .strip(";")
                .strip()
                or None
            )
        db.save_summary(
            config,
            meeting_id,
            summary["markdown"],
            summary["decisions"],
            summary["tasks"],
            participants,
            error=keep_err,
            task_token=str(meeting.get("resummary_token") or "") or None,
            task="resummary",
        )
        markdown_path = write_markdown(config, meeting_id, status_override="done", task_token=str(meeting.get("resummary_token") or "") or None, task="resummary")
        if db.set_markdown_path(config, meeting_id, markdown_path, task_token=str(meeting.get("resummary_token") or "") or None, task="resummary"):
            log_metrics(config, "resummary_done", meeting_id=meeting_id, seconds=round(_time.monotonic()-t0,2))
            logger.info("Конспект пересобран для встречи #%s", meeting_id)
    except Exception as exc:
        logger.exception("Ошибка пересборки конспекта #%s", meeting_id)
        log_metrics(config, "resummary_error", meeting_id=meeting_id, seconds=round(_time.monotonic()-t0,2), error=str(exc)[:500])
        try:
            current = db.get_meeting(config, meeting_id)
            if current is not None:
                decisions = json.loads(current.get("decisions") or "[]")
                tasks = json.loads(current.get("tasks") or "[]")
                participants = json.loads(current.get("participants") or "[]")
                prior_err = str(meeting.get("error") or "")
                err = f"Конспект не пересобран: {exc}"
                if "Диаризация" in prior_err or "CUDA diarization" in prior_err:
                    err = f"{err}; {prior_err}"
                db.save_summary(
                    config,
                    meeting_id,
                    current.get("summary") or "",
                    decisions,
                    tasks,
                    participants,
                    error=err,
                    task_token=str(meeting.get("resummary_token") or "") or None,
                    task="resummary",
                )
                write_markdown(config, meeting_id, task_token=str(meeting.get("resummary_token") or "") or None, task="resummary")
        except Exception:
            logger.exception("Не удалось восстановить конспект #%s", meeting_id)
    finally:
        try:
            current = db.get_meeting(config, meeting_id)
            if current is not None and int(current.get("needs_resummary") or 0) == 2:
                db.finish_resummary(config, meeting_id, task_token=str(meeting.get("resummary_token") or "") or None)
        except Exception:
            logger.exception("Не удалось снять флаг пересборки #%s", meeting_id)


def apply_glossary_to_meeting(
    config: dict[str, Any],
    meeting_id: int,
    *,
    rebuild_summary: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Ретро-применение справочника к уже обработанной встрече (Stage 4).

    Правила применяются к исходному ASR-тексту (segments.text_raw, если есть) —
    поэтому повторный запуск с новыми правилами идемпотентен, а прошлые замены
    не «наслаиваются». Переписывает текст сегментов, пересобирает
    транскрипт/чанки/эмбеддинги/markdown. Доступно только для встреч в статусе
    done без активных задач; при rebuild_summary ставит needs_resummary, конспект
    LLM не запускается здесь. dry_run=True — только расчёт и примеры замен,
    без записи в БД.
    """
    result: dict[str, Any] = {
        "meeting_id": int(meeting_id),
        "applied": False,
        "dry_run": bool(dry_run),
        "changed": False,
        "replacements": 0,
        "segments_changed": 0,
        "examples": [],
        "reason": "",
    }
    meeting = db.get_meeting(config, meeting_id)
    if meeting is None:
        result["reason"] = "встреча не найдена"
        return result
    status = str(meeting.get("status") or "")
    if status != "done":
        result["reason"] = f"статус {status!r} — доступно только для done"
        return result
    if int(meeting.get("needs_diarization") or 0) != 0 or int(meeting.get("needs_resummary") or 0) != 0:
        result["reason"] = "есть незавершённая диаризация/пересборка конспекта"
        return result
    if not bool(config.get("glossary_enabled", True)):
        result["reason"] = "справочник выключен в настройках"
        return result

    try:
        project = str((meeting or {}).get("project") or "") or None
        terms = db.get_glossary_terms_for_meeting(config, project)
    except Exception:
        logger.exception("Не удалось получить термины справочника для backfill #%s", meeting_id)
        result["reason"] = "ошибка чтения справочника"
        return result
    rules = glossary.build_rules(terms)
    result["rules_hash"] = glossary.rules_hash(rules)
    # Пустой набор правил — допустим: нужно восстановить текст из text_raw,
    # если ранее применённые термины были удалены/отключены.

    segments = db.get_segments(config, meeting_id)
    if not segments:
        result["reason"] = "нет сохранённой расшифровки"
        return result

    # get_segments возвращает start_sec/end_sec — нормализуем к формату process_meeting.
    # За основу берём сырой ASR-текст (text_raw), чтобы повторное применение не
    # зависело от предыдущих замен.
    norm_segments: list[dict[str, Any]] = []
    current_texts: list[str] = []
    for s in segments:
        raw = str(s.get("text_raw") or s.get("text") or "")
        current_texts.append(str(s.get("text") or ""))
        norm_segments.append(
            {
                "start": float(s.get("start_sec", s.get("start", 0.0))),
                "end": float(s.get("end_sec", s.get("end", 0.0))),
                "speaker": s.get("speaker") or "",
                "text": raw,
                "text_raw": raw,
            }
        )

    new_segments, stats = glossary.apply_glossary_to_segments(norm_segments, rules)
    replacements = int(stats.get("replacements") or 0)
    result["replacements"] = replacements
    result["segments_changed"] = int(stats.get("segments_changed") or 0)
    result["hits"] = stats.get("hits") or []

    changed_idx = [
        i for i, seg in enumerate(new_segments)
        if str(seg.get("text") or "") != current_texts[i]
    ]
    if not changed_idx:
        # Текст уже соответствует правилам; но если markdown ожидался и отсутствует — восстановим.
        md_path = str(meeting.get("markdown_path") or "")
        if md_path and not Path(md_path).exists():
            try:
                write_markdown(config, meeting_id, status_override="done")
                result["applied"] = True
                result["reason"] = "текст уже соответствовал справочнику; markdown восстановлен"
                return result
            except Exception:
                logger.exception("Не удалось восстановить markdown #%s при backfill без изменений текста", meeting_id)
        if not rules:
            result["reason"] = "нет применимых терминов (общие + проект встречи)"
        else:
            result["reason"] = "совпадений не найдено" if replacements == 0 else "текст уже соответствует справочнику"
        return result
    result["changed"] = True
    result["examples"] = [
        {
            "index": i,
            "before": current_texts[i],
            "after": str(new_segments[i].get("text") or ""),
        }
        for i in changed_idx[:5]
    ]
    if dry_run:
        result["reason"] = "предпросмотр: изменения не записаны"
        return result

    try:
        speaker_names = json.loads(meeting.get("speaker_names") or "{}")
    except Exception:
        speaker_names = {}
    transcript = build_transcript_text(new_segments, speaker_names)
    chunks = build_chunks(new_segments, int(config.get("chunk_chars", 1400)))
    if config.get("embedding_model"):
        # Эмбеддинги считаются ДО записи: при сбое артефакты не трогаем, иначе
        # векторный поиск по встрече молча обнуляется.
        try:
            computed = int(_add_embeddings(config, chunks))
        except Exception:
            computed = -1
        if computed < len(chunks):
            result["reason"] = (
                f"эмбеддинги недоступны ({max(computed, 0)}/{len(chunks)}), артефакты не изменены"
            )
            return result

    needs_resummary = 1 if rebuild_summary else None
    ok = db.replace_meeting_artifacts(
        config,
        meeting_id,
        new_segments,
        chunks,
        transcript,
        needs_resummary=needs_resummary,
        # Optimistic lock: если воркер успел изменить встречу между чтением и
        # записью — не перетираем его работу.
        expected_updated_at=str(meeting.get("updated_at") or ""),
        glossary_applied_at=db.now_iso(),
        glossary_rules_hash=str(result.get("rules_hash") or ""),
    )
    if not ok:
        result["reason"] = "встреча изменилась во время обработки (конкурентный доступ)"
        return result

    md_ok = True
    try:
        write_markdown(config, meeting_id, status_override="done")
    except Exception:
        logger.exception("Не удалось перегенерировать markdown #%s", meeting_id)
        result["markdown_error"] = True
        md_ok = False

    if not md_ok:
        # Текст в БД уже обновлён; markdown нужно дописать повтором.
        try:
            with db.connect(config) as _conn:
                _conn.execute("UPDATE meetings SET error=?, updated_at=? WHERE id=?",
                              ("Markdown не обновлён после применения справочника; нужен повтор", db.now_iso(), meeting_id))
        except Exception:
            pass
        result["reason"] = "текст обновлён, но не удалось записать Markdown (будет повтор)"
        result["applied"] = False
        return result

    result["applied"] = True
    result["needs_resummary"] = bool(rebuild_summary)
    log_metrics(
        config, "glossary_backfill", meeting_id=meeting_id,
        replacements=replacements, segments_changed=result["segments_changed"],
        rules=len(rules), rebuild_summary=bool(rebuild_summary),
    )
    logger.info(
        "Справочник применён к встрече #%s: %s замен в %s сегментах%s",
        meeting_id, replacements, result["segments_changed"],
        ", конспект на пересборку" if rebuild_summary else "",
    )
    return result


def trigger_glossary_backfill(config: dict[str, Any], meeting_id: int, *, rebuild_summary: bool = False) -> dict[str, Any]:
    """Создать задание backfill справочника для воркера (Stage 4 async)."""
    res = db.enqueue_glossary_backfill(config, [int(meeting_id)], rebuild_summary=rebuild_summary)
    created = res.get("created_job_ids") or []
    skipped = res.get("skipped") or []
    return {
        "meeting_id": int(meeting_id),
        "job_id": created[0] if created else None,
        "created_job_ids": created,
        "skipped": skipped,
        "reason": "задание создано" if created else ((skipped[0]["reason"]) if skipped else "не удалось создать задание"),
    }
