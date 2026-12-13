from __future__ import annotations

import argparse
import fcntl
import json
import logging
import multiprocessing as mp
import os
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from secretary import db
from secretary.config import ROOT, ConfigError, ensure_dirs, load_config
from secretary.monitoring import log_metrics
from secretary.pipeline import diarize_meeting, is_wsl, resummarize_meeting, resolve_diarization_device, apply_glossary_to_meeting
from secretary.scanner import FolderScanner
from secretary.utils import atomic_write_text, now_iso

logger = logging.getLogger("worker")
os.umask(0o077)


class Heartbeat:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.state = {
            "text": "Запуск",
            "meeting_id": None,
        }
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._beat()
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=5)

    def reload_config(self) -> dict[str, Any]:
        try:
            self.config = load_config()
        except Exception:
            logger.exception("Не удалось перечитать config в Heartbeat")
        return self.config

    def _beat(self) -> None:
        try:
            db.kv_set(self.config, "worker_heartbeat", now_iso())
            db.kv_set(self.config, "worker_state", str(self.state["text"]))
            db.kv_set(self.config, "worker_pid", str(os.getpid()))
            # periodic metrics snapshot; keep light (no torch)
            if int(time.time()) % 30 < 6:
                log_metrics(self.config, "heartbeat", pid=os.getpid(), stage=str(self.state.get("text") or ""), meeting_id=self.state.get("meeting_id"))
        except Exception:
            logger.exception("Не удалось обновить heartbeat")

    def _run(self) -> None:
        while not self.stop_event.wait(5):
            # Refresh config periodically so long-running worker sees updated settings.
            if int(time.time()) % 60 < 6:
                self.reload_config()
            self._beat()


def acquire_lock() -> Any:
    lock_path = ROOT / ".worker.lock"
    handle = lock_path.open("w", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


def write_pid() -> Path:
    path = ROOT / ".worker.pid"
    atomic_write_text(path, str(os.getpid()), 0o600)
    return path


def remove_pid(path: Path) -> None:
    try:
        if path.read_text(encoding="utf-8").strip() == str(os.getpid()):
            path.unlink(missing_ok=True)
    except OSError:
        pass


def guarded(label: str, action: Any) -> None:
    try:
        action()
    except Exception:
        logger.exception("Ошибка при завершении: %s", label)


def _set_progress(config: dict[str, Any], heartbeat: Heartbeat | None, stage: str, progress: int, meeting_id: int | None = None) -> None:
    if heartbeat is not None:
        heartbeat.state["text"] = stage
        if meeting_id is not None:
            heartbeat.state["meeting_id"] = meeting_id
        elif progress >= 100:
            heartbeat.state["meeting_id"] = None
    db.kv_set(config, "worker_stage", stage)
    db.kv_set(config, "worker_progress", str(int(progress)))
    db.kv_set(config, "worker_progress_at", now_iso())
    db.kv_set(config, "worker_meeting_id", "" if meeting_id is None else str(meeting_id))


def reconcile_artifacts(config: dict[str, Any]) -> dict[str, int]:
    stats = {"checked": 0, "missing_markdown": 0, "markdown_repaired": 0, "stale_processing_tokens": 0, "stale_resummary_tokens": 0, "stale_diarization_tokens": 0}
    try:
        meetings = db.list_meetings(config, limit=5000)
    except Exception:
        logger.exception("reconcile: не удалось получить список встреч")
        return stats
    now = time.time()
    proc_timeout = int(config.get("process_timeout_seconds", 7200) or 7200)
    stale_after = max(300, proc_timeout + 300)
    for m in meetings:
        stats["checked"] += 1
        mid = int(m.get("id") or 0)
        status = str(m.get("status") or "")
        md = str(m.get("markdown_path") or "").strip()
        if status == "done":
            try:
                md_path = Path(md) if md else None
                missing = (not md) or (
                    md_path is not None
                    and (not md_path.exists() or not md_path.is_file() or md_path.stat().st_size == 0)
                )
                if missing:
                    stats["missing_markdown"] += 1
                    logger.warning("reconcile: meeting #%s missing/empty markdown %s", mid, md or "<empty>")
                    # best-effort repair: regenerate markdown from DB at the canonical library path
                    from secretary import pipeline
                    new_path = pipeline.write_markdown(config, mid)
                    stats["markdown_repaired"] += 1
                    logger.info("reconcile: repaired markdown for meeting #%s -> %s", mid, new_path)
            except Exception:
                logger.exception("reconcile: markdown check/repair failed for meeting #%s", mid)
        try:
            upd = datetime.fromisoformat(str(m.get("updated_at") or "")).timestamp()
        except Exception:
            upd = now
        age = max(0, now - upd)
        if int(m.get("needs_resummary") or 0) == 2 and age > stale_after:
            stats["stale_resummary_tokens"] += 1
            logger.warning("reconcile: meeting #%s stale resummary claim age=%ss", mid, int(age))
            try:
                with db.connect(config) as conn:
                    conn.execute("UPDATE meetings SET needs_resummary=1, resummary_token='', updated_at=? WHERE id=? AND needs_resummary=2", (now_iso(), mid))
            except Exception:
                logger.exception("reconcile: failed to reset stale resummary #%s", mid)
        if int(m.get("needs_diarization") or 0) == 2 and age > stale_after:
            stats["stale_diarization_tokens"] += 1
            logger.warning("reconcile: meeting #%s stale diarization claim age=%ss", mid, int(age))
            try:
                with db.connect(config) as conn:
                    conn.execute("UPDATE meetings SET needs_diarization=1, diarization_token='', updated_at=? WHERE id=? AND needs_diarization=2", (now_iso(), mid))
            except Exception:
                logger.exception("reconcile: failed to reset stale diarization #%s", mid)
        if status == "processing" and age > stale_after:
            stats["stale_processing_tokens"] += 1
            logger.warning("reconcile: meeting #%s stale processing age=%ss", mid, int(age))
    if any(stats[k] for k in stats if k != "checked"):
        try:
            db.kv_set(config, "last_reconcile", json.dumps({**stats, "ts": now_iso()}, ensure_ascii=False))
        except Exception:
            pass
        log_metrics(config, "reconcile_issues", **stats)
    return stats


def _meeting_process_target(config: dict[str, Any], meeting: dict[str, Any], queue: Any) -> None:
    from secretary.monitoring import log_metrics
    import traceback
    meeting_id = int(meeting.get("id") or 0)
    task = str(meeting.get("_task") or "process")
    try:
        try:
            os.setsid()
        except Exception:
            pass
        log_metrics(config, "subprocess_start", meeting_id=meeting_id, task=task, file=meeting.get("file_name"), include_torch=True)
        from secretary import pipeline

        def cb(stage: str, progress: int, mid: int) -> None:
            queue.put(("progress", stage, int(progress), int(mid)))
            try:
                # throttle heavy torch stats to stage transitions roughly
                if int(progress) in (1,20,40,60,80,85,95,100) or "окно" in stage.lower():
                    log_metrics(config, "stage", meeting_id=int(mid), task=task, stage=stage, progress=int(progress), include_torch=True)
            except Exception:
                pass

        if task == "diarize":
            pipeline.diarize_meeting(config, meeting, progress_cb=cb)
        else:
            pipeline.process_meeting(config, meeting, progress_cb=cb)
        log_metrics(config, "subprocess_done", meeting_id=meeting_id, task=task, include_torch=True)
        queue.put(("done",))
    except Exception as exc:
        tb = traceback.format_exc(limit=30)
        try:
            log_metrics(config, "subprocess_error", meeting_id=meeting_id, task=task, error=str(exc)[:500], traceback=tb[-4000:], include_torch=True)
        except Exception:
            pass
        queue.put(("error", f"{type(exc).__name__}: {exc}"))


def _is_cuda_related_error(text: str) -> bool:
    t = (text or "").lower()
    needles = ["cuda", "cublas", "cudnn", "gpu", "dxg", "nvml", "out of memory", "oom", "device-side", "hip", "driver", "hang"]
    return any(n in t for n in needles)


def apply_diarization_safety(config: dict[str, Any], source: str = "worker") -> dict[str, Any]:
    """Persisted safety: after inflight CUDA diarization or WSL hard-hang risk, block CUDA."""
    inflight_raw = db.kv_get(config, "diarization_gpu_inflight")
    info: dict[str, Any] | None = None
    if inflight_raw:
        try:
            info = json.loads(inflight_raw)
        except Exception:
            info = {"raw": inflight_raw}
        mid = info.get("meeting_id")
        device = str((info or {}).get("device") or "").lower()
        # CPU-only inflight (native Linux CPU diarization) must not disable CUDA.
        # cpu_fallback means CUDA already failed earlier -> keep CUDA blocked.
        cuda_related = device not in {"cpu"}
        if cuda_related:
            logger.error("Обнаружен незавершённый GPU-diarization inflight=%s; включаю persisted CUDA block", info)
        else:
            logger.warning("Обнаружен незавершённый CPU-diarization inflight=%s; CUDA block не включаю", info)
        log_metrics(config, "diarize_gpu_inflight_detected", inflight=info, pid=os.getpid(), source=source, cuda_related=cuda_related)
        if cuda_related:
            db.kv_set(config, "diarization_cuda_blocked", now_iso())
        db.kv_delete(config, "diarization_gpu_inflight")
        if cuda_related:
            msg = "Диаризация CUDA прервана при предыдущем запуске (возможен hang WSL/GPU). CUDA diarization заблокирована; используйте CPU."
            with db.connect(config) as conn:
                if mid is not None:
                    try:
                        conn.execute(
                            "UPDATE meetings SET needs_diarization=0, "
                            "needs_resummary=CASE WHEN status='done' AND needs_resummary=0 THEN 1 ELSE needs_resummary END, "
                            "error=?, updated_at=? WHERE id=?",
                            (msg[:5000], now_iso(), int(mid)),
                        )
                    except Exception:
                        pass
                conn.execute(
                    "UPDATE meetings SET needs_diarization=0, "
                    "needs_resummary=CASE WHEN status='done' AND needs_resummary=0 THEN 1 ELSE needs_resummary END, "
                    "error=CASE WHEN COALESCE(error,'')='' THEN ? ELSE error END, updated_at=? WHERE needs_diarization=2",
                    (msg[:5000], now_iso()),
                )
        else:
            # CPU inflight: requeue diarization without blocking CUDA.
            msg = "Диаризация CPU прервана при предыдущем запуске. Требуется повторный запуск."
            with db.connect(config) as conn:
                if mid is not None:
                    try:
                        conn.execute(
                            "UPDATE meetings SET needs_diarization=1, diarization_token='', "
                            "error=?, updated_at=? WHERE id=? AND status='done'",
                            (msg[:5000], now_iso(), int(mid)),
                        )
                    except Exception:
                        pass
                conn.execute(
                    "UPDATE meetings SET needs_diarization=1, diarization_token='', "
                    "error=CASE WHEN COALESCE(error,'')='' THEN ? ELSE error END, updated_at=? WHERE needs_diarization=2",
                    (msg[:5000], now_iso()),
                )
    # Whisper CUDA safety (default mitigation): if process was inflight on CUDA in WSL, block whisper CUDA.
    winflight_raw = db.kv_get(config, "whisper_gpu_inflight")
    if winflight_raw:
        try:
            winfo = json.loads(winflight_raw)
        except Exception:
            winfo = {"raw": winflight_raw}
        logger.error("Обнаружен незавершённый GPU-whisper inflight=%s; включаю whisper CUDA block", winfo)
        log_metrics(config, "whisper_gpu_inflight_detected", inflight=winfo, pid=os.getpid(), source=source)
        db.kv_set(config, "whisper_cuda_blocked", now_iso())
        db.kv_delete(config, "whisper_gpu_inflight")
    if is_wsl() and str(config.get("diarization_device", "auto")).lower() == "cuda" and bool(config.get("diarization_allow_cuda_wsl", False)):
        logger.warning("WSL + CUDA diarization opt-in включён: риск hard hang dxg/GPU остаётся. Рекомендуется CPU.")
        log_metrics(config, "diarize_cuda_wsl_risk", pid=os.getpid(), source=source)
    return {"inflight": info, "cuda_blocked": bool(db.kv_get(config, "diarization_cuda_blocked")), "whisper_cuda_blocked": bool(db.kv_get(config, "whisper_cuda_blocked"))}


def _maybe_requeue_cpu_fallback(config: dict[str, Any], meeting: dict[str, Any], task: str, err: str, reason: str) -> bool:
    meeting_id = int(meeting["id"])
    attempts = int(meeting.get("processing_attempts") or 1)
    cpu_fallback = int(meeting.get("cpu_fallback") or 0)
    max_attempts = int(config.get("process_max_attempts", 2) or 2)
    if cpu_fallback or attempts >= max_attempts:
        return False
    if task == "process":
        if reason not in {"timeout", "hang", "crash"} and not _is_cuda_related_error(err):
            return False
        tok = str(meeting.get("processing_token") or "")
        with db.connect(config) as conn:
            conn.execute(
                "UPDATE meetings SET status='queued', error=?, last_error_type=?, cpu_fallback=1, needs_diarization=0, needs_resummary=0, processing_token='', updated_at=? WHERE id=? AND (processing_token=? OR processing_token='')",
                (f"Авто-повтор на CPU после ошибки: {err}"[:5000], reason[:120], now_iso(), meeting_id, tok),
            )
        log_metrics(config, "cpu_fallback_requeue", meeting_id=meeting_id, task=task, reason=reason, attempts=attempts, error=str(err)[:500])
        logger.warning("Встреча #%s переведена в очередь с CPU fallback (%s): %s", meeting_id, reason, err)
        return True
    if task == "diarize":
        # Never auto-retry CUDA diarization after hang/crash/CUDA-related error; block CUDA and require CPU.
        if reason not in {"timeout", "hang", "crash"} and not _is_cuda_related_error(err):
            return False
        db.kv_set(config, "diarization_cuda_blocked", now_iso())
        tok = str(meeting.get("diarization_token") or "")
        with db.connect(config) as conn:
            # Clear claim flag even if it is still 2; keep meeting in done state.
            conn.execute(
                "UPDATE meetings SET needs_diarization=1, diarization_token='', error=?, updated_at=? WHERE id=? AND status='done' AND (diarization_token=? OR diarization_token='')",
                (f"Диаризация будет повторена на CPU после ошибки: {err}"[:5000], now_iso(), meeting_id, tok),
            )
        log_metrics(config, "diarize_cpu_fallback_requeue", meeting_id=meeting_id, task=task, reason=reason, attempts=attempts, error=str(err)[:500])
        logger.warning("Встреча #%s: diarization переведена на CPU fallback (%s): %s", meeting_id, reason, err)
        return True
    return False


def _terminate_process_tree(proc: Any, grace: float = 10.0) -> None:
    """Best-effort terminate subprocess and its children (Linux/WSL)."""
    pid = getattr(proc, "pid", None)
    if pid is None:
        return
    def _children(parent_pid: int) -> list[int]:
        out: list[int] = []
        try:
            import subprocess as _sp
            res = _sp.run(["ps", "-o", "pid=", "--ppid", str(parent_pid)], capture_output=True, text=True, timeout=5)
            for line in (res.stdout or "").splitlines():
                v = line.strip()
                if v.isdigit():
                    out.append(int(v))
        except Exception:
            pass
        return out

    def _kill_group(sig: int) -> None:
        try:
            pgid = os.getpgid(pid)
            if pgid > 0:
                os.killpg(pgid, sig)
        except Exception:
            pass

    # terminate children/group first
    _kill_group(signal.SIGTERM)
    for child in _children(pid):
        for grand in _children(child):
            try:
                os.kill(grand, signal.SIGTERM)
            except Exception:
                pass
        try:
            os.kill(child, signal.SIGTERM)
        except Exception:
            pass
    try:
        proc.terminate()
    except Exception:
        pass
    try:
        proc.join(timeout=grace)
    except Exception:
        pass
    if proc.is_alive():
        _kill_group(signal.SIGKILL)
        for child in _children(pid):
            for grand in _children(child):
                try:
                    os.kill(grand, signal.SIGKILL)
                except Exception:
                    pass
            try:
                os.kill(child, signal.SIGKILL)
            except Exception:
                pass
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.join(timeout=5)
        except Exception:
            pass
    # N07/R07: дать дочерним CUDA-процессам шанс освободить ресурсы перед retry.
    time.sleep(1.0)


def process_meeting_with_timeout(config: dict[str, Any], meeting: dict[str, Any], heartbeat: Heartbeat | None) -> None:
    timeout = int(config.get("process_timeout_seconds", 7200))
    stage_timeout = int(config.get("process_stage_timeout_seconds", 900))
    name = meeting["file_name"]
    meeting_id = int(meeting["id"])
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_meeting_process_target, args=(config, meeting, queue), daemon=False)
    proc.start()
    started = time.monotonic()
    last_progress = started
    last_stage = "start"
    last_pct = 0
    try:
        task = meeting.get("_task")
        while True:
            try:
                msg = queue.get(timeout=5)
            except Exception:
                msg = None
            if msg:
                kind = msg[0]
                if kind == "progress":
                    _, stage, progress, mid = msg
                    last_progress = time.monotonic()
                    last_stage = str(stage)
                    last_pct = int(progress)
                    _set_progress(config, heartbeat, f"{stage}: {name}", progress, mid)
                elif kind == "error":
                    err = str(msg[1])[:500]
                    logger.error("Ошибка подпроцесса обработки #%s: %s", meeting_id, err)
                    log_metrics(config, "subprocess_reported_error", meeting_id=meeting_id, task=task, error=err, stage=last_stage, progress=last_pct)
                    if task == "diarize":
                        db.kv_set(config, "worker_last_error", str(err)[:500])
                        if not _maybe_requeue_cpu_fallback(config, meeting, task, err, "error"):
                            db.fail_diarization(config, meeting_id, f"Диаризация не выполнена: {err}", token=str(meeting.get('diarization_token') or ''))
                    else:
                        if not _maybe_requeue_cpu_fallback(config, meeting, task, err, "error"):
                            db.fail_meeting(config, meeting_id, err, "subprocess_error", task_token=str(meeting.get('processing_token') or '') or None)
                    return
                elif kind == "done":
                    proc.join(timeout=30)
                    return
            if not proc.is_alive():
                proc.join(timeout=5)
                if proc.exitcode == 0:
                    return
                err = f"Подпроцесс обработки завершился аварийно (exit {proc.exitcode}, stage={last_stage}, progress={last_pct}%)"
                logger.error("#%s %s", meeting_id, err)
                log_metrics(config, "subprocess_crash", meeting_id=meeting_id, task=task, exitcode=proc.exitcode, stage=last_stage, progress=last_pct)
                if task == "diarize":
                    db.kv_set(config, "worker_last_error", str(err)[:500])
                    if not _maybe_requeue_cpu_fallback(config, meeting, task, err, "crash"):
                        db.fail_diarization(config, meeting_id, f"Диаризация не выполнена: {err}", token=str(meeting.get('diarization_token') or ''))
                else:
                    if not _maybe_requeue_cpu_fallback(config, meeting, task, err, "crash"):
                        db.fail_meeting(config, meeting_id, err, "subprocess_crash", task_token=str(meeting.get('processing_token') or '') or None)
                return
            now = time.monotonic()
            no_progress = now - last_progress
            wall = now - started
            hard_timeout = int(config.get("process_hard_timeout_seconds", timeout) or timeout)
            wall_limit = int(timeout)
            if no_progress > stage_timeout or wall > wall_limit or wall > hard_timeout:
                reason = "timeout_no_progress" if no_progress > stage_timeout else "timeout_wall"
                err = f"Таймаут обработки ({reason}, {int(no_progress)}s без прогресса, {int(wall)}s всего, stage={last_stage}, {last_pct}%)."
                logger.error("Таймаут обработки #%s: %s", meeting_id, err)
                log_metrics(config, "hang_suspected", meeting_id=meeting_id, task=task, reason=reason, no_progress_s=round(no_progress,1), wall_s=round(wall,1), stage=last_stage, progress=last_pct, pid=proc.pid)
                try:
                    log_metrics(config, "subprocess_last_seen", meeting_id=meeting_id, task=task, pid=proc.pid, include_torch=False)
                except Exception:
                    pass
                _terminate_process_tree(proc, grace=10.0)
                if task == "diarize":
                    if not _maybe_requeue_cpu_fallback(config, meeting, task, err, "timeout"):
                        db.fail_diarization(config, meeting_id, f"Диаризация не выполнена: {err}", token=str(meeting.get('diarization_token') or ''))
                else:
                    if not _maybe_requeue_cpu_fallback(config, meeting, task, err, "timeout"):
                        db.fail_meeting(config, meeting_id, err, "timeout", task_token=str(meeting.get('processing_token') or '') or None)
                return
    finally:
        try:
            queue.close()
            queue.join_thread()
        except Exception:
            pass
        if proc.is_alive():
            _terminate_process_tree(proc, grace=5.0)


def process_queue(
    config: dict[str, Any],
    heartbeat: Heartbeat | None,
    stop_event: threading.Event | None = None,
) -> int:
    processed = 0
    while not (stop_event and stop_event.is_set()):
        config = load_config()
        apply_diarization_safety(config, source="process_queue")
        meeting = db.claim_next_queued(config)
        if meeting is None:
            break
        name = meeting["file_name"]
        if heartbeat is not None:
            heartbeat.state["text"] = f"Обработка: {name}"
            heartbeat.state["meeting_id"] = int(meeting["id"])
        logger.info("Взял в обработку #%s %s", meeting["id"], name)
        log_metrics(config, "meeting_claimed", meeting_id=int(meeting["id"]), task="process", file=name, size=meeting.get("file_size"), duration_sec=meeting.get("duration_sec"), token=str(meeting.get("processing_token") or "")[:8])
        _set_progress(config, heartbeat, f"Подготовка: {name}", 1, int(meeting["id"]))
        t0 = time.monotonic()
        process_meeting_with_timeout(config, {**meeting, "_task": "process"}, heartbeat)
        dt = round(time.monotonic() - t0, 2)
        done = db.get_meeting(config, int(meeting["id"]))
        tok = str(meeting.get("processing_token") or "")
        if tok and done and str(done.get("processing_token") or "") not in ("", tok):
            pass
        elif done and done.get("status") == "done":
            db.kv_set(config, "worker_last_done_id", str(done["id"]))
            db.kv_set(config, "worker_last_done_name", str(done.get("file_name") or ""))
            _set_progress(config, heartbeat, f"Готово: {name}", 100, int(meeting["id"]))
            log_metrics(config, "meeting_done", meeting_id=int(meeting["id"]), task="process", file=name, seconds=dt)
        elif done and done.get("status") == "queued" and int(done.get("cpu_fallback") or 0) == 1:
            err = (done or {}).get("error") or "повтор на CPU"
            _set_progress(config, heartbeat, f"Повтор на CPU: {name}", 100, int(meeting["id"]))
            db.kv_set(config, "worker_last_error", str(err)[:500])
            log_metrics(config, "meeting_requeued_cpu_fallback", meeting_id=int(meeting["id"]), task="process", file=name, seconds=dt, error=str(err)[:500])
        else:
            err = (done or {}).get("error") or "ошибка обработки"
            _set_progress(config, heartbeat, f"Ошибка: {name}", 100, int(meeting["id"]))
            db.kv_set(config, "worker_last_error", str(err)[:500])
            log_metrics(config, "meeting_failed", meeting_id=int(meeting["id"]), task="process", file=name, seconds=dt, error=str(err)[:500])
        if heartbeat is not None:
            heartbeat.state["meeting_id"] = None
        processed += 1
    while not (stop_event and stop_event.is_set()):
        config = load_config()
        apply_diarization_safety(config, source="process_queue")
        meeting = db.claim_resummary(config)
        if meeting is None:
            break
        name = meeting["file_name"]
        if heartbeat is not None:
            heartbeat.state["text"] = f"Конспект: {name}"
            heartbeat.state["meeting_id"] = int(meeting["id"])
        logger.info("Пересобираю конспект #%s", meeting["id"])
        log_metrics(config, "meeting_claimed", meeting_id=int(meeting["id"]), task="resummary", file=name, token=str(meeting.get("resummary_token") or "")[:8])
        _set_progress(config, heartbeat, f"Пересборка конспекта: {name}", 50, int(meeting["id"]))
        t0=time.monotonic()
        try:
            resummarize_meeting(config, meeting)
            ok=True; err=""
        except Exception as exc:
            ok=False; err=str(exc)[:500]
            logger.exception("Ошибка пересборки конспекта #%s", meeting["id"])
        dt=round(time.monotonic()-t0,2)
        done = db.get_meeting(config, int(meeting["id"]))
        final_err = str((done or {}).get("error") or "")
        if ok and done and not final_err.startswith("Конспект не пересобран"):
            db.kv_set(config, "worker_last_done_id", str(done["id"]))
            db.kv_set(config, "worker_last_done_name", str(done.get("file_name") or ""))
            _set_progress(config, heartbeat, f"Конспект готов: {name}", 100, int(meeting["id"]))
            log_metrics(config, "meeting_done", meeting_id=int(meeting["id"]), task="resummary", file=name, seconds=dt)
        else:
            log_metrics(config, "meeting_failed", meeting_id=int(meeting["id"]), task="resummary", file=name, seconds=dt, error=err or str((done or {}).get('error') or '')[:500])
        if heartbeat is not None:
            heartbeat.state["meeting_id"] = None
        processed += 1
    while not (stop_event and stop_event.is_set()):
        config = load_config()
        apply_diarization_safety(config, source="process_queue")
        meeting = db.claim_diarization(config)
        if meeting is None:
            break
        name = meeting["file_name"]
        if heartbeat is not None:
            heartbeat.state["meeting_id"] = int(meeting["id"])
        logger.info("Диаризация #%s %s", meeting["id"], name)
        log_metrics(config, "meeting_claimed", meeting_id=int(meeting["id"]), task="diarize", file=name, duration_sec=meeting.get("duration_sec"), token=str(meeting.get("diarization_token") or "")[:8])
        _set_progress(config, heartbeat, f"Подготовка диаризации: {name}", 1, int(meeting["id"]))
        t0=time.monotonic()
        process_meeting_with_timeout(config, {**meeting, "_task": "diarize"}, heartbeat)
        dt=round(time.monotonic()-t0,2)
        done = db.get_meeting(config, int(meeting["id"]))
        # if fallback requeued, needs_diarization==1 and error contains CPU retry
        status = str((done or {}).get("status") or "")
        nd = int((done or {}).get("needs_diarization") or 0)
        errtxt = str((done or {}).get("error") or "")
        tok2 = str(meeting.get("diarization_token") or "")
        if tok2 and done and str(done.get("diarization_token") or "") not in ("", tok2):
            pass
        elif done and status == "done" and nd == 1:
            db.kv_set(config, "worker_last_error", errtxt[:500])
            log_metrics(config, "meeting_requeued_cpu_fallback", meeting_id=int(meeting["id"]), task="diarize", file=name, seconds=dt, error=errtxt[:500])
        elif done and status == "done" and nd == 0 and not errtxt.startswith("Диаризация не выполнена"):
            db.kv_set(config, "worker_last_done_id", str(done["id"]))
            db.kv_set(config, "worker_last_done_name", str(done.get("file_name") or ""))
            _set_progress(config, heartbeat, f"Диаризация готова: {name}", 100, int(meeting["id"]))
            log_metrics(config, "meeting_done", meeting_id=int(meeting["id"]), task="diarize", file=name, seconds=dt)
        else:
            err = errtxt[:500] or "диаризация не выполнена"
            db.kv_set(config, "worker_last_error", err)
            log_metrics(config, "meeting_failed", meeting_id=int(meeting["id"]), task="diarize", file=name, seconds=dt, error=err)
        # safety: clear stuck claim=2, but if CUDA was involved, prefer CPU requeue
        try:
            cur = db.get_meeting(config, int(meeting["id"]))
            tok = str(meeting.get("diarization_token") or "")
            if cur and int(cur.get("needs_diarization") or 0) == 2 and (not tok or str(cur.get("diarization_token") or "") in ("", tok)):
                if not _maybe_requeue_cpu_fallback(config, meeting, "diarize", str(cur.get("error") or "диаризация зависла"), "hang"):
                    with db.connect(config) as conn:
                        conn.execute("UPDATE meetings SET needs_diarization=0, diarization_token='', "
                                     "needs_resummary=CASE WHEN status='done' AND needs_resummary=0 THEN 1 ELSE needs_resummary END, "
                                     "error=COALESCE(NULLIF(error,''), ?), updated_at=? WHERE id=? AND needs_diarization=2 AND (diarization_token=? OR diarization_token='')",
                                     ("Диаризация не завершилась корректно", db.now_iso(), int(meeting["id"]), tok))
        except Exception:
            pass
        if heartbeat is not None:
            heartbeat.state["meeting_id"] = None
        processed += 1
    # Backfill: низкий приоритет, ограниченный бюджет за проход (не голодать основную очередь).
    max_backfill = 3
    for _ in range(max_backfill):
        if stop_event and stop_event.is_set():
            break
        config = load_config()
        job = db.claim_next_glossary_backfill_job(config)
        if job is None:
            break
        if heartbeat is not None:
            heartbeat.state["text"] = f"Справочник: встреча #{job.get('meeting_id')}"
            heartbeat.state["meeting_id"] = int(job.get("meeting_id") or 0) or None
        logger.info("Backfill справочника job #%s meeting #%s (attempt %s)", job.get("id"), job.get("meeting_id"), job.get("attempts"))
        log_metrics(config, "glossary_backfill_job_claimed", job_id=int(job["id"]), meeting_id=int(job.get("meeting_id") or 0), attempt=int(job.get("attempts") or 0))
        t0 = time.monotonic()
        res = process_glossary_backfill_job(config, job)
        dt = round(time.monotonic() - t0, 2)
        _set_progress(config, heartbeat, f"Справочник: встреча #{job.get('meeting_id')}", 100, int(job.get("meeting_id") or 0) or None)
        log_metrics(config, "glossary_backfill_job_duration", job_id=int(job["id"]), meeting_id=int(job.get("meeting_id") or 0), seconds=dt, status=str(res.get("status") or ""))
        if heartbeat is not None:
            heartbeat.state["meeting_id"] = None
        processed += 1
    _set_progress(config, heartbeat, "Ожидание", 0, None)
    return processed


def run_once() -> int:
    config = load_config()
    ensure_dirs(config)
    lock = acquire_lock()
    if lock is None:
        logger.error("Обработчик уже запущен")
        return 1
    try:
        db.init_db(config)
    except Exception:
        lock.close()
        raise
    pid_path = write_pid()
    heartbeat = Heartbeat(config)
    heartbeat.state["text"] = "Разовый запуск"
    heartbeat.start()
    try:
        recovered = db.recover_processing(config)
        if recovered:
            logger.warning("Возвращено в очередь прерванных задач: %s", recovered)
        reconcile_artifacts(config)
        apply_diarization_safety(config, source="run_once")
        scanner = FolderScanner()
        found = scanner.scan(config)
        db.kv_set(config, "last_scan", now_iso())
        logger.info("Новых файлов: %s", len(found))
        total = 0
        while True:
            processed = process_queue(config, heartbeat)
            total += processed
            if processed == 0:
                break
        logger.info("Обработано задач: %s", total)
        return 0
    finally:
        heartbeat.state["text"] = "Остановлен"
        guarded(
            "состояние", lambda: db.kv_set(config, "worker_state", "Остановлен")
        )
        guarded("heartbeat", heartbeat.stop)
        guarded("PID-файл", lambda: remove_pid(pid_path))
        guarded("блокировка", lock.close)


def run_migrate() -> int:
    config = load_config()
    ensure_dirs(config)
    lock = acquire_lock()
    if lock is None:
        logger.error("Обработчик уже запущен")
        return 1
    try:
        db.init_db(config)
        logger.info("Схема базы проверена")
        return 0
    finally:
        lock.close()


def run_forever() -> int:
    config = load_config()
    ensure_dirs(config)
    lock = acquire_lock()
    if lock is None:
        logger.error("Обработчик уже запущен")
        return 1
    try:
        db.init_db(config)
    except Exception:
        lock.close()
        raise
    pid_path = write_pid()
    heartbeat = Heartbeat(config)
    heartbeat.start()
    stop_event = threading.Event()
    scanner = FolderScanner()

    def handle_signal(signum: int, frame: Any) -> None:
        logger.info("Получен сигнал %s, останавливаюсь", signum)
        stop_event.set()

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    try:
        recovered = db.recover_processing(config)
        if recovered:
            logger.warning("Возвращено в очередь прерванных задач: %s", recovered)
        reconcile = guarded("reconcile", lambda: reconcile_artifacts(config))
        if reconcile:
            log_metrics(config, "reconcile_done", **{k: reconcile[k] for k in ("checked","missing_markdown","stale_processing_tokens","stale_resummary_tokens","stale_diarization_tokens") if k in reconcile})
        apply_diarization_safety(config, source="worker_start")
        log_metrics(config, "worker_start", pid=os.getpid(), diarization_device=resolve_diarization_device(config), wsl=is_wsl(), cuda_blocked=bool(db.kv_get(config, "diarization_cuda_blocked")))
        while not stop_event.is_set():
            try:
                config = load_config()
                heartbeat.config = config
                heartbeat.state["text"] = "Сканирую папку"
                found = scanner.scan(config)
                db.kv_set(config, "last_scan", now_iso())
                for item in found:
                    logger.info("Новый файл: #%s %s", item["id"], item["name"])
                    log_metrics(config, "file_queued", meeting_id=item.get("id"), file=item.get("name"))
                heartbeat.state["text"] = "Ожидание"
                processed = process_queue(config, heartbeat, stop_event)
                if processed == 0:
                    stop_event.wait(float(config.get("worker_poll_seconds", 10)))
            except Exception as exc:
                logger.exception("Ошибка основного цикла")
                try:
                    log_metrics(config, "worker_loop_error", error=str(exc)[:500])
                except Exception:
                    pass
                stop_event.wait(10)
    finally:
        heartbeat.state["text"] = "Остановлен"
        guarded("metrics", lambda: log_metrics(config, "worker_stop", pid=os.getpid()))
        guarded(
            "состояние", lambda: db.kv_set(config, "worker_state", "Остановлен")
        )
        guarded("heartbeat", heartbeat.stop)
        guarded("PID-файл", lambda: remove_pid(pid_path))
        guarded("блокировка", lock.close)
    return 0


def process_glossary_backfill_job(config: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
    """Обработать одно задание backfill справочника (очередь воркера)."""
    job_id = int(job["id"])
    meeting_id = int(job["meeting_id"])
    stats: dict[str, Any] = {}
    try:
        stats = json.loads(job.get("stats_json") or "{}")
    except Exception:
        stats = {}
    rebuild_summary = bool(stats.get("rebuild_summary"))
    result: dict[str, Any] = {
        "job_id": job_id,
        "meeting_id": meeting_id,
        "applied": False,
        "replacements": 0,
        "segments_changed": 0,
        "reason": "",
    }
    try:
        app_res = apply_glossary_to_meeting(config, meeting_id, rebuild_summary=rebuild_summary, dry_run=False)
    except Exception as exc:
        result["reason"] = f"ошибка при применении: {exc}"
        db.finish_glossary_backfill_job(config, job_id, status="error", stats={**stats, **result}, error=result["reason"])
        log_metrics(config, "glossary_backfill_job_error", job_id=job_id, meeting_id=meeting_id, error=result["reason"][:500])
        return result

    result.update({k: app_res.get(k) for k in ("applied", "replacements", "segments_changed", "reason", "changed") if k in app_res})
    reason = str(result.get("reason") or "")
    attempts = int(job.get("attempts") or 0)
    max_attempts = 5
    transient = reason.startswith("эмбеддинги недоступны") or reason.startswith("встреча изменилась") or reason.startswith("ошибка")
    if app_res.get("applied"):
        status = "done"
        db.finish_glossary_backfill_job(config, job_id, status="done", stats={**stats, **result}, error="")
    elif transient and attempts < max_attempts:
        status = "queued"
        db.requeue_glossary_backfill_job(config, job_id, error=reason, stats={**stats, **result, "requeued": True})
    elif transient:
        status = "error"
        db.finish_glossary_backfill_job(config, job_id, status="error", stats={**stats, **result}, error=reason)
    else:
        # no-op / не применимо (нет терминов, выключено, не done, нет сегментов, уже соответствует)
        status = "skipped"
        db.finish_glossary_backfill_job(config, job_id, status="skipped", stats={**stats, **result}, error="")
    result["status"] = status
    log_metrics(config, "glossary_backfill_job_finished",
                job_id=job_id, meeting_id=meeting_id, status=status, attempt=attempts, applied=bool(result.get("applied")), replacements=int(result.get("replacements") or 0))
    logger.info("Backfill job #%s meeting #%s: %s (%s) attempt=%s", job_id, meeting_id, status, reason, attempts)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Обработчик записей встреч")
    parser.add_argument("--once", action="store_true", help="обработать очередь и выйти")
    parser.add_argument("--migrate", action="store_true", help="проверить схему базы")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )
    try:
        if args.once:
            return run_once()
        if args.migrate:
            return run_migrate()
        return run_forever()
    except ConfigError as exc:
        logger.error("Ошибка настроек: %s", exc)
        return 1
    except Exception:
        logger.exception("Критическая ошибка обработчика")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
