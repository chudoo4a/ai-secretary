from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from . import db
from .config import ROOT, load_config
from .utils import ensure_private_dir


def worker_age(status: dict[str, Any]) -> float | None:
    heartbeat = status.get("heartbeat")
    if not heartbeat:
        return None
    try:
        moment = datetime.fromisoformat(heartbeat)
    except (TypeError, ValueError):
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=datetime.now().astimezone().tzinfo)
    return (datetime.now().astimezone() - moment).total_seconds()


def pid_is_worker(pid: int) -> bool:
    try:
        parts = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    return any(b"worker.py" in part for part in parts)


def worker_lock_active() -> bool:
    lock_path = ROOT / ".worker.lock"
    if not lock_path.exists():
        return False
    try:
        import fcntl

        with lock_path.open("a+", encoding="utf-8") as fh:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                return False
            except OSError:
                return True
    except Exception:
        return True


def is_worker_running(status: dict[str, Any]) -> bool:
    age = worker_age(status)
    hb_ok = age is not None and age < 30 and status.get("state") not in ("", "Остановлен")
    pid = status.get("pid")
    try:
        pid_i = int(pid) if pid else 0
    except Exception:
        pid_i = 0
    pid_ok = pid_i > 0 and pid_is_worker(pid_i)
    return hb_ok and pid_ok


def start_worker() -> tuple[bool, str]:
    status = db.worker_status(load_config())
    if is_worker_running(status) or worker_lock_active():
        return False, "Обработчик уже работает"
    log_path = ROOT / "logs" / "worker.log"
    ensure_private_dir(log_path.parent)
    handle = log_path.open("ab", buffering=0)
    try:
        process = subprocess.Popen(
            [sys.executable, str(ROOT / "worker.py")],
            cwd=str(ROOT),
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=handle,
            start_new_session=True,
        )
    finally:
        handle.close()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if is_worker_running(db.worker_status(load_config())):
            return True, "Обработчик запущен"
        if process.poll() is not None:
            break
        time.sleep(0.5)
    return False, "Обработчик не запустился, смотрите logs/worker.log"


def stop_worker() -> tuple[bool, str]:
    status = db.worker_status(load_config())
    pid_value = status.get("pid")
    try:
        pid = int(pid_value) if pid_value else 0
    except (TypeError, ValueError):
        pid = 0
    if pid <= 0 or not pid_is_worker(pid):
        return False, "Активный процесс обработчика не найден"
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return False, "Активный процесс обработчика не найден"
    except PermissionError:
        return False, "Недостаточно прав для остановки обработчика"
    except OSError as exc:
        return False, f"Не удалось остановить обработчик: {exc}"
    return True, "Остановка после текущей задачи"
