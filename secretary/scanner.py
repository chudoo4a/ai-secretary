from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from . import db
from .utils import fingerprint


class FolderScanner:
    def __init__(self) -> None:
        self._states: dict[str, tuple[int, int, float]] = {}
        # R15: кэш sha256 по (size, mtime_ns), чтобы не читать весь архив на каждом poll.
        self._hash_cache: dict[str, tuple[int, int, str]] = {}

    def scan(self, config: dict[str, Any]) -> list[dict[str, Any]]:
        watch_dir = Path(config["watch_dir"]).expanduser()
        watch_dir.mkdir(parents=True, exist_ok=True)
        watch_root = watch_dir.resolve()
        extensions = {str(item).lower() for item in config.get("extensions", [])}
        stability = float(config.get("file_stability_seconds", 20))
        now = time.time()
        inserted: list[dict[str, Any]] = []
        seen: set[str] = set()

        for path in sorted(watch_dir.iterdir()):
            if not path.is_file() or path.is_symlink() or path.name.startswith("."):
                continue
            if extensions and path.suffix.lower() not in extensions:
                continue
            try:
                resolved = path.resolve()
                if not resolved.is_relative_to(watch_root):
                    continue
            except OSError:
                continue
            key = str(resolved)
            seen.add(key)
            try:
                stat = path.stat()
            except OSError:
                continue
            size = int(stat.st_size)
            mtime_ns = int(stat.st_mtime_ns)
            if size <= 0:
                continue
            state = self._states.get(key)
            if state is not None and (state[0] != size or state[1] != mtime_ns):
                state = None
            if state is None:
                if now - stat.st_mtime >= stability:
                    pass
                else:
                    self._states[key] = (size, mtime_ns, now)
                    continue
            elif now - state[2] < stability:
                continue
            source_fingerprint = fingerprint(path, size, mtime_ns)
            # Guard: same path exists but file changed -> do not auto-enqueue as new/duplicate.
            try:
                with db.connect(config) as conn:
                    drift = conn.execute("SELECT id,file_size,file_mtime,status,file_hash FROM meetings WHERE source_path=? ORDER BY id DESC LIMIT 1", (str(resolved),)).fetchone()
            except Exception:
                drift = None
            if drift and (int(drift["file_size"] or 0) != size or abs(float(drift["file_mtime"] or 0.0) - float(stat.st_mtime)) > 0.001):
                self._states[key] = (size, mtime_ns, now)
                try:
                    db.kv_set(config, "last_scan_drift", json.dumps({"path": str(resolved), "meeting_id": int(drift["id"]), "reason": "size_mtime"}, ensure_ascii=False))
                except Exception:
                    pass
                continue
            old_hash = str((drift["file_hash"] if drift else "") or "").strip()
            if drift:
                cached = self._hash_cache.get(key)
                if cached and cached[0] == size and cached[1] == mtime_ns and cached[2]:
                    cur_hash = cached[2]
                else:
                    try:
                        from .utils import sha256_file as _sha
                        cur_hash = _sha(resolved)
                    except Exception:
                        cur_hash = ""
                    if cur_hash:
                        self._hash_cache[key] = (size, mtime_ns, cur_hash)
                if old_hash and cur_hash and cur_hash != old_hash:
                    self._states[key] = (size, mtime_ns, now)
                    try:
                        db.kv_set(config, "last_scan_drift", json.dumps({"path": str(resolved), "meeting_id": int(drift["id"]), "reason": "hash"}, ensure_ascii=False))
                    except Exception:
                        pass
                    continue
                if (not old_hash) and cur_hash and str(drift["status"] if "status" in drift.keys() else "") in {"done","error","duplicate"}:
                    # No stored hash to compare; do not silently treat as same meeting.
                    self._states[key] = (size, mtime_ns, now)
                    try:
                        db.kv_set(config, "last_scan_drift", json.dumps({"path": str(resolved), "meeting_id": int(drift["id"]), "reason": "missing_old_hash"}, ensure_ascii=False))
                    except Exception:
                        pass
                    continue
            if db.has_fingerprint(config, source_fingerprint):
                self._states.pop(key, None)
                continue
            meeting_date = datetime.fromtimestamp(stat.st_mtime).date().isoformat()
            meeting_id = db.insert_scanned(
                config,
                path,
                source_fingerprint,
                size,
                float(stat.st_mtime),
                path.stem,
                meeting_date,
            )
            if meeting_id is not None:
                inserted.append(
                    {
                        "id": meeting_id,
                        "path": str(path.resolve()),
                        "name": path.name,
                    }
                )
            self._states.pop(key, None)

        for key in list(self._states):
            if key not in seen:
                self._states.pop(key, None)
        return inserted
