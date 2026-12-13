from __future__ import annotations

import fcntl
import json
import re
import secrets
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from .config import ROOT, ensure_dirs
from .utils import secure_chmod


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="microseconds")


logger = logging.getLogger(__name__)


class _Connection(sqlite3.Connection):
    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> Any:
        try:
            return super().__exit__(exc_type, exc, traceback)
        finally:
            self.close()


def connect(config: dict[str, Any]) -> sqlite3.Connection:
    db_path = Path(config["db_path"]).expanduser()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30, factory=_Connection)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    secure_chmod(db_path, 0o600)
    return conn


SCHEMA = """
CREATE TABLE IF NOT EXISTS meetings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_path TEXT NOT NULL,
    source_fingerprint TEXT NOT NULL UNIQUE,
    file_name TEXT NOT NULL,
    file_hash TEXT,
    file_size INTEGER,
    file_mtime REAL,
    title TEXT NOT NULL DEFAULT '',
    meeting_date TEXT,
    status TEXT NOT NULL DEFAULT 'queued',
    duration_sec REAL,
    language TEXT,
    transcript TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    decisions TEXT NOT NULL DEFAULT '[]',
    tasks TEXT NOT NULL DEFAULT '[]',
    participants TEXT NOT NULL DEFAULT '[]',
    participants_llm TEXT NOT NULL DEFAULT '[]',
    participants_manual INTEGER NOT NULL DEFAULT 0,
    force_process INTEGER NOT NULL DEFAULT 0,
    project TEXT NOT NULL DEFAULT '',
    project_manual INTEGER NOT NULL DEFAULT 0,
    speaker_names TEXT NOT NULL DEFAULT '{}',
    speaker_names_manual TEXT NOT NULL DEFAULT '{}',
    markdown_path TEXT,
    error TEXT,
    needs_resummary INTEGER NOT NULL DEFAULT 0,
    needs_diarization INTEGER NOT NULL DEFAULT 0,
    processing_attempts INTEGER NOT NULL DEFAULT 0,
    last_error_type TEXT NOT NULL DEFAULT '',
    cpu_fallback INTEGER NOT NULL DEFAULT 0,
    processing_token TEXT NOT NULL DEFAULT '',
    resummary_token TEXT NOT NULL DEFAULT '',
    diarization_token TEXT NOT NULL DEFAULT '',
    glossary_applied_at TEXT,
    glossary_rules_hash TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_meetings_status ON meetings(status);
CREATE INDEX IF NOT EXISTS idx_meetings_date ON meetings(meeting_date);
CREATE INDEX IF NOT EXISTS idx_meetings_hash ON meetings(file_hash);
CREATE INDEX IF NOT EXISTS idx_meetings_project ON meetings(project);

CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    speaker TEXT,
    text TEXT NOT NULL,
    text_raw TEXT
);

CREATE INDEX IF NOT EXISTS idx_segments_meeting ON segments(meeting_id, start_sec);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    speaker TEXT,
    text TEXT NOT NULL,
    embedding TEXT,
    embedding_model TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_chunks_meeting ON chunks(meeting_id, start_sec);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text,
    content='chunks',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    kind TEXT NOT NULL,
    period TEXT,
    content TEXT NOT NULL,
    path TEXT,
    path_docx TEXT,
    path_pdf TEXT,
    docx_status TEXT NOT NULL DEFAULT 'pending',
    pdf_status TEXT NOT NULL DEFAULT 'pending',
    export_error TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS speakers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    full_name TEXT NOT NULL,
    position TEXT NOT NULL DEFAULT '',
    project TEXT NOT NULL DEFAULT '',
    subordinates TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS speaker_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    speaker_id INTEGER NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
    file_name TEXT NOT NULL,
    file_path TEXT NOT NULL,
    mime_type TEXT NOT NULL DEFAULT '',
    duration_sec REAL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_speaker_samples_speaker ON speaker_samples(speaker_id, id);

CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    sources TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_created ON chat_messages(id);

CREATE TABLE IF NOT EXISTS glossary_projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    name_norm TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS glossary_terms (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER REFERENCES glossary_projects(id) ON DELETE CASCADE,
    canonical TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    aliases_json TEXT NOT NULL DEFAULT '[]',
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_glossary_terms_project ON glossary_terms(project_id, enabled);

CREATE TABLE IF NOT EXISTS glossary_backfill_jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    status TEXT NOT NULL DEFAULT 'queued',
    attempts INTEGER NOT NULL DEFAULT 0,
    stats_json TEXT NOT NULL DEFAULT '{}',
    error TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_glossary_backfill_meeting ON glossary_backfill_jobs(meeting_id);
CREATE INDEX IF NOT EXISTS idx_glossary_backfill_status ON glossary_backfill_jobs(status, id);
"""


SCHEMA_VERSION = 17
MIGRATIONS: list[tuple[int, str]] = [
    (
        4,
        """
        ALTER TABLE meetings ADD COLUMN participants_llm TEXT NOT NULL DEFAULT '[]';
        ALTER TABLE meetings ADD COLUMN participants_manual INTEGER NOT NULL DEFAULT 0;
        UPDATE meetings
        SET participants_llm=COALESCE(NULLIF(participants, ''), '[]'),
            participants_manual=CASE
                WHEN participants IS NOT NULL AND participants NOT IN ('', '[]') THEN 1
                ELSE 0
            END;
        """,
    ),
    (
        5,
        """
        ALTER TABLE meetings ADD COLUMN force_process INTEGER NOT NULL DEFAULT 0;
        """,
    ),
    (
        6,
        """
        ALTER TABLE meetings ADD COLUMN project TEXT NOT NULL DEFAULT '';
        ALTER TABLE meetings ADD COLUMN project_manual INTEGER NOT NULL DEFAULT 0;
        CREATE INDEX IF NOT EXISTS idx_meetings_project ON meetings(project);
        """,
    ),
    (
        7,
        """
        ALTER TABLE meetings ADD COLUMN needs_diarization INTEGER NOT NULL DEFAULT 0;
        """,
    ),
    (
        8,
        """
        ALTER TABLE reports ADD COLUMN path_docx TEXT;
        ALTER TABLE reports ADD COLUMN path_pdf TEXT;
        """,
    ),
    (
        9,
        """
        ALTER TABLE meetings ADD COLUMN speaker_names_manual TEXT NOT NULL DEFAULT '{}';
        UPDATE meetings SET speaker_names_manual=COALESCE(NULLIF(speaker_names, ''), '{}') WHERE speaker_names IS NOT NULL AND speaker_names <> '' AND speaker_names <> '{}';
        """,
    ),
    (
        10,
        """
        ALTER TABLE meetings ADD COLUMN processing_attempts INTEGER NOT NULL DEFAULT 0;
        ALTER TABLE meetings ADD COLUMN last_error_type TEXT NOT NULL DEFAULT '';
        ALTER TABLE meetings ADD COLUMN cpu_fallback INTEGER NOT NULL DEFAULT 0;
        """,
    ),
    (
        11,
        """
        ALTER TABLE reports ADD COLUMN docx_status TEXT NOT NULL DEFAULT 'pending';
        ALTER TABLE reports ADD COLUMN pdf_status TEXT NOT NULL DEFAULT 'pending';
        ALTER TABLE reports ADD COLUMN export_error TEXT NOT NULL DEFAULT '';
        ALTER TABLE reports ADD COLUMN updated_at TEXT;
        UPDATE reports SET docx_status=CASE WHEN path_docx IS NOT NULL AND path_docx<>'' THEN 'ok' ELSE 'pending' END;
        UPDATE reports SET pdf_status=CASE WHEN path_pdf IS NOT NULL AND path_pdf<>'' THEN 'ok' ELSE 'pending' END;
        UPDATE reports SET updated_at=created_at WHERE updated_at IS NULL OR updated_at='';
        """,
    ),
    (
        12,
        """
        ALTER TABLE meetings ADD COLUMN processing_token TEXT NOT NULL DEFAULT '';
        ALTER TABLE meetings ADD COLUMN resummary_token TEXT NOT NULL DEFAULT '';
        ALTER TABLE meetings ADD COLUMN diarization_token TEXT NOT NULL DEFAULT '';
        """,
    ),
    (
        13,
        """
        CREATE TABLE IF NOT EXISTS glossary_projects (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            name_norm TEXT NOT NULL UNIQUE,
            description TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS glossary_terms (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id INTEGER REFERENCES glossary_projects(id) ON DELETE CASCADE,
            canonical TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            aliases_json TEXT NOT NULL DEFAULT '[]',
            enabled INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_glossary_terms_project ON glossary_terms(project_id, enabled);
        """,
    ),
    (
        14,
        """
        ALTER TABLE segments ADD COLUMN text_raw TEXT;
        """,
    ),
    (
        15,
        """
        CREATE TABLE IF NOT EXISTS glossary_backfill_jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            meeting_id INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
            status TEXT NOT NULL DEFAULT 'queued',
            stats_json TEXT NOT NULL DEFAULT '{}',
            error TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            started_at TEXT,
            finished_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_glossary_backfill_meeting ON glossary_backfill_jobs(meeting_id);
        CREATE INDEX IF NOT EXISTS idx_glossary_backfill_status ON glossary_backfill_jobs(status, id);
        """,
    ),
    (
        16,
        """
        ALTER TABLE meetings ADD COLUMN glossary_applied_at TEXT;
        ALTER TABLE meetings ADD COLUMN glossary_rules_hash TEXT NOT NULL DEFAULT '';
        ALTER TABLE glossary_backfill_jobs ADD COLUMN error TEXT NOT NULL DEFAULT '';
        ALTER TABLE glossary_backfill_jobs ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0;
        ALTER TABLE glossary_backfill_jobs ADD COLUMN started_at TEXT;
        ALTER TABLE glossary_backfill_jobs ADD COLUMN finished_at TEXT;
        CREATE INDEX IF NOT EXISTS idx_glossary_backfill_status ON glossary_backfill_jobs(status, id);
        """,
    ),
    (
        17,
        """
        ALTER TABLE chunks ADD COLUMN embedding_model TEXT NOT NULL DEFAULT '';
        """,
    ),
]
_INITIALIZED: set[str] = set()


def init_db(config: dict[str, Any]) -> None:
    ensure_dirs(config)
    db_path = str(Path(config["db_path"]).expanduser().resolve())
    if db_path in _INITIALIZED:
        return
    lock_path = ROOT / ".db-init.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+", encoding="utf-8")
    secure_chmod(lock_path, 0o600)
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        if db_path in _INITIALIZED:
            return
        with connect(config) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"База создана более новой версией ({version} > {SCHEMA_VERSION})"
                )
            has_tables = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='meetings'"
            ).fetchone()
            if version == 0 and not has_tables:
                conn.executescript(SCHEMA)
                conn.execute(f"PRAGMA user_version = {int(SCHEMA_VERSION)}")
            else:
                if version == 0 and has_tables:
                    # R05: частичный bootstrap (таблицы есть, user_version=0) —
                    # сначала создаём недостающие таблицы из актуальной схемы.
                    conn.executescript(SCHEMA)
                for target, migration in MIGRATIONS:
                    if version < target:
                        for stmt in [s.strip() for s in migration.split(";") if s.strip()]:
                            try:
                                conn.execute(stmt)
                            except sqlite3.OperationalError as exc:
                                msg = str(exc).lower()
                                if "duplicate column name" in msg or "already exists" in msg:
                                    continue
                                # R05: при частичном bootstrap таблица могла отсутствовать;
                                # базовая схема уже применена выше/ниже.
                                if version == 0 and "no such table" in msg:
                                    continue
                                raise
                        conn.execute(f"PRAGMA user_version = {int(target)}")
                        version = target
                conn.executescript(SCHEMA)
                if version < SCHEMA_VERSION:
                    conn.execute(f"PRAGMA user_version = {int(SCHEMA_VERSION)}")
        _INITIALIZED.add(db_path)
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def _row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def _rows(rows: Iterable[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(row) for row in rows]


def _task_token_col(task: str) -> str:
    if task == "diarize":
        return "diarization_token"
    if task == "resummary":
        return "resummary_token"
    return "processing_token"


def task_token_matches(config: dict[str, Any], meeting_id: int, task: str, token: str | None) -> bool:
    if not token:
        return True  # backward compat for manual/internal calls
    col = _task_token_col(task)
    with connect(config) as conn:
        row = conn.execute(f"SELECT {col} AS tok FROM meetings WHERE id=?", (meeting_id,)).fetchone()
    if row is None:
        return False
    cur = str(row["tok"] or "")
    # Exact match only: empty DB token means no active owner, stale writer must not write.
    return cur == str(token)


def _log_stale_task(config: dict[str, Any], meeting_id: int, task: str, token: str | None, action: str) -> None:
    if not token:
        return
    try:
        logger.warning("stale_task_ignored meeting=%s task=%s action=%s token=%s", meeting_id, task, action, str(token)[:8])
    except Exception:
        pass
    try:
        from .monitoring import log_metrics  # lazy import to avoid cycles
        log_metrics(config, "stale_task_ignored", meeting_id=int(meeting_id), task=str(task), action=str(action), token=str(token)[:8])
    except Exception:
        pass


def guarded_task_update(config: dict[str, Any], meeting_id: int, task: str, token: str | None, action: str, query: str, vals: list[Any]) -> bool:
    """Execute an UPDATE with optional token guard and stale-task logging."""
    q = query
    v = list(vals)
    if token:
        col = _task_token_col(task)
        q += f" AND ({col}=? OR {col}='')"
        v.append(token)
    with connect(config) as conn:
        cur = conn.execute(q, tuple(v))
        ok = cur.rowcount > 0
    if not ok and token and not task_token_matches(config, meeting_id, task, token):
        _log_stale_task(config, meeting_id, task, token, action)
    return ok


def kv_set(config: dict[str, Any], key: str, value: str) -> None:
    with connect(config) as conn:
        conn.execute(
            "INSERT INTO kv(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )


def kv_get(config: dict[str, Any], key: str) -> str | None:
    with connect(config) as conn:
        row = conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
    return row["value"] if row else None


def kv_delete(config: dict[str, Any], key: str) -> None:
    with connect(config) as conn:
        conn.execute("DELETE FROM kv WHERE key=?", (key,))


def worker_status(config: dict[str, Any]) -> dict[str, Any]:
    with connect(config) as conn:
        rows = conn.execute(
            "SELECT key, value FROM kv WHERE key IN "
            "('worker_heartbeat','worker_state','worker_pid','last_scan',"
            "'worker_stage','worker_progress','worker_progress_at','worker_meeting_id','worker_last_done_id','worker_last_done_name','worker_last_error')"
        ).fetchall()
    data = {row["key"]: row["value"] for row in rows}
    try:
        progress = int(float(data.get("worker_progress") or 0))
    except (TypeError, ValueError):
        progress = 0
    return {
        "heartbeat": data.get("worker_heartbeat"),
        "state": data.get("worker_state", ""),
        "pid": data.get("worker_pid"),
        "last_scan": data.get("last_scan"),
        "stage": data.get("worker_stage", ""),
        "progress": max(0, min(100, progress)),
        "progress_at": data.get("worker_progress_at"),
        "meeting_id": data.get("worker_meeting_id"),
        "last_done_id": data.get("worker_last_done_id"),
        "last_done_name": data.get("worker_last_done_name", ""),
        "last_error": data.get("worker_last_error", ""),
    }


def has_fingerprint(config: dict[str, Any], source_fingerprint: str) -> bool:
    with connect(config) as conn:
        row = conn.execute(
            "SELECT 1 FROM meetings WHERE source_fingerprint=?",
            (source_fingerprint,),
        ).fetchone()
    return row is not None


def _project_from_rules(config: dict[str, Any], title: str, file_name: str) -> str:
    haystack = f"{title}\n{file_name}".casefold()
    for rule in config.get("project_rules", []) or []:
        name = str(rule.get("name") or "").strip()
        pattern = str(rule.get("pattern") or "").strip()
        if not name or not pattern:
            continue
        if pattern.casefold() in haystack:
            return name
    return ""


def insert_scanned(
    config: dict[str, Any],
    path: Path,
    source_fingerprint: str,
    size: int,
    mtime: float,
    title: str,
    meeting_date: str,
) -> int | None:
    created = now_iso()
    project = _project_from_rules(config, title, path.name)
    with connect(config) as conn:
        try:
            cursor = conn.execute(
                "INSERT INTO meetings("
                "source_path, source_fingerprint, file_name, file_size, file_mtime, "
                "title, meeting_date, project, project_manual, status, created_at, updated_at"
                ") VALUES(?, ?, ?, ?, ?, ?, ?, ?, 0, 'queued', ?, ?)",
                (
                    str(path.resolve()),
                    source_fingerprint,
                    path.name,
                    size,
                    mtime,
                    title,
                    meeting_date,
                    project,
                    created,
                    created,
                ),
            )
            return int(cursor.lastrowid)
        except sqlite3.IntegrityError:
            return None


def get_meeting(config: dict[str, Any], meeting_id: int) -> dict[str, Any] | None:
    with connect(config) as conn:
        row = conn.execute("SELECT * FROM meetings WHERE id=?", (meeting_id,)).fetchone()
    return _row(row)


def find_done_by_hash(
    config: dict[str, Any], file_hash: str, exclude_id: int
) -> dict[str, Any] | None:
    with connect(config) as conn:
        row = conn.execute(
            "SELECT * FROM meetings WHERE file_hash=? AND id<>? AND status='done' "
            "ORDER BY id LIMIT 1",
            (file_hash, exclude_id),
        ).fetchone()
    return _row(row)


def update_file_info(
    config: dict[str, Any], meeting_id: int, file_hash: str
) -> None:
    with connect(config) as conn:
        conn.execute(
            "UPDATE meetings SET file_hash=?, updated_at=? WHERE id=?",
            (file_hash, now_iso(), meeting_id),
        )


def claim_next_queued(config: dict[str, Any]) -> dict[str, Any] | None:
    conn = connect(config)
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT * FROM meetings WHERE status='queued' ORDER BY created_at, id LIMIT 1"
        ).fetchone()
        if row is None:
            conn.commit()
            return None
        now = now_iso()
        token = secrets.token_hex(16)
        conn.execute(
            "UPDATE meetings SET status='processing', error=NULL, started_at=?, updated_at=?, "
            "processing_attempts=COALESCE(processing_attempts,0)+1, processing_token=? "
            "WHERE id=?",
            (now, now, token, row["id"]),
        )
        conn.commit()
        result = dict(row)
        result["status"] = "processing"
        result["processing_attempts"] = int(row["processing_attempts"] or 0) + 1
        result["processing_token"] = token
        return result
    finally:
        conn.close()


def claim_resummary(config: dict[str, Any]) -> dict[str, Any] | None:
    conn = connect(config)
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT * FROM meetings WHERE needs_resummary=1 AND status='done' "
            "ORDER BY updated_at, id LIMIT 1"
        ).fetchone()
        if row is None:
            conn.commit()
            return None
        token = secrets.token_hex(16)
        conn.execute(
            "UPDATE meetings SET needs_resummary=2, error=NULL, updated_at=?, resummary_token=? WHERE id=?",
            (now_iso(), token, row["id"]),
        )
        conn.commit()
        result = dict(row)
        result["needs_resummary"] = 2
        result["resummary_token"] = token
        return result
    finally:
        conn.close()


def finish_resummary(config: dict[str, Any], meeting_id: int, task_token: str | None = None) -> bool:
    return guarded_task_update(
        config, meeting_id, 'resummary', task_token, 'finish_resummary',
        "UPDATE meetings SET needs_resummary=0, resummary_token='', updated_at=? WHERE id=?",
        [now_iso(), meeting_id],
    )


def recover_processing(config: dict[str, Any]) -> int:
    with connect(config) as conn:
        cursor = conn.execute(
            "UPDATE meetings SET status='queued', error='Обработка была прервана, запущена заново', "
            "processing_token='', updated_at=? WHERE status='processing'",
            (now_iso(),),
        )
        conn.execute(
            "UPDATE meetings SET needs_resummary=1, resummary_token='', updated_at=? "
            "WHERE needs_resummary=2 AND status='done'",
            (now_iso(),),
        )
        # Safety: if GPU diarization was inflight or CUDA is blocked, do not auto-requeue.
        inflight = None
        row = conn.execute("SELECT value FROM kv WHERE key='diarization_gpu_inflight'").fetchone()
        if row:
            inflight = row[0]
        blocked = conn.execute("SELECT 1 FROM kv WHERE key='diarization_cuda_blocked'").fetchone() is not None
        if inflight or blocked:
            conn.execute(
                "UPDATE meetings SET needs_diarization=0, diarization_token='', "
                "needs_resummary=CASE WHEN needs_resummary=0 THEN 1 ELSE needs_resummary END, "
                "error=CASE WHEN COALESCE(error,'')='' THEN ? ELSE error END, updated_at=? "
                "WHERE needs_diarization=2 AND status='done'",
                ("Диаризация CUDA заблокирована после предыдущего сбоя/hang; запустите вручную на CPU.", now_iso()),
            )
        else:
            conn.execute(
                "UPDATE meetings SET needs_diarization=1, diarization_token='', updated_at=? "
                "WHERE needs_diarization=2 AND status='done'",
                (now_iso(),),
            )
        # glossary backfill jobs: зависший processing -> queued
        conn.execute(
            "UPDATE glossary_backfill_jobs SET status='queued', error='Backfill был прерван, запущен заново', updated_at=? WHERE status='processing'",
            (now_iso(),),
        )
        return int(cursor.rowcount)


def replace_meeting_artifacts(
    config: dict[str, Any],
    meeting_id: int,
    segments: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    transcript: str,
    *,
    speaker_names: dict[str, str] | None = None,
    duration: float | None = None,
    language: str | None = None,
    needs_diarization: int | None = None,
    needs_resummary: int | None = None,
    error: str | None = None,
    clear_error: bool = False,
    task_token: str | None = None,
    task: str = "process",
    expected_updated_at: str | None = None,
    glossary_applied_at: str | None = None,
    glossary_rules_hash: str | None = None,
) -> bool:
    with connect(config) as conn:
        where = "id=?"
        vals_guard: list[Any] = [meeting_id]
        if task_token:
            col = _task_token_col(task)
            where += f" AND {col}=?"
            vals_guard.append(task_token)
        if expected_updated_at is not None:
            # Optimistic lock: строка не должна меняться между чтением и записью
            # (гонка ручного backfill с claim задачи воркером).
            where += " AND updated_at=?"
            vals_guard.append(expected_updated_at)
        row = conn.execute(f"SELECT id FROM meetings WHERE {where}", tuple(vals_guard)).fetchone()
        if row is None:
            return False
        conn.execute("DELETE FROM segments WHERE meeting_id=?", (meeting_id,))
        conn.execute("DELETE FROM chunks WHERE meeting_id=?", (meeting_id,))
        conn.executemany(
            "INSERT INTO segments(meeting_id, start_sec, end_sec, speaker, text, text_raw) VALUES(?,?,?,?,?,?)",
            [
                (
                    meeting_id,
                    float(segment.get("start", segment.get("start_sec", 0.0))),
                    float(segment.get("end", segment.get("end_sec", 0.0))),
                    segment.get("speaker") or "",
                    segment.get("text", ""),
                    segment.get("text_raw"),
                )
                for segment in segments
            ],
        )
        conn.executemany(
            "INSERT INTO chunks(meeting_id, start_sec, end_sec, speaker, text, embedding, embedding_model) VALUES(?,?,?,?,?,?,?)",
            [
                (
                    meeting_id,
                    float(chunk.get("start", chunk.get("start_sec", 0.0))),
                    float(chunk.get("end", chunk.get("end_sec", 0.0))),
                    chunk.get("speaker") or "",
                    chunk.get("text", ""),
                    chunk.get("embedding"),
                    str(chunk.get("embedding_model") or (config.get("embedding_model") if chunk.get("embedding") else "") or ""),
                )
                for chunk in chunks
            ],
        )
        sets = ["transcript=?", "updated_at=?"]
        vals: list[Any] = [transcript, now_iso()]
        if speaker_names is not None:
            sets.append("speaker_names=?"); vals.append(json.dumps(speaker_names, ensure_ascii=False))
        if duration is not None:
            sets.append("duration_sec=?"); vals.append(duration)
        if language is not None:
            sets.append("language=?"); vals.append(language)
        if needs_diarization is not None:
            sets.append("needs_diarization=?"); vals.append(int(needs_diarization))
            if int(needs_diarization) != 2:
                sets.append("diarization_token=?"); vals.append("")
        if needs_resummary is not None:
            sets.append("needs_resummary=?"); vals.append(int(needs_resummary))
            if int(needs_resummary) != 2:
                sets.append("resummary_token=?"); vals.append("")
        if clear_error:
            sets.append("error=NULL")
        elif error is not None:
            sets.append("error=?"); vals.append(str(error)[:5000])
        if glossary_applied_at is not None:
            sets.append("glossary_applied_at=?"); vals.append(glossary_applied_at)
        if glossary_rules_hash is not None:
            sets.append("glossary_rules_hash=?"); vals.append(str(glossary_rules_hash))
        vals.append(meeting_id)
        where_upd = "id=?"
        if task_token:
            col = _task_token_col(task)
            where_upd += f" AND {col}=?"
            vals.append(task_token)
        if expected_updated_at is not None:
            where_upd += " AND updated_at=?"
            vals.append(expected_updated_at)
        cur = conn.execute(f"UPDATE meetings SET {', '.join(sets)} WHERE {where_upd}", vals)
        ok = cur.rowcount > 0
        if not ok:
            # Откатываем удаление/вставку артефактов: запись не прошла по guard'у.
            conn.rollback()
    if not ok and task_token and not task_token_matches(config, meeting_id, task, task_token):
        _log_stale_task(config, meeting_id, task, task_token, 'replace_meeting_artifacts')
    return ok


def save_transcription(
    config: dict[str, Any],
    meeting_id: int,
    segments: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    transcript: str,
    duration_sec: float,
    language: str,
    task_token: str | None = None,
    task: str = "process",
) -> bool:
    return replace_meeting_artifacts(
        config, meeting_id, segments, chunks, transcript, duration=duration_sec, language=language,
        task_token=task_token, task=task,
    )


def save_summary(
    config: dict[str, Any],
    meeting_id: int,
    summary_markdown: str,
    decisions: list[str],
    tasks: list[str],
    participants: list[str],
    error: str | None = None,
    task_token: str | None = None,
    task: str = "process",
) -> bool:
    with connect(config) as conn:
        row = conn.execute(
            "SELECT participants, participants_manual FROM meetings WHERE id=?",
            (meeting_id,),
        ).fetchone()
        if row is None:
            return False
        participants_manual = bool(row["participants_manual"]) if row is not None else False
        current_participants = row["participants"] if row is not None else "[]"
        where = "id=?"
        vals: list[Any] = [
            summary_markdown,
            json.dumps(decisions, ensure_ascii=False),
            json.dumps(tasks, ensure_ascii=False),
            current_participants if participants_manual else json.dumps(participants, ensure_ascii=False),
            json.dumps(participants, ensure_ascii=False),
            1 if participants_manual else 0,
            error,
            now_iso(),
            meeting_id,
        ]
        if task_token:
            col = _task_token_col(task)
            where += f" AND {col}=?"
            vals.append(task_token)
        cur = conn.execute(
            "UPDATE meetings SET summary=?, decisions=?, tasks=?, participants=?, participants_llm=?, "
            f"participants_manual=?, error=?, updated_at=? WHERE {where}",
            tuple(vals),
        )
        ok = cur.rowcount > 0
    if not ok and task_token and not task_token_matches(config, meeting_id, task, task_token):
        _log_stale_task(config, meeting_id, task, task_token, 'save_summary')
    return ok


def finish_meeting(
    config: dict[str, Any],
    meeting_id: int,
    markdown_path: str,
    error: str | None = None,
    task_token: str | None = None,
) -> bool:
    lib_root = config.get("library_dir") or (ROOT / "library")
    if markdown_path and not _path_under_root(markdown_path, lib_root):
        logger.warning("finish_meeting rejected outside library_dir meeting=%s path=%s", meeting_id, markdown_path)
        return False
    with connect(config) as conn:
        where = "id=? AND status IN ('processing', 'done')"
        vals: list[Any] = [markdown_path, error, now_iso(), now_iso(), meeting_id]
        if task_token:
            where += " AND processing_token=?"
            vals.append(task_token)
        cursor = conn.execute(
            "UPDATE meetings SET status='done', markdown_path=?, error=?, finished_at=?, "
            "needs_resummary=0, force_process=0, processing_token='', updated_at=? WHERE " + where,
            tuple(vals),
        )
        ok = cursor.rowcount > 0
    if not ok and task_token and not task_token_matches(config, meeting_id, 'process', task_token):
        _log_stale_task(config, meeting_id, 'process', task_token, 'finish_meeting')
    return ok


def mark_duplicate(config: dict[str, Any], meeting_id: int, message: str, task_token: str | None = None) -> bool:
    with connect(config) as conn:
        where = "id=? AND status='processing'"
        vals: list[Any] = [message, now_iso(), now_iso(), meeting_id]
        if task_token:
            where += " AND processing_token=?"
            vals.append(task_token)
        cursor = conn.execute(
            "UPDATE meetings SET status='duplicate', error=?, finished_at=?, "
            "needs_resummary=0, processing_token='', updated_at=? WHERE " + where,
            tuple(vals),
        )
        ok = cursor.rowcount > 0
    if not ok and task_token and not task_token_matches(config, meeting_id, 'process', task_token):
        _log_stale_task(config, meeting_id, 'process', task_token, 'mark_duplicate')
    return ok


def fail_meeting(config: dict[str, Any], meeting_id: int, error: str, error_type: str = "", task_token: str | None = None) -> bool:
    with connect(config) as conn:
        where = "id=? AND status='processing'"
        vals: list[Any] = [error[:5000], (error_type or "")[:120], now_iso(), now_iso(), meeting_id]
        if task_token:
            where += " AND processing_token=?"
            vals.append(task_token)
        cursor = conn.execute(
            "UPDATE meetings SET status='error', error=?, last_error_type=?, finished_at=?, "
            "needs_resummary=0, needs_diarization=0, processing_token='', updated_at=? WHERE " + where,
            tuple(vals),
        )
        ok = cursor.rowcount > 0
    if not ok and task_token and not task_token_matches(config, meeting_id, 'process', task_token):
        _log_stale_task(config, meeting_id, 'process', task_token, 'fail_meeting')
    return ok


def _path_under_root(path: str | Path, root: str | Path) -> bool:
    try:
        p = Path(path).expanduser().resolve()
        r = Path(root).expanduser().resolve()
        return p.is_relative_to(r)
    except Exception:
        return False


def set_markdown_path(config: dict[str, Any], meeting_id: int, path: str, task_token: str | None = None, task: str = "process") -> bool:
    lib_root = config.get("library_dir") or (ROOT / "library")
    if path and not _path_under_root(path, lib_root):
        logger.warning("set_markdown_path rejected outside library_dir meeting=%s path=%s", meeting_id, path)
        return False
    return guarded_task_update(
        config, meeting_id, task, task_token, 'set_markdown_path',
        "UPDATE meetings SET markdown_path=?, updated_at=? WHERE id=?",
        [path, now_iso(), meeting_id],
    )


def set_retry(config: dict[str, Any], meeting_id: int) -> bool:
    with connect(config) as conn:
        row = conn.execute(
            "SELECT status, needs_resummary, needs_diarization FROM meetings WHERE id=?", (meeting_id,)
        ).fetchone()
        if row is None:
            return False
        if int(row["needs_resummary"] or 0) != 0 or int(row["needs_diarization"] or 0) != 0:
            return False
        clear_hash = 1 if row["status"] == "duplicate" else 0
        force_process = 1 if row["status"] == "duplicate" else 0
        cursor = conn.execute(
            "UPDATE meetings SET status='queued', error=NULL, needs_resummary=0, needs_diarization=0, force_process=?, "
            "file_hash=CASE WHEN ? THEN NULL ELSE file_hash END, "
            "started_at=NULL, finished_at=NULL, updated_at=? "
            "WHERE id=? AND status IN ('done','error','duplicate') AND needs_resummary=0 AND needs_diarization=0",
            (force_process, clear_hash, now_iso(), meeting_id),
        )
        return cursor.rowcount > 0


def set_needs_resummary(config: dict[str, Any], meeting_id: int) -> bool:
    with connect(config) as conn:
        cursor = conn.execute(
            "UPDATE meetings SET needs_resummary=1, updated_at=? "
            "WHERE id=? AND status='done' AND needs_resummary=0",
            (now_iso(), meeting_id),
        )
        return cursor.rowcount > 0


def set_needs_diarization(config: dict[str, Any], meeting_id: int) -> bool:
    with connect(config) as conn:
        cursor = conn.execute(
            "UPDATE meetings SET needs_diarization=1, updated_at=? "
            "WHERE id=? AND status='done' AND needs_resummary=0 AND needs_diarization=0",
            (now_iso(), meeting_id),
        )
        return cursor.rowcount > 0


def claim_diarization(config: dict[str, Any]) -> dict[str, Any] | None:
    conn = connect(config)
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT * FROM meetings WHERE needs_diarization=1 AND needs_resummary=0 AND status='done' "
            "ORDER BY updated_at, id LIMIT 1"
        ).fetchone()
        if row is None:
            conn.commit()
            return None
        token = secrets.token_hex(16)
        conn.execute(
            "UPDATE meetings SET needs_diarization=2, error=NULL, updated_at=?, diarization_token=?, processing_attempts=COALESCE(processing_attempts,0)+1 WHERE id=?",
            (now_iso(), token, row["id"]),
        )
        conn.commit()
        result = dict(row)
        result["needs_diarization"] = 2
        result["diarization_token"] = token
        return result
    finally:
        conn.close()


def fail_diarization(
    config: dict[str, Any],
    meeting_id: int,
    error: str,
    token: str | None = None,
) -> bool:
    """Терминальный сбой диаризации: снять клейм и поставить пересборку конспекта.

    needs_resummary ставится в той же транзакции, чтобы placeholder-конспект
    не остался навсегда (см. process_meeting с diarization_deferred).
    """
    with connect(config) as conn:
        cursor = conn.execute(
            "UPDATE meetings SET needs_diarization=0, diarization_token='', error=?, "
            "needs_resummary=CASE WHEN status='done' AND needs_resummary=0 THEN 1 ELSE needs_resummary END, "
            "updated_at=? WHERE id=? AND status='done' AND (diarization_token=? OR diarization_token='')",
            (str(error)[:5000], now_iso(), meeting_id, token or ""),
        )
        return cursor.rowcount > 0


def list_meetings(
    config: dict[str, Any],
    statuses: list[str] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    project: str | None = None,
    limit: int = 500,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if statuses:
        clauses.append("status IN (" + ",".join("?" for _ in statuses) + ")")
        params.extend(statuses)
    if date_from:
        clauses.append("meeting_date >= ?")
        params.append(date_from)
    if date_to:
        clauses.append("meeting_date <= ?")
        params.append(date_to)
    if project is not None:
        if project == "":
            clauses.append("(project IS NULL OR project='')")
        else:
            clauses.append("project=?")
            params.append(project)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    params.append(limit)
    with connect(config) as conn:
        rows = conn.execute(
            "SELECT * FROM meetings"
            + where
            + " ORDER BY COALESCE(meeting_date, created_at) DESC, id DESC LIMIT ?",
            params,
        ).fetchall()
    return _rows(rows)


def list_done_with_errors(config: dict[str, Any], limit: int = 200) -> list[dict[str, Any]]:
    with connect(config) as conn:
        rows = conn.execute(
            "SELECT * FROM meetings WHERE status='done' AND COALESCE(error,'')<>'' ORDER BY updated_at DESC, id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [dict(r) for r in rows]


def list_diarization_queue(config: dict[str, Any], limit: int = 200) -> list[dict[str, Any]]:
    with connect(config) as conn:
        rows = conn.execute(
            "SELECT * FROM meetings WHERE status='done' AND needs_diarization IN (1,2) ORDER BY updated_at DESC, id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [dict(r) for r in rows]


def list_resummary_queue(config: dict[str, Any], limit: int = 200) -> list[dict[str, Any]]:
    with connect(config) as conn:
        rows = conn.execute(
            "SELECT * FROM meetings WHERE status='done' AND needs_resummary IN (1,2) ORDER BY updated_at DESC, id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [dict(r) for r in rows]


def list_projects(config: dict[str, Any]) -> list[str]:
    with connect(config) as conn:
        rows = conn.execute(
            "SELECT DISTINCT project FROM meetings WHERE project<>'' ORDER BY project COLLATE NOCASE"
        ).fetchall()
    return [str(r["project"]) for r in rows if r["project"]]


def find_meetings(config: dict[str, Any], query: str, limit: int = 50, project: str | None = None) -> list[dict[str, Any]]:
    terms = _fts_terms(query)
    results: list[dict[str, Any]] = []
    seen: set[int] = set()
    project_clause = ""
    project_vals: list[Any] = []
    if project is not None:
        project_clause = " AND COALESCE(m.project,'') = ?"
        project_vals = [project]
    if terms:
        match = " OR ".join(f'"{term}"*' for term in terms)
        with connect(config) as conn:
            rows = conn.execute(
                "SELECT m.* FROM chunks_fts "
                "JOIN chunks c ON c.id=chunks_fts.rowid "
                "JOIN meetings m ON m.id=c.meeting_id "
                "WHERE chunks_fts MATCH ? AND m.status='done'" + project_clause + " "
                "ORDER BY bm25(chunks_fts) LIMIT ?",
                (match, *project_vals, max(limit * 5, 50)),
            ).fetchall()
        for row in rows:
            data = dict(row)
            if data["id"] in seen:
                continue
            results.append(data)
            seen.add(data["id"])
            if len(results) >= limit:
                break
    needle = query.casefold().strip()
    if needle:
        with connect(config) as conn:
            p_clause = ""
            p_vals: list[Any] = []
            if project is not None:
                p_clause = " AND COALESCE(project,'') = ?"
                p_vals = [project]
            rows = conn.execute(
                "SELECT * FROM meetings WHERE status='done'" + p_clause + " "
                "ORDER BY COALESCE(meeting_date, created_at) DESC, id DESC LIMIT ?",
                (*p_vals, max(limit * 10, 200)),
            ).fetchall()
        for row in rows:
            data = dict(row)
            if data["id"] in seen:
                continue
            if needle in (data.get("title") or "").casefold():
                results.append(data)
                seen.add(data["id"])
                if len(results) >= limit:
                    break
    return results[:limit]


def get_segments(config: dict[str, Any], meeting_id: int) -> list[dict[str, Any]]:
    with connect(config) as conn:
        rows = conn.execute(
            "SELECT * FROM segments WHERE meeting_id=? ORDER BY start_sec, id",
            (meeting_id,),
        ).fetchall()
    return _rows(rows)


def get_segment_speakers(config: dict[str, Any], meeting_id: int) -> list[str]:
    with connect(config) as conn:
        rows = conn.execute(
            "SELECT DISTINCT speaker FROM segments WHERE meeting_id=? AND speaker<>'' "
            "ORDER BY speaker",
            (meeting_id,),
        ).fetchall()
    return [row["speaker"] for row in rows]


def merge_speaker_names(manual: dict[str, str] | None, auto: dict[str, str] | None) -> dict[str, str]:
    out = {str(k): str(v).strip() for k, v in (auto or {}).items() if str(v).strip()}
    for k, v in (manual or {}).items():
        val = str(v).strip()
        if val:
            out[str(k)] = val
    return out


def update_speaker_names(config: dict[str, Any], meeting_id: int, speaker_names: dict[str, str]) -> None:
    with connect(config) as conn:
        row = conn.execute("SELECT speaker_names_manual FROM meetings WHERE id=?", (meeting_id,)).fetchone()
        manual = {}
        if row is not None:
            try:
                manual = json.loads(row["speaker_names_manual"] or "{}")
            except Exception:
                manual = {}
        merged = merge_speaker_names(manual, speaker_names)
        conn.execute(
            "UPDATE meetings SET speaker_names=?, updated_at=? WHERE id=?",
            (json.dumps(merged, ensure_ascii=False), now_iso(), meeting_id),
        )


def update_metadata(
    config: dict[str, Any],
    meeting_id: int,
    title: str,
    meeting_date: str,
    participants: list[str],
    speaker_names: dict[str, str],
    project: str | None = None,
    project_manual: bool | None = None,
    participants_manual: bool | None = None,
    expected_updated_at: str | None = None,
) -> bool:
    with connect(config) as conn:
        row = conn.execute(
            "SELECT project, project_manual, file_name, title, participants, participants_manual, speaker_names_manual, updated_at "
            "FROM meetings WHERE id=?",
            (meeting_id,),
        ).fetchone()
        if row is None:
            return False
        if expected_updated_at and str(row["updated_at"] or "") != str(expected_updated_at):
            return False
        if project is None:
            new_project = row["project"] or ""
            new_manual = int(row["project_manual"] or 0)
        else:
            new_project = project.strip()
            new_manual = 1 if project_manual else 0
            if not new_manual:
                auto = _project_from_rules(config, title or row["title"] or "", row["file_name"] or "")
                new_project = auto
        if participants_manual is None:
            try:
                old_participants = json.loads(row["participants"] or "[]")
            except Exception:
                old_participants = []
            new_participants_manual = 1 if list(participants) != list(old_participants) else int(row["participants_manual"] or 0)
        else:
            new_participants_manual = 1 if participants_manual else 0
        manual_map = {str(k): str(v).strip() for k, v in (speaker_names or {}).items() if str(v).strip()}
        cursor = conn.execute(
            "UPDATE meetings SET title=?, meeting_date=?, participants=?, participants_manual=?, "
            "project=?, project_manual=?, speaker_names=?, speaker_names_manual=?, updated_at=? "
            "WHERE id=? AND status='done' AND needs_resummary=0 AND needs_diarization=0 AND updated_at=?",
            (
                title,
                meeting_date,
                json.dumps(participants, ensure_ascii=False),
                new_participants_manual,
                new_project,
                new_manual,
                json.dumps(manual_map, ensure_ascii=False),
                json.dumps(manual_map, ensure_ascii=False),
                now_iso(),
                meeting_id,
                row["updated_at"],
            ),
        )
        return cursor.rowcount > 0


def apply_project_rules(config: dict[str, Any]) -> int:
    rules = config.get("project_rules", []) or []
    with connect(config) as conn:
        rows = conn.execute(
            "SELECT id, title, file_name, project, project_manual FROM meetings WHERE project_manual=0"
        ).fetchall()
        updated = 0
        for row in rows:
            new_project = _project_from_rules(config, row["title"] or "", row["file_name"] or "")
            if (row["project"] or "") != new_project:
                conn.execute(
                    "UPDATE meetings SET project=?, updated_at=? WHERE id=?",
                    (new_project, now_iso(), row["id"]),
                )
                updated += 1
        return updated


STOPWORDS = {
    "что", "как", "где", "когда", "кто", "чем", "это", "для", "или", "при",
    "без", "над", "под", "про", "все", "всё", "его", "она", "они", "оно",
    "the", "and", "for", "with", "from", "that", "this",
}


FTS_OPERATORS = {"and", "or", "not", "near"}


def _fts_terms(query: str) -> list[str]:
    terms = [
        term
        for term in re.findall(r"[^\W_]+", query, flags=re.UNICODE)
        if term.casefold() not in FTS_OPERATORS
    ]
    filtered = [
        term
        for term in terms
        if len(term) >= 3 and term.casefold() not in STOPWORDS
    ]
    return (filtered or terms)[:16]


def search_chunks(
    config: dict[str, Any],
    query: str,
    limit: int = 8,
    meeting_id: int | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> list[dict[str, Any]]:
    terms = _fts_terms(query)
    if not terms:
        return []
    match = " OR ".join(f'"{term}"*' for term in terms)
    clauses = ["chunks_fts MATCH ?", "m.status='done'"]
    params: list[Any] = [match]
    if meeting_id is not None:
        clauses.append("c.meeting_id=?")
        params.append(meeting_id)
    if date_from:
        clauses.append("m.meeting_date >= ?")
        params.append(date_from)
    if date_to:
        clauses.append("m.meeting_date <= ?")
        params.append(date_to)
    params.append(limit)
    sql = (
        "SELECT c.id, c.meeting_id, c.start_sec, c.end_sec, c.speaker, c.text, "
        "snippet(chunks_fts, 0, '[', ']', '…', 28) AS snippet, "
        "m.title, m.meeting_date "
        "FROM chunks_fts JOIN chunks c ON c.id=chunks_fts.rowid "
        "JOIN meetings m ON m.id=c.meeting_id "
        "WHERE " + " AND ".join(clauses) + " "
        "ORDER BY bm25(chunks_fts) LIMIT ?"
    )
    with connect(config) as conn:
        rows = conn.execute(sql, params).fetchall()
    return _rows(rows)


def get_chunks_for_period(
    config: dict[str, Any],
    date_from: str | None,
    date_to: str | None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    clauses = ["m.status='done'"]
    params: list[Any] = []
    if date_from:
        clauses.append("m.meeting_date >= ?")
        params.append(date_from)
    if date_to:
        clauses.append("m.meeting_date <= ?")
        params.append(date_to)
    params.append(limit)
    sql = (
        "WITH ranked AS ("
        "SELECT c.id, c.meeting_id, c.start_sec, c.end_sec, c.speaker, c.text, "
        "m.title, m.meeting_date, "
        "ROW_NUMBER() OVER (PARTITION BY c.meeting_id ORDER BY c.start_sec, c.id) AS rn "
        "FROM chunks c JOIN meetings m ON m.id=c.meeting_id "
        "WHERE " + " AND ".join(clauses) + " "
        ") SELECT id, meeting_id, start_sec, end_sec, speaker, text, title, meeting_date "
        "FROM ranked ORDER BY COALESCE(meeting_date, '') DESC, rn LIMIT ?"
    )
    with connect(config) as conn:
        rows = conn.execute(sql, params).fetchall()
    return _rows(rows)


def get_meeting_chunks(config: dict[str, Any], meeting_id: int) -> list[dict[str, Any]]:
    with connect(config) as conn:
        rows = conn.execute(
            "SELECT id, meeting_id, start_sec, end_sec, speaker, text, embedding, embedding_model "
            "FROM chunks WHERE meeting_id=? ORDER BY start_sec, id",
            (int(meeting_id),),
        ).fetchall()
    return _rows(rows)


def update_chunk_embedding(config: dict[str, Any], chunk_id: int, embedding: str, embedding_model: str) -> None:
    with connect(config) as conn:
        conn.execute(
            "UPDATE chunks SET embedding=?, embedding_model=? WHERE id=?",
            (embedding, str(embedding_model or ""), int(chunk_id)),
        )


def clear_incompatible_embeddings(config: dict[str, Any], embedding_model: str) -> int:
    with connect(config) as conn:
        cur = conn.execute(
            "UPDATE chunks SET embedding=NULL, embedding_model='' WHERE embedding IS NOT NULL AND embedding<>'' AND embedding_model<>? ",
            (str(embedding_model or ""),),
        )
        return cur.rowcount


def get_chunks_with_embeddings(
    config: dict[str, Any],
    limit: int = 20000,
    date_from: str | None = None,
    date_to: str | None = None,
    embedding_model: str | None = None,
) -> list[dict[str, Any]]:
    clauses = ["m.status='done'", "c.embedding IS NOT NULL", "c.embedding<>''"]
    params: list[Any] = []
    model = embedding_model if embedding_model is not None else str(config.get("embedding_model") or "")
    if model:
        # R20: не смешиваем векторы от разных моделей; пустой embedding_model = legacy.
        clauses.append("(c.embedding_model = ? OR c.embedding_model = '')")
        params.append(model)
    if date_from:
        clauses.append("m.meeting_date >= ?")
        params.append(date_from)
    if date_to:
        clauses.append("m.meeting_date <= ?")
        params.append(date_to)
    params.append(limit)
    with connect(config) as conn:
        rows = conn.execute(
            "SELECT c.id, c.meeting_id, c.start_sec, c.end_sec, c.speaker, c.text, "
            "c.embedding, m.title, m.meeting_date "
            "FROM chunks c JOIN meetings m ON m.id=c.meeting_id "
            "WHERE " + " AND ".join(clauses) + " "
            "ORDER BY c.id DESC LIMIT ?",
            params,
        ).fetchall()
    return _rows(rows)


def save_chunk_embeddings(
    config: dict[str, Any], meeting_id: int, chunks: list[dict[str, Any]]
) -> None:
    model = str(config.get("embedding_model") or "")
    with connect(config) as conn:
        for chunk in chunks:
            embedding = chunk.get("embedding")
            if not embedding:
                continue
            conn.execute(
                "UPDATE chunks SET embedding=?, embedding_model=? WHERE meeting_id=? AND start_sec=? "
                "AND end_sec=? AND text=?",
                (
                    embedding,
                    model,
                    meeting_id,
                    float(chunk["start"]),
                    float(chunk["end"]),
                    chunk["text"],
                ),
            )


def speaker_samples_dir(config: dict[str, Any]) -> Path:
    path = Path(config["library_dir"]).expanduser() / "speaker_samples"
    path.mkdir(parents=True, exist_ok=True)
    secure_chmod(path, 0o700)
    return path


def list_speakers(config: dict[str, Any]) -> list[dict[str, Any]]:
    with connect(config) as conn:
        rows = conn.execute(
            "SELECT s.*, COUNT(ss.id) AS sample_count "
            "FROM speakers s LEFT JOIN speaker_samples ss ON ss.speaker_id=s.id "
            "GROUP BY s.id ORDER BY s.full_name COLLATE NOCASE, s.id"
        ).fetchall()
    return _rows(rows)


def get_speaker(config: dict[str, Any], speaker_id: int) -> dict[str, Any] | None:
    with connect(config) as conn:
        row = conn.execute("SELECT * FROM speakers WHERE id=?", (speaker_id,)).fetchone()
    return _row(row)


def create_speaker(
    config: dict[str, Any],
    full_name: str,
    position: str = "",
    project: str = "",
    subordinates: str = "",
    notes: str = "",
) -> int:
    now = now_iso()
    with connect(config) as conn:
        cur = conn.execute(
            "INSERT INTO speakers(full_name, position, project, subordinates, notes, created_at, updated_at) "
            "VALUES(?,?,?,?,?,?,?)",
            (full_name.strip(), position.strip(), project.strip(), subordinates.strip(), notes.strip(), now, now),
        )
        return int(cur.lastrowid)


def update_speaker(
    config: dict[str, Any],
    speaker_id: int,
    full_name: str,
    position: str = "",
    project: str = "",
    subordinates: str = "",
    notes: str = "",
) -> bool:
    with connect(config) as conn:
        cur = conn.execute(
            "UPDATE speakers SET full_name=?, position=?, project=?, subordinates=?, notes=?, updated_at=? WHERE id=?",
            (full_name.strip(), position.strip(), project.strip(), subordinates.strip(), notes.strip(), now_iso(), speaker_id),
        )
        return cur.rowcount > 0


def delete_speaker(config: dict[str, Any], speaker_id: int) -> list[str]:
    with connect(config) as conn:
        rows = conn.execute("SELECT file_path FROM speaker_samples WHERE speaker_id=?", (speaker_id,)).fetchall()
        paths = [str(r["file_path"]) for r in rows]
        conn.execute("DELETE FROM speakers WHERE id=?", (speaker_id,))
    return paths


def list_speaker_samples(config: dict[str, Any], speaker_id: int) -> list[dict[str, Any]]:
    with connect(config) as conn:
        rows = conn.execute(
            "SELECT * FROM speaker_samples WHERE speaker_id=? ORDER BY id DESC",
            (speaker_id,),
        ).fetchall()
    return _rows(rows)


def add_speaker_sample(
    config: dict[str, Any],
    speaker_id: int,
    file_name: str,
    file_path: str,
    mime_type: str = "",
    duration_sec: float | None = None,
) -> int:
    with connect(config) as conn:
        cur = conn.execute(
            "INSERT INTO speaker_samples(speaker_id, file_name, file_path, mime_type, duration_sec, created_at) "
            "VALUES(?,?,?,?,?,?)",
            (speaker_id, file_name, file_path, mime_type, duration_sec, now_iso()),
        )
        return int(cur.lastrowid)


def delete_speaker_sample(config: dict[str, Any], sample_id: int) -> str | None:
    with connect(config) as conn:
        row = conn.execute("SELECT file_path FROM speaker_samples WHERE id=?", (sample_id,)).fetchone()
        if row is None:
            return None
        conn.execute("DELETE FROM speaker_samples WHERE id=?", (sample_id,))
        return str(row["file_path"])


def merge_speakers(config: dict[str, Any], source_speaker_id: int, target_speaker_id: int) -> dict[str, Any]:
    """Move samples from source speaker into target speaker and delete source.

    Target must have manually set FIO (not auto-created "Новый спикер...").
    DB changes committed before filesystem remap; file errors are logged/returned.
    """
    if int(source_speaker_id) == int(target_speaker_id):
        raise ValueError("Нельзя объединить спикера с самим собой")
    src = get_speaker(config, int(source_speaker_id))
    tgt = get_speaker(config, int(target_speaker_id))
    if src is None or tgt is None:
        raise ValueError("Спикер не найден")
    tgt_name = str(tgt.get("full_name") or "").strip()
    if not tgt_name or tgt_name.lower().startswith("новый спикер"):
        raise ValueError("Целевой спикер должен иметь вручную указанное ФИО")

    file_errors: list[str] = []
    sample_moves: list[tuple[Path, Path, int]] = []
    markdown_remaps: list[tuple[Path, int]] = []
    moved_samples = 0
    affected_meeting_ids: list[int] = []
    src_name = str(src.get("full_name") or "").strip()

    with connect(config) as conn:
        src_samples = conn.execute(
            "SELECT id, file_path FROM speaker_samples WHERE speaker_id=? ORDER BY id",
            (int(source_speaker_id),),
        ).fetchall()
        for row in src_samples:
            old_path = str(row["file_path"] or "")
            old = Path(old_path)
            new_path = old_path
            if old.exists():
                samples_dir = speaker_samples_dir(config)
                new_name = f"speaker_{int(target_speaker_id)}_{old.name}"
                candidate = samples_dir / new_name
                if candidate.exists() and candidate.resolve() != old.resolve():
                    stem, suffix = candidate.stem, candidate.suffix
                    candidate = samples_dir / f"{stem}_{int(row['id'])}{suffix}"
                if candidate.resolve() != old.resolve():
                    candidate.parent.mkdir(parents=True, exist_ok=True)
                    sample_moves.append((old, candidate, int(row["id"])))
                    new_path = str(candidate)
            conn.execute(
                "UPDATE speaker_samples SET speaker_id=?, file_path=? WHERE id=?",
                (int(target_speaker_id), new_path, int(row["id"])),
            )
            moved_samples += 1
        conn.execute("DELETE FROM speaker_samples WHERE speaker_id=?", (int(source_speaker_id),))
        conn.execute("DELETE FROM speakers WHERE id=?", (int(source_speaker_id),))
        conn.execute("UPDATE speakers SET updated_at=? WHERE id=?", (now_iso(), int(target_speaker_id)))

        if src_name and src_name != tgt_name:
            rows = conn.execute(
                "SELECT id, speaker_names, speaker_names_manual, participants, participants_llm, markdown_path, status FROM meetings"
            ).fetchall()
            for r in rows:
                changed = False
                seg_hit = conn.execute("SELECT 1 FROM segments WHERE meeting_id=? AND speaker=? LIMIT 1", (int(r["id"]), src_name)).fetchone()
                chunk_hit = conn.execute("SELECT 1 FROM chunks WHERE meeting_id=? AND text LIKE ? LIMIT 1", (int(r["id"]), f"%[{src_name}]%")).fetchone()

                def _replace_map(raw):
                    nonlocal changed
                    try:
                        obj = json.loads(raw or "{}")
                    except Exception:
                        return raw
                    if not isinstance(obj, dict):
                        return raw
                    new_obj = {}
                    for k, v in obj.items():
                        vs = str(v or "").strip()
                        if vs == src_name:
                            new_obj[k] = tgt_name; changed = True
                        else:
                            new_obj[k] = v
                    return json.dumps(new_obj, ensure_ascii=False)

                def _replace_list(raw):
                    nonlocal changed
                    try:
                        arr = json.loads(raw or "[]")
                    except Exception:
                        return raw
                    if not isinstance(arr, list):
                        return raw
                    out=[]; seen=set()
                    for v in arr:
                        vs=str(v or "").strip()
                        if vs == src_name:
                            vs=tgt_name; changed=True
                        if vs and vs not in seen:
                            seen.add(vs); out.append(vs)
                    return json.dumps(out, ensure_ascii=False)

                sn=_replace_map(r["speaker_names"])
                snm=_replace_map(r["speaker_names_manual"])
                p=_replace_list(r["participants"])
                pl=_replace_list(r["participants_llm"])
                if changed or seg_hit or chunk_hit:
                    affected_meeting_ids.append(int(r["id"]))
                    if changed:
                        conn.execute(
                            "UPDATE meetings SET speaker_names=?, speaker_names_manual=?, participants=?, participants_llm=?, updated_at=? WHERE id=?",
                            (sn,snm,p,pl,now_iso(), int(r["id"])),
                        )
                    conn.execute("UPDATE segments SET speaker=? WHERE meeting_id=? AND speaker=?", (tgt_name, int(r["id"]), src_name))
                    conn.execute(
                        "UPDATE chunks SET text=REPLACE(text, ?, ?), speaker=CASE WHEN speaker=? THEN ? ELSE speaker END WHERE meeting_id=? AND (text LIKE ? OR speaker=?)",
                        (f"[{src_name}]", f"[{tgt_name}]", src_name, tgt_name, int(r["id"]), f"%[{src_name}]%", src_name),
                    )
                    try:
                        segs = conn.execute(
                            "SELECT start_sec, speaker, text FROM segments WHERE meeting_id=? ORDER BY start_sec,id",
                            (int(r["id"]),),
                        ).fetchall()
                        if segs:
                            from .utils import format_ts as _format_ts
                            lines=[]
                            for seg in segs:
                                sp = str(seg["speaker"] or "").strip()
                                start = seg["start_sec"]
                                prefix = f"[{_format_ts(start)}]"
                                if sp:
                                    lines.append(f"{sp} {prefix}")
                                else:
                                    lines.append(prefix)
                                lines.append(str(seg["text"] or ""))
                                lines.append("")
                            new_transcript = "\n".join(lines).strip() + "\n"
                            conn.execute("UPDATE meetings SET transcript=?, updated_at=? WHERE id=?", (new_transcript, now_iso(), int(r["id"])))
                    except Exception:
                        logger.warning("merge_speakers: transcript remap failed meeting #%s", r["id"], exc_info=True)
                    try:
                        logger.info("Merge remap: meeting #%s updated (segments/chunks/transcript/markdown); summary/embeddings unchanged", r["id"])
                    except Exception:
                        pass
                    pth = str(r["markdown_path"] or "").strip()
                    if pth:
                        pp = Path(pth)
                        if pp.exists():
                            markdown_remaps.append((pp, int(r["id"])))

    # FS after DB commit
    for old, candidate, sid in sample_moves:
        try:
            if old.exists():
                old.replace(candidate)
                secure_chmod(candidate, 0o600)
        except Exception:
            file_errors.append(f"sample:{sid}")
            logger.warning("merge_speakers: не удалось переместить sample #%s", sid, exc_info=True)
    for pp, mid in markdown_remaps:
        try:
            txt = pp.read_text(encoding='utf-8', errors='replace')
            new_txt = txt.replace(f"[{src_name}]", f"[{tgt_name}]").replace(f"- {src_name}", f"- {tgt_name}")
            new_txt = new_txt.replace(f" {src_name}: ", f" {tgt_name}: ")
            if new_txt.startswith(src_name + ": "):
                new_txt = tgt_name + ": " + new_txt[len(src_name)+2:]
            new_txt = new_txt.replace("\n" + src_name + ": ", "\n" + tgt_name + ": ")
            if new_txt != txt:
                pp.write_text(new_txt, encoding='utf-8')
        except Exception:
            file_errors.append(f"markdown:{mid}")
            logger.warning("merge_speakers: не удалось обновить markdown %s для встречи #%s", pp, mid, exc_info=True)

    return {
        "source_id": int(source_speaker_id),
        "target_id": int(target_speaker_id),
        "moved_samples": moved_samples,
        "target_name": tgt_name,
        "source_name": src_name,
        "affected_meeting_ids": affected_meeting_ids,
        "file_errors": file_errors,
    }


def list_chat_messages(config: dict[str, Any], limit: int = 200) -> list[dict[str, Any]]:
    with connect(config) as conn:
        rows = conn.execute(
            "SELECT id, role, content, sources, created_at FROM chat_messages ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    items: list[dict[str, Any]] = []
    for row in reversed(rows):
        item = dict(row)
        try:
            item["sources"] = json.loads(item.get("sources") or "[]")
        except (json.JSONDecodeError, TypeError):
            item["sources"] = []
        items.append(item)
    return items


def add_chat_message(config: dict[str, Any], role: str, content: str, sources: list[dict[str, Any]] | None = None) -> int:
    with connect(config) as conn:
        cur = conn.execute(
            "INSERT INTO chat_messages(role, content, sources, created_at) VALUES(?,?,?,?)",
            (role, content, json.dumps(sources or [], ensure_ascii=False), now_iso()),
        )
        return int(cur.lastrowid)


def clear_chat_messages(config: dict[str, Any]) -> None:
    with connect(config) as conn:
        conn.execute("DELETE FROM chat_messages")


def insert_report(
    config: dict[str, Any],
    title: str,
    kind: str,
    period: str,
    content: str,
    path: str,
    path_docx: str | None = None,
    path_pdf: str | None = None,
) -> int:
    docx_status = "ok" if path_docx else "pending"
    pdf_status = "ok" if path_pdf else "pending"
    with connect(config) as conn:
        cursor = conn.execute(
            "INSERT INTO reports(title, kind, period, content, path, path_docx, path_pdf, docx_status, pdf_status, export_error, created_at, updated_at) "
            "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (title, kind, period, content, path, path_docx, path_pdf, docx_status, pdf_status, "", now_iso(), now_iso()),
        )
        return int(cursor.lastrowid)


def list_reports(config: dict[str, Any], limit: int = 50) -> list[dict[str, Any]]:
    with connect(config) as conn:
        rows = conn.execute(
            "SELECT id, title, kind, period, path, path_docx, path_pdf, docx_status, pdf_status, export_error, created_at, updated_at FROM reports "
            "ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return _rows(rows)


def get_report(config: dict[str, Any], report_id: int) -> dict[str, Any] | None:
    with connect(config) as conn:
        row = conn.execute("SELECT * FROM reports WHERE id=?", (report_id,)).fetchone()
    return _row(row)


def update_report_paths(config: dict[str, Any], report_id: int, path_docx: str | None = None, path_pdf: str | None = None, clear_export_error: bool = True) -> None:
    reports_root = config.get("reports_dir") or (ROOT / "reports")
    for candidate in (path_docx, path_pdf):
        if candidate and not _path_under_root(candidate, reports_root):
            logger.warning("update_report_paths rejected outside reports_dir report=%s path=%s", report_id, candidate)
            return
    sets = ["updated_at=?"]
    vals: list[Any] = [now_iso()]
    if path_docx is not None:
        sets.extend(["path_docx=?", "docx_status=?"]); vals.extend([path_docx, "ok" if path_docx else "pending"])
    if path_pdf is not None:
        sets.extend(["path_pdf=?", "pdf_status=?"]); vals.extend([path_pdf, "ok" if path_pdf else "pending"])
    if len(sets) == 1:
        return
    vals.append(report_id)
    with connect(config) as conn:
        conn.execute(f"UPDATE reports SET {', '.join(sets)} WHERE id=?", vals)
        if clear_export_error:
            conn.execute(
                "UPDATE reports SET export_error='' , updated_at=? WHERE id=? AND docx_status IN ('ok','skipped') AND pdf_status IN ('ok','skipped')",
                (now_iso(), report_id),
            )


def update_report_export_status(config: dict[str, Any], report_id: int, docx_status: str | None = None, pdf_status: str | None = None, export_error: str | None = None) -> None:
    sets = ["updated_at=?"]
    vals: list[Any] = [now_iso()]
    if docx_status is not None:
        sets.append("docx_status=?"); vals.append(str(docx_status))
    if pdf_status is not None:
        sets.append("pdf_status=?"); vals.append(str(pdf_status))
    if export_error is not None:
        sets.append("export_error=?"); vals.append(str(export_error)[:5000])
    if len(sets) == 1:
        return
    vals.append(report_id)
    with connect(config) as conn:
        conn.execute(f"UPDATE reports SET {', '.join(sets)} WHERE id=?", vals)


def delete_report(config: dict[str, Any], report_id: int) -> dict[str, str | None] | None:
    with connect(config) as conn:
        row = conn.execute("SELECT path, path_docx, path_pdf FROM reports WHERE id=?", (report_id,)).fetchone()
        if row is None:
            return None
        paths = {"path": row["path"], "path_docx": row["path_docx"], "path_pdf": row["path_pdf"]}
        conn.execute("DELETE FROM reports WHERE id=?", (report_id,))
    return paths


def stats(config: dict[str, Any]) -> dict[str, int]:
    with connect(config) as conn:
        rows = conn.execute(
            "SELECT status, COUNT(*) AS count FROM meetings GROUP BY status"
        ).fetchall()
    data = {row["status"]: int(row["count"]) for row in rows}
    data["total"] = sum(data.values())
    return data


# ---------------------------------------------------------------------------
# Glossary (project -> terms/aliases) for ASR post-correction and LLM hints
# ---------------------------------------------------------------------------

def normalize_glossary_name(name: str) -> str:
    return " ".join(str(name or "").casefold().split())


def _clean_aliases(aliases: list[Any] | str | None) -> list[str]:
    raw: list[Any]
    if aliases is None:
        raw = []
    elif isinstance(aliases, str):
        # allow comma or newline separated
        raw = re.split(r"[\n,]+", aliases)
    elif isinstance(aliases, list):
        raw = aliases
    else:
        raw = [aliases]
    seen: set[str] = set()
    result: list[str] = []
    for item in raw:
        alias = " ".join(str(item or "").split()).strip()
        if not alias:
            continue
        key = alias.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(alias)
    return result


def list_glossary_projects(config: dict[str, Any]) -> list[dict[str, Any]]:
    init_db(config)
    with connect(config) as conn:
        rows = conn.execute(
            "SELECT p.*, (SELECT COUNT(*) FROM glossary_terms t WHERE t.project_id=p.id) AS term_count "
            "FROM glossary_projects p ORDER BY p.name COLLATE NOCASE, p.id"
        ).fetchall()
    return _rows(rows)


def get_glossary_project(config: dict[str, Any], project_id: int) -> dict[str, Any] | None:
    init_db(config)
    with connect(config) as conn:
        row = conn.execute("SELECT * FROM glossary_projects WHERE id=?", (project_id,)).fetchone()
    return _row(row)


def create_glossary_project(config: dict[str, Any], name: str, description: str = "") -> int:
    init_db(config)
    clean = " ".join(str(name or "").split()).strip()
    if not clean:
        raise ValueError("Название проекта не может быть пустым")
    norm = normalize_glossary_name(clean)
    now = now_iso()
    try:
        with connect(config) as conn:
            cur = conn.execute(
                "INSERT INTO glossary_projects(name, name_norm, description, created_at, updated_at) VALUES(?,?,?,?,?)",
                (clean, norm, str(description or "").strip(), now, now),
            )
            return int(cur.lastrowid)
    except sqlite3.IntegrityError as exc:
        raise ValueError("Проект с таким названием уже существует") from exc


def update_glossary_project(config: dict[str, Any], project_id: int, name: str, description: str = "") -> bool:
    init_db(config)
    clean = " ".join(str(name or "").split()).strip()
    if not clean:
        raise ValueError("Название проекта не может быть пустым")
    norm = normalize_glossary_name(clean)
    try:
        with connect(config) as conn:
            old = conn.execute("SELECT name, name_norm FROM glossary_projects WHERE id=?", (int(project_id),)).fetchone()
            cur = conn.execute(
                "UPDATE glossary_projects SET name=?, name_norm=?, description=?, updated_at=? WHERE id=?",
                (clean, norm, str(description or "").strip(), now_iso(), project_id),
            )
            if cur.rowcount > 0 and old is not None:
                old_norm = str(old["name_norm"] or "")
                if old_norm and old_norm != norm:
                    # Сохраняем привязку встреч к проекту по нормализованному имени.
                    # Ручные проекты (project_manual=1) не трогаем.
                    old_name = str(old["name"] or "")
                    rows = conn.execute(
                        "SELECT id, project FROM meetings WHERE project_manual=0"
                    ).fetchall()
                    for r in rows:
                        p = str(r["project"] or "")
                        if not p.strip():
                            continue
                        if normalize_glossary_name(p) == old_norm or p.casefold().strip() == old_name.casefold().strip():
                            conn.execute(
                                "UPDATE meetings SET project=?, updated_at=? WHERE id=?",
                                (clean, now_iso(), int(r["id"])),
                            )
            return cur.rowcount > 0
    except sqlite3.IntegrityError as exc:
        raise ValueError("Проект с таким названием уже существует") from exc


def delete_glossary_project(config: dict[str, Any], project_id: int) -> bool:
    init_db(config)
    with connect(config) as conn:
        cur = conn.execute("DELETE FROM glossary_projects WHERE id=?", (project_id,))
        return cur.rowcount > 0


def _normalize_term_payload(canonical: str, aliases: list[Any] | str | None, description: str = "", enabled: bool = True) -> dict[str, Any]:
    canon = " ".join(str(canonical or "").split()).strip()
    if not canon:
        raise ValueError("Каноническое название термина не может быть пустым")
    clean_aliases = _clean_aliases(aliases)
    canon_key = canon.casefold()
    clean_aliases = [a for a in clean_aliases if a.casefold() != canon_key]
    return {
        "canonical": canon,
        "description": str(description or "").strip(),
        "aliases_json": json.dumps(clean_aliases, ensure_ascii=False),
        "enabled": 1 if enabled else 0,
    }


def _glossary_conflicts(conn: sqlite3.Connection, project_id: int | None, canonical: str, aliases_json: str, exclude_id: int | None = None) -> list[str]:
    keys = {str(canonical).casefold()}
    try:
        keys |= {str(x).casefold() for x in json.loads(aliases_json or "[]")}
    except Exception:
        pass
    if project_id is None:
        rows = conn.execute("SELECT id, canonical, aliases_json FROM glossary_terms WHERE project_id IS NULL").fetchall()
    else:
        rows = conn.execute("SELECT id, canonical, aliases_json FROM glossary_terms WHERE project_id=?", (int(project_id),)).fetchall()
    conflicts: list[str] = []
    for r in rows:
        if exclude_id is not None and int(r["id"]) == int(exclude_id):
            continue
        other = {str(r["canonical"] or "").casefold()}
        try:
            other |= {str(x).casefold() for x in json.loads(r["aliases_json"] or "[]")}
        except Exception:
            pass
        if keys & other:
            conflicts.append(str(r["canonical"] or ""))
    return conflicts


def list_glossary_terms(config: dict[str, Any], project_id: int | None = None, include_disabled: bool = True) -> list[dict[str, Any]]:
    init_db(config)
    clauses = []
    params: list[Any] = []
    if project_id is None:
        clauses.append("project_id IS NULL")
    else:
        clauses.append("project_id=?")
        params.append(int(project_id))
    if not include_disabled:
        clauses.append("enabled=1")
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    with connect(config) as conn:
        rows = conn.execute(
            f"SELECT * FROM glossary_terms{where} ORDER BY canonical COLLATE NOCASE, id",
            params,
        ).fetchall()
    result = _rows(rows)
    for item in result:
        try:
            item["aliases"] = json.loads(item.get("aliases_json") or "[]")
        except Exception:
            item["aliases"] = []
    return result


def list_all_glossary_terms(config: dict[str, Any], include_disabled: bool = True) -> list[dict[str, Any]]:
    init_db(config)
    where = "" if include_disabled else " WHERE t.enabled=1"
    with connect(config) as conn:
        rows = conn.execute(
            "SELECT t.*, p.name AS project_name, p.name_norm AS project_name_norm "
            "FROM glossary_terms t LEFT JOIN glossary_projects p ON p.id=t.project_id"
            f"{where} ORDER BY (t.project_id IS NULL) DESC, p.name COLLATE NOCASE, t.canonical COLLATE NOCASE, t.id"
        ).fetchall()
    result = _rows(rows)
    for item in result:
        try:
            item["aliases"] = json.loads(item.get("aliases_json") or "[]")
        except Exception:
            item["aliases"] = []
    return result


def create_glossary_term(
    config: dict[str, Any],
    canonical: str,
    aliases: list[Any] | str | None = None,
    description: str = "",
    project_id: int | None = None,
    enabled: bool = True,
) -> int:
    init_db(config)
    payload = _normalize_term_payload(canonical, aliases, description, enabled)
    now = now_iso()
    with connect(config) as conn:
        if project_id is not None:
            exists = conn.execute("SELECT 1 FROM glossary_projects WHERE id=?", (int(project_id),)).fetchone()
            if not exists:
                raise ValueError("Проект справочника не найден")
        conflicts = _glossary_conflicts(conn, int(project_id) if project_id is not None else None, payload["canonical"], payload["aliases_json"])
        if conflicts:
            raise ValueError("Конфликт alias/названия с термином(ами): " + ", ".join(conflicts[:5]))
        cur = conn.execute(
            "INSERT INTO glossary_terms(project_id, canonical, description, aliases_json, enabled, created_at, updated_at) "
            "VALUES(?,?,?,?,?,?,?)",
            (int(project_id) if project_id is not None else None, payload["canonical"], payload["description"], payload["aliases_json"], payload["enabled"], now, now),
        )
        return int(cur.lastrowid)


def update_glossary_term(
    config: dict[str, Any],
    term_id: int,
    canonical: str,
    aliases: list[Any] | str | None = None,
    description: str = "",
    project_id: int | None = None,
    enabled: bool = True,
) -> bool:
    init_db(config)
    payload = _normalize_term_payload(canonical, aliases, description, enabled)
    with connect(config) as conn:
        if project_id is not None:
            exists = conn.execute("SELECT 1 FROM glossary_projects WHERE id=?", (int(project_id),)).fetchone()
            if not exists:
                raise ValueError("Проект справочника не найден")
        conflicts = _glossary_conflicts(conn, int(project_id) if project_id is not None else None, payload["canonical"], payload["aliases_json"], exclude_id=int(term_id))
        if conflicts:
            raise ValueError("Конфликт alias/названия с термином(ами): " + ", ".join(conflicts[:5]))
        cur = conn.execute(
            "UPDATE glossary_terms SET project_id=?, canonical=?, description=?, aliases_json=?, enabled=?, updated_at=? WHERE id=?",
            (int(project_id) if project_id is not None else None, payload["canonical"], payload["description"], payload["aliases_json"], payload["enabled"], now_iso(), int(term_id)),
        )
        return cur.rowcount > 0


def delete_glossary_term(config: dict[str, Any], term_id: int) -> bool:
    init_db(config)
    with connect(config) as conn:
        cur = conn.execute("DELETE FROM glossary_terms WHERE id=?", (int(term_id),))
        return cur.rowcount > 0


def enqueue_glossary_backfill(config: dict[str, Any], meeting_ids: list[int], *, rebuild_summary: bool = False) -> dict[str, Any]:
    """Создаёт задания backfill для встреч (идемпотентно для queued/processing)."""
    init_db(config)
    now = now_iso()
    created: list[int] = []
    skipped: list[dict[str, Any]] = []
    with connect(config) as conn:
        for mid in meeting_ids:
            mid = int(mid)
            row = conn.execute("SELECT id, status, needs_diarization, needs_resummary FROM meetings WHERE id=?", (mid,)).fetchone()
            if row is None:
                skipped.append({"meeting_id": mid, "reason": "встреча не найдена"})
                continue
            if str(row["status"] or "") != "done":
                skipped.append({"meeting_id": mid, "reason": f"статус {row['status']!r} — доступно только для done"})
                continue
            if int(row["needs_diarization"] or 0) != 0 or int(row["needs_resummary"] or 0) != 0:
                skipped.append({"meeting_id": mid, "reason": "есть незавершённая диаризация/пересборка конспекта"})
                continue
            stats = json.dumps({"rebuild_summary": bool(rebuild_summary)}, ensure_ascii=False)
            # Атомарная дедупликация: вставка только если нет активного job.
            cur = conn.execute(
                "INSERT INTO glossary_backfill_jobs(meeting_id,status,stats_json,error,created_at,updated_at) "
                "SELECT ?, 'queued', ?, '', ?, ? "
                "WHERE NOT EXISTS (SELECT 1 FROM glossary_backfill_jobs WHERE meeting_id=? AND status IN ('queued','processing'))",
                (mid, stats, now, now, mid),
            )
            if cur.rowcount == 1:
                created.append(int(cur.lastrowid))
            else:
                existing = conn.execute(
                    "SELECT id FROM glossary_backfill_jobs WHERE meeting_id=? AND status IN ('queued','processing') ORDER BY id DESC LIMIT 1",
                    (mid,),
                ).fetchone()
                reason = f"уже в очереди (job #{existing['id']})" if existing else "не удалось создать задание"
                skipped.append({"meeting_id": mid, "reason": reason})
    return {"created_job_ids": created, "skipped": skipped}


def list_glossary_backfill_jobs(config: dict[str, Any], *, limit: int = 50) -> list[dict[str, Any]]:
    init_db(config)
    limit = max(1, min(int(limit), 500))
    with connect(config) as conn:
        rows = conn.execute(
            "SELECT j.*, m.title, m.file_name, m.status AS meeting_status "
            "FROM glossary_backfill_jobs j LEFT JOIN meetings m ON m.id=j.meeting_id "
            "ORDER BY j.id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    out = _rows(rows)
    for item in out:
        try:
            item["stats"] = json.loads(item.get("stats_json") or "{}")
        except Exception:
            item["stats"] = {}
    return out


def claim_next_glossary_backfill_job(config: dict[str, Any]) -> dict[str, Any] | None:
    init_db(config)
    now = now_iso()
    conn = connect(config)
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT * FROM glossary_backfill_jobs WHERE status='queued' ORDER BY id LIMIT 1"
        ).fetchone()
        if row is None:
            conn.commit()
            return None
        job = dict(row)
        attempts = int(job.get("attempts") or 0) + 1
        cur = conn.execute(
            "UPDATE glossary_backfill_jobs SET status='processing', attempts=?, started_at=?, updated_at=? WHERE id=? AND status='queued'",
            (attempts, now, now, int(job["id"])),
        )
        if cur.rowcount != 1:
            conn.rollback()
            return None
        conn.commit()
        job["status"] = "processing"
        job["started_at"] = now
        job["attempts"] = attempts
        return job
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def finish_glossary_backfill_job(config: dict[str, Any], job_id: int, *, status: str, stats: dict[str, Any] | None = None, error: str = "") -> None:
    init_db(config)
    now = now_iso()
    with connect(config) as conn:
        conn.execute(
            "UPDATE glossary_backfill_jobs SET status=?, stats_json=?, error=?, finished_at=?, updated_at=? WHERE id=?",
            (status, json.dumps(stats or {}, ensure_ascii=False), str(error or "")[:5000], now, now, int(job_id)),
        )


def requeue_glossary_backfill_job(config: dict[str, Any], job_id: int, *, error: str = "", stats: dict[str, Any] | None = None) -> None:
    init_db(config)
    now = now_iso()
    with connect(config) as conn:
        conn.execute(
            "UPDATE glossary_backfill_jobs SET status='queued', stats_json=?, error=?, finished_at=NULL, updated_at=? WHERE id=?",
            (json.dumps(stats or {}, ensure_ascii=False), str(error or "")[:5000], now, int(job_id)),
        )


def get_glossary_terms_for_meeting(config: dict[str, Any], meeting_project: str | None = None) -> list[dict[str, Any]]:
    """Enabled terms applicable to a meeting: global + matching project."""
    init_db(config)
    project_norm = normalize_glossary_name(meeting_project or "")
    with connect(config) as conn:
        rows = conn.execute(
            "SELECT t.*, p.name AS project_name, p.name_norm AS project_name_norm "
            "FROM glossary_terms t LEFT JOIN glossary_projects p ON p.id=t.project_id "
            "WHERE t.enabled=1 AND (t.project_id IS NULL OR p.name_norm=?) "
            "ORDER BY (t.project_id IS NULL) DESC, length(t.canonical) DESC, t.id",
            (project_norm,),
        ).fetchall()
    result = _rows(rows)
    for item in result:
        try:
            item["aliases"] = json.loads(item.get("aliases_json") or "[]")
        except Exception:
            item["aliases"] = []
    return result
