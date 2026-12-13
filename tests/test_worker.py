from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import worker
from secretary import db
from secretary.config import DEFAULTS


class WorkerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = dict(DEFAULTS)
        self.config.update(
            {
                "watch_dir": str(self.root / "inbox"),
                "library_dir": str(self.root / "library"),
                "reports_dir": str(self.root / "reports"),
                "models_dir": str(self.root / "models"),
                "db_path": str(self.root / "secretary.db"),
                "worker_poll_seconds": 1,
            }
        )
        for k in ("watch_dir", "library_dir", "reports_dir", "models_dir"):
            Path(self.config[k]).mkdir(parents=True, exist_ok=True)
        db.init_db(self.config)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_acquire_lock_contention(self) -> None:
        with mock.patch.object(worker, "ROOT", self.root):
            lock1 = worker.acquire_lock()
            self.assertIsNotNone(lock1)
            self.addCleanup(lock1.close)
            lock2 = worker.acquire_lock()
            self.assertIsNone(lock2)
            lock1.close()
            lock3 = worker.acquire_lock()
            self.assertIsNotNone(lock3)
            self.addCleanup(lock3.close)
            lock3.close()

    def test_write_and_remove_pid(self) -> None:
        with mock.patch.object(worker, "ROOT", self.root):
            path = worker.write_pid()
            self.assertEqual(path.read_text(encoding="utf-8").strip(), str(worker.os.getpid()))
            worker.remove_pid(path)
            self.assertFalse(path.exists())

    def test_guarded_catches(self) -> None:
        called = []
        worker.guarded("boom", lambda: (_ for _ in ()).throw(RuntimeError("x")))
        worker.guarded("ok", lambda: called.append(1))
        self.assertEqual(called, [1])

    def test_process_queue_handles_queued_resummary_diarization(self) -> None:
        calls = []
        meeting = {"id": 1, "file_name": "a.mp4"}
        res = {"id": 2, "file_name": "b.mp4"}
        diar = {"id": 3, "file_name": "c.mp4"}
        with mock.patch.object(db, "claim_next_queued", side_effect=[meeting, None]), \
             mock.patch.object(db, "claim_resummary", side_effect=[res, None]), \
             mock.patch.object(db, "claim_diarization", side_effect=[diar, None]), \
             mock.patch.object(db, "get_meeting", side_effect=[
                 {"id":1,"status":"done","file_name":"a.mp4"},
                 {"id":2,"status":"done","file_name":"b.mp4","error":None},
                 {"id":3,"status":"done","file_name":"c.mp4","error":None},
             ]), \
             mock.patch.object(worker, "process_meeting_with_timeout", side_effect=lambda c, m, h: calls.append((m.get("_task","p"), m["id"]))), \
             mock.patch.object(worker, "resummarize_meeting", side_effect=lambda c, m: calls.append(("r", m["id"]))):
            count = worker.process_queue(self.config, None)
        self.assertEqual(count, 3)
        self.assertEqual(calls, [("process", 1), ("r", 2), ("diarize", 3)])

    def test_run_once_scans_and_processes(self) -> None:
        with mock.patch.object(worker, "ROOT", self.root), \
             mock.patch.object(worker, "load_config", return_value=self.config), \
             mock.patch.object(worker, "ensure_dirs"), \
             mock.patch.object(db, "init_db"), \
             mock.patch.object(db, "recover_processing", return_value=0) as rec, \
             mock.patch.object(db, "kv_set"), \
             mock.patch.object(worker.FolderScanner, "scan", return_value=[{"id": 1, "name": "f"}]) as scan, \
             mock.patch.object(worker, "process_queue", side_effect=[1, 0]) as pq:
            code = worker.run_once()
        self.assertEqual(code, 0)
        rec.assert_called_once()
        scan.assert_called_once()
        self.assertGreaterEqual(pq.call_count, 1)

    def test_run_migrate(self) -> None:
        with mock.patch.object(worker, "ROOT", self.root), \
             mock.patch.object(worker, "load_config", return_value=self.config), \
             mock.patch.object(worker, "ensure_dirs"), \
             mock.patch.object(db, "init_db") as init_db:
            code = worker.run_migrate()
        self.assertEqual(code, 0)
        init_db.assert_called_once_with(self.config)

    def test_run_once_lock_busy(self) -> None:
        with mock.patch.object(worker, "ROOT", self.root), \
             mock.patch.object(worker, "load_config", return_value=self.config), \
             mock.patch.object(worker, "ensure_dirs"), \
             mock.patch.object(worker, "acquire_lock", return_value=None):
            code = worker.run_once()
        self.assertEqual(code, 1)

    def test_diarization_gpu_inflight_blocks_cuda(self):
        db.kv_set(self.config, "diarization_gpu_inflight", '{"meeting_id":1}')
        worker.apply_diarization_safety(self.config, source="test")
        self.assertTrue(db.kv_get(self.config, "diarization_cuda_blocked"))
        self.assertIsNone(db.kv_get(self.config, "diarization_gpu_inflight"))

    def test_cpu_diarization_inflight_does_not_block_cuda(self):
        src = Path(self.config["watch_dir"]) / "cpu.wav"; src.write_bytes(b"x")
        st = src.stat(); mid = db.insert_scanned(self.config, src, 'cpu_fp', st.st_size, st.st_mtime, 'cpu.wav', '2026-01-01')
        with db.connect(self.config) as conn:
            conn.execute(
                "UPDATE meetings SET status='done', needs_diarization=2, diarization_token='tok', updated_at=? WHERE id=?",
                (db.now_iso(), mid),
            )
        db.kv_set(self.config, "diarization_gpu_inflight", '{"meeting_id":%d,"device":"cpu"}' % mid)
        worker.apply_diarization_safety(self.config, source="test")
        self.assertIsNone(db.kv_get(self.config, "diarization_cuda_blocked"))
        self.assertIsNone(db.kv_get(self.config, "diarization_gpu_inflight"))
        m = db.get_meeting(self.config, mid)
        self.assertEqual(int(m["needs_diarization"]), 1)
        self.assertEqual((m.get("diarization_token") or ""), "")
        self.assertIn("CPU", m.get("error") or "")

    def test_apply_safety_gpu_inflight_queues_resumary(self):
        src = Path(self.config["watch_dir"]) / "s.wav"; src.write_bytes(b"x")
        st = src.stat(); mid = db.insert_scanned(self.config, src, 'fps', st.st_size, st.st_mtime, 's', '2026-01-01')
        placeholder = "Конспект будет сформирован после диаризации и расстановки спикеров."
        with db.connect(self.config) as conn:
            conn.execute(
                "UPDATE meetings SET status='done', needs_diarization=2, summary=?, updated_at=? WHERE id=?",
                (placeholder, db.now_iso(), mid),
            )
        db.kv_set(self.config, "diarization_gpu_inflight", '{"meeting_id":%d}' % mid)
        worker.apply_diarization_safety(self.config, source="test")
        m = db.get_meeting(self.config, mid)
        self.assertEqual(int(m["needs_diarization"]), 0)
        self.assertEqual(int(m["needs_resummary"]), 1)
        self.assertIn("CUDA", m.get("error") or "")

    def test_recover_processing_quarantines_diarization_when_blocked(self):
        src = Path(self.config["watch_dir"]) / "a.wav"; src.write_bytes(b"x")
        st=src.stat(); mid=db.insert_scanned(self.config,src,'fp',st.st_size,st.st_mtime,'a','2026-01-01')
        with db.connect(self.config) as conn:
            conn.execute("UPDATE meetings SET status='done', needs_diarization=2, updated_at=? WHERE id=?", (db.now_iso(), mid))
        db.kv_set(self.config, "diarization_cuda_blocked", "1")
        db.recover_processing(self.config)
        m=db.get_meeting(self.config, mid)
        self.assertEqual(int(m["needs_diarization"]), 0)
        self.assertIn("CUDA", m.get("error") or "")

    def test_recover_blocked_diarization_queues_resumary(self):
        src = Path(self.config["watch_dir"]) / "p.wav"; src.write_bytes(b"x")
        st = src.stat(); mid = db.insert_scanned(self.config, src, 'fpp', st.st_size, st.st_mtime, 'p', '2026-01-01')
        placeholder = "Конспект будет сформирован после диаризации и расстановки спикеров."
        with db.connect(self.config) as conn:
            conn.execute(
                "UPDATE meetings SET status='done', needs_diarization=2, summary=?, updated_at=? WHERE id=?",
                (placeholder, db.now_iso(), mid),
            )
        db.kv_set(self.config, "diarization_cuda_blocked", "1")
        db.recover_processing(self.config)
        m = db.get_meeting(self.config, mid)
        self.assertEqual(int(m["needs_diarization"]), 0)
        self.assertEqual(int(m["needs_resummary"]), 1)

    def test_fail_diarization_queues_resumary(self):
        src = Path(self.config["watch_dir"]) / "f.wav"; src.write_bytes(b"x")
        st = src.stat(); mid = db.insert_scanned(self.config, src, 'fpf', st.st_size, st.st_mtime, 'f', '2026-01-01')
        with db.connect(self.config) as conn:
            conn.execute(
                "UPDATE meetings SET status='done', needs_diarization=1, summary=?, updated_at=? WHERE id=?",
                ("Конспект будет сформирован после диаризации и расстановки спикеров.", db.now_iso(), mid),
            )
        d = db.claim_diarization(self.config)
        self.assertIsNotNone(d)
        ok = db.fail_diarization(
            self.config, mid, "Диаризация не выполнена: boom", token=str(d["diarization_token"])
        )
        self.assertTrue(ok)
        m = db.get_meeting(self.config, mid)
        self.assertEqual(int(m["needs_diarization"]), 0)
        self.assertEqual(int(m["needs_resummary"]), 1)
        self.assertIn("Диаризация не выполнена", m.get("error") or "")
        # чужой токен не должен снимать текущий клейм
        with db.connect(self.config) as conn:
            conn.execute(
                "UPDATE meetings SET needs_diarization=2, diarization_token='other' WHERE id=?",
                (mid,),
            )
        self.assertFalse(db.fail_diarization(self.config, mid, "x", token="stale"))
        m = db.get_meeting(self.config, mid)
        self.assertEqual(int(m["needs_diarization"]), 2)
        self.assertEqual(m.get("diarization_token"), "other")

    def test_reconcile_repairs_missing_markdown(self):
        src = Path(self.config["watch_dir"]) / "r.wav"; src.write_bytes(b"x")
        st = src.stat(); mid = db.insert_scanned(self.config, src, 'fpr', st.st_size, st.st_mtime, 'r', '2026-01-01')
        lib = Path(self.config["library_dir"])
        good = lib / "existing.md"
        good.write_text("# ok", encoding="utf-8")
        with db.connect(self.config) as conn:
            conn.execute(
                "UPDATE meetings SET status='done', summary='## S', markdown_path=?, updated_at=? WHERE id=?",
                (str(lib / "missing.md"), db.now_iso(), mid),
            )
        stats = worker.reconcile_artifacts(self.config)
        self.assertEqual(stats["missing_markdown"], 1)
        self.assertEqual(stats["markdown_repaired"], 1)
        m = db.get_meeting(self.config, mid)
        repaired = Path(m["markdown_path"])
        self.assertTrue(repaired.exists())
        self.assertIn("## S", repaired.read_text(encoding="utf-8"))
