import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from secretary import db
from secretary.config import load_config
from secretary import pipeline


class DiarizationTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.cfg = load_config().copy()
        self.cfg.update({
            "db_path": str(self.root / "t.db"),
            "library_dir": str(self.root / "lib"),
            "reports_dir": str(self.root / "rep"),
            "watch_dir": str(self.root / "watch"),
            "diarization_enabled": True,
            "diarization_max_seconds": 60,
        })
        for k in ("db_path", "library_dir", "reports_dir", "watch_dir"):
            Path(self.cfg[k]).parent.mkdir(parents=True, exist_ok=True)
        Path(self.cfg["watch_dir"]).mkdir(parents=True, exist_ok=True)
        db.init_db(self.cfg)

    def tearDown(self):
        self.td.cleanup()

    def _make_done(self, meeting_id=1):
        src = Path(self.cfg["watch_dir"]) / "a.wav"
        src.write_bytes(b"RIFF")
        mid = db.insert_scanned(self.cfg, src, "fp", 1, 1.0, "a", "2026-01-01")
        db.claim_next_queued(self.cfg)
        segs = [{"start": 0.0, "end": 1.0, "speaker": "S1", "text": "hello"}]
        db.save_transcription(self.cfg, mid, segs, [{"start":0.0,"end":1.0,"speaker":"S1","text":"hello"}], "hello", 10.0, "ru")
        db.save_summary(self.cfg, mid, "## S\nok", ["d"], [], ["p"])
        db.finish_meeting(self.cfg, mid, str(self.root / "lib" / "m.md"))
        return mid

    def test_diarize_meeting_success_schedules_resummary(self):
        mid = self._make_done()
        self.assertTrue(db.set_needs_diarization(self.cfg, mid))
        db.claim_diarization(self.cfg)  # sets to 2
        fake_audio = mock.Mock(); fake_audio.__len__ = lambda self=None: 16000
        def fake_assign(segs, turns):
            for s in segs:
                s["speaker"] = "Спикер 1"
            return {"A": "Спикер 1"}
        with mock.patch.object(pipeline, "decode_audio", return_value=fake_audio), \
             mock.patch.object(pipeline, "diarize", return_value=[(0.0,1.0,"A")]), \
             mock.patch.object(pipeline, "assign_speakers", side_effect=fake_assign), \
             mock.patch.object(pipeline, "identify_speakers_by_samples", return_value={"Спикер 1":"Иванов"}), \
             mock.patch.object(pipeline, "auto_register_unknown_speakers", return_value=0), \
             mock.patch.object(pipeline, "_add_embeddings"), \
             mock.patch.object(pipeline, "write_markdown", return_value="m.md"):
            pipeline.diarize_meeting(self.cfg, {"id": mid})
        m = db.get_meeting(self.cfg, mid)
        self.assertEqual(int(m["needs_diarization"]), 0)
        self.assertEqual(int(m["needs_resummary"]), 1)
        segs = db.get_segments(self.cfg, mid)
        self.assertEqual(segs[0]["speaker"], "Иванов")

    def test_process_meeting_defers_diarization(self):
        src = Path(self.cfg["watch_dir"]) / "b.wav"
        src.write_bytes(b"RIFF")
        st = src.stat()
        mid = db.insert_scanned(self.cfg, src, "fp2", st.st_size, st.st_mtime, "b", "2026-01-01")
        meeting = db.claim_next_queued(self.cfg)
        import numpy as np
        fake_audio = np.zeros(16000 * 120, dtype=np.float32)
        with mock.patch.object(pipeline, "decode_audio", return_value=fake_audio), \
             mock.patch.object(pipeline, "transcribe", return_value=([{"start":0.0,"end":1.0,"speaker":"","text":"hi"}], "ru", "cpu")), \
             mock.patch.object(pipeline, "summarize_segments", return_value={"markdown":"## S","decisions":[],"tasks":[],"participants":[]}) as sum_mock, \
             mock.patch.object(pipeline, "_add_embeddings"), \
             mock.patch.object(pipeline, "write_markdown", return_value=str(Path(self.cfg["library_dir"]) / "m.md")), \
             mock.patch.object(pipeline, "diarize", side_effect=AssertionError("should not diarize inline")):
            pipeline.process_meeting(self.cfg, meeting)
        m = db.get_meeting(self.cfg, mid)
        self.assertEqual(m["status"], "done")
        self.assertEqual(int(m["needs_diarization"]), 1)
        self.assertEqual(int(m["needs_resummary"]), 0)
        sum_mock.assert_not_called()
        self.assertIn("Конспект будет сформирован после диаризации", m.get("summary") or "")
        self.assertIn("Диаризация отложена", m.get("error") or "")

    def test_resumary_preserves_diarization_error(self):
        mid = self._make_done()
        with db.connect(self.cfg) as conn:
            conn.execute(
                "UPDATE meetings SET needs_resummary=1, error='Диаризация не выполнена: cuda' WHERE id=?",
                (mid,),
            )
        claimed = db.claim_resummary(self.cfg)
        self.assertIsNotNone(claimed)
        with mock.patch.object(pipeline, "summarize_segments", return_value={"markdown": "## S2", "decisions": [], "tasks": [], "participants": []}), \
             mock.patch.object(pipeline, "write_markdown", return_value="m.md"):
            pipeline.resummarize_meeting(self.cfg, claimed)
        m = db.get_meeting(self.cfg, mid)
        self.assertEqual(int(m["needs_resummary"]), 0)
        self.assertIn("## S2", m.get("summary") or "")
        self.assertIn("Диаризация не выполнена", m.get("error") or "")

    def test_resumary_clears_non_diarization_error(self):
        mid = self._make_done()
        with db.connect(self.cfg) as conn:
            conn.execute(
                "UPDATE meetings SET needs_resummary=1, error='Конспект не пересобран: старая ошибка' WHERE id=?",
                (mid,),
            )
        claimed = db.claim_resummary(self.cfg)
        self.assertIsNotNone(claimed)
        with mock.patch.object(pipeline, "summarize_segments", return_value={"markdown": "## S3", "decisions": [], "tasks": [], "participants": []}), \
             mock.patch.object(pipeline, "write_markdown", return_value="m.md"):
            pipeline.resummarize_meeting(self.cfg, claimed)
        m = db.get_meeting(self.cfg, mid)
        self.assertEqual(int(m["needs_resummary"]), 0)
        self.assertIn("## S3", m.get("summary") or "")
        self.assertFalse((m.get("error") or "").strip())

    def test_resolve_diarization_device_wsl_blocks_cuda(self):
        cfg = dict(self.cfg)
        cfg["diarization_device"] = "cuda"
        fake_torch = mock.Mock()
        fake_torch.cuda.is_available.return_value = True
        cfg["diarization_allow_cuda_wsl"] = False
        with mock.patch.object(pipeline, "is_wsl", return_value=True):
            with mock.patch.dict("sys.modules", {"torch": fake_torch}):
                self.assertEqual(pipeline.resolve_diarization_device(cfg), "cpu")
        cfg["diarization_allow_cuda_wsl"] = True
        with mock.patch.object(pipeline, "is_wsl", return_value=True):
            with mock.patch.dict("sys.modules", {"torch": fake_torch}):
                self.assertEqual(pipeline.resolve_diarization_device(cfg), "cuda")

    def test_resolve_diarization_device_blocked_by_kv(self):
        cfg = dict(self.cfg)
        cfg["diarization_device"] = "auto"
        db.kv_set(cfg, "diarization_cuda_blocked", "1")
        fake_torch = mock.Mock(); fake_torch.cuda.is_available.return_value = True
        with mock.patch.object(pipeline, "is_wsl", return_value=False):
            with mock.patch.dict("sys.modules", {"torch": fake_torch}):
                self.assertEqual(pipeline.resolve_diarization_device(cfg), "cpu")

    def test_resolve_diarization_device_cuda_outside_wsl(self):
        cfg = dict(self.cfg)
        cfg["diarization_device"] = "cuda"
        fake_torch = mock.Mock(); fake_torch.cuda.is_available.return_value = True
        with mock.patch.object(pipeline, "is_wsl", return_value=False):
            with mock.patch.dict("sys.modules", {"torch": fake_torch}):
                self.assertEqual(pipeline.resolve_diarization_device(cfg), "cuda")
