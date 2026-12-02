import os, tempfile, unittest
from pathlib import Path
from secretary import db
from secretary.config import DEFAULTS

class MergeSpeakerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.cfg = dict(DEFAULTS)
        self.cfg.update({
            "db_path": str(root/"s.db"),
            "watch_dir": str(root/"inbox"),
            "library_dir": str(root/"lib"),
            "reports_dir": str(root/"rep"),
            "models_dir": str(root/"models"),
        })
        for k in ["watch_dir","library_dir","reports_dir","models_dir"]:
            Path(self.cfg[k]).mkdir(parents=True, exist_ok=True)
        db.init_db(self.cfg)

    def tearDown(self):
        self.tmp.cleanup()

    def test_merge_moves_samples_and_deletes_source(self):
        src = db.create_speaker(self.cfg, "Новый спикер 1 (2026-12-02)")
        tgt = db.create_speaker(self.cfg, "Иванов Иван")
        samples_dir = db.speaker_samples_dir(self.cfg)
        p1 = samples_dir / f"speaker_{src}_a.wav"; p1.write_bytes(b"1")
        p2 = samples_dir / f"speaker_{src}_b.wav"; p2.write_bytes(b"2")
        db.add_speaker_sample(self.cfg, src, "a.wav", str(p1), "audio/wav", 1.0)
        db.add_speaker_sample(self.cfg, src, "b.wav", str(p2), "audio/wav", 1.0)
        res = db.merge_speakers(self.cfg, src, tgt)
        self.assertEqual(res["moved_samples"], 2)
        self.assertIsNone(db.get_speaker(self.cfg, src))
        tgt_samples = db.list_speaker_samples(self.cfg, tgt)
        self.assertEqual(len(tgt_samples), 2)
        for s in tgt_samples:
            self.assertTrue(Path(s["file_path"]).exists())
            self.assertIn(f"speaker_{tgt}_", Path(s["file_path"]).name)

    def test_merge_requires_manual_target_fio(self):
        src = db.create_speaker(self.cfg, "Новый спикер 1")
        tgt = db.create_speaker(self.cfg, "Новый спикер 2")
        with self.assertRaises(ValueError):
            db.merge_speakers(self.cfg, src, tgt)

if __name__ == "__main__":
    unittest.main()
