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

    def test_merge_propagates_names_to_meetings(self) -> None:
        target = db.create_speaker(self.cfg, "Target Name", "")
        source = db.create_speaker(self.cfg, "Source Name", "")
        md = Path(self.cfg['reports_dir'])/'m.md'
        md.write_text('## Участники\n- Source Name\n\n[Source Name]: hi', encoding='utf-8')
        with db.connect(self.cfg) as conn:
            conn.execute("INSERT INTO meetings(file_name,source_path,file_size,file_mtime,status,created_at,updated_at,speaker_names,speaker_names_manual,participants,participants_llm,source_fingerprint,markdown_path) VALUES('f','/tmp/f',1,1,'done',datetime('now'),datetime('now'),?,?,?,?,?,?)",
                         ('{"S1":"Source Name"}','{"S1":"Source Name"}','["Source Name","X"]','["Source Name"]','fp-test',str(md)))
            mid = conn.execute('SELECT id FROM meetings').fetchone()['id']
            conn.execute("INSERT INTO segments(meeting_id,start_sec,end_sec,speaker,text) VALUES(?,?,?,?,?)", (mid,0,1,'Source Name','hello'))
            conn.execute("INSERT INTO chunks(meeting_id,start_sec,end_sec,speaker,text) VALUES(?,?,?,?,?)", (mid,0,1,'Source Name','[Source Name] hello'))
        db.merge_speakers(self.cfg, source, target)
        with db.connect(self.cfg) as conn:
            r = conn.execute("SELECT speaker_names,speaker_names_manual,participants,participants_llm FROM meetings").fetchone()
            seg = conn.execute("SELECT speaker FROM segments").fetchone()['speaker']
            chk = conn.execute("SELECT text FROM chunks").fetchone()['text']
        import json
        self.assertEqual(json.loads(r["speaker_names"])["S1"], "Target Name")
        self.assertEqual(json.loads(r["participants"])[0], "Target Name")
        self.assertEqual(seg, 'Target Name')
        self.assertIn('[Target Name]', chk)
        self.assertIn('Target Name', md.read_text(encoding='utf-8'))

if __name__ == "__main__":
    unittest.main()
