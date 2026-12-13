import json, tempfile, unittest
from pathlib import Path
from unittest import mock
from secretary import db, config as cfg_mod, pipeline
import worker

class ReviewFixTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.cfg = dict(cfg_mod.DEFAULTS)
        self.cfg.update({
            "db_path": str(root/"s.db"),
            "watch_dir": str(root/"inbox"),
            "library_dir": str(root/"lib"),
            "reports_dir": str(root/"rep"),
            "models_dir": str(root/"models"),
            "process_timeout_seconds": 60,
            "process_stage_timeout_seconds": 60,
        })
        for k in ["watch_dir","library_dir","reports_dir","models_dir"]:
            Path(self.cfg[k]).mkdir(parents=True, exist_ok=True)
        db.init_db(self.cfg)

    def tearDown(self):
        self.tmp.cleanup()

    def _make_done(self, name="a.wav"):
        src=Path(self.cfg["watch_dir"])/name; src.write_bytes(b"RIFF")
        st=src.stat(); mid=db.insert_scanned(self.cfg,src,'fp'+name,st.st_size,st.st_mtime,name,'2026-01-01')
        with db.connect(self.cfg) as conn:
            conn.execute("UPDATE meetings SET status='done', updated_at=? WHERE id=?", (db.now_iso(), mid))
        return mid

    def test_config_backup_redacts_llm_api_key(self):
        old = dict(self.cfg)
        old["llm_api_key"] = "secret"
        p = Path(self.tmp.name)/"config.json"
        p.write_text(json.dumps(old), encoding="utf-8")
        backup = p.with_name("config.json.bak")
        # simulate save logic by calling save-like path? easier: patch CONFIG_PATH
        with mock.patch.object(cfg_mod, "CONFIG_PATH", p):
            cfg_mod.save_config({"llm_api_key": "newsecret", "watch_dir": self.cfg["watch_dir"], "library_dir": self.cfg["library_dir"], "reports_dir": self.cfg["reports_dir"], "models_dir": self.cfg["models_dir"], "db_path": self.cfg["db_path"]})
        b = json.loads(backup.read_text(encoding="utf-8"))
        self.assertEqual(b.get("llm_api_key"), "")

    def test_set_retry_rejects_when_diarization_pending(self):
        mid=self._make_done()
        with db.connect(self.cfg) as conn:
            conn.execute("UPDATE meetings SET status='error', needs_diarization=1 WHERE id=?", (mid,))
        self.assertFalse(db.set_retry(self.cfg, mid))
        m=db.get_meeting(self.cfg, mid)
        self.assertEqual(int(m["needs_diarization"]), 1)

    def test_diarize_fallback_preserves_needs_resummary(self):
        mid=self._make_done()
        with db.connect(self.cfg) as conn:
            conn.execute("UPDATE meetings SET needs_diarization=2, needs_resummary=1 WHERE id=?", (mid,))
        meeting=db.get_meeting(self.cfg, mid)
        meeting["_task"]="diarize"
        ok = worker._maybe_requeue_cpu_fallback(self.cfg, meeting, "diarize", "cuda out of memory", "crash")
        self.assertTrue(ok)
        m=db.get_meeting(self.cfg, mid)
        self.assertEqual(int(m["needs_diarization"]), 1)
        self.assertEqual(int(m["needs_resummary"]), 1)

    def test_process_meeting_raises_on_error(self):
        src=Path(self.cfg["watch_dir"])/"bad.wav"; src.write_bytes(b"RIFF")
        st=src.stat(); mid=db.insert_scanned(self.cfg,src,'fpb',st.st_size,st.st_mtime,'bad','2026-01-01')
        meeting=db.claim_next_queued(self.cfg)
        with mock.patch.object(pipeline, "decode_audio", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                pipeline.process_meeting(self.cfg, meeting)
        m=db.get_meeting(self.cfg, mid)
        self.assertEqual(m["status"], "error")

    def test_stale_processing_token_cannot_finish(self):
        src=Path(self.cfg["watch_dir"])/"t.wav"; src.write_bytes(b"RIFF")
        st=src.stat(); mid=db.insert_scanned(self.cfg,src,'fpt',st.st_size,st.st_mtime,'t','2026-01-01')
        m=db.claim_next_queued(self.cfg)
        self.assertTrue(m and m.get('processing_token'))
        # simulate requeue/reclaim by another worker
        with db.connect(self.cfg) as conn:
            conn.execute("UPDATE meetings SET status='queued', processing_token='' WHERE id=?", (mid,))
        m2=db.claim_next_queued(self.cfg)
        self.assertNotEqual(m['processing_token'], m2['processing_token'])
        p=str(Path(self.cfg['library_dir'])/'x.md'); Path(p).write_text('x',encoding='utf-8'); ok=db.finish_meeting(self.cfg, mid, p, None, task_token=m['processing_token'])
        self.assertFalse(ok)
        cur=db.get_meeting(self.cfg, mid)
        self.assertEqual(cur['status'], 'processing')

    def test_stale_processing_token_cannot_fail(self):
        src=Path(self.cfg["watch_dir"])/"t2.wav"; src.write_bytes(b"RIFF")
        st=src.stat(); mid=db.insert_scanned(self.cfg,src,'fpt2',st.st_size,st.st_mtime,'t2','2026-01-01')
        m=db.claim_next_queued(self.cfg)
        with db.connect(self.cfg) as conn:
            conn.execute("UPDATE meetings SET status='queued', processing_token='' WHERE id=?", (mid,))
        m2=db.claim_next_queued(self.cfg)
        ok=db.fail_meeting(self.cfg, mid, 'old', 'old', task_token=m['processing_token'])
        self.assertFalse(ok)
        cur=db.get_meeting(self.cfg, mid)
        self.assertEqual(cur['status'], 'processing')

    def test_claim_sets_tokens(self):
        src=Path(self.cfg["watch_dir"])/"t3.wav"; src.write_bytes(b"RIFF")
        st=src.stat(); mid=db.insert_scanned(self.cfg,src,'fpt3',st.st_size,st.st_mtime,'t3','2026-01-01')
        m=db.claim_next_queued(self.cfg)
        self.assertTrue(str(m.get('processing_token') or ''))
        with db.connect(self.cfg) as conn:
            conn.execute("UPDATE meetings SET status='done', needs_resummary=1 WHERE id=?", (mid,))
        r=db.claim_resummary(self.cfg)
        with db.connect(self.cfg) as conn:
            conn.execute("UPDATE meetings SET needs_resummary=0, needs_diarization=1 WHERE id=?", (mid,))
        d=db.claim_diarization(self.cfg)
        self.assertTrue(str(r.get('resummary_token') or ''))
        self.assertTrue(str(d.get('diarization_token') or ''))

    def test_stale_resummary_token_cannot_finish(self):
        mid=self._make_done('r.wav')
        with db.connect(self.cfg) as conn:
            conn.execute("UPDATE meetings SET needs_resummary=1 WHERE id=?", (mid,))
        r=db.claim_resummary(self.cfg)
        with db.connect(self.cfg) as conn:
            conn.execute("UPDATE meetings SET needs_resummary=1, resummary_token='' WHERE id=?", (mid,))
        r2=db.claim_resummary(self.cfg)
        db.finish_resummary(self.cfg, mid, task_token=r['resummary_token'])
        cur=db.get_meeting(self.cfg, mid)
        self.assertEqual(int(cur['needs_resummary']), 2)  # stale token should not clear current claim

    def test_stale_diarization_token_cannot_replace_artifacts(self):
        mid=self._make_done('d.wav')
        with db.connect(self.cfg) as conn:
            conn.execute("UPDATE meetings SET needs_diarization=1 WHERE id=?", (mid,))
        d=db.claim_diarization(self.cfg)
        with db.connect(self.cfg) as conn:
            conn.execute("UPDATE meetings SET needs_diarization=1, diarization_token='' WHERE id=?", (mid,))
        d2=db.claim_diarization(self.cfg)
        ok=db.replace_meeting_artifacts(self.cfg, mid, [], [], 't', needs_diarization=0, task_token=d['diarization_token'], task='diarize')
        self.assertFalse(ok)
        cur=db.get_meeting(self.cfg, mid)
        self.assertEqual(int(cur['needs_diarization']), 2)

    def test_stale_save_summary_does_not_overwrite(self):
        src=Path(self.cfg["watch_dir"])/"s.wav"; src.write_bytes(b"RIFF")
        st=src.stat(); mid=db.insert_scanned(self.cfg,src,'fps',st.st_size,st.st_mtime,'s','2026-01-01')
        m=db.claim_next_queued(self.cfg)
        with db.connect(self.cfg) as conn:
            conn.execute("UPDATE meetings SET status='queued', processing_token='' WHERE id=?", (mid,))
        m2=db.claim_next_queued(self.cfg)
        db.save_summary(self.cfg, mid, "old", [], [], ["old"], task_token=m['processing_token'], task='process')
        cur=db.get_meeting(self.cfg, mid)
        self.assertNotEqual(cur.get('summary') or '', 'old')

    def test_stale_resummary_save_summary_does_not_overwrite(self):
        mid = self._make_done('rs.wav')
        with db.connect(self.cfg) as conn:
            conn.execute("UPDATE meetings SET needs_resummary=1 WHERE id=?", (mid,))
        r = db.claim_resummary(self.cfg)
        self.assertIsNotNone(r)
        with db.connect(self.cfg) as conn:
            conn.execute("UPDATE meetings SET needs_resummary=1, resummary_token='' WHERE id=?", (mid,))
        r2 = db.claim_resummary(self.cfg)
        self.assertIsNotNone(r2)
        self.assertNotEqual(r['resummary_token'], r2['resummary_token'])
        ok = db.save_summary(
            self.cfg, mid, "stale-resumary", [], [], [],
            task_token=r['resummary_token'], task='resummary',
        )
        self.assertFalse(ok)
        cur = db.get_meeting(self.cfg, mid)
        self.assertNotEqual(cur.get('summary') or '', 'stale-resumary')

    def test_stale_set_markdown_path_does_not_overwrite(self):
        src=Path(self.cfg["watch_dir"])/"m.wav"; src.write_bytes(b"RIFF")
        st=src.stat(); mid=db.insert_scanned(self.cfg,src,'fpm',st.st_size,st.st_mtime,'m','2026-01-01')
        m=db.claim_next_queued(self.cfg)
        with db.connect(self.cfg) as conn:
            conn.execute("UPDATE meetings SET status='queued', processing_token='', markdown_path='new.md' WHERE id=?", (mid,))
        m2=db.claim_next_queued(self.cfg)
        oldp=str(Path(self.cfg['library_dir'])/'old.md'); newp=str(Path(self.cfg['library_dir'])/'new.md'); Path(newp).write_text('n',encoding='utf-8'); ok=db.set_markdown_path(self.cfg, mid, oldp, task_token=m['processing_token'], task='process')
        self.assertFalse(ok)
        cur=db.get_meeting(self.cfg, mid)
        self.assertEqual(cur.get('markdown_path'), 'new.md')

    def test_glossary_alias_conflict_rejected(self):
        db.create_glossary_term(self.cfg, "SSO", aliases=["single sign-on"])
        with self.assertRaises(ValueError):
            db.create_glossary_term(self.cfg, "Single Sign-On", aliases=[])
        with self.assertRaises(ValueError):
            db.create_glossary_term(self.cfg, "Другое", aliases=["sso"])

    def test_embedding_model_saved_per_chunk(self):
        self.cfg["embedding_model"] = "test-embed"
        src = Path(self.cfg["watch_dir"]) / "a.wav"
        src.write_bytes(b"RIFF")
        mid = db.insert_scanned(self.cfg, src, "fp1", 4, 1.0, "a.wav", "2026-01-01")
        db.replace_meeting_artifacts(
            self.cfg,
            mid,
            [{"start": 0.0, "end": 1.0, "speaker": "S1", "text": "hello"}],
            [{"start": 0.0, "end": 1.0, "speaker": "S1", "text": "hello", "embedding": "[0.1,0.2]", "embedding_model": "test-embed"}],
            "hello",
        )
        with db.connect(self.cfg) as conn:
            conn.execute("UPDATE meetings SET status='done' WHERE id=?", (mid,))
        chunks = db.get_meeting_chunks(self.cfg, mid)
        self.assertEqual(chunks[0]["embedding_model"], "test-embed")
        rows = db.get_chunks_with_embeddings(self.cfg, embedding_model="other-model")
        self.assertEqual(rows, [])
        rows2 = db.get_chunks_with_embeddings(self.cfg, embedding_model="test-embed")
        self.assertEqual(len(rows2), 1)


if __name__ == "__main__":
    unittest.main()
