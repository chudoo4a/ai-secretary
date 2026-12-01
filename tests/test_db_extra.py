from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

from secretary import db
from secretary.config import DEFAULTS


class DbExtraTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.config = dict(DEFAULTS)
        self.config.update(
            {
                "watch_dir": str(root / "inbox"),
                "library_dir": str(root / "library"),
                "reports_dir": str(root / "reports"),
                "models_dir": str(root / "models"),
                "db_path": str(root / "secretary.db"),
                "file_stability_seconds": 0,
            }
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _make_done(self, title: str, meeting_date: str, text: str) -> int:
        path = Path(self.config["watch_dir"])
        path.mkdir(parents=True, exist_ok=True)
        src = path / f"{title}.mp4"
        src.write_bytes(title.encode())
        mid = db.insert_scanned(self.config, src, title, src.stat().st_size, src.stat().st_mtime, title, meeting_date)
        assert mid is not None
        db.claim_next_queued(self.config)
        segs = [{"start": 0.0, "end": 1.0, "speaker": "", "text": text}]
        db.save_transcription(self.config, mid, segs, segs, text, 1.0, "ru")
        db.save_summary(self.config, mid, "## Итог\n- ok", ["ok"], [], [])
        db.finish_meeting(self.config, mid, str(Path(self.config["library_dir"]) / f"{mid}.md"))
        return int(mid)

    def test_init_db_idempotent_and_worker_status(self) -> None:
        db.init_db(self.config)
        db.init_db(self.config)
        db.kv_set(self.config, "worker_heartbeat", "2026-01-01T00:00:00")
        db.kv_set(self.config, "worker_state", "Ожидание")
        db.kv_set(self.config, "worker_pid", "123")
        st = db.worker_status(self.config)
        self.assertEqual(st["heartbeat"], "2026-01-01T00:00:00")
        self.assertEqual(st["state"], "Ожидание")
        self.assertEqual(st["pid"], "123")
        self.assertEqual(db.kv_get(self.config, "missing"), None)

    def test_init_db_concurrent_lock(self) -> None:
        errors: list[Exception] = []
        lock = threading.Lock()

        def run() -> None:
            try:
                db.init_db(self.config)
            except Exception as exc:  # pragma: no cover
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=run) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        with db.connect(self.config) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        self.assertIn("meetings", tables)
        self.assertIn("kv", tables)

    def test_recover_processing_and_resummary(self) -> None:
        db.init_db(self.config)
        mid = self._make_done("A", "2026-01-01", "текст")
        with db.connect(self.config) as conn:
            conn.execute("UPDATE meetings SET status='processing', updated_at=? WHERE id=?", (db.now_iso(), mid))
        recovered = db.recover_processing(self.config)
        self.assertEqual(recovered, 1)
        meeting = db.get_meeting(self.config, mid)
        self.assertEqual(meeting["status"], "queued")
        with db.connect(self.config) as conn:
            conn.execute("UPDATE meetings SET status='done', error=NULL, updated_at=? WHERE id=?", (db.now_iso(), mid))
        self.assertTrue(db.set_needs_resummary(self.config, mid))
        with db.connect(self.config) as conn:
            conn.execute("UPDATE meetings SET needs_resummary=2, updated_at=? WHERE id=?", (db.now_iso(), mid))
        recovered2 = db.recover_processing(self.config)
        self.assertEqual(recovered2, 0)
        self.assertEqual(db.get_meeting(self.config, mid)["needs_resummary"], 1)

    def test_search_and_period_date_filters(self) -> None:
        db.init_db(self.config)
        id1 = self._make_done("m1", "2026-01-01", "бюджет января")
        id2 = self._make_done("m2", "2026-02-01", "бюджет февраля")
        chunks = db.search_chunks(self.config, "бюджет", date_from="2026-02-01", date_to="2026-02-28")
        self.assertEqual([c["meeting_id"] for c in chunks], [id2])
        period = db.get_chunks_for_period(self.config, "2026-02-01", "2026-02-28", limit=10)
        self.assertEqual([c["meeting_id"] for c in period], [id2])
        meetings = db.find_meetings(self.config, "бюджет")
        self.assertEqual({m["id"] for m in meetings}, {id1, id2})

    def test_list_meetings_filters_and_order(self) -> None:
        db.init_db(self.config)
        id1 = self._make_done("older", "2026-01-01", "старое")
        id2 = self._make_done("newer", "2026-03-01", "новое")
        with db.connect(self.config) as conn:
            conn.execute("UPDATE meetings SET status='error', error='x' WHERE id=?", (id1,))
        errs = db.list_meetings(self.config, statuses=["error"])
        self.assertEqual([m["id"] for m in errs], [id1])
        all_done = db.list_meetings(self.config, statuses=["done"])
        self.assertEqual([m["id"] for m in all_done], [id2])

    def test_speaker_profiles_and_samples(self) -> None:
        db.init_db(self.config)
        sid = db.create_speaker(self.config, "Иванов Иван", "Инженер", "SSO", "2 сотрудника", "заметка")
        speakers = db.list_speakers(self.config)
        self.assertEqual(speakers[0]["full_name"], "Иванов Иван")
        self.assertTrue(db.update_speaker(self.config, sid, "Иванов И.И.", "Ведущий инженер", "SSO", "3 сотрудника", ""))
        self.assertEqual(db.get_speaker(self.config, sid)["position"], "Ведущий инженер")
        sample_path = Path(self.config["library_dir"]) / "speaker_samples" / "s.wav"
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        sample_path.write_bytes(b"RIFFfake")
        sample_id = db.add_speaker_sample(self.config, sid, "s.wav", str(sample_path), "audio/wav", 1.0)
        samples = db.list_speaker_samples(self.config, sid)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["id"], sample_id)
        deleted_path = db.delete_speaker_sample(self.config, sample_id)
        self.assertEqual(deleted_path, str(sample_path))
        self.assertEqual(db.list_speaker_samples(self.config, sid), [])
        sample_path.write_bytes(b"RIFFfake")
        db.add_speaker_sample(self.config, sid, "s.wav", str(sample_path), "audio/wav", 1.0)
        paths = db.delete_speaker(self.config, sid)
        self.assertEqual(paths, [str(sample_path)])
        self.assertIsNone(db.get_speaker(self.config, sid))

    def test_project_rules_assign_and_filter(self) -> None:
        db.init_db(self.config)
        self.config["project_rules"] = [{"name": "SSO", "pattern": "Эксплуатация SSO"}]
        id1 = self._make_done("2026-11-30_Conference_Эксплуатация SSO", "2026-11-30", "текст sso")
        id2 = self._make_done("Other meeting", "2026-11-29", "другое")
        # emulate meetings created before rule existed
        with db.connect(self.config) as conn:
            conn.execute("UPDATE meetings SET project='', project_manual=0 WHERE id IN (?,?)", (id1, id2))
        updated = db.apply_project_rules(self.config)
        self.assertEqual(updated, 1)
        m1 = db.get_meeting(self.config, id1)
        m2 = db.get_meeting(self.config, id2)
        self.assertEqual(m1["project"], "SSO")
        self.assertEqual(m2["project"], "")
        only_sso = db.list_meetings(self.config, project="SSO")
        self.assertEqual([m["id"] for m in only_sso], [id1])

    def test_update_speaker_names(self) -> None:
        db.init_db(self.config)
        mid = self._make_done("M", "2026-01-01", "text")
        db.update_speaker_names(self.config, mid, {"Спикер 1": "Иванов"})
        m = db.get_meeting(self.config, mid)
        self.assertEqual(json.loads(m["speaker_names"]), {"Спикер 1": "Иванов"})

    def test_update_metadata_participants_manual_and_signature(self) -> None:
        db.init_db(self.config)
        mid = self._make_done("M", "2026-01-01", "text")
        ok = db.update_metadata(
            self.config, mid, title="T2", meeting_date="2026-01-02",
            participants=["Alice"], speaker_names={"S1": "Alice"}, project="P", project_manual=True,
            participants_manual=False,
        )
        self.assertTrue(ok)
        m = db.get_meeting(self.config, mid)
        self.assertEqual(m["title"], "T2")
        self.assertEqual(m["project"], "P")
        self.assertEqual(int(m["participants_manual"]), 0)

    def test_update_metadata_stale_expected_updated_at_rejected(self) -> None:
        db.init_db(self.config)
        mid = self._make_done("M", "2026-01-01", "text")
        m = db.get_meeting(self.config, mid)
        ok1 = db.update_metadata(self.config, mid, "T1", "2026-01-01", ["A"], {}, expected_updated_at=m["updated_at"])
        self.assertTrue(ok1)
        ok2 = db.update_metadata(self.config, mid, "T2", "2026-01-01", ["B"], {}, expected_updated_at=m["updated_at"])
        self.assertFalse(ok2)
        self.assertEqual(db.get_meeting(self.config, mid)["title"], "T1")

    def test_manual_speaker_names_merge(self) -> None:
        db.init_db(self.config)
        mid = self._make_done("M", "2026-01-01", "text")
        db.update_metadata(self.config, mid, "M", "2026-01-01", [], {"Спикер 1": "Иванов"}, expected_updated_at=db.get_meeting(self.config, mid)["updated_at"])
        db.update_speaker_names(self.config, mid, {"Спикер 1": "Авто", "Спикер 2": "Петров"})
        m = db.get_meeting(self.config, mid)
        names = json.loads(m["speaker_names"])
        self.assertEqual(names["Спикер 1"], "Иванов")
        self.assertEqual(names["Спикер 2"], "Петров")

    def test_diarization_queue_claim_recover(self) -> None:
        db.init_db(self.config)
        mid = self._make_done("M", "2026-01-01", "text")
        self.assertTrue(db.set_needs_diarization(self.config, mid))
        self.assertEqual(int(db.get_meeting(self.config, mid)["needs_diarization"]), 1)
        claimed = db.claim_diarization(self.config)
        self.assertIsNotNone(claimed)
        self.assertEqual(claimed["id"], mid)
        self.assertEqual(int(claimed["needs_diarization"]), 2)
        # recover should move 2 -> 1
        db.recover_processing(self.config)
        self.assertEqual(int(db.get_meeting(self.config, mid)["needs_diarization"]), 1)

    def test_delete_report(self) -> None:
        db.init_db(self.config)
        rid = db.insert_report(self.config, "t", "k", "p", "c", "a.md", "a.docx", "a.pdf")
        paths = db.delete_report(self.config, rid)
        self.assertEqual(paths["path_docx"], "a.docx")
        self.assertIsNone(db.get_report(self.config, rid))

    def test_chat_messages_persist(self) -> None:
        db.init_db(self.config)
        self.assertEqual(db.list_chat_messages(self.config), [])
        db.add_chat_message(self.config, "user", "вопрос")
        db.add_chat_message(self.config, "assistant", "ответ", [{"title":"t","meeting_date":"2026-01-01","start_sec":0,"end_sec":1,"text":"x"}])
        msgs = db.list_chat_messages(self.config)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[1]["role"], "assistant")
        self.assertEqual(msgs[1]["sources"][0]["title"], "t")
        db.clear_chat_messages(self.config)
        self.assertEqual(db.list_chat_messages(self.config), [])
        for i in range(5):
            db.add_chat_message(self.config, "user", f"q{i}")
        msgs = db.list_chat_messages(self.config, limit=2)
        self.assertEqual([m["content"] for m in msgs], ["q3", "q4"])
