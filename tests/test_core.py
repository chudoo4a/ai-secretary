from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from secretary import config as config_module
from secretary import db, pipeline
from secretary.config import DEFAULTS, ConfigError, validate_config
from secretary.scanner import FolderScanner
from secretary.utils import (
    auth_fingerprint,
    format_ts,
    hash_password,
    normalize_summary,
    parse_json_object,
    split_text,
    verify_password,
)


class CoreTests(unittest.TestCase):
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
        db.init_db(self.config)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def make_meeting(
        self,
        name: str = "recording.mp4",
        fingerprint: str = "fingerprint-1",
        title: str = "recording",
    ) -> int:
        path = Path(self.config["watch_dir"]) / name
        path.write_bytes(b"fake-audio")
        stat = path.stat()
        meeting_id = db.insert_scanned(
            self.config,
            path,
            fingerprint,
            stat.st_size,
            stat.st_mtime,
            title,
            "2026-11-27",
        )
        self.assertIsNotNone(meeting_id)
        return int(meeting_id)

    def make_done_meeting(
        self, text: str = "Обсудили бюджет проекта.", title: str = "recording"
    ) -> int:
        meeting_id = self.make_meeting(title=title)
        db.claim_next_queued(self.config)
        segments = [{"start": 0.0, "end": 4.0, "speaker": "", "text": text}]
        chunks = [{"start": 0.0, "end": 4.0, "speaker": "", "text": text}]
        db.save_transcription(
            self.config, meeting_id, segments, chunks, text, 4.0, "ru"
        )
        db.save_summary(self.config, meeting_id, "## Итог\n- Готово", ["Готово"], [], [])
        path = pipeline.write_markdown(self.config, meeting_id)
        db.finish_meeting(self.config, meeting_id, path)
        return meeting_id

    def test_format_and_split(self) -> None:
        self.assertEqual(format_ts(0), "00:00")
        self.assertEqual(format_ts(65), "01:05")
        self.assertEqual(format_ts(3661), "01:01:01")
        parts = split_text("a" * 25, 10)
        self.assertEqual(len(parts), 3)

    def test_parse_and_normalize(self) -> None:
        raw = '```json\n{"краткое_содержание": "Итог", "решения": ["Решение 1"]}\n```'
        data = parse_json_object(raw)
        result = normalize_summary(data)
        self.assertIn("## Краткое содержание", result["markdown"])
        self.assertIn("## Решения", result["markdown"])
        self.assertEqual(result["decisions"], ["Решение 1"])

    def test_scanner_and_queue(self) -> None:
        path = Path(self.config["watch_dir"]) / "meeting.mp4"
        path.write_bytes(b"content")
        scanner = FolderScanner()
        inserted = scanner.scan(self.config)
        self.assertEqual(len(inserted), 1)
        self.assertEqual(scanner.scan(self.config), [])
        meeting = db.claim_next_queued(self.config)
        self.assertIsNotNone(meeting)
        self.assertEqual(meeting["file_name"], "meeting.mp4")
        self.assertIsNone(db.claim_next_queued(self.config))

    def test_transcription_search_and_markdown(self) -> None:
        meeting_id = self.make_meeting()
        meeting = db.claim_next_queued(self.config)
        self.assertIsNotNone(meeting)
        segments = [
            {"start": 0.0, "end": 4.0, "speaker": "Спикер 1", "text": "Обсудили бюджет проекта."},
            {"start": 4.0, "end": 8.0, "speaker": "Спикер 1", "text": "Запуск в январе."},
        ]
        chunks = [
            {
                "start": 0.0,
                "end": 8.0,
                "speaker": "Спикер 1",
                "text": "Обсудили бюджет проекта. Запуск в январе.",
            }
        ]
        transcript = pipeline.build_transcript_text(segments)
        db.save_transcription(
            self.config, meeting_id, segments, chunks, transcript, 8.0, "ru"
        )
        db.save_summary(
            self.config,
            meeting_id,
            "## Решения\n- Утвердить бюджет",
            ["Утвердить бюджет"],
            [],
            ["Иван"],
        )
        initial_path = pipeline.write_markdown(self.config, meeting_id)
        db.finish_meeting(self.config, meeting_id, initial_path)
        db.update_metadata(
            self.config,
            meeting_id,
            "План проекта",
            "2026-11-27",
            ["Иван"],
            {"Спикер 1": "Иван"},
        )
        path = pipeline.write_markdown(self.config, meeting_id)
        self.assertTrue(Path(path).exists())
        content = Path(path).read_text(encoding="utf-8")
        self.assertIn("План проекта", content)
        self.assertIn("Утвердить бюджет", content)
        self.assertIn("Иван", content)
        db.finish_meeting(self.config, meeting_id, path)
        self.assertEqual(db.get_meeting(self.config, meeting_id)["status"], "done")
        found = db.search_chunks(self.config, "бюджет", limit=5)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["meeting_id"], meeting_id)
        meetings = db.find_meetings(self.config, "бюджет")
        self.assertEqual(meetings[0]["id"], meeting_id)

    def test_reports_storage(self) -> None:
        report_id = db.insert_report(
            self.config,
            "Отчёт",
            "Отчёт",
            "2026-11-01 — 2026-11-27",
            "# Отчёт",
            "/tmp/report.md",
        )
        report = db.get_report(self.config, report_id)
        self.assertIsNotNone(report)
        self.assertEqual(report["title"], "Отчёт")
        self.assertEqual(len(db.list_reports(self.config)), 1)

    def test_metadata_json(self) -> None:
        meeting_id = self.make_meeting()
        db.claim_next_queued(self.config)
        path = pipeline.write_markdown(self.config, meeting_id)
        db.finish_meeting(self.config, meeting_id, path)
        db.update_metadata(
            self.config,
            meeting_id,
            "Название",
            "2026-11-20",
            ["Анна", "Борис"],
            {"Спикер 1": "Анна"},
        )
        meeting = db.get_meeting(self.config, meeting_id)
        self.assertEqual(json.loads(meeting["participants"]), ["Анна", "Борис"])
        self.assertEqual(json.loads(meeting["speaker_names"]), {"Спикер 1": "Анна"})

    def test_config_validation(self) -> None:
        with self.assertRaises(ConfigError):
            validate_config({**self.config, "watch_dir": ""})
        with self.assertRaises(ConfigError):
            validate_config({**self.config, "db_path": self.config["watch_dir"]})
        result = validate_config(
            {**self.config, "watch_dir": "inbox", "extensions": ["mp4"]}
        )
        self.assertTrue(Path(result["watch_dir"]).is_absolute())
        self.assertEqual(result["extensions"], [".mp4"])
        # лимит слоёв GPU: 0 допустим (полностью CPU), вне диапазона — ошибка
        self.assertEqual(validate_config({**self.config, "llm_num_gpu": 0})["llm_num_gpu"], 0)
        self.assertEqual(validate_config({**self.config, "llm_num_gpu": 22})["llm_num_gpu"], 22)
        with self.assertRaises(ConfigError):
            validate_config({**self.config, "llm_num_gpu": -1})
        with self.assertRaises(ConfigError):
            validate_config({**self.config, "llm_num_gpu": "много"})

    def test_config_atomic_save(self) -> None:
        path = Path(self.temp.name) / "config.json"
        lock = Path(self.temp.name) / ".config.lock"
        with mock.patch.object(config_module, "CONFIG_PATH", path), mock.patch.object(
            config_module, "LOCK_PATH", lock
        ):
            saved = config_module.save_config(
                {
                    "watch_dir": self.config["watch_dir"],
                    "db_path": self.config["db_path"],
                    "ui_password": "Пароль",
                    "hf_token": "СекретныйТокен",
                }
            )
            self.assertTrue(saved["ui_password"].startswith("pbkdf2_sha256$"))
            self.assertTrue(verify_password("Пароль", saved["ui_password"]))
            self.assertTrue(path.exists())
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            config_module.save_config({"language": "ru"})
            backup = config_module.CONFIG_PATH.with_name(
                config_module.CONFIG_PATH.name + ".bak"
            )
            backup_text = backup.read_text(encoding="utf-8")
            self.assertNotIn("Пароль", backup_text)
            self.assertNotIn("СекретныйТокен", backup_text)
            self.assertEqual(config_module.load_config()["db_path"], self.config["db_path"])
            path.write_text("{", encoding="utf-8")
            with self.assertRaises(ConfigError):
                config_module.load_config()

    def test_password_hash_and_non_ascii(self) -> None:
        stored = hash_password("Пароль")
        self.assertTrue(stored.startswith("pbkdf2_sha256$"))
        self.assertTrue(verify_password("Пароль", stored))
        self.assertFalse(verify_password("пароль", stored))
        self.assertTrue(verify_password("Пароль", "Пароль"))
        self.assertFalse(verify_password("другой", "Пароль"))

    def test_fts_operators_and_title_casefold(self) -> None:
        meeting_id = self.make_done_meeting(
            "Бюджет проекта утверждён.", title="План проекта"
        )
        for query in ("AND", "OR", "NOT"):
            self.assertEqual(db.search_chunks(self.config, query), [])
        found = db.search_chunks(self.config, "бюджет OR проект")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["meeting_id"], meeting_id)
        meetings = db.find_meetings(self.config, "план")
        self.assertEqual(meetings[0]["id"], meeting_id)
        self.assertEqual(db.find_meetings(self.config, "OR"), [])

    def test_retry_guard_and_duplicate(self) -> None:
        meeting_id = self.make_meeting()
        db.claim_next_queued(self.config)
        self.assertFalse(db.set_retry(self.config, meeting_id))
        db.update_file_info(self.config, meeting_id, "same-hash")
        db.fail_meeting(self.config, meeting_id, "ошибка")
        self.assertTrue(db.set_retry(self.config, meeting_id))
        self.assertEqual(db.get_meeting(self.config, meeting_id)["status"], "queued")
        db.claim_next_queued(self.config)
        db.mark_duplicate(self.config, meeting_id, "копия")
        self.assertTrue(db.set_retry(self.config, meeting_id))
        self.assertIsNone(db.get_meeting(self.config, meeting_id)["file_hash"])

    def test_duplicate_only_matches_done(self) -> None:
        meeting_id = self.make_meeting()
        db.update_file_info(self.config, meeting_id, "hash-1")
        self.assertIsNone(db.find_done_by_hash(self.config, "hash-1", 0))
        db.claim_next_queued(self.config)
        md=Path(self.config["library_dir"])/"markdown.md"; md.write_text("x",encoding="utf-8"); db.finish_meeting(self.config, meeting_id, str(md))
        found = db.find_done_by_hash(self.config, "hash-1", 0)
        self.assertIsNotNone(found)
        self.assertEqual(found["id"], meeting_id)

    def test_resummary_recovery(self) -> None:
        meeting_id = self.make_done_meeting()
        self.assertTrue(db.set_needs_resummary(self.config, meeting_id))
        self.assertFalse(db.set_needs_resummary(self.config, meeting_id))
        claimed = db.claim_resummary(self.config)
        self.assertIsNotNone(claimed)
        self.assertEqual(claimed["needs_resummary"], 2)
        self.assertEqual(db.recover_processing(self.config), 0)
        self.assertEqual(db.get_meeting(self.config, meeting_id)["needs_resummary"], 1)
        self.assertIsNotNone(db.claim_resummary(self.config))
        db.finish_resummary(self.config, meeting_id)
        self.assertEqual(db.get_meeting(self.config, meeting_id)["needs_resummary"], 0)

    def test_scanner_skips_symlink(self) -> None:
        outside = Path(self.temp.name) / "outside.mp4"
        outside.write_bytes(b"outside")
        link = Path(self.config["watch_dir"]) / "link.mp4"
        os.symlink(outside, link)
        self.assertEqual(FolderScanner().scan(self.config), [])

    def test_markdown_is_private(self) -> None:
        meeting_id = self.make_done_meeting()
        meeting = db.get_meeting(self.config, meeting_id)
        path = Path(meeting["markdown_path"])
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(path.parent.stat().st_mode & 0o777, 0o700)

    def test_process_meeting_integration(self) -> None:
        meeting_id = self.make_meeting()
        meeting = db.claim_next_queued(self.config)
        segments = [
            {"start": 0.0, "end": 1.0, "speaker": "", "text": "Обсудили запуск."}
        ]
        summary = {
            "markdown": "## Итог\n- Запуск согласован",
            "decisions": ["Запуск согласован"],
            "tasks": [],
            "participants": [],
        }
        with mock.patch.object(
            pipeline, "decode_audio", return_value=[0.0] * 16000
        ), mock.patch.object(
            pipeline, "transcribe", return_value=(segments, "ru", "cpu")
        ), mock.patch.object(
            pipeline, "summarize_segments", return_value=summary
        ), mock.patch.object(
            pipeline, "_add_embeddings"
        ):
            pipeline.process_meeting(self.config, meeting)
        result = db.get_meeting(self.config, meeting_id)
        self.assertEqual(result["status"], "done")
        self.assertIsNone(result["error"])
        self.assertTrue(Path(result["markdown_path"]).exists())
        self.assertTrue(Path(result["source_path"]).exists())
        self.assertIn("Обсудили запуск", result["transcript"])
        self.assertIn("Запуск согласован", result["summary"])
        self.assertEqual(len(db.get_segments(self.config, meeting_id)), 1)

    def test_empty_llm_summary_is_error(self) -> None:
        segments = [{"start": 0.0, "end": 1.0, "speaker": "", "text": "Текст"}]
        with mock.patch.object(pipeline.llm, "ollama_chat", return_value="{}"):
            with self.assertRaises(RuntimeError):
                pipeline.summarize_segments(self.config, segments)

    def test_period_chunks_are_diverse(self) -> None:
        self.make_done_meeting("Первая встреча про бюджет.")
        chunks = db.get_chunks_for_period(self.config, None, None, limit=10)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["text"], "Первая встреча про бюджет.")


    def test_auth_fingerprint_changes(self) -> None:
        first = auth_fingerprint("Пароль")
        self.assertEqual(first, auth_fingerprint("Пароль"))
        self.assertNotEqual(first, auth_fingerprint("Другой пароль"))

    def test_retry_blocked_during_resummary(self) -> None:
        meeting_id = self.make_done_meeting()
        self.assertTrue(db.set_needs_resummary(self.config, meeting_id))
        claimed = db.claim_resummary(self.config)
        self.assertIsNotNone(claimed)
        self.assertFalse(db.set_retry(self.config, meeting_id))
        self.assertEqual(db.get_meeting(self.config, meeting_id)["status"], "done")
        db.finish_resummary(self.config, meeting_id)

    def test_finish_does_not_overwrite_queued(self) -> None:
        meeting_id = self.make_meeting()
        db.claim_next_queued(self.config)
        db.fail_meeting(self.config, meeting_id, "ошибка")
        self.assertTrue(db.set_retry(self.config, meeting_id))
        self.assertFalse(db.finish_meeting(self.config, meeting_id, "/tmp/stale.md"))
        self.assertEqual(db.get_meeting(self.config, meeting_id)["status"], "queued")

    def test_metadata_guard_during_resummary(self) -> None:
        meeting_id = self.make_done_meeting()
        self.assertTrue(db.set_needs_resummary(self.config, meeting_id))
        self.assertFalse(
            db.update_metadata(
                self.config,
                meeting_id,
                "Новое название",
                "2026-11-29",
                [],
                {},
            )
        )
        self.assertNotEqual(
            db.get_meeting(self.config, meeting_id)["title"], "Новое название"
        )

    def test_resummary_failure_clears_flag(self) -> None:
        meeting_id = self.make_done_meeting()
        self.assertTrue(db.set_needs_resummary(self.config, meeting_id))
        claimed = db.claim_resummary(self.config)
        self.assertIsNotNone(claimed)
        with mock.patch.object(
            pipeline, "summarize_segments", side_effect=RuntimeError("LLM упал")
        ), mock.patch.object(
            pipeline, "write_markdown", side_effect=OSError("диск недоступен")
        ):
            pipeline.resummarize_meeting(self.config, claimed)
        result = db.get_meeting(self.config, meeting_id)
        self.assertEqual(result["needs_resummary"], 0)
        self.assertIn("LLM упал", result["error"])

    def test_manual_participants_survive_resummary(self) -> None:
        meeting_id = self.make_done_meeting()
        db.update_metadata(self.config, meeting_id, "T", "2026-11-27", ["Анна"], {})
        self.assertTrue(db.set_needs_resummary(self.config, meeting_id))
        claimed = db.claim_resummary(self.config)
        summary = {"markdown":"## Итог\n- ok","decisions":[],"tasks":[],"participants":["LLM"]}
        with mock.patch.object(pipeline, "summarize_segments", return_value=summary):
            pipeline.resummarize_meeting(self.config, claimed)
        result = db.get_meeting(self.config, meeting_id)
        self.assertEqual(json.loads(result["participants"]), ["Анна"])
        self.assertEqual(json.loads(result["participants_llm"]), ["LLM"])
        md = Path(result["markdown_path"]).read_text(encoding="utf-8")
        self.assertIn("Анна", md)

    def test_process_rejects_changed_source_file(self) -> None:
        meeting_id = self.make_meeting(name="a.mp4")
        meeting = db.claim_next_queued(self.config)
        src = Path(meeting["source_path"])
        src.write_bytes(b"changed-content")
        with self.assertRaises(RuntimeError):
            pipeline.process_meeting(self.config, meeting)
        result = db.get_meeting(self.config, meeting_id)
        self.assertEqual(result["status"], "error")
        self.assertIn("отличается от зарегистрированной версии", result["error"] or "")


if __name__ == "__main__":
    unittest.main()
