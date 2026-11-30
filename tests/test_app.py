from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

from secretary import db
from secretary.config import DEFAULTS


ROOT = Path(__file__).resolve().parent.parent


class AppSmokeTests(unittest.TestCase):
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
                "ui_password": "",
                "llm_model": "qwen2.5-coder:7b",
                "embedding_model": "",
            }
        )
        for k in ("watch_dir", "library_dir", "reports_dir", "models_dir"):
            Path(self.config[k]).mkdir(parents=True, exist_ok=True)
        db.init_db(self.config)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _run(self):
        patches = [
            mock.patch("secretary.config.load_config", return_value=self.config),
            mock.patch("secretary.config.ensure_dirs", return_value=None),
            mock.patch("secretary.db.init_db", return_value=None),
            mock.patch("secretary.llm.list_models", return_value=["qwen2.5-coder:7b"]),
        ]
        for p in patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in patches])
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
        return at.run()

    def test_overview_smoke(self) -> None:
        at = self._run()
        self.assertFalse(at.exception)
        titles = [t.value for t in at.title]
        self.assertTrue(any("Обзор" in str(v) for v in titles))

    def test_library_empty_and_settings(self) -> None:
        at = self._run()
        self.assertFalse(at.exception)
        # Library
        at.sidebar.radio[0].set_value("Библиотека").run()
        self.assertFalse(at.exception)
        body = "\n".join(str(x.value) for x in list(at.info) + list(at.title) + list(at.markdown))
        self.assertTrue(any("Библиотека" in s for s in [str(x.value) for x in list(at.title)]))
        # Settings
        at.sidebar.radio[0].set_value("Настройки").run()
        self.assertFalse(at.exception)
        labels = [str(getattr(x, "label", "")) for x in list(at.text_input) + list(at.number_input) + list(at.selectbox)]
        self.assertTrue(any("Папка с записями" in l or "Модель Whisper" in l for l in labels))

    def test_queue_empty(self) -> None:
        at = self._run()
        at.sidebar.radio[0].set_value("Очередь").run()
        self.assertFalse(at.exception)
        msgs = [str(s.value) for s in at.success]
        self.assertTrue(any("Очередь пуста" in m for m in msgs))

    def test_speakers_page_smoke(self) -> None:
        at = self._run()
        at.sidebar.radio[0].set_value("Спикеры").run()
        self.assertFalse(at.exception)
        titles = [str(t.value) for t in at.title]
        self.assertTrue(any("Спикеры" in t for t in titles))

    def test_library_shows_done_meeting(self) -> None:
        # create done meeting
        src = Path(self.config["watch_dir"]) / "m.mp4"
        src.write_bytes(b"data")
        mid = db.insert_scanned(self.config, src, "fp1", src.stat().st_size, src.stat().st_mtime, "m", "2026-01-01")
        db.claim_next_queued(self.config)
        segs = [{"start": 0.0, "end": 1.0, "speaker": "", "text": "тест бюджет"}]
        db.save_transcription(self.config, mid, segs, segs, "тест бюджет", 1.0, "ru")
        db.save_summary(self.config, mid, "## Итог\n- ок", ["ок"], [], [])
        from secretary import pipeline
        md = pipeline.write_markdown(self.config, mid)
        db.finish_meeting(self.config, mid, md)
        at = self._run()
        at.sidebar.radio[0].set_value("Библиотека").run()
        self.assertFalse(at.exception)
        # dataframe or selectbox should include meeting
        found = False
        for df in at.dataframe:
            try:
                found = found or "m.mp4" in str(df.value)
            except Exception:
                pass
        for sb in at.selectbox:
            try:
                found = found or any("m.mp4" in str(o) or "2026-01-01" in str(o) for o in sb.options)
            except Exception:
                pass
        self.assertTrue(found)
