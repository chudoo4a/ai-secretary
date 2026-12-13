import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from secretary import config as cfg_mod
from secretary import db
from secretary import pipeline
from secretary.glossary import apply_glossary_text, apply_glossary_to_segments, build_rules, glossary_prompt_block


class GlossaryRulesTests(unittest.TestCase):
    def test_replaces_cyrillic_case_insensitive(self):
        rules = build_rules([
            {"id": 1, "canonical": "WC-front", "aliases": ["висифронт", "веб си фронт"], "enabled": 1},
        ])
        text, hits, total = apply_glossary_text("На встрече обсуждали висифронт и ВисиФронт.", rules)
        self.assertEqual(text, "На встрече обсуждали WC-front и WC-front.")
        self.assertEqual(total, 2)
        self.assertEqual(hits[0].canonical, "WC-front")

    def test_longer_alias_wins(self):
        rules = build_rules([
            {"id": 1, "canonical": "WC-front", "aliases": ["веб си", "веб си фронт"], "enabled": 1},
        ])
        text, _, total = apply_glossary_text("починили веб си фронт сегодня", rules)
        self.assertEqual(text, "починили WC-front сегодня")
        self.assertEqual(total, 1)

    def test_word_boundaries_do_not_break_substrings(self):
        rules = build_rules([
            {"id": 1, "canonical": "SSO", "aliases": ["ссо"], "enabled": 1},
        ])
        text, _, total = apply_glossary_text("процессор ссора ссо, ССО.", rules)
        # "ссора" must remain untouched, standalone "ссо"/"ССО" replaced
        self.assertEqual(text, "процессор ссора SSO, SSO.")
        self.assertEqual(total, 2)

    def test_punctuation_and_brackets(self):
        rules = build_rules([
            {"id": 1, "canonical": "WC-front", "aliases": ["висифронт"], "enabled": 1},
        ])
        text, _, total = apply_glossary_text("(висифронт), висифронт! «висифронт»", rules)
        self.assertEqual(text, "(WC-front), WC-front! «WC-front»")
        self.assertEqual(total, 3)

    def test_disabled_term_ignored(self):
        rules = build_rules([
            {"id": 1, "canonical": "WC-front", "aliases": ["висифронт"], "enabled": 0},
        ])
        text, hits, total = apply_glossary_text("это висифронт", rules)
        self.assertEqual(text, "это висифронт")
        self.assertEqual(total, 0)
        self.assertEqual(hits, [])

    def test_alias_equal_to_canonical_ignored(self):
        rules = build_rules([
            {"id": 1, "canonical": "WC-front", "aliases": ["WC-front", "висифронт"], "enabled": 1},
        ])
        text, _, total = apply_glossary_text("висифронт и WC-front", rules)
        # alias "висифронт" replaced; canonical itself not rematched/replaced oddly
        self.assertEqual(text, "WC-front и WC-front")
        self.assertEqual(total, 1)

    def test_short_alias_ignored(self):
        rules = build_rules([
            {"id": 1, "canonical": "X", "aliases": ["я"], "enabled": 1},
        ], min_alias_len=2)
        text, _, total = apply_glossary_text("я пошел", rules)
        self.assertEqual(text, "я пошел")
        self.assertEqual(total, 0)

    def test_latin_boundary(self):
        rules = build_rules([
            {"id": 1, "canonical": "RTK-KEY", "aliases": ["ртк ключ"], "enabled": 1},
        ])
        text, _, total = apply_glossary_text("ошибка в ртк ключ сегодня", rules)
        self.assertEqual(text, "ошибка в RTK-KEY сегодня")
        self.assertEqual(total, 1)

    def test_apply_to_segments_returns_new_objects_and_stats(self):
        rules = build_rules([
            {"id": 1, "canonical": "WC-front", "aliases": ["висифронт"], "enabled": 1},
        ])
        segments = [
            {"start": 0.0, "end": 1.0, "speaker": "S1", "text": "это висифронт"},
            {"start": 1.0, "end": 2.0, "speaker": "S1", "text": "а это нормально"},
        ]
        out, stats = apply_glossary_to_segments(segments, rules)
        self.assertEqual(out[0]["text"], "это WC-front")
        self.assertEqual(out[1]["text"], "а это нормально")
        # original not mutated
        self.assertEqual(segments[0]["text"], "это висифронт")
        self.assertEqual(stats["replacements"], 1)
        self.assertEqual(stats["segments_changed"], 1)
        self.assertEqual(stats["hits"][0]["canonical"], "WC-front")

    def test_empty_text_and_rules(self):
        self.assertEqual(apply_glossary_text("", []), ("", [], 0))
        self.assertEqual(apply_glossary_text("abc", []), ("abc", [], 0))

    def test_prompt_block(self):
        block = glossary_prompt_block([
            {"canonical": "WC-front", "description": "фронтовая часть веб-компонента", "aliases": ["висифронт", "веб си фронт"], "enabled": 1},
            {"canonical": "off", "aliases": ["x"], "enabled": 0},
        ])
        self.assertIn("Словарь терминов", block)
        self.assertIn("WC-front", block)
        self.assertIn("фронтовая часть веб-компонента", block)
        self.assertIn("висифронт", block)
        self.assertNotIn("- off", block)


class GlossaryDbTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.cfg = dict(cfg_mod.DEFAULTS)
        self.cfg.update({
            "db_path": str(root / "s.db"),
            "watch_dir": str(root / "inbox"),
            "library_dir": str(root / "lib"),
            "reports_dir": str(root / "rep"),
            "models_dir": str(root / "models"),
        })
        for k in ["watch_dir", "library_dir", "reports_dir", "models_dir"]:
            Path(self.cfg[k]).mkdir(parents=True, exist_ok=True)
        db.init_db(self.cfg)

    def tearDown(self):
        self.tmp.cleanup()

    def test_migration_creates_tables_on_existing_db(self):
        # Simulate pre-v13 DB: drop glossary tables and set version back to 12.
        with db.connect(self.cfg) as conn:
            conn.execute("DROP TABLE IF EXISTS glossary_terms")
            conn.execute("DROP TABLE IF EXISTS glossary_projects")
            conn.execute("PRAGMA user_version = 12")
        # reset init cache
        db_path = str(Path(self.cfg["db_path"]).expanduser().resolve())
        db._INITIALIZED.discard(db_path)
        db.init_db(self.cfg)
        with db.connect(self.cfg) as conn:
            names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        self.assertIn("glossary_projects", names)
        self.assertIn("glossary_terms", names)
        self.assertGreaterEqual(version, 13)

    def test_project_crud_and_unique_norm(self):
        pid = db.create_glossary_project(self.cfg, "  SSO  ", "Единый вход")
        self.assertGreater(pid, 0)
        projects = db.list_glossary_projects(self.cfg)
        self.assertEqual(len(projects), 1)
        self.assertEqual(projects[0]["name"], "SSO")
        self.assertEqual(projects[0]["name_norm"], "sso")

        with self.assertRaises(Exception):
            db.create_glossary_project(self.cfg, "sso")  # unique name_norm

        ok = db.update_glossary_project(self.cfg, pid, "SSO Platform", "desc2")
        self.assertTrue(ok)
        p = db.get_glossary_project(self.cfg, pid)
        self.assertEqual(p["name"], "SSO Platform")

        self.assertTrue(db.delete_glossary_project(self.cfg, pid))
        self.assertIsNone(db.get_glossary_project(self.cfg, pid))

    def test_term_crud_and_cleanup(self):
        pid = db.create_glossary_project(self.cfg, "SSO")
        tid = db.create_glossary_term(
            self.cfg,
            canonical="WC-front",
            aliases=["висифронт", "ВисиФронт", " WC-front ", "", "веб си фронт"],
            description="фронтовая часть веб-компонента",
            project_id=pid,
            enabled=True,
        )
        terms = db.list_glossary_terms(self.cfg, project_id=pid)
        self.assertEqual(len(terms), 1)
        t = terms[0]
        self.assertEqual(t["canonical"], "WC-front")
        # duplicates removed, canonical removed from aliases, order preserved
        self.assertEqual(t["aliases"], ["висифронт", "веб си фронт"])
        self.assertEqual(t["enabled"], 1)

        ok = db.update_glossary_term(self.cfg, tid, "WC-front", aliases="висифронт, web front", description="", project_id=pid, enabled=False)
        self.assertTrue(ok)
        t2 = db.list_glossary_terms(self.cfg, project_id=pid, include_disabled=True)[0]
        self.assertEqual(t2["aliases"], ["висифронт", "web front"])
        self.assertEqual(t2["enabled"], 0)

        self.assertTrue(db.delete_glossary_term(self.cfg, tid))
        self.assertEqual(db.list_glossary_terms(self.cfg, project_id=pid), [])

    def test_global_and_project_term_selection(self):
        pid = db.create_glossary_project(self.cfg, "SSO")
        other = db.create_glossary_project(self.cfg, "RTK")
        db.create_glossary_term(self.cfg, "WC-front", aliases=["висифронт"], project_id=pid)
        db.create_glossary_term(self.cfg, "SSO", aliases=["эсэсо"], project_id=None)  # global
        db.create_glossary_term(self.cfg, "RTK-KEY", aliases=["ртк ключ"], project_id=other)
        db.create_glossary_term(self.cfg, "OFF", aliases=["офф"], project_id=pid, enabled=False)

        sso_terms = db.get_glossary_terms_for_meeting(self.cfg, "SSO")
        names = [t["canonical"] for t in sso_terms]
        self.assertIn("WC-front", names)
        self.assertIn("SSO", names)
        self.assertNotIn("RTK-KEY", names)
        self.assertNotIn("OFF", names)

        none_terms = db.get_glossary_terms_for_meeting(self.cfg, None)
        names2 = [t["canonical"] for t in none_terms]
        self.assertEqual(names2, ["SSO"])

    def test_cascade_delete_project_removes_terms(self):
        pid = db.create_glossary_project(self.cfg, "SSO")
        db.create_glossary_term(self.cfg, "WC-front", aliases=["висифронт"], project_id=pid)
        self.assertTrue(db.delete_glossary_project(self.cfg, pid))
        # project-scoped terms gone
        self.assertEqual(db.list_all_glossary_terms(self.cfg), [])


class GlossaryPipelineTests(unittest.TestCase):
    """Stage 3-4: встройка в пайплайн и ретро-применение к готовым встречам."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.cfg = dict(cfg_mod.DEFAULTS)
        self.cfg.update({
            "db_path": str(root / "s.db"),
            "watch_dir": str(root / "inbox"),
            "library_dir": str(root / "lib"),
            "reports_dir": str(root / "rep"),
            "models_dir": str(root / "models"),
            "embedding_model": "",
            "chunk_chars": 1400,
        })
        for k in ("watch_dir", "library_dir", "reports_dir", "models_dir"):
            Path(self.cfg[k]).mkdir(parents=True, exist_ok=True)
        db.init_db(self.cfg)
        db.create_glossary_term(
            self.cfg, "WC-front", aliases=["висифронт"],
            description="фронтовая часть веб-компонента", project_id=None,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _make_done(self, text="это висифронт и больше ничего", project=""):
        src = Path(self.cfg["watch_dir"]) / "a.wav"
        src.write_bytes(b"RIFF")
        mid = db.insert_scanned(self.cfg, src, f"fp{mid_rand()}", 1, 1.0, "a", "2026-01-01")
        if project:
            with db.connect(self.cfg) as conn:
                conn.execute("UPDATE meetings SET project=? WHERE id=?", (project, mid))
        db.claim_next_queued(self.cfg)
        segs = [{"start": 0.0, "end": 1.0, "speaker": "S1", "text": text}]
        chunks = [{"start": 0.0, "end": 1.0, "speaker": "S1", "text": text}]
        db.save_transcription(self.cfg, mid, segs, chunks, text, 10.0, "ru")
        db.save_summary(self.cfg, mid, "## S\nok", [], [], [])
        md_path = Path(self.cfg["library_dir"]) / f"m_{mid}.md"
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text("# placeholder", encoding="utf-8")
        db.finish_meeting(self.cfg, mid, str(md_path))
        return mid

    def test_load_rules_respects_enabled_flag(self):
        from secretary import pipeline
        rules = pipeline.load_glossary_rules(self.cfg, {})
        self.assertEqual(len(rules), 1)
        self.cfg["glossary_enabled"] = False
        self.assertEqual(pipeline.load_glossary_rules(self.cfg, {}), [])

    def test_load_prompt_block_respects_flags(self):
        from secretary import pipeline
        block = pipeline.load_glossary_prompt_block(self.cfg, {})
        self.assertIn("WC-front", block)
        self.cfg["glossary_apply_in_prompt"] = False
        self.assertEqual(pipeline.load_glossary_prompt_block(self.cfg, {}), "")

    def test_prompt_block_is_passed_to_llm(self):
        from secretary import pipeline
        with mock.patch.object(pipeline.llm, "ollama_chat") as chat:
            chat.return_value = json.dumps(
                {"краткое_содержание": "ок", "ключевые_темы": [], "решения": [],
                 "задачи": [], "риски": [], "участники": [], "открытые_вопросы": []},
                ensure_ascii=False,
            )
            segments = [{"start": 0.0, "end": 1.0, "speaker": "S1", "text": "висифронт"}]
            pipeline.summarize_segments(self.cfg, segments, {}, {"project": ""})
        self.assertTrue(chat.called)
        sent = json.dumps([c for call in chat.call_args_list for c in call.args[1]],
                          ensure_ascii=False)
        self.assertIn("Словарь терминов", sent)
        self.assertIn("WC-front", sent)
        self.assertIn("фронтовая часть веб-компонента", sent)

    def test_backfill_normalizes_segments_and_rebuilds(self):
        from secretary import pipeline
        mid = self._make_done()
        res = pipeline.apply_glossary_to_meeting(self.cfg, mid)
        self.assertTrue(res["applied"], res)
        self.assertEqual(res["replacements"], 1)
        segs = db.get_segments(self.cfg, mid)
        self.assertEqual(segs[0]["text"], "это WC-front и больше ничего")
        m = db.get_meeting(self.cfg, mid)
        self.assertIn("WC-front", m["transcript"])
        # markdown пересобран из нормализованных сегментов
        md = Path(m["markdown_path"])
        self.assertTrue(md.exists())
        self.assertIn("WC-front", md.read_text(encoding="utf-8"))
        # без rebuild_summary флаг не ставится
        self.assertEqual(int(m["needs_resummary"]), 0)

    def test_backfill_can_schedule_resummary(self):
        from secretary import pipeline
        mid = self._make_done()
        res = pipeline.apply_glossary_to_meeting(self.cfg, mid, rebuild_summary=True)
        self.assertTrue(res["applied"])
        m = db.get_meeting(self.cfg, mid)
        self.assertEqual(int(m["needs_resummary"]), 1)

    def test_backfill_skips_when_no_match(self):
        from secretary import pipeline
        mid = self._make_done(text="ничего похожего")
        res = pipeline.apply_glossary_to_meeting(self.cfg, mid)
        self.assertFalse(res["applied"])
        self.assertEqual(res["reason"], "совпадений не найдено")

    def test_backfill_rejects_non_done(self):
        from secretary import pipeline
        src = Path(self.cfg["watch_dir"]) / "b.wav"
        src.write_bytes(b"RIFF")
        mid = db.insert_scanned(self.cfg, src, "fpb", 1, 1.0, "b", "2026-01-02")
        res = pipeline.apply_glossary_to_meeting(self.cfg, mid)
        self.assertFalse(res["applied"])
        self.assertIn("done", res["reason"])

    def test_backfill_rejects_pending_diarization(self):
        from secretary import pipeline
        mid = self._make_done()
        with db.connect(self.cfg) as conn:
            conn.execute("UPDATE meetings SET needs_diarization=1 WHERE id=?", (mid,))
        res = pipeline.apply_glossary_to_meeting(self.cfg, mid)
        self.assertFalse(res["applied"])
        self.assertIn("диаризация", res["reason"])

    def test_backfill_no_terms_returns_reason(self):
        from secretary import pipeline
        mid = self._make_done()
        with db.connect(self.cfg) as conn:
            conn.execute("DELETE FROM glossary_terms")
        res = pipeline.apply_glossary_to_meeting(self.cfg, mid)
        self.assertFalse(res["applied"])
        self.assertIn("терминов", res["reason"])

    def test_backfill_reindexes_search(self):
        """FTS-индекс (триггеры на chunks) должен отражать нормализованный текст."""
        from secretary import pipeline
        mid = self._make_done()
        self.assertEqual(db.find_meetings(self.cfg, "WC-front"), [])
        self.assertEqual([m["id"] for m in db.find_meetings(self.cfg, "висифронт")], [mid])

        res = pipeline.apply_glossary_to_meeting(self.cfg, mid)
        self.assertTrue(res["applied"], res)
        self.assertEqual([m["id"] for m in db.find_meetings(self.cfg, "WC-front")], [mid])
        self.assertEqual(db.find_meetings(self.cfg, "висифронт"), [])


def mid_rand() -> str:
    import uuid
    return uuid.uuid4().hex[:8]


class GlossarySafetyTests(unittest.TestCase):
    """Идемпотентность, сырой текст, гонки, эмбеддинги, dry-run (замечания ревью)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.cfg = dict(cfg_mod.DEFAULTS)
        self.cfg.update({
            "db_path": str(root / "s.db"),
            "watch_dir": str(root / "inbox"),
            "library_dir": str(root / "lib"),
            "reports_dir": str(root / "rep"),
            "models_dir": str(root / "models"),
            "embedding_model": "",
            "chunk_chars": 1400,
        })
        for k in ("watch_dir", "library_dir", "reports_dir", "models_dir"):
            Path(self.cfg[k]).mkdir(parents=True, exist_ok=True)
        db.init_db(self.cfg)
        self.term_id = db.create_glossary_term(
            self.cfg, "WC-front", aliases=["висифронт"], description="фронт", project_id=None,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _make_done(self, text="это висифронт и больше ничего"):
        src = Path(self.cfg["watch_dir"]) / "a.wav"
        src.write_bytes(b"RIFF")
        mid = db.insert_scanned(self.cfg, src, f"fp{mid_rand()}", 1, 1.0, "a", "2026-01-01")
        db.claim_next_queued(self.cfg)
        segs = [{"start": 0.0, "end": 1.0, "speaker": "S1", "text": text}]
        db.save_transcription(self.cfg, mid, segs, list(segs), text, 10.0, "ru")
        db.save_summary(self.cfg, mid, "## S\nok", [], [], [])
        db.finish_meeting(self.cfg, mid, str(Path(self.cfg["library_dir"]) / "m.md"))
        return mid

    # --- идемпотентность ---

    def test_alias_inside_canonical_is_dropped(self):
        # Алиас «ртк» входит в canonical «РТК Ключ» целым словом: замена породила
        # бы «РТК Ключ Ключ» и размножалась при каждом прогоне.
        rules = build_rules([{"id": 1, "canonical": "РТК Ключ", "aliases": ["ртк"], "enabled": 1}])
        self.assertEqual(rules, [])
        text, _, total = apply_glossary_text("ртк на встрече", rules)
        self.assertEqual(text, "ртк на встрече")
        self.assertEqual(total, 0)

    def test_alias_inside_other_terms_canonical_is_dropped(self):
        rules = build_rules([
            {"id": 1, "canonical": "РТК Ключ", "aliases": [], "enabled": 1},
            {"id": 2, "canonical": "Другое", "aliases": ["ртк ключ"], "enabled": 1},
        ])
        self.assertEqual([r.alias for r in rules], [])

    def test_double_application_is_idempotent(self):
        mid = self._make_done("обсудили висифронт")
        first = pipeline.apply_glossary_to_meeting(self.cfg, mid)
        self.assertTrue(first["applied"], first)
        segs = db.get_segments(self.cfg, mid)
        after_first = segs[0]["text"]

        second = pipeline.apply_glossary_to_meeting(self.cfg, mid)
        self.assertFalse(second["applied"], second)
        segs = db.get_segments(self.cfg, mid)
        self.assertEqual(segs[0]["text"], after_first)
        self.assertEqual(after_first, "обсудили WC-front")

    # --- исходный ASR-текст ---

    def test_text_raw_preserved_and_reapplied_from_raw(self):
        mid = self._make_done("это висифронт")
        res = pipeline.apply_glossary_to_meeting(self.cfg, mid)
        self.assertTrue(res["applied"], res)
        segs = db.get_segments(self.cfg, mid)
        self.assertEqual(segs[0]["text"], "это WC-front")
        self.assertEqual(segs[0]["text_raw"], "это висифронт")

        # Меняем каноническое написание: повторное применение идёт от сырого текста,
        # иначе «висифронт» в уже нормализованном тексте просто не найдётся.
        db.update_glossary_term(self.cfg, self.term_id, "WC Front", aliases=["висифронт"])
        res2 = pipeline.apply_glossary_to_meeting(self.cfg, mid)
        self.assertTrue(res2["applied"], res2)
        segs = db.get_segments(self.cfg, mid)
        self.assertEqual(segs[0]["text"], "это WC Front")
        self.assertEqual(segs[0]["text_raw"], "это висифронт")

    # --- предпросмотр ---

    def test_dry_run_does_not_write(self):
        mid = self._make_done("это висифронт")
        res = pipeline.apply_glossary_to_meeting(self.cfg, mid, dry_run=True)
        self.assertFalse(res["applied"])
        self.assertTrue(res["dry_run"])
        self.assertTrue(res["changed"], res)
        self.assertTrue(res["examples"], res)
        segs = db.get_segments(self.cfg, mid)
        self.assertEqual(segs[0]["text"], "это висифронт")
        self.assertIsNone(segs[0].get("text_raw"))

    # --- гонки ---

    def test_replace_guard_rejects_stale_updated_at(self):
        mid = self._make_done("это висифронт")
        meeting = db.get_meeting(self.cfg, mid)
        ok = db.replace_meeting_artifacts(
            self.cfg, mid,
            [{"start": 0.0, "end": 1.0, "speaker": "S1", "text": "x"}],
            [{"start": 0.0, "end": 1.0, "speaker": "S1", "text": "x"}],
            "x",
            expected_updated_at="1970-01-01T00:00:00",
        )
        self.assertFalse(ok)
        segs = db.get_segments(self.cfg, mid)
        self.assertEqual(segs[0]["text"], "это висифронт")  # ничего не перезаписано
        self.assertEqual(db.get_meeting(self.cfg, mid)["updated_at"], meeting["updated_at"])

    def test_concurrent_change_aborts_backfill(self):
        mid = self._make_done("это висифронт")
        real_get = db.get_meeting

        def stale_meeting(config, meeting_id):
            row = real_get(config, meeting_id)
            if row is not None:
                row = dict(row)
                row["updated_at"] = "1970-01-01T00:00:00"
            return row

        with mock.patch.object(db, "get_meeting", side_effect=stale_meeting):
            res = pipeline.apply_glossary_to_meeting(self.cfg, mid)
        self.assertFalse(res["applied"], res)
        self.assertIn("конкурент", res["reason"])
        segs = db.get_segments(self.cfg, mid)
        self.assertEqual(segs[0]["text"], "это висифронт")

    # --- эмбеддинги ---

    def test_embedding_failure_aborts_before_write(self):
        mid = self._make_done("это висифронт")
        self.cfg["embedding_model"] = "emb-model"
        with mock.patch.object(pipeline.llm, "ollama_embed", side_effect=RuntimeError("down")):
            res = pipeline.apply_glossary_to_meeting(self.cfg, mid)
        self.assertFalse(res["applied"], res)
        self.assertIn("эмбеддинги", res["reason"])
        segs = db.get_segments(self.cfg, mid)
        self.assertEqual(segs[0]["text"], "это висифронт")  # артефакты не тронуты
        self.assertEqual(db.find_meetings(self.cfg, "висифронт")[0]["id"], mid)

    # --- встройка в process_meeting ---

    def test_process_meeting_applies_glossary(self):
        src = Path(self.cfg["watch_dir"]) / "p.wav"
        src.write_bytes(b"RIFF")
        stat = src.stat()
        mid = db.insert_scanned(
            self.cfg, src, f"fp{mid_rand()}", stat.st_size, stat.st_mtime, "p", "2026-02-01"
        )
        meeting = db.claim_next_queued(self.cfg)
        segments = [{"start": 0.0, "end": 1.0, "speaker": "", "text": "обсудили висифронт"}]
        summary = {"markdown": "## Итог\n- ок", "decisions": [], "tasks": [], "participants": []}
        with mock.patch.object(pipeline, "decode_audio", return_value=[0.0] * 16000), \
                mock.patch.object(pipeline, "transcribe", return_value=(segments, "ru", "cpu")), \
                mock.patch.object(pipeline, "summarize_segments", return_value=summary), \
                mock.patch.object(pipeline, "_add_embeddings"):
            pipeline.process_meeting(self.cfg, meeting)

        result = db.get_meeting(self.cfg, mid)
        self.assertEqual(result["status"], "done", result.get("error"))
        segs = db.get_segments(self.cfg, mid)
        self.assertEqual(segs[0]["text"], "обсудили WC-front")
        self.assertEqual(segs[0]["text_raw"], "обсудили висифронт")
        self.assertIn("WC-front", result["transcript"])

    # --- миграция ---

    def test_migration_v14_adds_text_raw(self):
        with db.connect(self.cfg) as conn:
            conn.execute("DROP TABLE segments")
            conn.execute(
                "CREATE TABLE segments ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "meeting_id INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE, "
                "start_sec REAL NOT NULL, end_sec REAL NOT NULL, "
                "speaker TEXT, text TEXT NOT NULL)"
            )
            conn.execute("PRAGMA user_version = 13")
        db._INITIALIZED.discard(str(Path(self.cfg["db_path"]).expanduser().resolve()))
        db.init_db(self.cfg)
        with db.connect(self.cfg) as conn:
            cols = [r[1] for r in conn.execute("PRAGMA table_info(segments)").fetchall()]
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        self.assertIn("text_raw", cols)
        self.assertGreaterEqual(version, 14)


class GlossaryBackfillJobsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.cfg = dict(cfg_mod.DEFAULTS)
        self.cfg.update({
            "db_path": str(root / "s.db"),
            "watch_dir": str(root / "inbox"),
            "library_dir": str(root / "lib"),
            "reports_dir": str(root / "rep"),
            "models_dir": str(root / "models"),
            "embedding_model": "",
            "chunk_chars": 1400,
        })
        for k in ("watch_dir", "library_dir", "reports_dir", "models_dir"):
            Path(self.cfg[k]).mkdir(parents=True, exist_ok=True)
        db.init_db(self.cfg)
        db.create_glossary_term(self.cfg, "WC-front", aliases=["висифронт"])

    def tearDown(self):
        self.tmp.cleanup()

    def _make_done(self, text="это висифронт"):
        src = Path(self.cfg["watch_dir"]) / f"a{mid_rand()}.wav"
        src.write_bytes(b"RIFF")
        mid = db.insert_scanned(self.cfg, src, f"fp{mid_rand()}", 1, 1.0, "a", "2026-01-01")
        db.claim_next_queued(self.cfg)
        segs = [{"start": 0.0, "end": 1.0, "speaker": "S1", "text": text}]
        db.save_transcription(self.cfg, mid, segs, list(segs), text, 10.0, "ru")
        db.save_summary(self.cfg, mid, "## S\nok", [], [], [])
        md_path = Path(self.cfg["library_dir"]) / f"m_{mid}.md"
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text("# placeholder", encoding="utf-8")
        db.finish_meeting(self.cfg, mid, str(md_path))
        return mid

    def test_enqueue_claim_finish_job(self):
        mid = self._make_done()
        enq = db.enqueue_glossary_backfill(self.cfg, [mid], rebuild_summary=True)
        self.assertEqual(len(enq["created_job_ids"]), 1)
        self.assertEqual(enq["skipped"], [])
        job = db.claim_next_glossary_backfill_job(self.cfg)
        self.assertIsNotNone(job)
        self.assertEqual(int(job["meeting_id"]), mid)
        self.assertEqual(job["status"], "processing")
        stats = json.loads(job["stats_json"])
        self.assertTrue(stats["rebuild_summary"])
        # second claim -> none
        self.assertIsNone(db.claim_next_glossary_backfill_job(self.cfg))
        db.finish_glossary_backfill_job(self.cfg, int(job["id"]), status="done", stats={"applied": True})
        jobs = db.list_glossary_backfill_jobs(self.cfg)
        self.assertEqual(jobs[0]["status"], "done")
        self.assertTrue(jobs[0]["stats"]["applied"])

    def test_enqueue_skips_duplicate_active_job(self):
        mid = self._make_done()
        db.enqueue_glossary_backfill(self.cfg, [mid])
        enq2 = db.enqueue_glossary_backfill(self.cfg, [mid])
        self.assertEqual(enq2["created_job_ids"], [])
        self.assertIn("уже в очереди", enq2["skipped"][0]["reason"])

    def test_migration_v16_adds_audit_columns(self):
        with db.connect(self.cfg) as conn:
            cols = [r[1] for r in conn.execute("PRAGMA table_info(meetings)").fetchall()]
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        self.assertIn("glossary_applied_at", cols)
        self.assertIn("glossary_rules_hash", cols)
        self.assertGreaterEqual(version, 16)

    def test_apply_sets_audit_fields(self):
        mid = self._make_done("это висифронт")
        res = pipeline.apply_glossary_to_meeting(self.cfg, mid)
        self.assertTrue(res["applied"], res)
        self.assertTrue(res.get("rules_hash"))
        meeting = db.get_meeting(self.cfg, mid)
        self.assertTrue(meeting.get("glossary_applied_at"))
        self.assertEqual(meeting.get("glossary_rules_hash"), res["rules_hash"])

    def test_rename_project_updates_non_manual_meetings(self):
        pid = db.create_glossary_project(self.cfg, "SSO")
        src = Path(self.cfg["watch_dir"]) / "p.wav"
        src.write_bytes(b"RIFF")
        mid = db.insert_scanned(self.cfg, src, f"fp{mid_rand()}", 1, 1.0, "p", "2026-01-01")
        with db.connect(self.cfg) as conn:
            conn.execute("UPDATE meetings SET project='SSO', project_manual=0 WHERE id=?", (mid,))
        db.update_glossary_project(self.cfg, pid, "SSO v2", "")
        meeting = db.get_meeting(self.cfg, mid)
        self.assertEqual(meeting["project"], "SSO v2")

    def test_recover_processing_resets_stuck_backfill_job(self):
        mid = self._make_done()
        enq = db.enqueue_glossary_backfill(self.cfg, [mid])
        job = db.claim_next_glossary_backfill_job(self.cfg)
        self.assertIsNotNone(job)
        self.assertEqual(job["status"], "processing")
        # simulate crash
        db.recover_processing(self.cfg)
        jobs = db.list_glossary_backfill_jobs(self.cfg)
        self.assertEqual(jobs[0]["status"], "queued")
        self.assertIn("прерван", jobs[0].get("error") or "")

    def test_worker_processes_backfill_job(self):
        import worker
        mid = self._make_done("это висифронт")
        db.enqueue_glossary_backfill(self.cfg, [mid], rebuild_summary=False)
        job = db.claim_next_glossary_backfill_job(self.cfg)
        self.assertIsNotNone(job)
        res = worker.process_glossary_backfill_job(self.cfg, job)
        self.assertEqual(res["status"], "done")
        self.assertTrue(res["applied"])
        meeting = db.get_meeting(self.cfg, mid)
        self.assertTrue(meeting.get("glossary_applied_at"))
        segs = db.get_segments(self.cfg, mid)
        self.assertEqual(segs[0]["text"], "это WC-front")
        self.assertEqual(segs[0]["text_raw"], "это висифронт")

    def test_worker_skips_noop_job(self):
        import worker
        mid = self._make_done("ничего не совпадает")
        db.enqueue_glossary_backfill(self.cfg, [mid])
        job = db.claim_next_glossary_backfill_job(self.cfg)
        res = worker.process_glossary_backfill_job(self.cfg, job)
        self.assertEqual(res["status"], "skipped")

    def test_migration_v14_to_v16(self):
        # simulate v14 DB
        with db.connect(self.cfg) as conn:
            conn.execute("DROP TABLE IF EXISTS glossary_backfill_jobs")
            # remove v16 columns if present (sqlite can't drop columns easily) - use fresh db approach
        # fresh DB at v14: create manually
        tmp2 = tempfile.TemporaryDirectory()
        root = Path(tmp2.name)
        cfg2 = dict(self.cfg)
        cfg2.update({
            "db_path": str(root / "s2.db"),
            "watch_dir": str(root / "inbox"),
            "library_dir": str(root / "lib"),
            "reports_dir": str(root / "rep"),
            "models_dir": str(root / "models"),
        })
        for k in ("watch_dir", "library_dir", "reports_dir", "models_dir"):
            Path(cfg2[k]).mkdir(parents=True, exist_ok=True)
        # build a v14-like DB
        db.init_db(cfg2)
        with db.connect(cfg2) as conn:
            conn.execute("DROP TABLE IF EXISTS glossary_backfill_jobs")
            # downgrade version to 14 and drop v16 columns simulation by recreating meetings
            conn.execute("PRAGMA user_version = 14")
        db_path = str(Path(cfg2["db_path"]).expanduser().resolve())
        db._INITIALIZED.discard(db_path)
        # ensure missing table triggers migration path
        with db.connect(cfg2) as conn:
            conn.execute("DROP TABLE IF EXISTS glossary_backfill_jobs")
        db._INITIALIZED.discard(db_path)
        db.init_db(cfg2)
        with db.connect(cfg2) as conn:
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            cols = [r[1] for r in conn.execute("PRAGMA table_info(meetings)").fetchall()]
            job_cols = [r[1] for r in conn.execute("PRAGMA table_info(glossary_backfill_jobs)").fetchall()]
        self.assertGreaterEqual(version, 16)
        self.assertIn("glossary_backfill_jobs", tables)
        self.assertIn("glossary_applied_at", cols)
        self.assertIn("glossary_rules_hash", cols)
        self.assertIn("attempts", job_cols)
        tmp2.cleanup()

if __name__ == "__main__":
    unittest.main()
