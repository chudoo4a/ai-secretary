import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from secretary import config as cfg_mod
from secretary import db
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


if __name__ == "__main__":
    unittest.main()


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
        db.finish_meeting(self.cfg, mid, str(Path(self.cfg["library_dir"]) / "m.md"))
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


def mid_rand() -> str:
    import uuid
    return uuid.uuid4().hex[:8]
