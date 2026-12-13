import unittest

from secretary.report_export import markdown_to_docx_bytes, markdown_to_pdf_bytes


class ReportExportTests(unittest.TestCase):
    def test_docx_and_pdf_bytes(self):
        md = "# Заголовок\n\nТекст [1].\n\n## Источники\n1. Источник\n- пункт\n"
        docx = markdown_to_docx_bytes(md, "Тест")
        pdf = markdown_to_pdf_bytes(md, "Тест")
        self.assertGreater(len(docx), 1000)
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertGreater(len(pdf), 1000)

    def test_pdf_cyrillic(self):
        md = "# Привет\n\nРусский текст и источники [1]"
        pdf = markdown_to_pdf_bytes(md, "Тест")
        # Должен использоваться один из Unicode-шрифтов (или fallback).
        self.assertTrue(any(name in pdf for name in (b"DejaVu", b"Liberation", b"NotoSans", b"Helvetica")))

    def test_update_report_paths_clears_export_error(self):
        import tempfile
        from secretary import db, config as cfg_mod
        tmp=tempfile.TemporaryDirectory(); root=__import__('pathlib').Path(tmp.name)
        cfg=dict(cfg_mod.DEFAULTS)
        cfg.update({k:str(root/k) for k in ['db_path','watch_dir','library_dir','reports_dir','models_dir']})
        cfg['db_path']=str(root/'s.db')
        for k in ['watch_dir','library_dir','reports_dir','models_dir']:
            __import__('pathlib').Path(cfg[k]).mkdir(parents=True, exist_ok=True)
        db.init_db(cfg)
        reports_dir = __import__('pathlib').Path(cfg['reports_dir'])
        rid=db.insert_report(cfg,'t','r','p','content',str(reports_dir/'r.md'))
        db.update_report_export_status(cfg,rid,docx_status='error',export_error='boom')
        db.update_report_paths(cfg,rid,path_docx=str(reports_dir/'r.docx'))
        r=db.get_report(cfg,rid)
        self.assertEqual(r['docx_status'],'ok')
        # export_error clears only when all formats are ok/skipped
        self.assertEqual(r.get('export_error') or '', 'boom')
        db.update_report_paths(cfg,rid,path_pdf=str(reports_dir/'r.pdf'))
        r=db.get_report(cfg,rid)
        self.assertEqual(r.get('export_error') or '', '')
        tmp.cleanup()
