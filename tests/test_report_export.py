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
        # DejaVu font name should appear when registered
        self.assertIn(b"DejaVu", pdf)
