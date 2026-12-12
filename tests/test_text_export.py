import unittest
from unittest import mock

from ui.pages.common import markdown_to_plain, strip_frontmatter, summary_pdf


class TextExportTests(unittest.TestCase):
    def test_frontmatter_stripped(self):
        md = (
            "---\n"
            "id: 9\n"
            "date: 2026-12-03\n"
            'source_file: "a.mp4"\n'
            "---\n"
            "# Title\n\nText body\n"
        )
        out = markdown_to_plain(md)
        self.assertNotIn("id: 9", out)
        self.assertNotIn("source_file", out)
        self.assertIn("Title", out)
        self.assertIn("Text body", out)

    def test_horizontal_rule_not_eaten(self):
        md = "---\nintro\n---\nbody\n---\nfooter\n"
        out = markdown_to_plain(md)
        self.assertIn("intro", out)
        self.assertIn("body", out)
        self.assertIn("footer", out)

    def test_strip_frontmatter_requires_key_value_lines(self):
        self.assertEqual(strip_frontmatter("no frontmatter"), "no frontmatter")
        self.assertEqual(strip_frontmatter("---\nintro\n---\nbody"), "---\nintro\n---\nbody")
        self.assertEqual(
            strip_frontmatter("---\nid: 1\n---\nbody"), "body"
        )

    def test_inline_markdown_stripped(self):
        out = markdown_to_plain("## H\n\n- item\n\n**bold** and [link](http://x)\n")
        self.assertNotIn("##", out)
        self.assertNotIn("**", out)
        self.assertNotIn("](http", out)
        self.assertIn("bold and link", out)
        self.assertIn("• item", out)

    def test_summary_pdf_strips_frontmatter(self):
        with mock.patch(
            "secretary.report_export.markdown_to_pdf_bytes", return_value=b"%PDF-fake"
        ) as pdf_mock:
            out = summary_pdf("---\nid: 1\ndate: 2026-01-01\n---\n# T\n", "T")
        self.assertEqual(out, b"%PDF-fake")
        src = pdf_mock.call_args[0][0]
        self.assertNotIn("id: 1", src)
        self.assertIn("# T", src)


if __name__ == "__main__":
    unittest.main()
