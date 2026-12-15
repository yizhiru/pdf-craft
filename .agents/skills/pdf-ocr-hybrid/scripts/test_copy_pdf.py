"""Side-by-side PDF regression tests using generated pages and frozen OCR strings."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pymupdf

from copy_pdf import FILENAME, write_copy_pdf
from hybrid_ocr import stage_export


class CopyPDFTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = self.folder / "source.pdf"
        with pymupdf.open() as pdf:
            for n in range(1, 5):
                page = pdf.new_page(width=280, height=400)
                if n != 4:
                    page.insert_text((30, 40), f"Page {n}")
                if n == 2:
                    page.set_rotation(90)
            pdf.set_toc([[1, "One", 1], [2, "Two", 2], [1, "Three", 3], [2, "Four", 4]])
            pdf.save(self.source)
        self.out = self.folder / FILENAME

    def test_selected_rotated_blank_and_nested_bookmarks(self):
        md = ("## 日语\nV-~~ます~~\n"
              "<table><tr><td>例</td><td>一&amp;二<br>三</td></tr></table>")
        records = [dict(pdf_page=2, markdown=md), dict(pdf_page=4, markdown="")]
        with pymupdf.open(self.source) as doc:
            stats = write_copy_pdf(doc, records, self.out, ["iv", ""])
            self.assertEqual(doc[1].rotation, 90)
        self.assertEqual(stats["bookmarks"], 2)
        with pymupdf.open(self.out) as out:
            self.assertEqual(out.get_toc(), [[1, "Two", 1], [1, "Four", 2]])
            self.assertEqual(out[0].get_label(), "iv")
            body = out[0].get_text(clip=pymupdf.Rect(400, 38, 1000, 280))
            self.assertEqual("".join(body.split()), "日语V-ます例｜一&二三")
            self.assertIn("扫描第4页", out[1].get_text())
            self.assertEqual(out[1].get_label(), "")

    def test_dense_page_and_custom_bookmarks(self):
        toc = self.folder / "toc.json"
        toc.write_text('[[1, "Part", 1], [2, "Example", 3]]')
        rows = [dict(pdf_page=3, markdown="\n".join(["日本語の長い文。" * 16] * 55))]
        with pymupdf.open(self.source) as doc:
            write_copy_pdf(doc, rows, self.out, ["20"], toc)
        with pymupdf.open(self.out) as out:
            self.assertEqual(out.get_toc(), [[1, "Example", 1]])
            self.assertEqual(len(out), 1)
            self.assertGreater(out[0].rect.height, 400)
            self.assertEqual(out[0].get_text().count("日本語"), 55 * 16)

    def test_export_rebuilds_both_pdfs_and_protects_old_outputs_on_failure(self):
        work = self.folder / ".ocr-work"
        args = SimpleNamespace(source=self.source, output=self.folder, no_vertical=False)
        (work / "paddle").mkdir(parents=True)
        (work / "paddle/1.json").write_text('{"ref":{"lines":[]}}')
        files = [self.out, self.folder / "可搜索.pdf", self.folder / "识别文本.md",
                 self.folder / "pages.jsonl", work / "export.json"]
        with pymupdf.open(self.source) as doc:
            for tag, text in [("first", "最初の本文"), ("second", "校訂後の本文")]:
                block = dict(type="text", text=text, bbox_0_999=[[80, 200, 900, 270]])
                r = dict(pdf_page=1, markdown=text, review=[], blocks=[block])
                verified = work / f"verified-{tag}"
                verified.mkdir()
                (verified / "1.json").write_text(json.dumps(r))
                stage_export(args, doc, [1], work, {1: "5"}, tag, {})
                with pymupdf.open(self.out) as pdf:
                    self.assertTrue(pdf[0].search_for(text))
                    self.assertEqual(pdf[0].get_label(), "5")
                self.assertEqual(json.loads(files[-1].read_text())["copy_pdf"]["pages"], 1)
            snapshot = [p.read_bytes() for p in files]
            with patch("hybrid_ocr.write_copy_pdf", side_effect=ValueError("bad transcript")):
                with self.assertRaisesRegex(ValueError, "bad transcript"):
                    stage_export(args, doc, [1], work, {1: "5"}, "first", {})
            self.assertEqual(snapshot, [p.read_bytes() for p in files])


if __name__ == "__main__":
    unittest.main()
