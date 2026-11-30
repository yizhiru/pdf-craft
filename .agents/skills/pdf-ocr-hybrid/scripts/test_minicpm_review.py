"""Regression tests for candidate-only OCR and human-approved publication."""
import argparse
from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pymupdf

from fusion import apply, proposals
from hybrid_ocr import add_minicpm_options, minicpm_url
from minicpm_review import DEFAULT_MODEL, profile, read_region, write_report


class ReviewTests(unittest.TestCase):
    def test_candidate_needs_an_explicit_decision(self):
        text = "ずいぶん長いね。"
        original = {"pdf_page": 284, "markdown": text + "\n",
                    "blocks": [{"text": text, "type": "text", "bbox_0_999": [[1, 2, 300, 30]]}]}
        p = {"type": "body-insertion", "block": 0, "bbox": [1, 2, 300, 30],
             "text": "長いわね", "original_anchor": "長いね", "offset": text.index("ね"),
             "addition": "わ", "concordant": True}
        read = Mock(return_value={"source_read": "長いわね。"})
        self.assertEqual(apply(deepcopy(original), [], read, {}, "doc")["review"], [])
        read.assert_not_called()
        result = apply(deepcopy(original), [p], read, {}, "doc")
        read.assert_called_once_with(p["bbox"])
        item, = result["review"]
        self.assertEqual((item["status"], item["agreement"]), ("unresolved", "accepted"))
        self.assertEqual(result["markdown"], original["markdown"])
        for choice, expected in [("accepted", "長いわね"), ("rejected", "長いね"),
                                 ({"replacement": "よ"}, "長いよね")]:
            reviewed = apply(deepcopy(original), [p], read, {item["id"]: choice}, "doc")
            self.assertEqual(reviewed["markdown"], "ずいぶん" + expected + "。\n")

    def test_old_paddle_fallback_becomes_pending_lines(self):
        record = {"pdf_page": 2, "markdown": "一行", "page_recovery": {"method": "paddle_page_fallback"},
                  "blocks": [{"text": "一行", "type": "text", "bbox_0_999": [[5, 10, 100, 50]]}]}
        plan = proposals(record, {}, [], 0)
        result = apply(record, plan, lambda bbox: {"source_read": "一行"}, {}, "doc")
        self.assertEqual(result["markdown"], "")
        self.assertEqual(result["review"][0]["status"], "unresolved")

    def test_minicpm_requires_explicit_opt_in(self):
        parser = argparse.ArgumentParser()
        add_minicpm_options(parser)
        with patch.dict(os.environ, {"PDF_CRAFT_MINICPM_URL": "http://localhost:8123"}):
            self.assertIsNone(minicpm_url(parser.parse_args([])))
            self.assertEqual(minicpm_url(parser.parse_args(["--minicpm-review"])), "http://localhost:8123")
            explicit = ["--minicpm-url", "http://localhost:8124"]
            self.assertEqual(minicpm_url(parser.parse_args(explicit)), "http://localhost:8124")
        self.assertNotEqual(profile(None, DEFAULT_MODEL), profile("http://localhost:8123", DEFAULT_MODEL))

    def test_default_saves_crop_and_report_without_model_call(self):
        with TemporaryDirectory() as folder, pymupdf.open() as doc:
            page = doc.new_page(width=400, height=600)
            output = Path(folder)
            with patch("minicpm_review.transcribe") as server:
                item = read_region(page, [80, 50, 400, 72], output)
                server.assert_not_called()
            self.assertTrue((output / item["crop"]).is_file())
            self.assertNotIn("minicpm_model", item)
            report_row = dict(item, id="test", status="unresolved", agreement="unresolved",
                              pdf_page=1, printed_page="5", source_pdf="scan.pdf",
                              primary_context="原文", text="候选")
            write_report(output, [report_row])
            report = (output / "疑点复核" / "复核.html").read_text(encoding="utf8")
            self.assertIn("原文", report)
            self.assertIn("候选", report)
            self.assertNotIn("MiniCPM", report)

    def test_read_retries_failed_crops_and_caches_only_completed_reads(self):
        with TemporaryDirectory() as folder, pymupdf.open() as doc:
            page = doc.new_page(width=400, height=600)
            out = Path(folder)
            box = [80, 50, 400, 72]
            with patch("minicpm_review.transcribe", side_effect=[OSError("offline"), "原文"]) as server:
                first = read_region(page, box, out, "http://localhost", "mini")
                self.assertIn("minicpm_error", first)
                second = read_region(page, box, out, "http://localhost", "mini")
                self.assertEqual(read_region(page, box, out, "http://localhost", "mini"), second)
                self.assertEqual(server.call_count, 2)
                png = (out / second["crop"]).read_bytes()
                self.assertEqual(png, server.call_args.args[2])
                self.assertEqual(second["source_read"], "原文")
                with pymupdf.open(stream=png, filetype="png") as crop:
                    self.assertLess(crop[0].rect.height, page.rect.height)


if __name__ == "__main__":
    unittest.main()
