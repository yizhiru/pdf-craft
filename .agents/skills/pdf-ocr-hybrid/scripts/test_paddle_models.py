"""Check model selection and labels without loading model weights."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from deepseek import independent_blocks
from vertical_review import vertical_columns
from paddle import ModelType, OCRVersion, PaddleReader


class ModelSelectionTests(unittest.TestCase):
    def test_select_matched_models_and_preserve_source(self):
        for pattern, label, version, tier in (
            ("ch_PP-OCRv5_{}_server.onnx", "PP-OCRv5 Server", OCRVersion.PPOCRV5, ModelType.SERVER),
            ("PP-OCRv6_{}_medium.onnx", "PP-OCRv6 Medium", OCRVersion.PPOCRV6, ModelType.MEDIUM),
        ):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as folder, patch("paddle.RapidOCR") as ocr:
                for stage in ("det", "rec"):
                    (Path(folder) / pattern.format(stage)).touch()
                reader = PaddleReader(folder, cpu=True)
                opts = ocr.call_args.kwargs["params"]
                for stage in ("Det", "Rec"):
                    self.assertEqual(opts[f"{stage}.ocr_version"], version)
                    self.assertEqual(opts[f"{stage}.model_type"], tier)
                    self.assertEqual(opts[f"{stage}.model_path"], str(Path(folder) / pattern.format(stage.lower())))
                ref = {"lines": [{"text": "例", "quad_pt": [[1, 2], [5, 7]], "confidence": .9}],
                       "width_pt": 10, "height_pt": 10}
                self.assertEqual(independent_blocks(ref)[0]["ocr_source"], "PP-OCRv5 Server")
                ref["model"] = reader.label
                self.assertEqual(independent_blocks(ref)[0]["ocr_source"], label)

    def test_column_review_keeps_original_order_intact(self):
        ref = {"width_pt": 500, "lines": [{"line": i, "quad_pt": [[i*20, 0], [i*20+15, 150]]}
                                         for i in range(5)]}
        self.assertEqual(vertical_columns(ref), [])
        ref["lines"].extend([{"line": 5, "quad_pt": [[100, 0], [115, 150]]},
                             {"line": 6, "quad_pt": [[60, 0], [64, 120]]}])
        self.assertEqual([row["line"] for row in vertical_columns(ref)], [5, 4, 3, 2, 1, 0])
        self.assertEqual([row["line"] for row in ref["lines"]], list(range(7)))

    def test_reject_mixed_or_ambiguous_models(self):
        with tempfile.TemporaryDirectory() as folder:
            for stage in ("det", "rec"):
                (Path(folder) / f"ch_PP-OCRv5_{stage}_server.onnx").touch()
                (Path(folder) / f"PP-OCRv6_{'rec' if stage == 'det' else 'det'}_medium.onnx").touch()
                with self.assertRaises(ValueError):
                    PaddleReader(folder, cpu=True)


if __name__ == "__main__":
    unittest.main()
