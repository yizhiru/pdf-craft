"""Coordinate-bearing PP-OCRv5 reads from full pages and image regions."""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pymupdf
from rapidocr import ModelType, OCRVersion, RapidOCR
from rapidocr.inference_engine.onnxruntime.main import ONNXRuntimeError


def engine(model_dir, cpu=False):
    opts = {
        "Global.use_cls": False, "Global.text_score": .24, "Global.log_level": "warning",
        "Det.limit_type": "max", "Det.limit_side_len": 1120,
        "Det.mean": [.485, .456, .406], "Det.std": [.229, .224, .225],
        "Rec.rec_batch_num": 8,
        "EngineConfig.onnxruntime.intra_op_num_threads": 3,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
    }
    for stage in ("Det", "Rec"):
        opts[f"{stage}.model_path"] = str(model_dir / f"ch_PP-OCRv5_{stage.lower()}_server.onnx")
        opts[f"{stage}.model_type"] = ModelType.SERVER
        opts[f"{stage}.ocr_version"] = OCRVersion.PPOCRV5
    if not cpu and "CUDAExecutionProvider" in ort.get_available_providers():
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(directory="")
        opts["EngineConfig.onnxruntime.use_cuda"] = True
        prefix = "EngineConfig.onnxruntime.cuda_ep_cfg."
        opts.update({prefix + k: v for k, v in {
            "cudnn_conv_algo_search": "HEURISTIC", "cudnn_conv_use_max_workspace": 0,
            "gpu_mem_limit": 2600000000, "arena_extend_strategy": "kSameAsRequested",
        }.items()})
    return RapidOCR(params=opts)


class PaddleReader:
    def __init__(self, model_dir, cpu=False):
        self.model_dir = Path(model_dir)
        self.cpu = cpu
        self.model = engine(self.model_dir, cpu)
        self.backup = None

    def read(self, page, scale=2.75, bbox=None):
        rect = None
        if bbox is not None:
            x0, y0, x1, y1 = bbox
            w, h = page.rect.width, page.rect.height
            rect = pymupdf.Rect(max(0, x0-8)*w/999, max(0, y0-8)*h/999,
                                min(999, x1+8)*w/999, min(999, y1+8)*h/999)
            if rect.is_empty:
                return []
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=rect,
                              alpha=False, colorspace=pymupdf.csRGB)
        rgb = np.frombuffer(pix.samples_mv, np.uint8).reshape(pix.height, pix.width, 3)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        try:
            ans = self.model(bgr)
        except ONNXRuntimeError as exc:
            if self.cpu or not any(w in str(exc).lower() for w in ("cuda", "cudnn", "memory", "allocat")):
                raise
            if self.backup is None:
                self.backup = engine(self.model_dir, cpu=True)
            ans = self.backup(bgr)
        return [
            {"line": i+1, "text": t, "confidence": float(ans.scores[i]),
             "quad_pt": [[float(x+pix.x)/scale, float(y+pix.y)/scale] for x, y in ans.boxes[i]]}
            for i, t in enumerate(ans.txts or ())
        ]
