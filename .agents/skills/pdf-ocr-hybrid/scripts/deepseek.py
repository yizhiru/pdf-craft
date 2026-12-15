"""Local DeepSeek recognition and grounded-page parsing."""

from contextlib import contextmanager
import json
from pathlib import Path
import re
import tempfile

import pymupdf

from searchable_pdf import TableRows, text_runs

PROMPT = "<image>\n<|grounding|>Convert the document to markdown."
TAG = re.compile(r"<\|ref\|>(.*?)<\|/ref\|>\s*<\|det\|>(.*?)<\|/det\|>", re.DOTALL)

def parse_page(raw, book, source, number):
    matches = list(TAG.finditer(raw))
    blocks = []
    prefix = raw[: matches[0].start()] if matches else raw
    if prefix.strip():
        blocks.append(
            {"type": "text", "bbox_0_999": [[0, 0, 999, 999]], "text": prefix.strip()}
        )
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
        # Some grounded blocks repeat the opening coordinate marker.
        payload = re.sub(r"^(?:\s*<\|det\|>)+", "", m.group(2))
        boxes = json.loads(payload.replace("(", "[").replace(")", "]"))
        blocks.append(
            {
                "type": m.group(1),
                "bbox_0_999": boxes,
                "text": raw[m.end() : end].strip(),
            }
        )
    return {
        "book": book,
        "source_pdf": source.name,
        "pdf_page": number,
        "markdown": TAG.sub("", raw).strip(),
        "blocks": blocks,
    }


def independent_blocks(ref):
    blocks = []
    for line in ref["lines"]:
        text = line["text"].strip()
        if not text:
            continue
        xx, yy = zip(*line["quad_pt"])
        rect = [round(999 * min(xx) / ref["width_pt"], 3),
                round(999 * min(yy) / ref["height_pt"], 3),
                round(999 * max(xx) / ref["width_pt"], 3),
                round(999 * max(yy) / ref["height_pt"], 3)]
        if rect[2] > rect[0] and rect[3] > rect[1]:
            blocks.append({"type": "text", "bbox_0_999": [rect], "text": text,
                           "ocr_source": ref.get("model", "PP-OCRv5 Server"), "confidence": line["confidence"]})
    return blocks


def recover_invalid_layout(record, ref, page_rect):
    reason = None
    for block in record["blocks"]:
        text = block["text"]
        if block["type"] == "table" and text.lower().count("<tr") > 75:
            table = TableRows()
            table.feed(text)
            # An autoregressive loop can vary numbers while repeating other cells.
            patterns = [tuple(re.sub(r"[0-9]+", "#", cell) for cell in row) for row in table.rows]
            if len(set(patterns)) * 3 < len(patterns):
                reason = "repeated_table_rows"
                break
    if reason is None:
        matched = []
        for idx, block in enumerate(record["blocks"], 1):
            try:
                for _ in text_runs(page_rect, {"blocks": [block], "pdf_page": record["pdf_page"]}):
                    pass
            except ValueError as error:
                candidates = [b for b in independent_blocks(ref)
                              if b["text"] == block["text"].strip() and b["confidence"] >= .7]
                if len(candidates) != 1:
                    reason = str(error)
                    break
                block["bbox_0_999"] = candidates[0]["bbox_0_999"]
                block["bbox_source"] = ref.get("model", "PP-OCRv5 Server")
                matched.append(idx)
        if matched and reason is None:
            record["page_recovery"] = {"method": "independent_line_coordinates", "blocks": matched}
    if reason is None:
        return False
    blocks = independent_blocks(ref)
    if not blocks or not any(b["confidence"] >= .7 for b in blocks):
        raise ValueError(f"Page {record['pdf_page']} lacks usable independent text for {reason}")
    record.update(blocks=blocks, markdown="\n".join(b["text"] for b in blocks),
                  page_recovery={"method": "independent_line_ocr", "reason": reason, "lines": len(blocks)})
    return True


@contextmanager
def recognizer(model_path):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=True
    )
    model = (
        AutoModel.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True,
            use_safetensors=True,
            attn_implementation="eager",
            torch_dtype=torch.bfloat16,
        )
        .eval()
        .cuda()
    )
    with tempfile.TemporaryDirectory() as directory, torch.inference_mode():
        image = Path(directory) / "page.png"

        def recognize(rendered, prompt=PROMPT):
            rendered.save(image)
            return model.infer(
                tokenizer,
                prompt=prompt,
                image_file=str(image),
                output_path=directory,
                base_size=1024,
                image_size=768,
                crop_mode=True,
                save_results=False,
                eval_mode=True,
            )

        yield recognize


def page_image(page):
    from PIL import Image

    pix = page.get_pixmap(
        matrix=pymupdf.Matrix(2.75, 2.75), alpha=False, colorspace=pymupdf.csRGB
    )
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
