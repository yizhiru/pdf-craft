"""Place DeepSeek OCR text over its original scan without changing page pixels."""

import math
import re
import tempfile
import unicodedata
from html.parser import HTMLParser
from pathlib import Path

import pymupdf
from pdf_font import make_font, obj


class TableRows(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows = []
        self.row = []
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.cell = []
        elif tag == "br" and self.cell is not None:
            self.cell.append(" ")

    def handle_data(self, text):
        if self.cell is not None:
            self.cell.append(text)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.row.append("".join(self.cell).strip())
            self.cell = None
        elif tag == "tr" and self.row:
            self.rows.append(self.row)


def wrap_text(text, count):
    # The OCR gives paragraph boxes, so internal line positions are estimates.
    count = min(max(1, count), len(text))
    weights = [
        2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text
    ]
    width = sum(weights) / count
    lines = []
    used = start = 0
    for i, weight in enumerate(weights, 1):
        used += weight
        if len(lines) < count - 1 and used >= width * (len(lines) + 1):
            lines.append(text[start:i])
            start = i
    if start < len(text):
        lines.append(text[start:])
    return lines


def text_runs(page, record):
    for block in record["blocks"]:
        text = block["text"].strip()
        if not text:
            continue
        boxes = block["bbox_0_999"]
        if not boxes:
            raise ValueError(f"Missing text box on PDF page {record['pdf_page']}")
        # A model block can associate the same text with multiple regions.
        # Use their union so the text appears exactly once in the text layer.
        box = pymupdf.EMPTY_RECT()
        for left, top, right, bottom in boxes:
            box |= pymupdf.Rect(
                left * page.width / 999,
                top * page.height / 999,
                right * page.width / 999,
                bottom * page.height / 999,
            )
        box &= page
        if box.is_empty:
            raise ValueError(f"Invalid text box on PDF page {record['pdf_page']}")
        if block["type"] == "table" and "<tr" in text.lower():
            table = TableRows()
            table.feed(text)
            if table.rows:
                for row_id, row in enumerate(table.rows):
                    for col, cell in enumerate(row):
                        if cell:
                            yield (
                                cell.replace("\n", " "),
                                pymupdf.Rect(
                                    box.x0 + box.width * col / len(row),
                                    box.y0 + box.height * row_id / len(table.rows),
                                    box.x0 + box.width * (col + 1) / len(row),
                                    box.y0
                                    + box.height * (row_id + 1) / len(table.rows),
                                ),
                                False,
                            )
                continue
        lines = [
            re.sub(r"^#{1,6}\s+", "", line.strip())
            for line in text.splitlines()
            if line.strip()
        ]
        if block.get("vertical"):
            yield "".join(lines), box, True
            continue
        if len(lines) == 1:
            width_em = sum(
                1 if unicodedata.east_asian_width(c) in ("W", "F") else 0.55
                for c in lines[0]
            )
            n = round(math.sqrt(max(1.0, width_em * box.height / (1.3 * box.width))))
            lines = wrap_text(lines[0], n)
        for i, line in enumerate(lines):
            if line.strip():
                yield (
                    line,
                    pymupdf.Rect(
                        box.x0,
                        box.y0 + i * box.height / len(lines),
                        box.x1,
                        box.y0 + (i + 1) * box.height / len(lines),
                    ),
                    False,
                )


def write_searchable(source, records, output, labels):
    output = Path(output)
    pages = [int(r["pdf_page"]) for r in records]
    if not pages or len(set(pages)) != len(pages):
        raise ValueError("Expected distinct, one-based PDF page numbers")
    with pymupdf.open(source) as doc, pymupdf.open() as overlays:
        if min(pages) < 1 or max(pages) > len(doc):
            raise ValueError("Page outside source PDF")
        if pages != list(range(1, len(doc) + 1)):
            doc.select([p - 1 for p in pages])
            doc.set_toc([])
        if len(labels) != len(pages):
            raise ValueError("Every exported page requires a label, which may be empty")
        if not all(isinstance(label, str) for label in labels):
            raise TypeError("Printed page labels must be strings")
        doc.set_page_labels(
            [{"startpage": i, "prefix": label, "style": "", "firstpagenum": 1}
             for i, label in enumerate(labels)]
        )
        runs = [list(text_runs(doc[i].rect, r)) for i, r in enumerate(records)]
        chars = sorted({c for run in runs for s, _, _ in run for c in s})
        if len(chars) > 65535:
            raise ValueError("Text layer exceeds CID font capacity")
        ids = {c: i for i, c in enumerate(chars, 1)}
        font = make_font(overlays, ids)
        resources = obj(overlays, f"<< /Font << /OCR {font} 0 R >> >>")
        indices = []
        for i, run in enumerate(runs):
            if not run:
                continue
            rect = doc[i].rect
            overlay = overlays.new_page(width=rect.width, height=rect.height)
            overlays.xref_set_key(overlay.xref, "Resources", f"{resources} 0 R")
            body = ["q", "BT", "/OCR 1 Tf", "3 Tr"]
            for text, box, vertical in run:
                encoded = "".join(f"{ids[ch]:04x}" for ch in text)
                if vertical:
                    # The glyphless font advances by half an em along the text axis.
                    x = box.x0 + 0.15 * box.width
                    y = rect.height - box.y0
                    body.append(f"0 {-2*box.height/len(text):.6f} {box.width:.6f} 0 {x:.6f} {y:.6f} Tm <{encoded}> Tj")
                    continue
                scale_x = 2 * box.width / len(text)
                y = rect.height - box.y1 + 0.15 * box.height
                body.append(
                    f"{scale_x:.6f} 0 0 {box.height:.6f} {box.x0:.6f} {y:.6f} Tm <{encoded}> Tj"
                )
            body.extend(["ET", "Q"])
            overlay.set_contents(
                obj(overlays, "<< >>", "\n".join(body).encode("ascii"))
            )
            indices.append((i, overlay.number))
        for page_index, overlay_index in indices:
            page = doc[page_index]
            page.show_pdf_page(page.rect, overlays, overlay_index, overlay=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
            tmp = Path(temporary) / "output.pdf"
            doc.save(tmp, garbage=3, deflate=True)
            with pymupdf.open(tmp) as check:
                if len(check) != len(pages):
                    raise ValueError("Unexpected output page count")
            tmp.replace(output)
