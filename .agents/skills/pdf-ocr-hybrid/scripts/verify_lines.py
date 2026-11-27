"""Cross-check possible omissions against an independent OCR and a fresh image crop."""

import hashlib
import re
import unicodedata
from difflib import SequenceMatcher
from statistics import median

from PIL import Image

JAPANESE = re.compile(r"[ぁ-ゖァ-ヺー一-龯々]")
KANA = re.compile(r"[ぁ-ゖァ-ヺ]")
LAYOUT_TAG = re.compile(r"<\|ref\|>.*?<\|/det\|>", re.DOTALL)


def indexed_text(text):
    """Match letters/digits while retaining the exact source offset for a splice."""
    value = []
    offsets = []
    for i, ch in enumerate(text):
        for c in unicodedata.normalize("NFKC", ch):
            if c.isalnum():
                value.append(c)
                offsets.append(i)
    return "".join(value), offsets


def rows_in_block(reference, box):
    w, h = reference["width_pt"], reference["height_pt"]
    x0, y0, x1, y1 = box
    spans = []
    for line in reference["lines"]:
        xs, ys = zip(*line["quad_pt"])
        left, right = min(xs) * 999 / w, max(xs) * 999 / w
        top, bottom = min(ys) * 999 / h, max(ys) * 999 / h
        cy = (top + bottom) / 2
        if x0 - 2 <= (left + right) / 2 <= x1 + 2 and y0 - 2 <= cy <= y1 + 2:
            spans.append((cy, left, top, right, bottom, line))
    if not spans:
        return []
    height = median(s[4] - s[2] for s in spans)
    rows = []
    for span in sorted(spans, key=lambda s: s[0]):
        if span[4] - span[2] < 0.66 * height:
            continue
        if not rows or span[0] - rows[-1][0][0] > 0.46 * height:
            rows.append([])
        rows[-1].append(span)
    return [sorted(row, key=lambda s: s[1]) for row in rows]


def candidate_edits(block, ref):
    # Tables and ungrounded text do not provide a reliable single line location.
    if (
        block["type"] not in ("text", "sub_title", "title")
        or len(block["bbox_0_999"]) != 1
    ):
        return
    old, offsets = indexed_text(block["text"])
    if not old:
        return
    rows = rows_in_block(ref, block["bbox_0_999"][0])
    segments = []
    where = []
    for row_id, row in enumerate(rows):
        for *_, l in row:
            txt, _ = indexed_text(l["text"])
            segments.append(txt)
            where.extend([(row_id, l["confidence"])] * len(txt))
    other = "".join(segments)
    if not other:
        return
    matcher = SequenceMatcher(None, old, other, autojunk=False)
    if matcher.ratio() < 0.65:
        return
    ops = matcher.get_opcodes()
    for j, (tag, a, b, c, d) in enumerate(ops):
        if tag != "insert" or not 0 < j < len(ops) - 1 or not 1 <= d - c <= 16:
            continue
        if ops[j - 1][0] != "equal" or ops[j + 1][0] != "equal":
            continue
        addition = other[c:d]
        if not all(JAPANESE.fullmatch(ch) for ch in addition):
            continue
        rid = where[c][0]
        if any(row != rid or conf < 0.75 for row, conf in where[c:d]):
            continue
        row = rows[rid]
        row_left = c
        while row_left and where[row_left - 1][0] == rid:
            row_left -= 1
        row_right = d
        while row_right < len(where) and where[row_right][0] == rid:
            row_right += 1
        pre = min(6, a - ops[j - 1][1], c - row_left)
        post = min(6, ops[j + 1][2] - b, row_right - d)
        if min(pre, post) < 1 or pre + post < 5:
            continue
        neighborhood = other[c - pre : d + post]
        if not KANA.search(neighborhood) or other.count(neighborhood) != 1:
            continue
        # For an insertion next to punctuation, align source punctuation as well
        # (e.g. distinguish 学ぶ「た形」 from 学ぶた「形」).
        source = block["text"]
        before, after = offsets[a - 1] + 1, offsets[a]
        between = source[before:after]
        pos = before if between and between[0] in "」』”’）)]】。、，,." else after
        bbox = [
            min(s[1] for s in row),
            min(s[2] for s in row),
            max(s[3] for s in row),
            max(s[4] for s in row),
        ]
        yield {
            "offset": pos,
            "addition": addition,
            "anchor": neighborhood,
            "original_anchor": old[a - pre : b + post],
            "bbox": bbox,
            "reference_text": " ".join(s[-1]["text"] for s in row),
        }


def line_image(image, bounds):
    w, h = image.size
    left, top, right, bottom = bounds
    # Preserve source resolution, including small characters near the baseline.
    pad_y = max(2, (bottom - top) * 0.18)
    rect = (
        max(0, int((left - 9) * w / 999)),
        max(0, int((top - pad_y) * h / 999)),
        min(w, round((right + 9) * w / 999)),
        min(h, round((bottom + pad_y) * h / 999)),
    )
    strip = image.crop(rect)
    side = max(strip.width + 40, strip.height + 40, 768)
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(strip, ((side - strip.width) // 2, (side - strip.height) // 2))
    return canvas


def repair_page(record, ref, get_image, read_crop, read_free, decisions):
    audit = []
    image = None
    free = None
    original_page, _ = indexed_text(record["markdown"])
    original_blocks = [b["text"] for b in record["blocks"]]
    changed = False
    for n, block in enumerate(record["blocks"], 1):
        edits = []
        block_id = hashlib.sha256(block["text"].encode("utf8")).hexdigest()
        for candidate in candidate_edits(block, ref):
            if image is None:
                image = get_image()
            crop = LAYOUT_TAG.sub(
                "", read_crop(line_image(image, candidate["bbox"]))
            ).strip()
            recognized, _ = indexed_text(crop)
            corrected = candidate["anchor"]
            original = candidate["original_anchor"]
            event = {
                "block": n,
                "block_sha256": block_id,
                **candidate,
                "crop_text": crop,
                "status": "review",
            }
            if recognized.count(corrected) == 1 and original not in recognized:
                event.update(
                    status="applied", basis="independent_line_and_centered_crop"
                )
            # A full-page reading only provides local evidence if both anchors
            # disambiguate this occurrence from every other example on the page.
            elif (
                len(corrected) >= 8
                and original_page.count(original) == 1
                and corrected not in original_page
            ):
                if free is None:
                    free, _ = indexed_text(LAYOUT_TAG.sub("", read_free(image)))
                if free.count(corrected) == 1 and original not in free:
                    event.update(
                        status="applied", basis="independent_line_and_unique_free_ocr"
                    )
            key = (
                record["pdf_page"],
                n,
                block_id,
                candidate["offset"],
                candidate["addition"],
            )
            if key in decisions:
                decision = decisions[key]
                event.update(
                    status="applied" if decision["accept"] else "rejected",
                    basis="source_image_review",
                    note=decision["note"],
                )
            audit.append(event)
            if event["status"] == "applied":
                edits.append((candidate["offset"], candidate["addition"]))
        for pos, addition in sorted(edits, reverse=True):
            s = block["text"]
            block["text"] = s[:pos] + addition + s[pos:]
            changed = True
    if changed:
        # Preserve inter-block whitespace and the locations of duplicate sentences.
        source = record["markdown"]
        parts = []
        cursor = 0
        for before, block in zip(original_blocks, record["blocks"], strict=True):
            if not before:
                continue
            start = source.index(before, cursor)
            parts.extend((source[cursor:start], block["text"]))
            cursor = start + len(before)
        parts.append(source[cursor:])
        record["markdown"] = "".join(parts)
    record["omission_checks"] = audit
    return record
