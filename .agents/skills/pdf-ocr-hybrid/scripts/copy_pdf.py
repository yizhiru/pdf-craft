"""Place each selected scan beside its reviewed, selectable OCR transcript."""
import argparse
import json
import os
import re
import tempfile
from itertools import groupby
from pathlib import Path

import pymupdf

from searchable_pdf import TableRows

FILENAME = "原页对照-可复制文字版.pdf"
PANEL = 600
MARGIN = 22


def paragraphs(markdown):
    """Linearize OCR tables in row order, retaining text if markup is malformed."""
    for part in re.split(r"(<table\b.*?</table>)", markdown, flags=re.S | re.I):
        if part.lower().startswith("<table"):
            table = TableRows()
            table.feed(part)
            table.close()
            if table.rows:
                for row in table.rows:
                    yield "　｜　".join(" ".join(cell.split()) for cell in row), False
                continue
        for line in part.splitlines():
            line = line.strip().replace("\t", "    ")
            if line and line != "---":
                body = re.sub(r"^#{1,6}\s+", "", line)
                yield body, body != line


class Fonts:
    def __init__(self):
        self.fonts = {"CopyCJK": pymupdf.Font("cjk")}
        path = os.environ.get("PDF_CRAFT_COPY_FONT")
        if path:
            self.fonts["CopyExtra"] = pymupdf.Font(fontfile=path)
        fallback = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
        if fallback.is_file():
            self.fonts["CopySymbol"] = pymupdf.Font(fontfile=str(fallback))
        self.buffers = {name: font.buffer for name, font in self.fonts.items()}
        self.widths = {}
        self.names = {}

    def measure(self, char):
        if char not in self.widths:
            for name, font in self.fonts.items():
                if font.has_glyph(ord(char)):
                    self.names[char] = name
                    self.widths[char] = font.text_length(char, fontsize=1)
                    break
            else:
                raise ValueError(f"Missing U+{ord(char):04X} in copy PDF fonts. "
                                 "Set PDF_CRAFT_COPY_FONT to a font containing that character.")
        return self.widths[char]

    def draw(self, page, shape, x, y, text, size, color):
        for char in text:
            self.measure(char)
        for name, chars in groupby(text, self.names.__getitem__):
            run = "".join(chars)
            page.insert_font(fontname=name, fontbuffer=self.buffers[name])
            shape.insert_text((x, y), run, fontsize=size, fontname=name, color=color)
            x += sum(self.widths[c] for c in run) * size


def layout(lines, size, fonts):
    y = 0
    result = []
    for raw, heading in lines:
        strikes = []
        def unmark(match):
            start = match.start() - 4 * len(strikes)
            strikes.append((start, start + len(match[1])))
            return match[1]

        text = re.sub(r"~~(.+?)~~", unmark, raw)
        pt = size * (1.08 if heading else 1)
        widths = [fonts.measure(c) * pt for c in text]
        i = 0
        while i < len(text):
            j, used = i, 0
            while j < len(text) and used + widths[j] <= PANEL - 2 * MARGIN - 2:
                used += widths[j]
                j += 1
            if j < len(text):
                while j > i + 1 and text[j] in "、。，：）】」！？』":
                    j -= 1
                # Prefer a nearby sentence boundary to splitting a short phrase.
                j = max((k + 1 for k in range(max(i + 1, j - 9), j)
                         if text[k] in "。！？" and text[k + 1] not in "」』）】"), default=j)
            j = max(i + 1, j)
            bars = [(sum(widths[i:max(i, a)]), sum(widths[i:min(j, b)]))
                    for a, b in strikes if a < j and b > i]
            y += pt * 1.31
            result.append((text[i:j], heading, pt, y, bars))
            i = j
        y += size * .13
    return y + 61, result


def add_page(out, scan, record, label, fonts):
    lines = list(paragraphs(record["markdown"]))
    width, height = scan.rect.width, scan.rect.height
    size = 14
    while True:
        required, runs = layout(lines, size, fonts)
        if required <= height or size <= 7.5:
            break
        size -= .25
    # Keep a single pair even for a very short scan or a dense table.
    page = out.new_page(width=width + PANEL, height=max(height, required))
    if scan.rotation or scan.first_annot or scan.first_widget:
        # Normalize just this imported page without modifying the source document.
        with pymupdf.open() as normalized:
            normalized.insert_pdf(scan.parent, from_page=scan.number, to_page=scan.number)
            if scan.first_annot or scan.first_widget:
                normalized.bake()
            if scan.rotation:
                normalized[0].remove_rotation()
            if normalized[0].get_contents():
                page.show_pdf_page(scan.rect, normalized, 0)
    elif scan.get_contents():
        page.show_pdf_page(scan.rect, scan.parent, scan.number)
    page.draw_line((width + 1, 0), (width + 1, page.rect.height), color=(.8, .84, .84))
    shape = page.new_shape()
    title = f"印刷页码 {label}" if label else f"扫描第{record['pdf_page']}页"
    x = width + MARGIN
    fonts.draw(page, shape, x, 27, "OCR 原文　／　" + title, 10, (.12, .37, .37))
    for text, heading, pt, offset, bars in runs:
        color = (.08, .27, .30) if heading else (.10, .12, .13)
        fonts.draw(page, shape, x, 40 + offset, text, pt, color)
        for start, end in bars:
            y = 40 + offset - .36 * pt
            shape.draw_line((x + start, y), (x + end, y))
            shape.finish(color=color, width=.85)
    shape.commit()
    return "".join(run[0] for run in runs), size


def bookmarks(source, numbers, path):
    """Remap internal destinations and promote children of omitted chapters."""
    selected = {n: j for j, n in enumerate(numbers, 1)}
    parents, toc = [], []
    entries = source.get_toc() if path is None else json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError("Expected an array of [level, title, source page] bookmarks")
    previous = 0
    for level, title, n in entries:
        if path is not None and not (isinstance(n, int) and 1 <= n <= len(source)
                                    and isinstance(level, int) and 1 <= level <= previous + 1
                                    and isinstance(title, str) and title.strip()):
            raise ValueError(f"Invalid bookmark: {[level, title, n]}")
        previous = level
        while parents and parents[-1] >= level:
            parents.pop()
        if n in selected:
            parents.append(level)
            toc.append([len(parents), title, selected[n]])
    return toc


def write_copy_pdf(source, records, output, labels, bookmark_path=None):
    numbers = [record["pdf_page"] for record in records]
    if (not numbers or len(set(numbers)) != len(numbers) or
            min(numbers) < 1 or max(numbers) > len(source) or len(labels) != len(numbers)):
        raise ValueError("Expected distinct source pages and one printed label per page")
    fonts = Fonts()
    toc = bookmarks(source, numbers, bookmark_path)
    expected, sizes = [], []
    output = Path(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        trial = Path(tmp) / "copy.pdf"
        with pymupdf.open() as out:
            for r, n, label in zip(records, numbers, labels, strict=True):
                body, size = add_page(out, source[n-1], r, label, fonts)
                expected.append(body)
                sizes.append(size)
            title = source.metadata.get("title") or Path(source.name or "OCR").stem
            out.set_metadata({"title": f"{title}｜原页对照·可复制文字版"})
            out.set_page_labels([dict(startpage=i, prefix=label, style="", firstpagenum=1)
                                 for i, label in enumerate(labels)])
            if toc:
                out.set_toc(toc)
            out.subset_fonts()
            out.save(trial, garbage=3, deflate=True)
        with pymupdf.open(trial) as check:
            if len(check) != len(records) or check.get_toc() != toc:
                raise ValueError("Unexpected copy PDF page count or bookmarks")
            for i, n in enumerate(numbers):
                page, scan = check[i], source[n-1]
                if page.get_label() != labels[i]:
                    raise ValueError(f"Copy PDF label changed on source page {n}")
                if page.get_pixmap(clip=scan.rect).digest != scan.get_pixmap().digest:
                    raise ValueError(f"Copy PDF image changed on source page {n}")
                clip = pymupdf.Rect(scan.rect.width, 38, page.rect.width, page.rect.height)
                actual = page.get_text(clip=clip, sort=False)
                if "".join(actual.split()) != "".join(expected[i].split()):
                    raise ValueError(f"Copy PDF transcript mismatch on source page {n}")
        trial.replace(output)
    return dict(pages=len(numbers), bookmarks=len(toc), min_font_pt=min(sizes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copy-bookmarks", type=Path, help="JSON array of [level, title, source page]")
    parser.add_argument("source", type=Path)
    parser.add_argument("pages", type=Path, help="Reviewed pages.jsonl from this PDF")
    parser.add_argument("--output", type=Path, help="New PDF path, defaults beside pages.jsonl")
    args = parser.parse_args()
    output = args.output or args.pages.with_name(FILENAME)
    if output.exists():
        parser.error(f"Output already exists. Choose another --output path: {output}")
    records = [json.loads(line) for line in args.pages.read_text(encoding="utf-8").splitlines()]
    if any(r.get("source_pdf", args.source.name) != args.source.name for r in records):
        parser.error("Source PDF filename does not match pages.jsonl")
    labels = [r["printed_page"] for r in records]
    with pymupdf.open(args.source) as source:
        stats = write_copy_pdf(source, records, output, labels, args.copy_bookmarks)
    print(json.dumps(dict(copy_pdf=str(output), **stats), ensure_ascii=False))


if __name__ == "__main__":
    main()
