"""Suggest right-to-left column order from stored PP boxes, without editing the PDF."""
import argparse
import json
from pathlib import Path


def is_long_column(line, ref):
    xs, ys = zip(*line["quad_pt"])
    width, height = max(xs) - min(xs), max(ys) - min(ys)
    return width >= ref["width_pt"] * .024 and height > width * 4


def vertical_columns(ref):
    """Heuristic for large Japanese columns. Keep small annotations out of the sort."""
    columns = []
    for line in ref["lines"]:
        if is_long_column(line, ref):
            xs, ys = zip(*line["quad_pt"])
            columns.append(((min(xs) + max(xs)) / 2, min(ys), line))
    if len(columns) < 6:
        return []
    columns.sort(key=lambda c: (-c[0], c[1]))
    return [line for _, _, line in columns]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path, help="Hybrid OCR output directory")
    args = parser.parse_args()
    work = args.job / ".ocr-work"
    manifest = json.loads((work / "manifest.json").read_text(encoding="utf8"))
    for n in manifest["page_selection"]:
        ref = json.loads((work / "paddle" / f"{n}.json").read_text(encoding="utf8"))["ref"]
        columns = vertical_columns(ref)
        if columns:
            print(json.dumps({"pdf_page": n, "model": ref.get("model", "PP-OCRv5 Server"),
                              "lines": [row["line"] for row in columns],
                              "text": "\n".join(row["text"] for row in columns)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
