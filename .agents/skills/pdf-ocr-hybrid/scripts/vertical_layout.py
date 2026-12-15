"""Route confident Japanese vertical regions at export, keeping the verified source intact."""
import re
from statistics import median

from deepseek import independent_blocks
from fusion import center, inside, location, overlap, valid
from vertical_review import is_long_column
from verify_lines import KANA


def _bounds(rects):
    xs, ys, rights, bottoms = zip(*rects)
    return [min(xs), min(ys), max(rights), max(bottoms)]


def _adjacent(a, b):
    # Require common vertical extent. Two stacked panels must never interleave.
    height = min(a[3] - a[1], b[3] - b[1])
    shared = min(a[3], b[3]) - max(a[1], b[1])
    gap = max(a[0], b[0]) - min(a[2], b[2])
    return shared >= .25 * height and gap <= 3.5 * max(a[2] - a[0], b[2] - b[0])


def _regions(seeds, boxes):
    remaining = list(seeds)
    groups = []
    while remaining:
        group = [remaining.pop()]
        for current in group:
            rest = []
            for i in remaining:
                if _adjacent(boxes[current], boxes[i]):
                    group.append(i)
                else:
                    rest.append(i)
            remaining = rest
        # Several fragments of one column are not independent columns.
        centers = sorted(center(boxes[i])[0] for i in group)
        width = median(boxes[i][2] - boxes[i][0] for i in group)
        if sum(b - a > width / 2 for a, b in zip(centers, centers[1:])) >= 5:
            groups.append((_bounds(boxes[i] for i in group), group))
    return sorted(groups, key=lambda pair: (pair[0][1], -pair[0][2]))


def _coverage(a, b):
    """Fraction of block a contained in region b."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / ((a[2]-a[0]) * (a[3]-a[1]))


def _targets(blocks, region, columns, horizontal, protected):
    targets = []
    for idx, block in enumerate(blocks):
        if not block["text"].strip():
            continue
        rects = block["bbox_0_999"]
        if not any(overlap(box, col) > .45 for box in rects for col in columns):
            continue
        if idx in protected or block.get("ocr_source") == "human-reviewed scan":
            return [], "reviewed_block"
        # A single DeepSeek block spanning horizontal and vertical material cannot
        # be safely split by geometry. Keep the original rather than duplicate it.
        if block["type"] not in ("text", "table") or len(rects) != 1:
            return [], "mixed_block"
        box = rects[0]
        if (_coverage(box, region) < .72 or any(inside(line, box) for line in horizontal)
                or (box[2]-box[0]) > 6 * (box[3]-box[1])):
            return [], "mixed_block"
        if block["type"] == "table" and sum(inside(col, box) for col in columns) < 6:
            return [], "table"
        targets.append(idx)
    return targets, None


def _track_labels(lines, boxes, region, blocks):
    """Keep paired audio labels immediately above a panel if DeepSeek omitted them."""
    for i, line in enumerate(lines[:-1]):
        if not re.fullmatch(r"MP3", line["text"].strip(), re.I):
            continue
        number = lines[i+1]
        if not number["text"].strip().isdecimal() or min(line["confidence"], number["confidence"]) < .9:
            continue
        a, b = boxes[i:i+2]
        x, y = center(b)
        if (valid(a) and valid(b) and region[0] <= x <= region[2] + 20 and 0 <= region[1]-y <= 80
                and abs(center(a)[0]-x) < 20 and 0 < y-center(a)[1] < 30
                and not any(inside(a, box) or inside(b, box) for block in blocks
                            for box in block["bbox_0_999"] if block["text"].strip())):
            return [i, i+1]
    return []


def _panel_lines(boxes, wide, region, group, tables, ref):
    """Attach short continuations and speaker names to the nearest column."""
    def column_x(i):
        return center(boxes[i])[0]

    aligned = {i: column_x(i) for i in group}
    for i in wide:
        x0, y0, x1, y1 = boxes[i]
        aspect = (y1-y0)*ref["height_pt"] / ((x1-x0)*ref["width_pt"])
        if i in aligned or aspect <= 1:
            continue
        in_panel = inside(boxes[i], region)
        if not in_panel and not (y1 <= region[1] and any(inside(boxes[i], b) for b in tables)):
            continue
        nearest = min(group, key=lambda j: abs(column_x(i) - column_x(j)))
        if abs(column_x(i) - column_x(nearest)) <= (boxes[nearest][2]-boxes[nearest][0]) / 2:
            aligned[i] = column_x(nearest)
        elif in_panel and aspect > 2:
            aligned[i] = column_x(i)
    return sorted(aligned, key=lambda i: (-aligned[i], boxes[i][1]))


def route_vertical(record, ref):
    """Replace only grounded vertical panels. Never mutate the reusable PP checkpoint."""
    if ref.get("model") != "PP-OCRv6 Medium" or record.get("page_recovery"):
        return
    lines = ref["lines"]
    boxes = [location(line, ref) for line in lines]
    good = [i for i, line in enumerate(lines) if valid(boxes[i]) and line["text"].strip()
            and line["confidence"] >= .75]
    tall = {i for i, line in enumerate(lines) if valid(boxes[i]) and is_long_column(line, ref)}
    candidates = [i for i in good if i in tall]
    if len(candidates) < 6:
        return
    blocks = record["blocks"]
    # Review indices address the original blocks, before insertion of accepted extras.
    original = [i for i, b in enumerate(blocks) if b.get("ocr_source") != "human-reviewed scan"]
    protected = {original[d["block"]] for d in record.get("review", [])}
    horizontal = [boxes[i] for i in good if (boxes[i][2]-boxes[i][0])*ref["width_pt"]
                  > 3*(boxes[i][3]-boxes[i][1])*ref["height_pt"]]
    wide = [i for i in good if boxes[i][2]-boxes[i][0] >= .024 * 999 - 1e-6]
    weak = tall.difference(candidates)
    remove, used, insert = set(), set(), {}
    for region, group in _regions(candidates, boxes):
        if not any(KANA.search(lines[i]["text"]) for i in group):
            continue
        info = {"bbox_0_999": region, "long_columns": len(group)}
        record.setdefault("vertical_regions", []).append(info)
        if any(inside(boxes[i], region) for i in weak):
            info["skipped"] = "low_confidence_column"
            continue
        if any(inside(d["bbox"], region) for d in record.get("review", []) if "bbox" in d):
            info["skipped"] = "reviewed_block"
            continue
        tables = [b["bbox_0_999"][0] for b in blocks if b["type"] == "table"
                  and len(b["bbox_0_999"]) == 1 and inside(region, b["bbox_0_999"][0])]
        order = _panel_lines(boxes, wide, region, group, tables, ref)
        targets, reason = _targets(blocks, region, [boxes[i] for i in order], horizontal, protected)
        if reason or remove.intersection(targets):
            info["skipped"] = reason or "overlapping_regions"
            continue
        kept = [b for j, b in enumerate(blocks) if j not in targets]
        labels = _track_labels(lines, boxes, region, kept)
        order = labels + order
        if used.intersection(order):
            info["skipped"] = "overlapping_regions"
            continue
        anchor = min(targets) if targets else next(
            (j for j, b in enumerate(blocks) if b["bbox_0_999"] and b["bbox_0_999"][0][1] > region[3]),
            len(blocks))
        replacements = independent_blocks(dict(ref, lines=[lines[i] for i in order]))
        for i, block in zip(order, replacements, strict=True):
            block["vertical"] = i not in labels
            block["pp_line"] = lines[i]["line"]
        info.update(lines=[lines[i]["line"] for i in order], replaced_blocks=targets)
        used.update(order)
        remove.update(targets)
        insert.setdefault(anchor, []).extend(replacements)
    if insert:
        _splice(record, insert, remove)


def _splice(record, insert, remove):
    """Preserve the original Markdown around replaced blocks, including figures."""
    source, cursor, pieces, output = record["markdown"], 0, [], []
    for j, block in enumerate(record["blocks"]):
        text = block["text"]
        start = source.find(text, cursor) if text else cursor
        if start < 0:
            for info in record["vertical_regions"]:
                if "skipped" not in info:
                    info["skipped"] = "markdown_anchor"
            return
        gap = source[cursor:start]
        if j in insert:
            output.extend(insert[j])
            pieces.extend([gap, "\n".join(b["text"] for b in insert[j])])
            gap = "\n\n"
        if j not in remove:
            output.append(block)
            pieces.extend([gap, text])
        elif gap.strip():
            pieces.append(gap)
        cursor = start + len(text)
    pieces.append(source[cursor:])
    extra = insert.get(len(record["blocks"]), [])
    if extra:
        output.extend(extra)
        pieces.extend(["\n\n", "\n".join(b["text"] for b in extra)])
    record.update(blocks=output, markdown="".join(pieces))
