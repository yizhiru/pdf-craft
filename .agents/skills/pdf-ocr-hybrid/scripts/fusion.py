"""Grounded OCR supplements. Comparison normalization never rewrites exported strings."""
from collections import defaultdict
import difflib
import hashlib
import html
import json
import re
from statistics import median
import unicodedata

from deepseek import independent_blocks, parse_page, recover_invalid_layout
from verify_lines import candidate_edits, indexed_text

HTML = re.compile(r"</?(?:table|tbody|thead|tr|td|th|br|ruby|span)\b[^>]*>", re.I)
REF = re.compile(r"<\|ref\|>.*?<\|/det\|>", re.S)
COURSE = re.compile(r"\d{1,4}[※▼]?(?:[,、・.·]\d{1,4}[※▼]?)*$")
KANA = str.maketrans("ぁぃぅぇぉゃゅょっァィゥェォャュョッ", "あいうえおやゆよつアイウエオヤユヨツ")


def plain(s):
    s = re.sub(r"<rt\b[^>]*>.*?</rt>", "", s, flags=re.I | re.S)
    return "".join(unicodedata.normalize("NFKC", html.unescape(HTML.sub("", REF.sub("", s)))).split())


def folded(s):
    return plain(s).translate(KANA).replace("·", "・").replace("、", ",")


def location(line, ref):
    x, y = zip(*line["quad_pt"])
    w, h = ref["width_pt"], ref["height_pt"]
    return [999*min(x)/w, 999*min(y)/h, 999*max(x)/w, 999*max(y)/h]


def center(b):
    return (b[0]+b[2])/2, (b[1]+b[3])/2


def inside(a, b):
    x, y = center(a)
    return b[0] <= x <= b[2] and b[1] <= y <= b[3]


def overlap(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0]))*max(0, min(a[3], b[3])-max(a[1], b[1]))
    size = min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1]))
    return intersection/max(1, size)


def valid(box):
    return (isinstance(box, (tuple, list)) and len(box)==4 and
            all(isinstance(x, (float, int)) and -5 <= x <= 1004 for x in box)
            and box[2]>box[0] and box[3]>box[1])


def baseline(text, src, page_no, ref, rect):
    try:
        record = parse_page(text, src.stem, src, page_no)
        if any(not b["bbox_0_999"] or not all(valid(v) for v in b["bbox_0_999"])
               for b in record["blocks"] if b["text"]):
            raise ValueError("Invalid geometry")
        if record["markdown"].strip() or not ref["lines"]:
            recover_invalid_layout(record, ref, rect)
            return record
    except (ValueError, TypeError, IndexError):
        pass
    blocks = independent_blocks(ref)
    return {"pdf_page": page_no, "blocks": blocks,
            "markdown": "\n".join(b["text"] for b in blocks),
            "page_recovery": {"method": "paddle_page_fallback"}}


def image_candidates(record, ref, crops):
    for item in crops:
        block = item["block"]
        main = record["blocks"][block]
        local = item["lines"]
        for line in local:
            text = plain(line["text"])
            if (not text or "□" in text or not any(c.isalnum() for c in text)
                    or re.fullmatch(r"[ぁ-ゖ]{1,6}|(?:例)?[0-9]{1,3}[.)]", text)):
                continue
            box = location(line, ref)
            if not any(inside(box, b) for b in main["bbox_0_999"] if valid(b)):
                continue
            same = [other for other in ref["lines"] if plain(other["text"]) == text
                    and overlap(location(other, ref), box) >= .6]
            support = (same and line["confidence"] >= .80
                       and max(q["confidence"] for q in same) >= (.94 if len(text)==1 or text.isdecimal() else .80))
            if support or (len(text)>=2 and not text.isdecimal() and line["confidence"] >= .85):
                yield {"type": "image", "block": block, "bbox": box,
                       "text": line["text"], "concordant": bool(support)}


def index_candidates(record, ref, columns):
    existing = folded(record["markdown"])
    for idx, block in enumerate(record["blocks"]):
        if block["type"] not in ("text", "table"):
            continue
        for box in block["bbox_0_999"]:
            if not valid(box):
                continue
            col_count = columns if box[2]-box[0]>670 else 1
            width = (box[2]-box[0])/col_count
            for col in range(col_count):
                x = box[0]+width*col
                scope = [x, box[1]-8, x+width, box[3]+25]
                tokens = [(location(line, ref), line["text"]) for line in ref["lines"]
                          if line["confidence"] >= .76 and inside(location(line, ref), scope)]
                if not tokens:
                    continue
                height = median(b[3]-b[1] for b,_ in tokens)
                groups = []
                for b,t in sorted(tokens, key=lambda row:center(row[0])[1]):
                    if not groups or abs(center(b)[1]-center(groups[-1][0][0])[1])>height*.49:
                        groups.append([])
                    groups[-1].append((b, t))
                for group in groups:
                    group.sort(key=lambda v:v[0][0])
                    value = " ".join(t for _,t in group)
                    if len(group)<2 or not COURSE.fullmatch(plain(group[-1][1])):
                        continue
                    if (len(plain(value))<4 or not any(c.isalpha() for c in value)
                            or folded(value) in existing or folded(group[0][1]) in existing):
                        continue
                    bounds = [min(b[0] for b,_ in group), min(b[1] for b,_ in group),
                              max(b[2] for b,_ in group), max(b[3] for b,_ in group)]
                    yield {"type": "index", "block": idx, "bbox": bounds, "text": value}


def proposals(record, ref, crops, columns=0):
    if record.get("page_recovery", {}).get("method") in ("independent_line_ocr", "paddle_page_fallback"):
        # Old Paddle checkpoints contain whole-page fallback text. Treat each
        # grounded line as a proposal, including when resuming an older job.
        plan = [{"type": "page-line", "block": i, "bbox": b["bbox_0_999"][0], "text": b["text"]}
                for i, b in enumerate(record["blocks"]) if b["text"].strip()]
        record["blocks"] = [dict(b, text="") for b in record["blocks"]]
        record["markdown"] = ""
        record["page_recovery"]["method"] = "lines_pending_human_review"
        return plan
    plan = list(image_candidates(record, ref, crops))
    if columns:
        plan.extend(index_candidates(record, ref, columns))
    for idx, block in enumerate(record["blocks"]):
        for entry in candidate_edits(block, ref):
            plan.append(dict(entry, type="body-insertion", block=idx, text=entry["anchor"]))
        if block["type"] not in ("text", "title", "sub_title"):
            continue
        old, offsets = indexed_text(block["text"])
        if not old:
            continue
        for line in ref["lines"]:
            bbox = location(line, ref)
            if line["confidence"]<.88 or not any(inside(bbox, box) for box in block["bbox_0_999"] if valid(box)):
                continue
            proposed,_ = indexed_text(line["text"])
            if len(proposed)<10 or proposed in old:
                continue
            for op,i,j,k,l in difflib.SequenceMatcher(None, old, proposed, autojunk=False).get_opcodes():
                if op!="replace" or not 0<j-i<=2 or j-i!=l-k:
                    continue
                left,right=min(6,i,k),min(6,len(old)-j,len(proposed)-l)
                if left<3 or right<3 or old[i-left:i]!=proposed[k-left:k] or old[j:j+right]!=proposed[l:l+right]:
                    continue
                if offsets[j-1]-offsets[i]+1 != j-i:
                    continue
                plan.append({"type":"body-replace", "block":idx, "bbox":bbox, "start":offsets[i],
                             "end":offsets[j-1]+1, "addition":proposed[k:l],
                             "text":proposed[k-left:l+right], "original_anchor":old[i-left:j+right]})
    unique = {}
    for p in plan:
        identity = (p["type"],p["block"],plain(p["text"]),*(round(x/5) for x in center(p["bbox"])))
        unique.setdefault(identity,p)
    return list(unique.values())


def classify(p, reading):
    """Require an independently read, local source crop for every text conflict."""
    source = plain(reading)
    proposed = plain(p["text"])
    old = p.get("original_anchor","")
    if p["type"].startswith("body-"):
        source, _ = indexed_text(source)
    if proposed and source.count(proposed)==1 and (not old or old not in source):
        return "accepted"
    if old and source.count(old)==1 and proposed not in source:
        return "rejected"
    return "unresolved"


def candidate_id(document_key, record, p):
    identity = [document_key, record["pdf_page"], record["blocks"][p["block"]]["text"], p]
    return hashlib.sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def apply(record, plan, read_crop, decisions, document_key):
    additions = defaultdict(list)
    edits = defaultdict(list)
    audit = []
    for p in plan:
        i = p["block"]
        key = candidate_id(document_key, record, p)
        reading = read_crop(p["bbox"])
        decision = decisions.get(key)
        replacement = decision["replacement"] if isinstance(decision, dict) else None
        status = ("accepted" if replacement is not None else decision) or "unresolved"
        block_text = record["blocks"][i]["text"]
        if p["type"].startswith("body-"):
            start = p["offset"] if "offset" in p else p["start"]
            end = p.get("end", start)
            context = block_text[max(0,start-16):end+16]
        else:
            context = block_text
        item = dict(p, **reading, id=key, status=status,
                    primary_context=context,
                    agreement=classify(p, reading["source_read"]),
                    method="original-image review" if decision else "pending human review")
        if decision:
            item["human_decision"] = decision
        audit.append(item)
        if status!="accepted":
            continue
        if p["type"]=="body-insertion":
            edits[i].append((p["offset"],p["offset"],replacement or p["addition"],audit[-1]))
        elif p["type"]=="body-replace":
            edits[i].append((p["start"],p["end"],replacement or p["addition"],audit[-1]))
        else:
            additions[i].append({"type":"text","text":replacement or p["text"],"bbox_0_999":[p["bbox"]],
                                 "ocr_source":"human-reviewed scan"})
    output = []
    original = [block["text"] for block in record["blocks"]]
    segments = []
    for i,b in enumerate(record["blocks"]):
        last = len(b["text"])+1
        for a,z,value,item in sorted(edits[i],key=lambda e:e[0],reverse=True):
            if z > last or (a == z == last):
                item["status"]="unresolved"
                item["method"]="overlapping edits"
                continue
            b["text"]=b["text"][:a]+value+b["text"][z:]
            last=a
        output.append(b)
        extra = sorted(additions[i],key=lambda e:center(e["bbox_0_999"][0])[::-1])
        output.extend(extra)
        segments.append("\n\n".join(t for t in [b["text"], *(e["text"] for e in extra)] if t))
    record["blocks"] = output
    if any(item["status"] == "accepted" for item in audit):
        # Replace the original blocks in place to preserve whitespace between them.
        source, cursor, pieces = record["markdown"], 0, []
        for before, after in zip(original, segments, strict=True):
            start = source.find(before, cursor) if before else cursor
            if start < 0:
                raise ValueError("Cannot anchor a reviewed block in the primary Markdown")
            pieces.extend((source[cursor:start], after if before else ("\n\n" + after if after else "")))
            cursor = start + len(before)
        record["markdown"] = "".join(pieces) + source[cursor:]
    record["review"] = audit
    return record
