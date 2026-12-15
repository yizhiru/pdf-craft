#!/usr/bin/env python3
"""Run DeepSeek OCR, locate differences with PP-OCR, and save original crops for review."""
import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import pymupdf

from deepseek import PROMPT, page_image, recognizer
from fusion import apply, baseline, location, proposals, valid
from searchable_pdf import write_searchable
from copy_pdf import FILENAME as COPY_PDF, write_copy_pdf
from vertical_layout import route_vertical
from split_runtime import recognise_on_two_devices
from minicpm_review import DEFAULT_MODEL, DEFAULT_URL, profile, read_region, write_report

SCHEMA = 1
STAGES = ("deepseek", "paddle", "verify", "export")


def atomic(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(value)
            f.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    atomic(path, json.dumps(obj, ensure_ascii=False, sort_keys=True))


def model_file_stats(folder, globs):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    items = sorted({file for pattern in globs for file in folder.glob(pattern) if file.is_file()})
    if not items:
        raise ValueError(f"Missing local model files in {folder}")
    return {"path": str(folder), "files": [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in items]}


def pages_for(text, count):
    if not text:
        return list(range(1,count+1))
    pages = set()
    for piece in text.split(","):
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", piece)
        if not match:
            raise ValueError(f"Invalid page selector: {piece}")
        a,b = int(match[1]),int(match[2] or match[1])
        if not 1<=a<=b<=count:
            raise ValueError(f"Page range {piece} outside source with {count} pages")
        pages.update(range(a,b+1))
    return sorted(pages)


def index_map(entries, count):
    result = {}
    for choice in entries:
        match = re.fullmatch(r"(\d+)-(\d+):([1-4])",choice)
        if not match:
            raise ValueError(f"Expected --index-range START-END:COLUMNS, got {choice}")
        a,b,n = map(int,match.groups())
        if not 1<=a<=b<=count or any(i in result for i in range(a,b+1)):
            raise ValueError(f"Invalid or overlapping index range: {choice}")
        result.update({i:n for i in range(a,b+1)})
    return result


def page_labels(doc, supplied):
    # Without explicit PDF labels, fitz page numbers are viewer ordinals.
    has_metadata = bool(doc.get_page_labels())
    result = {}
    for i,p in enumerate(doc,1):
        value = p.get_label() if has_metadata else ""
        result[i] = value if re.fullmatch(r"[1-9][0-9]*|[ivxlcdm]+",value) else ""
    if supplied:
        overrides = read(supplied)
        for k,v in overrides.items():
            if not k.isdecimal() or not 1<=int(k)<=len(doc) or not isinstance(v,str) or "\n" in v or "\r" in v:
                raise ValueError(f"Invalid printed label override: {k!r}")
            result[int(k)] = v
    return result


def recognizer_for(path, split):
    return recognise_on_two_devices(path,PROMPT) if split else recognizer(path)


def stage_deepseek(args, doc, pages, work):
    with ExitStack() as stack:
        infer = None
        for i in pages:
            dest = work/"raw"/f"{i}.txt"
            if dest.exists():
                continue
            if infer is None:
                infer = stack.enter_context(recognizer_for(args.deepseek_model,args.split))
            raw = infer(page_image(doc[i-1]))
            if not isinstance(raw,str):
                raise TypeError(f"Invalid DeepSeek response on page {i}")
            atomic(dest, raw)
            print(f"deepseek {i}",flush=True)


def stage_paddle(args,doc,pages,work):
    from paddle import PaddleReader
    paddle = None
    for i in pages:
        dest = work/"paddle"/f"{i}.json"
        if dest.exists():
            continue
        raw = (work/"raw"/f"{i}.txt").read_text(encoding="utf-8")
        if paddle is None:
            paddle = PaddleReader(args.paddle_model,args.paddle_cpu)
        page = doc[i-1]
        ref = {"model":paddle.label,"width_pt":page.rect.width,"height_pt":page.rect.height,"lines":paddle.read(page)}
        primary = baseline(raw,args.source,i,ref,page.rect)
        crops = []
        for n,block in enumerate(primary["blocks"]):
            if block["type"]!="image":
                continue
            found = []
            for bbox in block["bbox_0_999"]:
                if valid(bbox) and bbox[2]-bbox[0]>=35 and bbox[3]-bbox[1]>=22:
                    found.extend(paddle.read(page,scale=4,bbox=bbox))
            if found:
                crops.append({"block":n,"lines":found})
        save(dest,{"ref":ref,"crops":crops,"primary":primary})
        print(f"paddle {i}",flush=True)


def review_settings(path):
    choices = read(path) if path else {}
    if not isinstance(choices, dict):
        raise ValueError("Decisions must be a JSON object")
    for key, value in choices.items():
        valid_id = re.fullmatch("[0-9a-f]{64}", key)
        valid_choice = value in ("accepted", "rejected")
        if isinstance(value, dict) and value.keys() == {"replacement"}:
            replacement = value["replacement"]
            valid_choice = isinstance(replacement, str) and bool(replacement.strip()) and len(replacement.splitlines()) == 1
        if not valid_id or not valid_choice:
            raise ValueError(f"Invalid decision for candidate {key}")
    tag = hashlib.sha256(json.dumps(choices,sort_keys=True).encode()).hexdigest()[:20]
    return choices,tag


def stage_verify(args,doc,pages,work,index,doc_key,decisions,tag):
    for i in pages:
        dest = work/f"verified-{tag}"/f"{i}.json"
        if dest.exists() and all("minicpm_error" not in item and (args.output/item["crop"]).is_file()
                                 for item in read(dest)["review"]):
            continue
        bundle = read(work/"paddle"/f"{i}.json")
        primary = bundle["primary"]
        plan = proposals(primary,bundle["ref"],bundle["crops"],index.get(i,0))
        page = doc[i-1]

        def local(bounds):
            return read_region(page, bounds, args.output, args.minicpm_url, args.minicpm_model)

        result = apply(primary,plan,local,decisions,doc_key)
        save(dest,result)
        count = Counter(x["status"] for x in result["review"])
        print(f"verify {i} {dict(count)}",flush=True)


def add_searchable_label(record, ref, label):
    if not label:
        return
    options = []
    for line in ref["lines"]:
        if line["text"].strip()!=label or line["confidence"]<.85:
            continue
        b = location(line,ref)
        x,y = (b[0]+b[2])/2,(b[1]+b[3])/2
        if valid(b) and (x<100 or x>899 or y>942):
            options.append((line["confidence"],b))
    if options:
        record["blocks"].append({"type":"text","text":label,"bbox_0_999":[max(options)[1]]})


def stage_export(args,doc,pages,work,labels,tag,index):
    records = [read(work/f"verified-{tag}"/f"{i}.json") for i in pages]
    printed = [labels[i] for i in pages]
    review = Counter()
    details = []
    sections = []
    vertical = Counter()
    for i,record,label in zip(pages,records,printed,strict=True):
        ref = read(work/"paddle"/f"{i}.json")["ref"]
        if not args.no_vertical and i not in index:
            route_vertical(record,ref)
        regions = record.get("vertical_regions", [])
        routed = sum("skipped" not in region for region in regions)
        vertical["vertical_pages"] += int(routed > 0)
        vertical["vertical_regions"] += routed
        vertical["vertical_skipped"] += len(regions) - routed
        add_searchable_label(record,ref,label)
        body = record["markdown"].strip()
        sections.append(f"## 印刷页码 {label}\n\n{body}".strip() if label else body)
        for d in record["review"]:
            review[d["status"]] += 1
            details.append(dict(d,source_pdf=args.source.name,pdf_page=i,printed_page=label))
            if "minicpm_error" in d:
                review["minicpm_failed"] += 1
        if record.get("page_recovery",{}).get("method") == "lines_pending_human_review":
            review["primary_layout_failed"] += 1
    pdf_out = args.output/"可搜索.pdf"
    copy_out = args.output/COPY_PDF
    txt_out = args.output/"识别文本.md"
    with tempfile.TemporaryDirectory(dir=args.output) as folder:
        trial = Path(folder)/"pdf-out.pdf"
        write_searchable(args.source,records,trial,printed)
        with pymupdf.open(trial) as preview:
            if len(preview)!=len(pages):
                raise ValueError("Unexpected exported page count")
            matrix=pymupdf.Matrix(.49,.49)
            for j,(i,label) in enumerate(zip(pages,printed,strict=True)):
                before,after=doc[i-1],preview[j]
                if before.rect!=after.rect or before.get_pixmap(matrix=matrix).digest!=after.get_pixmap(matrix=matrix).digest:
                    raise ValueError(f"Visible PDF content changed on source page {i}")
                if after.get_label()!=label:
                    raise ValueError(f"Printed label mismatch on source page {i}")
                if not after.get_text().strip():
                    review["empty_text_layer"]+=1
        copy_trial = Path(folder)/COPY_PDF
        copy_stats = write_copy_pdf(doc, records, copy_trial, printed, getattr(args, "copy_bookmarks", None))
        os.replace(trial,pdf_out)
        os.replace(copy_trial,copy_out)
        title=" ".join(args.source.stem.split())
        atomic(txt_out,f"# {title}\n\n"+"\n\n---\n\n".join(sections)+"\n")
        for record, label in zip(records, printed, strict=True):
            record.update(source_pdf=args.source.name, printed_page=label)
        atomic(args.output/"pages.jsonl", "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records))
        write_report(args.output, details)
        save(work/"unresolved.json",[d for d in details if d["status"]=="unresolved"])
        save(work/"export.json",dict(pages=len(pages),copy_pdf=copy_stats,**review,**vertical))
    print(json.dumps({"pdf":str(pdf_out),"copy_pdf":str(copy_out),"text":str(txt_out),"pages":len(pages),"review":dict(review),**vertical},ensure_ascii=False))


def add_minicpm_options(parser):
    parser.add_argument("--minicpm-review", action="store_true",
                        help="Read the PP candidate crops with MiniCPM")
    parser.add_argument("--minicpm-url", help="Enable MiniCPM review at this service URL")
    parser.add_argument("--minicpm-model",
                        default=os.environ.get("PDF_CRAFT_MINICPM_MODEL", DEFAULT_MODEL))


def minicpm_url(args):
    if args.minicpm_url is not None:
        return args.minicpm_url
    if args.minicpm_review:
        return os.environ.get("PDF_CRAFT_MINICPM_URL", DEFAULT_URL)
    return None


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("run","status",*STAGES))
    parser.add_argument("source",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--deepseek-model",type=Path,required=True)
    parser.add_argument("--paddle-model",type=Path,required=True,
                        help="Directory containing a PP-OCRv5 Server or PP-OCRv6 Medium ONNX pair")
    parser.add_argument("--pages",help="PDF page selectors for a sample, such as 4,6-12")
    parser.add_argument("--copy-bookmarks",type=Path,
                        help="Override source bookmarks in the side-by-side PDF with [level, title, source page] rows in JSON")
    parser.add_argument("--no-vertical",action="store_true",
                        help="Disable automatic Japanese vertical region routing on PP-OCRv6 export")
    parser.add_argument("--index-range",action="append",default=[],help="PDF START-END:COLUMNS, repeatable")
    parser.add_argument("--printed-labels",type=Path,help="JSON map of source positions to printed labels")
    parser.add_argument("--decisions",type=Path,help="JSON candidate IDs to source-reviewed decisions")
    parser.add_argument("--split",action="store_true",help="Use two visible GPUs for DeepSeek")
    parser.add_argument("--paddle-cpu",action="store_true")
    add_minicpm_options(parser)
    parser.add_argument("--deepseek-python",default=sys.executable)
    parser.add_argument("--deepseek-pythonpath")
    parser.add_argument("--paddle-python",default=sys.executable)
    parser.add_argument("--deepseek-devices")
    parser.add_argument("--paddle-devices")
    args=parser.parse_args()
    args.minicpm_url = minicpm_url(args)
    for key in ("source","output","deepseek_model","paddle_model"):
        setattr(args,key,getattr(args,key).expanduser().resolve())
    if args.output==args.source.parent:
        parser.error("--output must be a separate job folder")
    if args.stage=="run":
        for stage in STAGES:
            is_ds=stage=="deepseek"
            env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1","HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1",
                 "OMP_NUM_THREADS":os.environ.get("OMP_NUM_THREADS","2")}
            device=args.deepseek_devices if is_ds else args.paddle_devices
            if device is not None:
                env["CUDA_VISIBLE_DEVICES"]=device
            if is_ds and args.deepseek_pythonpath:
                env["PYTHONPATH"]=args.deepseek_pythonpath
            exe=args.deepseek_python if is_ds else args.paddle_python
            # argparse supports both conventional flag positions. Reorder only the known action.
            child_args=sys.argv[1:]
            action=child_args.index("run")
            child_args[action]=stage
            subprocess.run([exe,str(Path(__file__).resolve()),*child_args],env=env,check=True)
        return
    with pymupdf.open(args.source) as doc:
        pages=pages_for(args.pages,len(doc))
        index=index_map(args.index_range,len(doc))
        choices,tag=review_settings(args.decisions)
        tag = profile(args.minicpm_url,args.minicpm_model)[:20] + "-" + tag
        work=args.output/".ocr-work"
        paths={"deepseek":"raw","paddle":"paddle","verify":f"verified-{tag}"}
        if args.stage=="status":
            progress={name:sum((work/folder/f"{i}{'.txt' if name=='deepseek' else '.json'}").exists()
                               for i in pages) for name,folder in paths.items()}
            print(json.dumps({"pages":len(pages),**progress,
                              "last_export":read(work/"export.json") if (work/"export.json").exists() else None},
                             ensure_ascii=False,indent=2))
            return
        with args.source.open("rb") as f:
            digest=hashlib.file_digest(f,"sha256").hexdigest()
        identity={"schema":SCHEMA,"source":digest,"page_selection":pages,"indexes":index,
                  "deepseek":model_file_stats(args.deepseek_model,("*.safetensors","*.json","*.py")),
                  "paddle":model_file_stats(args.paddle_model,("*.onnx",))}
        work.mkdir(parents=True,exist_ok=True)
        with (work/"lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            manifest=work/"manifest.json"
            normalized=json.loads(json.dumps(identity))
            if manifest.exists() and read(manifest)!=normalized:
                raise ValueError("This folder belongs to a different input or OCR configuration")
            if not manifest.exists():
                if any((args.output/f).exists() for f in ("可搜索.pdf",COPY_PDF,"识别文本.md")):
                    raise FileExistsError("Existing exports have no matching job identity")
                save(manifest,normalized)
            match args.stage:
                case "deepseek": stage_deepseek(args,doc,pages,work)
                case "paddle": stage_paddle(args,doc,pages,work)
                case "verify": stage_verify(args,doc,pages,work,index,digest,choices,tag)
                case "export": stage_export(args,doc,pages,work,page_labels(doc,args.printed_labels),tag,index)


if __name__=="__main__":
    cli()
