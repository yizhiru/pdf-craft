"""Save PP-OCRv5 candidate crops and optionally transcribe them with MiniCPM."""
import base64
import hashlib
import html
from http.client import HTTPException
import json
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen

import pymupdf

VERSION = "minicpm-line-review-v1"
DEFAULT_URL = "http://127.0.0.1:18500"
DEFAULT_MODEL = "minicpm-ocr"
REVIEW = Path("疑点复核")


def atomic_bytes(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def profile(url, model):
    if url is None:
        return "deepseek-paddle-v1"
    return hashlib.sha256(json.dumps([VERSION, url.rstrip("/"), model]).encode()).hexdigest()


def transcribe(url, model, png):
    content = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
        {"type": "text", "text": "Text Recognition:"},
    ]
    payload = {"model": model, "messages": [{"role": "user", "content": content}],
               "temperature": 0, "max_tokens": 900, "stream": False}
    request = Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=150) as response:
        choice = json.load(response)["choices"][0]
    text = choice["message"]["content"]
    if choice.get("finish_reason") != "stop" or not isinstance(text, str) or not text.strip():
        raise ValueError("MiniCPM returned an incomplete or empty transcription")
    return text.strip()


def read_region(page, bounds, output, url=None, model=DEFAULT_MODEL):
    x, y, right, bottom = bounds
    w, h = page.rect.width / 999, page.rect.height / 999
    rect = pymupdf.Rect((x-4)*w, (y-3)*h, (right+5)*w, (bottom+3)*h) & page.rect
    png = page.get_pixmap(matrix=pymupdf.Matrix(4, 4), clip=rect, colorspace=pymupdf.csRGB,
                          alpha=False).tobytes("png")
    digest = hashlib.sha256(png).hexdigest()
    crop = REVIEW / "裁图" / f"p{page.number+1:04d}-{digest}.png"
    if not (output / crop).exists():
        atomic_bytes(output / crop, png)
    info = {"crop": crop.as_posix(), "crop_bbox_pt": list(rect), "source_read": ""}
    if url is None:
        return info
    info["minicpm_model"] = model
    cache = output / ".ocr-work" / "minicpm" / profile(url, model) / (digest + ".txt")
    if cache.exists():
        info["source_read"] = cache.read_text(encoding="utf-8")
        return info
    try:
        text = transcribe(url, model, png)
    except (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError) as exc:
        info["minicpm_error"] = str(exc)
        return info
    atomic_bytes(cache, text.encode())
    info["source_read"] = text
    return info


def write_report(output, rows):
    path = output / REVIEW
    atomic_bytes(path / "逐项.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode())
    esc = html.escape
    statuses = {"accepted": "已采纳", "rejected": "已拒绝", "unresolved": "待确认"}
    matches = {"accepted": "支持 PP 候选", "rejected": "支持 DeepSeek 原文", "unresolved": "无法判定"}
    parts = ['<!doctype html><html lang="zh"><meta charset="utf-8"><title>OCR 疑点复核</title>',
             '<style>body{max-width:66em;margin:2em auto;font:18px sans-serif;padding:0 1em}'
             'section{border-top:1px solid #aaa}img{max-width:100%}dd,code{overflow-wrap:anywhere;white-space:pre-wrap}</style>',
             f'<h1>OCR 疑点复核</h1><p>共 {len(rows)} 处，'
             f'其中 {sum(r["status"]=="unresolved" for r in rows)} 处待确认。</p>']
    if rows:
        parts.append('<p>逐项选择后下载决定文件，用 <code>--decisions 复核决定.json</code> 重新导出。</p>'
                     '<button type="button" id="download">下载复核决定</button>')
    for r in rows:
        crop = esc(Path(r["crop"]).relative_to(REVIEW).as_posix(), quote=True)
        label = esc(str(r["printed_page"] or "未核定"))
        agreement = f' · {matches[r["agreement"]]}' if "minicpm_model" in r else ""
        parts.append(f'<section><h2>{esc(r["source_pdf"])} · PDF 第 {r["pdf_page"]} 页 · 印刷页 {label}</h2>'
                     f'<p>{statuses[r["status"]]}{agreement}</p>'
                     f'<a href="{crop}"><img loading="lazy" src="{crop}" alt="原书疑点裁图"></a><dl>')
        fields = [("DeepSeek 原文片段", r["primary_context"]), ("PP 候选片段", r["text"]),
                  ("待插入、替换或补录的文字", r.get("addition", r["text"])),
                  ("人工裁决", r.get("human_decision", "")), ("候选 ID", r["id"])]
        if "minicpm_model" in r:
            fields.insert(3, ("MiniCPM 裁图读数", r.get("minicpm_error") or r["source_read"]))
        for key, value in fields:
            parts.append(f'<dt>{key}</dt><dd>{esc(str(value))}</dd>')
        choice = r.get("human_decision", "")
        selected = "replacement" if isinstance(choice, dict) else choice
        replacement = choice["replacement"] if isinstance(choice, dict) else ""
        parts.append(f'</dl><label>我的决定 <select data-id="{esc(r["id"], quote=True)}">')
        for value, label in [("", "待确认"), ("accepted", "采纳 PP 候选"), ("rejected", "保留原文"),
                             ("replacement", "填写裁图上的正确文字")]:
            attr = " selected" if value == selected else ""
            parts.append(f'<option value="{value}"{attr}>{label}</option>')
        parts.append(f'</select></label> <label>自填文字 <input value="{esc(replacement, quote=True)}">'
                     '</label></section>')
    parts.append("""<script>
const download = document.getElementById('download');
if (download) download.addEventListener('click', () => {
  const decisions = {};
  for (const select of document.querySelectorAll('select[data-id]')) {
    if (!select.value) continue;
    const field = select.closest('section').querySelector('input');
    if (select.value === 'replacement' && !field.value.trim()) {
      field.focus();
      field.setCustomValidity('请填写原图上应插入或替换的文字');
      field.reportValidity();
      field.setCustomValidity('');
      return;
    }
    decisions[select.dataset.id] = select.value === 'replacement' ? {replacement: field.value} : select.value;
  }
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([JSON.stringify(decisions, null, 2)], {type: 'application/json'}));
  link.download = '复核决定.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
});
</script>""")
    atomic_bytes(path / "复核.html", ("\n".join(parts)+"\n</html>").encode())
