"""Read selected pages or a cropped region with local PaddleOCR-VL-1.8 for comparison."""
import argparse
from pathlib import Path

import pymupdf
from PIL import Image

from hybrid_ocr import atomic, pages_for, save


def render(page, box):
    clip = None
    if box:
        left, top, right, bottom = box
        w, h = page.rect.width / 999, page.rect.height / 999
        clip = pymupdf.Rect(left*w, top*h, right*w, bottom*h)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(2.75, 2.75), clip=clip,
                          alpha=False, colorspace=pymupdf.csRGB)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def transcribe(processor, model, image, limit):
    messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                               {"type": "text", "text": "OCR:"}]}]
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True,
                                           tokenize=True, return_dict=True, return_tensors="pt")
    tokens = model.generate(**inputs.to(model.device), do_sample=False, use_cache=True,
                            max_new_tokens=limit)[0, inputs.input_ids.shape[-1]:].tolist()
    complete = tokens[-1:] == [processor.tokenizer.eos_token_id]
    return processor.decode(tokens[:-1] if complete else tokens), complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New folder for independent readings")
    parser.add_argument("--pages", required=True, help="1-based page numbers or ranges")
    parser.add_argument("--box", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                        help="Optional single-page clip, scaled to 0-999")
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    with pymupdf.open(args.source) as doc:
        pages = pages_for(args.pages, len(doc))
        if not args.pages or args.max_new_tokens <= 0:
            parser.error("Specify pages and a positive generation limit")
        if args.box:
            x0, y0, x1, y1 = args.box
            if len(pages) != 1 or not (0 <= x0 < x1 <= 999 and 0 <= y0 < y1 <= 999):
                parser.error("--box needs a single page and a valid 0-999 rectangle")
        if args.output.exists():
            parser.error("--output must be a new directory")
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        device = "cuda" if not args.cpu and torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(
            args.model, dtype=dtype, local_files_only=True).to(device).eval()
        args.output.mkdir(parents=True, exist_ok=False)
        with torch.inference_mode():
            for n in pages:
                image = render(doc[n-1], args.box)
                text, complete = transcribe(processor, model, image, args.max_new_tokens)
                atomic(args.output / f"{n}.txt", text)
                save(args.output / f"{n}.json", dict(source=str(args.source.resolve()), pdf_page=n,
                     model=str(args.model.resolve()), box=args.box, complete=complete,
                     max_new_tokens=args.max_new_tokens, device=device))
                print(n, "complete" if complete else "WARNING: no EOS, check truncation", flush=True)


if __name__ == "__main__":
    main()
