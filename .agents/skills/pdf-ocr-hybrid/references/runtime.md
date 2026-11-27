# 执行与验收

## 在另一台服务器上准备环境

仓库内的入口是 `.agents/skills/pdf-ocr-hybrid/scripts/hybrid_ocr.py`。从仓库根目录可以直接运行脚本。在仓库内使用 Codex 时，也可以调用 `$pdf-ocr-hybrid`。需要在其他项目使用时，把整个 `.agents/skills/pdf-ocr-hybrid` 目录复制到目标项目的 `.agents/skills/` 下。

- 使用 Linux 和 Python 3.11。两套解释器都需要 PyMuPDF 和 Pillow。可以用两个独立虚拟环境管理模型依赖。
- DeepSeek 环境需要和服务器 CUDA 兼容的 PyTorch、torchvision，以及 Transformers、accelerate、safetensors、einops、addict、requests 和 tqdm。已用的版本组合为 PyTorch 2.5.1、torchvision 0.20.1 和 Transformers 4.46.3。权重目录需要保留可信的模型 Python 文件、配置、tokenizer 和 safetensors。
- Paddle 环境需要 RapidOCR、OpenCV、NumPy 和 ONNX Runtime。RapidOCR 已验证版本为 3.10.0。CPU 使用 `onnxruntime`，GPU 使用适配服务器 CUDA 和 cuDNN 的 `onnxruntime-gpu`。PP-OCRv5 Server 权重目录需要 `ch_PP-OCRv5_det_server.onnx` 和 `ch_PP-OCRv5_rec_server.onnx`。
- 将权重、虚拟环境和 OCR 工作目录放在服务器的本地运行目录。脚本通过命令行参数读取路径。输出可写入仓库内已忽略的 `pdf-craft-output/` 或仓库外。

## 运行

在仓库根目录运行下面的命令，将解释器、权重和输入路径替换成目标服务器上的路径。先跑一页可以检查依赖和设备配置。全量运行时省略 `--pages` 并使用另一输出目录。

```bash
/环境/paddle/bin/python .agents/skills/pdf-ocr-hybrid/scripts/hybrid_ocr.py run /输入/教材.pdf \
  --output pdf-craft-output/教材-ocr-抽样 \
  --deepseek-model /模型/DeepSeek-OCR-2 \
  --paddle-model /模型/PP-OCRv5-Server \
  --deepseek-python /环境/deepseek/bin/python \
  --paddle-python /环境/paddle/bin/python \
  --pages 1
```

- 独立环境可加 `--deepseek-pythonpath`。用 `--deepseek-devices` 和 `--paddle-devices` 指定 GPU；显存不足时可为 DeepSeek 选 `--split --deepseek-devices 1,0`，或用 `--paddle-cpu` 降低竞争。
- `--pages 8,24-27` 只导出这些页。重复 `--index-range 102-120:3` 可标注按三栏处理的索引区间。这些参数使用工作流内部的一基 PDF 页序。
- 提供 `--printed-labels printed.json` 可覆盖显式 PDF 标签。内容形如 `{"1":"","8":"iv","24":"7"}`，键是内部页序，值为从扫描图确认的印刷编号。空值表示未印编号。
- 同一命令在原目录可断点续跑。模型配置、选页或索引范围变化用新目录。把 `run` 换成 `status` 可查页数和导出统计。
- 也可把 `run` 换成 `deepseek`、`paddle`、`verify` 或 `export` 执行单阶段。调用单阶段时请直接切到对应解释器和设备环境。保持同一输入、模型、选页和索引范围。同一输出目录只运行一个写入阶段。

## 复核与验收

`.ocr-work/unresolved.json` 是内部冲突清单。每项保留候选 ID、裁图坐标、出处和复读片段。坐标为相对页面宽高的 0–999 坐标，原 PDF 只读。按 ID 写入 `{"候选SHA256":"accepted"}` 或 `"rejected"` 的 JSON 后，用 `--decisions` 重跑。接受表示原图支持现有候选文字。两种读法均错时，可写入 `{"候选SHA256":{"replacement":"原图上的文字"}}`。索引或图内文字填写整条，正文填写候选位置需要插入或替换的字。未核准冲突沿用主文字层并保留内部记录。

导出逐页对照原图像素、页尺寸及页标签。检查 `.ocr-work/export.json` 中的空文字层、整页 Paddle 回退和待核冲突。空文字层结合扫描确认是否属于实际空白页。成品路径为 `可搜索.pdf` 和 `识别文本.md`。

## PDF 文字层字体

`scripts/pdf.ttf` 是 Tesseract 的 GlyphLessFont（© 2020 Google Inc.），用于可搜索 PDF 的不可见文字层。[上游字体来源](https://github.com/tesseract-ocr/tesseract/blob/main/src/api/pdf_ttf.h) · [Apache 2.0 许可证](font-license.txt)
