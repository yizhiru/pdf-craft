# 执行与验收

## 在另一台服务器上准备环境

仓库内的入口是 `.agents/skills/pdf-ocr-hybrid/scripts/hybrid_ocr.py`。从仓库根目录可以直接运行脚本。在仓库内使用 Codex 时，也可以调用 `$pdf-ocr-hybrid`。需要在其他项目使用时，把整个 `.agents/skills/pdf-ocr-hybrid` 目录复制到目标项目的 `.agents/skills/` 下。

- 使用 Linux 和 Python 3.11。两套解释器都需要 PyMuPDF 和 Pillow。可以用两个独立虚拟环境管理模型依赖。
- DeepSeek 环境需要和服务器 CUDA 兼容的 PyTorch、torchvision，以及 Transformers、accelerate、safetensors、einops、addict、requests 和 tqdm。已用的版本组合为 PyTorch 2.5.1、torchvision 0.20.1 和 Transformers 4.46.3。权重目录需要保留可信的模型 Python 文件、配置、tokenizer 和 safetensors。
- Paddle 环境需要 RapidOCR、OpenCV、NumPy 和 ONNX Runtime。RapidOCR 已验证版本为 3.10.0。CPU 使用 `onnxruntime`，GPU 使用适配服务器 CUDA 和 cuDNN 的 `onnxruntime-gpu`。
- 将权重、虚拟环境和 OCR 工作目录放在服务器的本地运行目录。脚本通过命令行参数读取路径。输出可写入仓库内已忽略的 `pdf-craft-output/` 或仓库外。

## 选择行识别权重

用 `--paddle-model` 显式指定一个目录。脚本按文件名识别一对检测和识别权重。两套权重分目录保存，缺少完整配对或同一目录有两套完整配对时会报错。

| 用途 | 模型 | 检测文件 | 识别文件 |
|---|---|---|---|
| 新日语教材抽样与全量 | PP-OCRv6 Medium | `PP-OCRv6_det_medium.onnx` | `PP-OCRv6_rec_medium.onnx` |
| 续跑 v5 任务、复现旧结果 | PP-OCRv5 Server | `ch_PP-OCRv5_det_server.onnx` | `ch_PP-OCRv5_rec_server.onnx` |

新生成的 `.ocr-work/paddle/页序.json` 在 `ref.model` 记录版本。切换权重时使用新输出目录，保留旧 PDF 和裁决。新任务要重新核对候选 ID、文字与框，避免套用旧裁决。抽样证据见 [TRY-N1 十页对照](TRY-N1十页模型对照.md)。

## 运行

在仓库根目录运行下面的命令，将解释器、权重和输入路径替换成目标服务器上的路径。先跑一页可以检查依赖和设备配置。全量运行时省略 `--pages` 并使用另一输出目录。

```bash
/环境/paddle/bin/python .agents/skills/pdf-ocr-hybrid/scripts/hybrid_ocr.py run /输入/教材.pdf \
  --output pdf-craft-output/教材-ocr-抽样 \
  --deepseek-model /模型/DeepSeek-OCR-2 \
  --paddle-model /模型/PP-OCRv6-Medium \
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

DeepSeek-OCR-2 提供基础版面和正文，PP 提供带坐标的候选。v6 也负责下述日文竖排区域。未传裁决时脚本也会导出 PDF，保留待核项。单独比较 PP 行文本与 PDF 文字层，避免把候选改善计为成品增益。

打开 `疑点复核/复核.html` 查看每一项的 PDF 页序、印刷页码、DeepSeek 片段、PP 候选和原书裁图。在页面里选择采纳、保留或自填文字，点击“下载复核决定”，然后用相同的 `run` 命令加 `--decisions 复核决定.json` 重新导出。保留完整决定文件供下次续跑。机器可读记录在 `疑点复核/逐项.jsonl`，图片在旁边的 `裁图/` 中。复制复核资料时保留目录结构。

`.ocr-work/unresolved.json` 是待确认清单。每项保留候选 ID、裁图坐标、出处和对照文字。坐标为相对页面宽高的 0–999 坐标，原 PDF 只读。按 ID 写入 `{"候选SHA256":"accepted"}` 或 `"rejected"` 的 JSON 后，用 `--decisions` 重跑。接受表示原图支持现有候选文字。两种读法均错时，可写入 `{"候选SHA256":{"replacement":"原图上的文字"}}`。索引或图内文字填写整条，正文填写候选位置需要插入或替换的字。未核准冲突沿用主文字层并保留内部记录。

导出逐页对照原图像素、页尺寸及页标签。检查 `.ocr-work/export.json` 中的空文字层、主版面解析失败的页（PP 各行转为待确认项）和待核冲突。空文字层结合扫描确认是否属于实际空白页。成品路径为 `可搜索.pdf`、`原页对照-可复制文字版.pdf`、`识别文本.md` 和包含逐页正文、页码和裁决的 `pages.jsonl`。

## 默认交付原页对照可复制版

执行 `run` 或 `export` 会在任务目录生成 `原页对照-可复制文字版.pdf`。左侧按原尺寸放扫描页，右侧放与 `识别文本.md` 同源的可选择文字。正文采用本次导出的复核决定和竖排分流结果。更新裁决后用同一配置重新导出，两份 PDF 一起更新。额外导出只用 CPU，无需再跑模型。请为第二份含扫描图的 PDF 和临时文件预留磁盘空间。

- 全书与 `--pages` 抽样都保持一页原图对应一页对照。右栏按阅读顺序横排，标题与表格按行展示，跨栏或竖排段落不会按原图坐标定位。文字密集时缩小字号，达到 7.5 磅仍放不下会加高页面，不截断文字。未印编号页的 PDF 标签留空，右栏页眉用扫描页序定位。
- 默认继承源 PDF 指向所选页的内部书签，按输出页序重映射。可用 `--copy-bookmarks 书签.json` 提供校订过的书签，例如 `[[1,"第一章",16],[2,"练习",17]]`，三个字段分别为层级、标题和原 PDF 的一基页序。没有书签时不猜测章节。
- 使用 PyMuPDF 内置中日韩字体。可用本机 DejaVu Sans 补充特殊符号。遇到缺字时将环境变量 `PDF_CRAFT_COPY_FONT` 指向包含该字符的字体文件，再执行 `export`。旋转页和含批注的页面需要支持 `Page.remove_rotation()` 与 `Document.bake()` 的 PyMuPDF。
- 导出时在临时目录逐页校验左侧 72 DPI 图像、页标签、书签和右栏文字。文字比对忽略空白与排版换行。校验失败时不替换原有 PDF。`status` 的 `last_export.copy_pdf` 以及 `.ocr-work/export.json` 的 `copy_pdf` 记录页数、书签数和最小正文字号。交付前抽查跨列长句、图表和附录，实际选择右侧文字进行复制。

### 给已有校订成品补生成对照版

如果人工改动已保存在最终 `pages.jsonl` 中，直接运行 [copy_pdf.py](../scripts/copy_pdf.py)，无需模型目录和中间检查点。使用同一本原始扫描件，确认每条记录的 `pdf_page`、`printed_page` 和 `markdown` 分别对应原页序、印刷页码和最终正文。

```bash
/环境/paddle/bin/python .agents/skills/pdf-ocr-hybrid/scripts/copy_pdf.py /输入/教材.pdf /成品/教材/pages.jsonl
```

默认输出到 `pages.jsonl` 所在目录。单独补生成时已有同名文件会停止，用 `--output /成品/教材/新版对照.pdf` 指定新路径。该命令同样支持 `--copy-bookmarks`，不会改动原有文字稿和可搜索 PDF。

## 自动检测日文竖排并按区域导出

新日语教材使用 `--paddle-model /模型/PP-OCRv6-Medium`。`run` 和 `export` 在导出时默认调用 [vertical_layout.py](../scripts/vertical_layout.py)，读取已保存的 v6 行框，无需另跑模型。横排正文、页首说明和插图继续沿用 DeepSeek 版面。每块竖排独立按从右到左、列内从上到下排列。PDF 不可见文字沿列向下，Markdown 和 JSONL 采用同一读序。遇到被识别成表格的对话，按列对齐人名。紧邻区域上方且未保留的高置信度 MP3 标记和编号可作为横排补入。

- 按邻近程度和纵向重叠聚类。单个区域至少有 6 个不同列位，长列宽度至少为页宽的 2.4%，高宽比大于 4，置信度至少 0.75，且区域中含日文假名。窄注音不作正文列。短列、纯汉字或稀疏竖排可能漏检，抽样时仍需对照原图。
- 跳过 `--index-range` 标记的索引页、版面恢复页和 v5 任务。存在低置信长列、横竖文字共框难以拆分、与待核或已裁决内容冲突时保留原文。不会从候选中自动采纳有争议的修改。PaddleOCR-VL-1.8 与 MiniCPM 均按需启用。
- 查看 `status` 或 `.ocr-work/export.json` 的 `vertical_pages`、`vertical_regions` 和 `vertical_skipped`，分别为实际分流页数、区域数和跳过的候选区域数。`pages.jsonl` 中的 `vertical_regions` 记录区域框、PP 行号、替换前的块序号或 `skipped` 原因。导出的 PP 块含 `pp_line` 和方向标记 `vertical`。核对竖列搜索框、跨列顺序、标点及同页横排，尤其留意 `mixed_block` 和 `reviewed_block`。
- 为复现旧流程加 `--no-vertical`。已有 v6 任务可先将完整任务目录复制到新目录，沿用原参数和裁决文件，将命令改为 `export`，并用 `--output` 指向副本。若尚无对应的 verify 检查点，先用 `run` 续跑。导出会更新所选目录的成品，保留原目录以便对照。
- `python3 SKILL目录/scripts/vertical_review.py 任务输出目录` 只按整页几何条件列出原始长列，便于排查漏检。实际分流还会检查区域和复核状态，以导出记录为准。

## 用 PaddleOCR-VL-1.8 复读指定页或裁图

本地离线运行 [vl_read.py](../scripts/vl_read.py)。独立环境需要 PyMuPDF、Pillow、PyTorch 和 Transformers。本次 CPU 实测使用 Python 3.11、PyTorch 2.15.0+cpu 和 Transformers 5.26.0。模型目录保留 `model.safetensors`、配置、处理器及分词器。无需修改 DeepSeek 环境。

```bash
/环境/vl/bin/python .agents/skills/pdf-ocr-hybrid/scripts/vl_read.py /输入/教材.pdf \
  --model /模型/PaddleOCR-VL-1.8 --pages 82,138 --output pdf-craft-output/教材-VL整页 --cpu
```

单页可加 `--box 左 上 右 下`，按页面宽高归一化到 0–999，如本次第 82 页用 `--pages 82 --box 130 303 970 970`。每次指定新输出目录。省略 `--cpu` 时，有可用 CUDA 则使用 GPU。按页输出 `页序.txt` 和记录来源、裁框及结束状态的 `页序.json`。若 `complete` 为假，检查是否截断，必要时提高 `--max-new-tokens`（默认 1536）或拆区复读。

该脚本用 Transformers 的 `OCR:` 提示读图，整页模式未运行版面检测。竖排先按从右到左的列序核对，逐一确认舞台说明、对白、章名、中文和图标。VL 读数供人工查漏，不会自动写入 PDF。PP 未提出的漏段也需对照原书单独记录，`--decisions` 只能处理已有候选。

## 按需用 MiniCPM 复核指定页

标日教材的模型对照结果和两路优先的依据见[OCR 评估与两路归并决策](标日教材OCR评估与两路归并决策.md)。

为待查页设置 `--pages`，并显式加 `--minicpm-review`。MiniCPM 复读 PP 标出的疑点裁图，供人工取舍。可以用已有抽样目录的同一页集运行 `verify`、`export`，复用 DeepSeek 和 PP 检查点。两路复核记录和 MiniCPM 辅助复核使用各自的检查点；两种模式在同一目录导出时都会写入同名成品。

服务默认地址为 `http://127.0.0.1:18500`，模型别名为 `minicpm-ocr`。可加 `--minicpm-url` 和 `--minicpm-model` 选择服务；显式传入 `--minicpm-url` 也会启用复读。环境变量 `PDF_CRAFT_MINICPM_URL` 和 `PDF_CRAFT_MINICPM_MODEL` 供已启用的复核读取。服务异常会记在对应裁图旁，服务恢复后可用相同配置续跑。

## PDF 文字层字体

`scripts/pdf.ttf` 是 Tesseract 的 GlyphLessFont（© 2020 Google Inc.），用于可搜索 PDF 的不可见文字层。[上游字体来源](https://github.com/tesseract-ocr/tesseract/blob/main/src/api/pdf_ttf.h) · [Apache 2.0 许可证](font-license.txt)
