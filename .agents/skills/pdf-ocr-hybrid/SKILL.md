---
name: pdf-ocr-hybrid
description: 识别扫描 PDF、教材和含插图或多栏索引的文档，生成可搜索 PDF、原页对照可复制 PDF 和结构化识别文本。用户提出 OCR、补漏、OCR 复核、抽样评估或批量识别时使用。用 DeepSeek-OCR-2 主识别，PP-OCRv6 Medium 自动检测日文竖排、按区域重排列序并生成竖向文字层，兼容 v5 旧任务。PaddleOCR-VL-1.8 按需复读难页。
---

# PDF 混合 OCR

默认用两路模型归并。DeepSeek-OCR-2 负责整页正文和版面，PP 提供独立行识别和坐标。新日语教材默认选 PP-OCRv6 Medium，先抽样验证横排和竖排页，原有 PP-OCRv5 Server 任务按原配置续跑。用原书裁图确认补漏、替换和索引字段后回填。一个输入 PDF 使用一个输出目录，默认交付 `可搜索.pdf`、`原页对照-可复制文字版.pdf`、`识别文本.md`、`pages.jsonl` 和 `疑点复核/复核.html`。多册分别运行和验收。教材已有通过原书复核的底稿时，优先从该版本及其人工裁决继续。

1. 检查总页数、文字层、图文密集页、多栏索引和印刷编号。有词汇或汉字索引时记录内部页区间和真实列数，传 `--index-range`；正文表格无需强行当作索引。
2. 用 [scripts/hybrid_ocr.py](scripts/hybrid_ocr.py) 运行。为抽样传 `--pages`，全量省略。模型、解释器和设备从当前主机确定。运行接口和本机配置见 [references/runtime.md](references/runtime.md)。
3. 保留 DeepSeek 的版面及横排阅读顺序。PaddleOCR 用于图内可定位文字、索引漏行和局部正文冲突定位。打开复核页对照 DeepSeek、PP 候选和原书裁图，把确认的修改写入裁决文件后回填。总词汇表按栏核对词头、课次和 `※`／`▼` 的对应关系。局部冲突可按需启用 MiniCPM 裁图复核。
4. v6 在导出时自动检测日文竖排。每个可信区域按右到左、列内上到下重建文字层和 Markdown，保留其余区域。检查 `pages.jsonl` 的 `vertical_regions`，核对跳过的区域、短列、对话人名和跨列长句。遇到混排难页可用 [vertical_review.py](scripts/vertical_review.py) 查看原始长列，按需用 [vl_read.py](scripts/vl_read.py) 复读裁图。用 `--no-vertical` 可关闭分流。详见 [运行说明](references/runtime.md) 和 [TRY-N1 十页对照](references/TRY-N1十页模型对照.md)。
5. `run` 和 `export` 默认生成两份 PDF。可搜索版保留原页尺寸，对照版左侧放扫描原页，右侧用复核和分流后的正文横排，供选择和复制。交付时提供两份 PDF 和 Markdown 的链接，核对页数、原图、印刷页码及右栏复制结果。已有校订版 `pages.jsonl` 时，可按[运行说明](references/runtime.md)用 [copy_pdf.py](scripts/copy_pdf.py) 单独补生成对照版，保留旧成品。
6. Markdown 按页分隔并标出可核对的印刷页码。未印编号留空，内部页序仅用于定位、抽样和断点续跑。发现源 PDF 页标签与印刷编号不一致时显式传入校对映射。
7. 长任务用原目录续跑并检查阶段进度。原图仍不能判读的冲突在交付时说明。抽样评估沿用同一批人工原文和分母，区分模型直读、未复核 PDF 和人工复核结果，分别报告字符准确率、单元召回率和完全正确数，并说明振假名、图内文字和表格结构的计分范围。
