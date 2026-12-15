"""Exercise mixed layouts without loading models or using OCR ground truth."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import pymupdf

from hybrid_ocr import stage_export
from vertical_layout import route_vertical


def line(number, text, x, y, width=30, height=240, confidence=.96):
    return dict(line=number, text=text, confidence=confidence, quad_pt=[[x, y], [x+width, y+height]])


def panel(y, start=0, count=6):
    return [line(start+i, f"これは縦書きの列です{i}", 200+50*i, y) for i in range(count)]


def reference(lines):
    return dict(model="PP-OCRv6 Medium", width_pt=999, height_pt=999, lines=lines)


def block(text, box):
    return {"type": "text", "bbox_0_999": [box], "text": text}


def page():
    return dict(pdf_page=1, blocks=[block("見出し", [50,30,500,70]),
                                    block("元の段落", [200,120,480,360]),
                                    block("右の解説", [550,120,900,360]),
                                    block("脚注", [50,900,700,940])],
                markdown="見出し\n\n元の段落\n\n右の解説\n\n脚注", review=[])


class VerticalTests(unittest.TestCase):
    def test_routing_never_changes_other_text_or_checkpoint(self):
        record = page()
        ref = reference(panel(120) + [line(6, "小さい", 350, 130, 10),
                                      line(7, "完了", 410, 300, 26, 45)])
        old = deepcopy(ref)
        route_vertical(record, ref)
        self.assertEqual(ref, old)
        self.assertEqual(record["vertical_regions"][0]["lines"], [5,4,7,3,2,1,0])
        self.assertEqual(record["blocks"][0], page()["blocks"][0])
        self.assertEqual(record["blocks"][-2:], page()["blocks"][-2:])
        self.assertNotIn("元の段落", record["markdown"])
        self.assertTrue(record["markdown"].endswith("\n\n右の解説\n\n脚注"))

    def test_stacked_panels_do_not_interleave(self):
        record = page()
        record["blocks"].insert(3, block("下段", [200,510,480,750]))
        record["markdown"] = record["markdown"].replace("脚注", "下段\n\n脚注")
        route_vertical(record, reference(panel(510,10) + panel(120)))
        self.assertEqual([r["lines"] for r in record["vertical_regions"]],
                         [[5,4,3,2,1,0],[15,14,13,12,11,10]])
        self.assertEqual(record["blocks"][7]["text"], "右の解説")

    def test_exclude_unrelated_columns_ruby_non_japanese_and_legacy(self):
        for ref in [reference(panel(120,0,3) + panel(510,3,3)),
                    reference([line(i, "中文正文", 200+50*i, 120) for i in range(6)]),
                    reference([line(i, "かな", 200+50*i, 120, 12) for i in range(6)]),
                    reference([line(i, "かな", 200, 120+i) for i in range(6)]),
                    dict(reference(panel(120)),model="PP-OCRv5 Server")]:
            record = page()
            route_vertical(record,ref)
            self.assertEqual(record,page())

    def test_ambiguous_and_reviewed_blocks_keep_the_original(self):
        for status in ["accepted","unresolved","rejected","mixed","weak","recovery","horizontal"]:
            with self.subTest(status=status):
                record, ref = page(), reference(panel(120))
                if status == "mixed":
                    record["blocks"][1]["bbox_0_999"] = [[0,0,700,400]]
                elif status == "weak":
                    ref["lines"].append(line(6,"低い",275,120,confidence=.5))
                elif status == "recovery":
                    record["page_recovery"] = {"method": "lines_pending_human_review"}
                elif status == "horizontal":
                    ref["lines"].append(line(6,"横書き",210,130,180,20))
                else:
                    record["review"] = [{"block":1,"status":status}]
                before = deepcopy(record)
                route_vertical(record,ref)
                self.assertEqual(record["blocks"],before["blocks"])
                self.assertEqual(record["markdown"],before["markdown"])
                if status != "recovery":
                    self.assertIn("skipped", record["vertical_regions"][0])

    def test_pdf_and_index_or_opt_out_reexport(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            args = SimpleNamespace(output=out, source=out/"source.pdf", no_vertical=False)
            work = out/".ocr-work"
            for name, item in [("verified-test",page()), ("paddle",{"ref":reference(panel(120))})]:
                (work/name).mkdir(parents=True)
                (work/name/"1.json").write_text(json.dumps(item))
            with pymupdf.open() as pdf:
                pdf.new_page(width=500,height=500).insert_text((50,50),"Scan")
                pdf.save(args.source)
            with pymupdf.open(args.source) as src:
                for args.no_vertical, index, active in [(False,{},True),(True,{},False),(False,{1:3},False)]:
                    stage_export(args,src,[1],work,{1:"i"},"test",index)
                    self.assertEqual(json.loads((work/"export.json").read_text())["vertical_regions"],int(active))
                    with pymupdf.open(out/"可搜索.pdf") as result:
                        p = result[0]
                        self.assertEqual(p.get_pixmap().digest,src[0].get_pixmap().digest)
                        self.assertEqual(p.get_label(),"i")
                        self.assertEqual("元の段落" in "".join(p.get_text().split()),not active)
                        hits = p.search_for("これは縦書き")
                        self.assertEqual(len(hits),6 if active else 0)
                        self.assertTrue(all(h.height > h.width for h in hits))
                        self.assertTrue(p.search_for("見出し"))


if __name__ == "__main__":
    unittest.main()
