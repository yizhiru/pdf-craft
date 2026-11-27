"""Embed the invisible Unicode font used by the searchable PDF layer."""

from pathlib import Path


def obj(doc, value, stream=None):
    number = doc.get_new_xref()
    doc.update_object(number, value)
    if stream is not None:
        doc.update_stream(number, stream)
    return number


def make_font(doc, ids):
    data = Path(__file__).with_name("pdf.ttf").read_bytes()
    fontfile = obj(doc, f"<< /Length1 {len(data)} >>", data)
    desc = obj(
        doc,
        f"<< /Type /FontDescriptor /FontName /GlyphLessFont /Flags 5 /FontBBox [0 0 500 1000] /ItalicAngle 0 /Ascent 850 /Descent -150 /CapHeight 850 /StemV 80 /FontFile2 {fontfile} 0 R >>",
    )
    mapping = obj(doc, "<< >>", b"\x00\x00" + b"\x00\x01" * len(ids))
    cid = obj(
        doc,
        f"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /GlyphLessFont /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /FontDescriptor {desc} 0 R /DW 500 /CIDToGIDMap {mapping} 0 R >>",
    )
    cmap = [
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap",
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
        "/CMapName /OCRUnicode def /CMapType 2 def",
        "1 begincodespacerange <0000> <FFFF> endcodespacerange",
    ]
    rows = [
        f"<{code:04x}> <{ch.encode('utf-16-be').hex()}>" for ch, code in ids.items()
    ]
    for index in range(0, len(rows), 100):
        part = rows[index : index + 100]
        cmap.extend([f"{len(part)} beginbfchar", *part, "endbfchar"])
    cmap.append("endcmap CMapName currentdict /CMap defineresource pop end end")
    unicode_map = obj(doc, "<< >>", "\n".join(cmap).encode("ascii"))
    return obj(
        doc,
        f"<< /Type /Font /Subtype /Type0 /BaseFont /GlyphLessFont /Encoding /Identity-H /DescendantFonts [{cid} 0 R] /ToUnicode {unicode_map} 0 R >>",
    )
