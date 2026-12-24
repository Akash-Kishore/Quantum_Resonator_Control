"""Build Word files for the paper's sections.

Run:  python -B build.py [Results.docx ...]      (all files, or only those named)
Text: 3_methods.md and so on. References: references.json. Figure captions come from ../paper_figures/CAPTIONS.md.
"""
import copy
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from lxml import etree

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parent / "paper_figures"
PAPER = ["0_front.md", "1_introduction.md", "2_related_work.md", "3_methods.md", "4_results.md", "5_discussion.md", "6_conclusion.md", "9_declarations.md"]
SECTIONS = {"Manuscript.docx": PAPER, "Introduction.docx": ["1_introduction.md", "2_related_work.md"], "Methods.docx": ["3_methods.md"], "Results.docx": ["4_results.md"], "Discussion.docx": ["5_discussion.md", "6_conclusion.md"],
            "Supplement.docx": ["7_supplement.md"]}
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
NS = {"w": W, "m": M}
TEXT_WIDTH = 9072                  # twentieths of a point: 160 mm between 25 mm margins on A4
PICTURE = 5760000                  # the same width in the unit pictures use
q = lambda name: f"{{{W if name[0] == 'w' else M}}}{name[2:]}"


def xml(text):
    return etree.fromstring(f'<x xmlns:w="{W}" xmlns:m="{M}" xmlns:r="{R}">{text}</x>')[0]


def fill_tables(text):
    """Put the tables computed by supplement_tables.py in place of '{{table S1}}' and so on."""
    if "{{table" not in text:
        return text
    found = dict(re.findall(r"<!-- (S\d+) -->\n(.+?)\n(?=\n<!--|\Z)", (HERE / "supplement_tables.md").read_text(encoding="utf-8"), re.S))
    return re.sub(r"\{\{table (S\d+)\}\}", lambda m: found[m[1]], text)


def fill_figures(text):
    captions = (FIGURES / "CAPTIONS.md").read_text(encoding="utf-8")

    def figure(match):
        n = match[1]
        block = re.search(rf"## Figure {n}\n\nFile: `(\S+)\.pdf`\n\n(\*\*Fig\. {n}\*\* .+?)\n\n", captions, re.S)
        return f"![{block[2]}]({(FIGURES / block[1]).as_posix()}.png){{width=160mm}}"
    return re.sub(r"\{\{figure (\d+)\}\}", figure, text)


def number_equations(body):
    """Turn the '{#n}' written after a display equation into Word's own right-aligned equation number."""
    count = 0
    for marker in list(body.iter(q("w:p"))):
        found = re.fullmatch(r"\{#(\d+)\}", "".join(marker.itertext(q("w:t"))).strip())
        if not found:
            continue
        math = marker.getprevious().find("m:oMathPara/m:oMath", NS)
        marker.getparent().remove(marker)
        array = xml('<m:eqArr><m:eqArrPr><m:maxDist m:val="1"/></m:eqArrPr><m:e/></m:eqArr>')
        inside = array.find("m:e", NS)
        for child in list(math):
            inside.append(child)
        inside.append(xml("<m:r><m:t>#</m:t></m:r>"))
        inside.append(xml(f"<m:d><m:e><m:r><m:t>{found[1]}</m:t></m:r></m:e></m:d>"))
        math.append(array)
        count += 1
        assert int(found[1]) == count, "equation numbers must run in order"
    return count


def tables(body):
    rule = lambda side, size: f'<w:{side} w:val="single" w:sz="{size}" w:space="0" w:color="444444"/>'
    for table in body.iter(q("w:tbl")):
        old = table.find("w:tblPr", NS)
        new = xml(f'<w:tblPr><w:tblW w:w="{TEXT_WIDTH}" w:type="dxa"/><w:tblBorders>{rule("top", 8)}{rule("bottom", 8)}</w:tblBorders>'
                  '<w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="60" w:type="dxa"/><w:right w:w="60" w:type="dxa"/></w:tblCellMar>'
                  '<w:tblLook w:val="0020" w:firstRow="1"/></w:tblPr>')
        table.replace(old, new)
        columns = table.findall("w:tblGrid/w:gridCol", NS)
        parts = [int(c.get(q("w:w"))) for c in columns]
        widths = [round(TEXT_WIDTH * p / sum(parts)) for p in parts]
        widths[-1] += TEXT_WIDTH - sum(widths)
        for column, width in zip(columns, widths):
            column.set(q("w:w"), str(width))
        rows, after = table.findall("w:tr", NS), table.getnext()
        noted = after is not None and after.find("w:pPr/w:pStyle", NS) is not None and after.find("w:pPr/w:pStyle", NS).get(q("w:val")) == "TableNote"
        for i, row in enumerate(rows):
            props = row.find("w:trPr", NS)
            if props is not None:
                row.remove(props)
            row.insert(0, xml('<w:trPr><w:cantSplit/>' + ('<w:tblHeader/>' if i == 0 else '') + '</w:trPr>'))
            for cell, width in zip(row.findall("w:tc", NS), widths):
                props = cell.find("w:tcPr", NS)
                if props is not None:
                    cell.remove(props)
                cell.insert(0, xml(f'<w:tcPr><w:tcW w:w="{width}" w:type="dxa"/>' + (f'<w:tcBorders>{rule("bottom", 4)}</w:tcBorders>' if i == 0 else '') + '</w:tcPr>'))
                for para in cell.findall("w:p", NS):
                    props = para.find("w:pPr", NS)
                    if props is not None:
                        para.remove(props)
                    para.insert(0, xml('<w:pPr><w:pStyle w:val="TableText"/>' + ("<w:keepNext/>" if noted or i < len(rows) - 1 else "") + '</w:pPr>'))
                    if i == 0:
                        for run in para.iter(q("w:r")):
                            look = run.find("w:rPr", NS)
                            if look is None:
                                look = etree.Element(q("w:rPr"))
                                run.insert(0, look)
                            look.insert(0, etree.Element(q("w:b")))


def style(kind, ident, name, para="", run="", based="Normal"):
    parent = f'<w:basedOn w:val="{based}"/>' if ident != "Normal" else ""
    return xml(f'<w:style w:type="{kind}" w:styleId="{ident}"' + (' w:default="1"' if ident == "Normal" else "") + f'><w:name w:val="{name}"/>{parent}<w:qFormat/>'
               f'<w:pPr>{para}</w:pPr><w:rPr>{run}</w:rPr></w:style>')


def styles(root):
    font = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman" w:eastAsia="Times New Roman"/>'
    ink = '<w:color w:val="000000"/>'
    size = lambda points: f'<w:sz w:val="{round(points * 2)}"/><w:szCs w:val="{round(points * 2)}"/>'
    gap = lambda before, after, line=240: f'<w:spacing w:before="{before}" w:after="{after}" w:line="{line}" w:lineRule="auto"/>'
    heading = lambda level: f'<w:keepNext/><w:keepLines/>{gap(*((360, 160) if level == 1 else (300, 100)))}<w:outlineLvl w:val="{level - 1}"/>'
    new = [
        style("paragraph", "Normal", "Normal", gap(0, 140, 336), font + ink + size(11)),
        style("paragraph", "BodyText", "Body Text"), style("paragraph", "FirstParagraph", "First Paragraph"),
        style("paragraph", "Compact", "Compact", gap(0, 80, 336)),
        style("paragraph", "Heading1", "heading 1", heading(1), "<w:b/>" + size(15)),
        style("paragraph", "Heading2", "heading 2", heading(2), "<w:b/>" + size(12)),
        style("paragraph", "CaptionedFigure", "Captioned Figure", "<w:keepNext/>" + gap(200, 80)),
        style("paragraph", "ImageCaption", "Image Caption", gap(0, 280, 264), size(10)),
        style("paragraph", "TableCaption", "Table Caption", "<w:keepNext/>" + gap(280, 80, 264), size(10)),
        style("paragraph", "TableText", "Table Text", gap(30, 30), size(9)),
        style("paragraph", "TableNote", "Table Note", gap(80, 280), size(9)),
        style("paragraph", "PaperTitle", "Paper Title", gap(0, 240, 288), "<w:b/>" + size(17)),
        style("paragraph", "FrontHeading", "Front Heading", "<w:keepNext/>" + gap(300, 100), "<w:b/>" + size(12)),
        style("paragraph", "AuthorName", "Author Name", gap(0, 60), size(12)),
        style("paragraph", "AuthorDetails", "Author Details", gap(0, 40)),
        style("paragraph", "AuthorEnd", "Author End", gap(0, 240)),
        style("paragraph", "AuthorNote", "Author Note", gap(0, 140, 336), '<w:highlight w:val="yellow"/>'),
        style("paragraph", "Bibliography", "Bibliography", gap(0, 100, 264) + '<w:ind w:left="360" w:hanging="360"/>'),
        style("paragraph", "Footer", "footer", gap(0, 0) + '<w:jc w:val="center"/>', size(9)),
    ]
    for item in new:
        ident = item.get(q("w:styleId"))
        for old in root.xpath(f'w:style[@w:styleId="{ident}"]', namespaces=NS):
            root.remove(old)
        root.append(item)


def strict_order(doc, look):
    """Pandoc writes a few elements in an order that Word accepts but the file format does not allow."""
    for props in doc.iter(q("w:pPr")):
        name = props.find("w:pStyle", NS)
        if name is not None:
            props.insert(0, name)
    for props in doc.iter(q("m:rPr")):
        if props.find("m:nor", NS) is not None:
            for extra in props.xpath("m:sty|m:scr", namespaces=NS):
                props.remove(extra)
        elif props.find("m:scr", NS) is not None:
            props.insert(0, props.find("m:scr", NS))
    for props in look.iter(q("w:tcPr")):
        if props.find("w:tcBorders", NS) is not None:
            props.insert(0, props.find("w:tcBorders", NS))


def patch(source, target):
    parts = {}
    with zipfile.ZipFile(source) as pack:
        for info in pack.infolist():
            if not info.is_dir():
                parts[info.filename] = pack.read(info)
    doc = etree.fromstring(parts["word/document.xml"])
    body = doc.find("w:body", NS)
    equations = number_equations(body)
    for size in [e for e in body.iter() if e.tag.endswith(("}extent", "}ext")) and e.get("cx")]:      # pictures fill the text width
        size.set("cy", str(round(int(size.get("cy")) * PICTURE / int(size.get("cx")))))
        size.set("cx", str(PICTURE))
    tables(body)
    for old in body.findall("w:sectPr", NS):
        body.remove(old)
    body.append(xml('<w:sectPr><w:footerReference w:type="default" r:id="rIdPageNumber"/><w:pgSz w:w="11906" w:h="16838"/>'
                    '<w:pgMar w:top="1417" w:right="1417" w:bottom="1417" w:left="1417" w:header="708" w:footer="708" w:gutter="0"/></w:sectPr>'))
    look = etree.fromstring(parts["word/styles.xml"])
    styles(look)
    strict_order(doc, look)
    settings = xml('<w:settings><w:zoom w:percent="100"/><w:defaultTabStop w:val="720"/><w:characterSpacingControl w:val="doNotCompress"/><w:compat>'
                   '<w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat>'
                   '<m:mathPr><m:mathFont m:val="Cambria Math"/></m:mathPr></w:settings>')
    tidy = lambda node: etree.tostring(node, xml_declaration=True, encoding="UTF-8", standalone=True)
    parts["word/document.xml"], parts["word/styles.xml"], parts["word/settings.xml"] = tidy(doc), tidy(look), tidy(copy.deepcopy(settings))
    parts["word/footer1.xml"] = tidy(copy.deepcopy(xml('<w:ftr><w:p><w:pPr><w:pStyle w:val="Footer"/></w:pPr><w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r>'
        '<w:instrText xml:space="preserve"> PAGE </w:instrText></w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>1</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p></w:ftr>')))
    rels = parts["word/_rels/document.xml.rels"].decode()
    parts["word/_rels/document.xml.rels"] = rels.replace("</Relationships>", f'<Relationship Id="rIdPageNumber" Type="{R}/footer" Target="footer1.xml"/></Relationships>').encode()
    types = parts["[Content_Types].xml"].decode()
    parts["[Content_Types].xml"] = types.replace("</Types>", '<Default Extension="png" ContentType="image/png"/><Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/></Types>').encode()
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as pack:
        for name in sorted(parts, key=lambda n: n != "[Content_Types].xml"):
            pack.writestr(zipfile.ZipInfo(name, (2026, 12, 23, 0, 0, 0)), parts[name], zipfile.ZIP_DEFLATED)
    return equations


def main():
    for target, sources in SECTIONS.items():
        if len(sys.argv) > 1 and target not in sys.argv[1:]:
            continue
        text = fill_tables(fill_figures("\n\n".join((HERE / s).read_text(encoding="utf-8").strip() for s in sources)))
        if target == "Supplement.docx":       # title, author and address from the title page of the paper
            front = (HERE / PAPER[0]).read_text(encoding="utf-8").split('::: {custom-style="Front Heading"}')[0].strip()
            front = "Author End".join(front.rsplit("Author Details", 1))
            heading, rest = text.split("\n\n", 1)
            text = f"{heading}\n\n{front}\n\n{rest}"
        text += "\n\n# References\n" if re.search(r"@[a-z]+\d{4}", text) else ""
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder) / "raw.docx"
            subprocess.run(["pandoc", "-f", "markdown", "--columns=40", "-o", str(raw), "--citeproc", "--csl", str(HERE / "springer-basic.csl"),
                            "--bibliography", str(HERE / "references.json")], input=text.encode(), check=True)
            print(target, "equations numbered:", patch(raw, HERE / target))


if __name__ == "__main__":
    main()
