"""將初步分析報告轉成具有封面、目錄及列印樣式的 HTML，供瀏覽器輸出 PDF。"""

from __future__ import annotations

import html
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "初步分析報告.md"
HTML_OUTPUT = ROOT / "tmp" / "pdfs" / "初步分析報告_列印版.html"


def inline_markup(value: str) -> str:
    """處理報告實際使用的粗體、行內程式碼及一般連結。"""

    safe = html.escape(value, quote=True)
    safe = re.sub(r"`([^`]+)`", r"<code>\1</code>", safe)
    safe = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", safe)
    safe = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", safe)
    safe = re.sub(r"\[([^]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', safe)
    return safe


def join_lines(lines: list[str]) -> str:
    """合併 Markdown 手動換行，中文接續時不插入多餘空格。"""

    result = ""
    for line in lines:
        piece = line.strip()
        if not result:
            result = piece
        elif re.search(r"[\u4e00-\u9fff]$", result) and re.match(r"^[\u4e00-\u9fff]", piece):
            result += piece
        else:
            result += " " + piece
    return result


def render_table(lines: list[str]) -> str:
    """將 Markdown 表格轉成可跨頁的 HTML 表格。"""

    parsed = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines]
    if len(parsed) < 2:
        return ""
    headers = parsed[0]
    body = [row for row in parsed[2:] if len(row) == len(headers)]
    head_html = "".join(f"<th>{inline_markup(cell)}</th>" for cell in headers)
    rows_html = []
    for row in body:
        rows_html.append("<tr>" + "".join(f"<td>{inline_markup(cell)}</td>" for cell in row) + "</tr>")
    return f'<div class="table-wrap"><table><thead><tr>{head_html}</tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>'


def render_report(markdown: str) -> tuple[str, list[tuple[str, str]]]:
    """把此報告使用的標題、段落、圖、表與清單轉為 HTML。"""

    lines = markdown.splitlines()
    output: list[str] = []
    chapters: list[tuple[str, str]] = []
    paragraph: list[str] = []
    index = 0
    chapter_number = 0

    def flush_paragraph() -> None:
        if paragraph:
            output.append(f"<p>{inline_markup(join_lines(paragraph))}</p>")
            paragraph.clear()

    while index < len(lines):
        line = lines[index].rstrip()
        stripped = line.strip()
        if not stripped:
            flush_paragraph()
            index += 1
            continue
        if stripped.startswith("# "):
            # 正式標題已在封面，正文從第一章開始。
            flush_paragraph()
            index += 1
            continue
        if stripped.startswith("## "):
            flush_paragraph()
            chapter_number += 1
            title = stripped[3:].strip()
            anchor = f"chapter-{chapter_number}"
            chapters.append((anchor, title))
            page_class = " start-page" if chapter_number in {1, 3, 6, 9, 11} else ""
            output.append(f'<h1 class="chapter{page_class}" id="{anchor}">{inline_markup(title)}</h1>')
            index += 1
            continue
        if stripped.startswith("### "):
            flush_paragraph()
            output.append(f"<h2>{inline_markup(stripped[4:].strip())}</h2>")
            index += 1
            continue
        image_match = re.fullmatch(r"!\[([^]]*)\]\(([^)]+)\)", stripped)
        if image_match:
            flush_paragraph()
            caption, relative_path = image_match.groups()
            image_path = ROOT / relative_path
            if not image_path.is_file():
                raise FileNotFoundError(f"報告圖片不存在：{relative_path}")
            output.append(
                f'<figure><img src="{html.escape(image_path.as_uri(), quote=True)}" '
                f'alt="{html.escape(caption, quote=True)}">'
                f'<figcaption>{inline_markup(caption)}</figcaption></figure>'
            )
            index += 1
            continue
        if stripped.startswith("|"):
            flush_paragraph()
            table_lines = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index])
                index += 1
            output.append(render_table(table_lines))
            continue
        list_match = re.match(r"^(?:([-*])|([0-9]+)\.)\s+(.*)$", stripped)
        if list_match:
            flush_paragraph()
            ordered = bool(list_match.group(2))
            tag = "ol" if ordered else "ul"
            items: list[str] = []
            while index < len(lines):
                current = lines[index]
                match = re.match(r"^\s*(?:([-*])|([0-9]+)\.)\s+(.*)$", current)
                if not match or bool(match.group(2)) != ordered:
                    break
                item_lines = [match.group(3)]
                index += 1
                while index < len(lines) and lines[index].strip() and not re.match(
                    r"^\s*(?:[-*]|[0-9]+\.)\s+", lines[index]
                ):
                    item_lines.append(lines[index])
                    index += 1
                items.append(f"<li>{inline_markup(join_lines(item_lines))}</li>")
                if index < len(lines) and not lines[index].strip():
                    break
            output.append(f"<{tag}>" + "".join(items) + f"</{tag}>")
            continue
        paragraph.append(stripped)
        index += 1

    flush_paragraph()
    return "\n".join(output), chapters


def main() -> None:
    markdown = SOURCE.read_text(encoding="utf-8")
    body, chapters = render_report(markdown)
    toc = "\n".join(
        f'<li><a href="#{anchor}">{inline_markup(title)}</a></li>' for anchor, title in chapters
    )
    css = r"""
    @page { size: A4; margin: 18mm 17mm 19mm 17mm;
      @bottom-center { content: counter(page); color: #718096; font: 9pt "Microsoft JhengHei", sans-serif; }
      @top-right { content: "能登半島地震前後人流分析與缺口補值"; color: #8a9bad; font: 8pt "Microsoft JhengHei", sans-serif; }
    }
    @page:first { margin: 0; @top-right { content: ""; } @bottom-center { content: ""; } }
    * { box-sizing: border-box; }
    body { margin: 0; color: #213047; background: white; font-family: "Microsoft JhengHei", "Noto Sans CJK TC", sans-serif; font-size: 10.2pt; line-height: 1.68; }
    .cover { height: 297mm; padding: 36mm 29mm 26mm; display: flex; flex-direction: column; page-break-after: always; background: #f7fafc; position: relative; overflow: hidden; }
    .cover::before { content: ""; position: absolute; top: 0; left: 0; right: 0; height: 12mm; background: #173955; }
    .cover::after { content: ""; position: absolute; right: -38mm; bottom: -48mm; width: 150mm; height: 150mm; border: 1.8mm solid #d8e8ec; transform: rotate(28deg); z-index: 0; }
    .cover > * { position: relative; z-index: 1; }
    .cover .eyebrow { color: #277785; font-size: 16pt; letter-spacing: 0.12em; font-weight: 700; margin-top: 28mm; }
    .cover .rule { width: 28mm; height: 2mm; background: #277785; margin: 15mm 0 17mm; }
    .cover .title { color: #173955; font-size: 29pt; font-weight: 800; line-height: 1.42; max-width: 145mm; letter-spacing: 0.02em; }
    .cover .meta { margin-top: auto; border-top: 1px solid #a9bbc7; padding-top: 10mm; position: relative; z-index: 1; }
    .cover .label { font-size: 10pt; color: #5e7180; letter-spacing: 0.12em; margin-bottom: 5mm; }
    .cover .member { font-size: 13pt; line-height: 1.95; color: #203c55; }
    .toc { break-after: page; }
    .toc h1 { font-size: 22pt; color: #173955; margin: 4mm 0 12mm; border-bottom: 2px solid #2c7d8a; padding-bottom: 5mm; }
    .toc ol { list-style: none; padding: 0; margin: 0; columns: 1; }
    .toc li { padding: 4.2mm 0; border-bottom: 1px solid #e2e9ee; font-size: 11pt; }
    .toc a { color: #244d67; text-decoration: none; }
    h1.chapter { color: #173955; font-size: 19pt; line-height: 1.35; margin: 0 0 8mm; padding-bottom: 4mm; border-bottom: 2px solid #2c7d8a; break-after: avoid; }
    h1.chapter.start-page { break-before: page; }
    h2 { color: #246b77; font-size: 13pt; line-height: 1.4; margin: 9mm 0 3mm; break-after: avoid; }
    p { margin: 0 0 3.6mm; text-align: justify; orphans: 3; widows: 3; }
    strong { color: #173955; font-weight: 700; }
    code { font-family: Consolas, "Microsoft JhengHei", monospace; font-size: 0.92em; background: #edf3f5; color: #225c68; border-radius: 2px; padding: 0.1em 0.25em; overflow-wrap: anywhere; }
    ul, ol { margin: 2mm 0 5mm; padding-left: 7mm; }
    li { margin: 1.2mm 0; padding-left: 1mm; break-inside: avoid; }
    li::marker { color: #2c7d8a; }
    figure { margin: 5mm 0 7mm; padding: 2.5mm; background: #f8fbfc; border: 1px solid #e5ecef; break-inside: avoid; }
    figure img { display: block; width: auto; max-width: 100%; max-height: 118mm; margin: 0 auto; object-fit: contain; }
    figcaption { color: #56697a; font-size: 8.8pt; text-align: center; margin-top: 2.5mm; line-height: 1.45; }
    .table-wrap { margin: 4mm 0 7mm; }
    table { width: 100%; border-collapse: collapse; font-size: 8.6pt; line-height: 1.42; }
    thead { display: table-header-group; }
    th { background: #e8f0f3; color: #193e58; text-align: left; border-top: 1px solid #b7ced6; border-bottom: 1px solid #b7ced6; padding: 1.8mm 2mm; }
    td { border-bottom: 1px solid #dce6ea; padding: 1.5mm 2mm; vertical-align: top; }
    tbody tr:nth-child(even) { background: #f9fbfc; }
    tr { break-inside: avoid; }
    a { color: #1b6676; }
    """
    document = f"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
    <title>2024 年能登半島地震前後人流分析與缺口補值</title><style>{css}</style></head><body>
    <section class="cover"><div class="eyebrow">類神經期末作業</div><div class="rule"></div>
    <div class="title">2024 年能登半島地震前後人流分析與缺口補值</div>
    <div class="meta"><div class="label">組員</div>
    <div class="member">7115056009　葉冠廷<br>7115056039　張嘉晏<br>7115056212　張家誠</div></div></section>
    <section class="toc"><h1>目錄</h1><ol>{toc}</ol></section>
    <main>{body}</main></body></html>"""
    HTML_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    HTML_OUTPUT.write_text(document, encoding="utf-8")
    print(f"已產生 {HTML_OUTPUT}；章節 {len(chapters)}、圖片 {body.count('<figure>')}")


if __name__ == "__main__":
    main()
