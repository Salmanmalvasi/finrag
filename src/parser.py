"""Fast HTML & iXBRL parser for SEC 10-K / 10-Q filings with section detection."""

from __future__ import annotations

import re
from dataclasses import dataclass

from bs4 import BeautifulSoup
from lxml import etree, html as lxml_html

# Canonical SEC 10-K / 10-Q Item headings
_ITEM_HEADER_RE = re.compile(
    r"^(?:PART\s+[IVX]+\s*[-–—.]?\s*)?"
    r"(ITEM\s+\d+[A-Z]?\.?)"
    r"(?:\s*[-–—:.]?\s*([A-Za-z][A-Za-z0-9,'’&/\- ]{2,90}))?$",
    re.IGNORECASE,
)

_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{2,}")
_HIDDEN_STYLE_RE = re.compile(r"display\s*:\s*none", re.IGNORECASE)

_CANONICAL_SECTIONS: dict[str, str] = {
    "ITEM 1": "Item 1. Business",
    "ITEM 1A": "Item 1A. Risk Factors",
    "ITEM 1B": "Item 1B. Unresolved Staff Comments",
    "ITEM 1C": "Item 1C. Cybersecurity",
    "ITEM 2": "Item 2. Properties / MD&A",
    "ITEM 3": "Item 3. Legal Proceedings",
    "ITEM 4": "Item 4. Controls & Disclosures",
    "ITEM 5": "Item 5. Market for Common Equity",
    "ITEM 7": "Item 7. MD&A",
    "ITEM 7A": "Item 7A. Market Risk Disclosures",
    "ITEM 8": "Item 8. Financial Statements",
    "ITEM 9A": "Item 9A. Controls and Procedures",
}


@dataclass
class ParsedSection:
    """Section of cleaned filing text with logical page estimate."""

    section: str
    text: str
    start_page: int


@dataclass
class ParsedDocument:
    """Structured output of SEC HTML parsing with cleaning metrics."""

    sections: list[ParsedSection]
    full_text: str
    raw_bytes: int
    clean_bytes: int
    word_count: int
    page_count: int

    @property
    def reduction_pct(self) -> float:
        if self.raw_bytes <= 0:
            return 0.0
        return max(0.0, (1.0 - self.clean_bytes / self.raw_bytes) * 100.0)


def _normalize_line(line: str) -> str:
    cleaned = line.replace("\xa0", " ").replace("\u200b", " ")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def _detect_item_heading(line: str, form: str = "10-K") -> str | None:
    """Return canonical SEC section label if line looks like a real Item heading (not TOC)."""
    if len(line) < 6 or len(line) > 120:
        return None
    # Skip Table of Contents lines ending in bare page numbers like "Item 1A. Risk Factors 14"
    if re.search(r"\s+\d{1,3}$", line):
        return None

    match = _ITEM_HEADER_RE.match(line)
    if not match:
        return None

    raw_item = re.sub(r"\s+", " ", match.group(1).upper().rstrip("."))
    subtitle = (match.group(2) or "").strip()

    if form == "10-Q":
        q_map = {
            "ITEM 1": "Item 1. Financial Statements",
            "ITEM 1A": "Item 1A. Risk Factors",
            "ITEM 2": "Item 2. MD&A",
            "ITEM 3": "Item 3. Market Risk Disclosures",
            "ITEM 4": "Item 4. Controls and Procedures",
        }
        if raw_item in q_map:
            return q_map[raw_item]

    if raw_item in _CANONICAL_SECTIONS:
        return _CANONICAL_SECTIONS[raw_item]
    if subtitle:
        return f"{raw_item.title()}. {subtitle[:60]}"
    return raw_item.title()


def parse_html(html_text: str) -> str:
    """Convert raw HTML into clean readable text (backwards-compatible utility)."""
    soup = BeautifulSoup(html_text, "lxml")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    text = soup.get_text(separator=" ", strip=True)
    return _normalize_line(text)


def parse_sec_filing(
    html_bytes: bytes | str,
    form: str = "10-K",
    words_per_page: int = 500,
) -> ParsedDocument:
    """
    Parse an SEC EDGAR HTML/iXBRL filing using fast lxml traversal.

    Strips XBRL hidden headers, scripts, styles, and invisible spans while preserving
    paragraph and table-row structure and tagging SEC Item sections.
    """
    if isinstance(html_bytes, str):
        raw_bytes = len(html_bytes.encode("utf-8", errors="ignore"))
        html_str = html_bytes
    else:
        raw_bytes = len(html_bytes)
        html_str = html_bytes.decode("utf-8", errors="ignore")

    # Strip XML declaration if present so lxml.html handles XHTML/iXBRL cleanly
    if html_str.lstrip().startswith("<?xml"):
        html_str = re.sub(r"^\s*<\?xml[^>]*\?>", "", html_str, count=1)

    doc = lxml_html.fromstring(html_str)

    # Remove non-content elements & iXBRL hidden blocks in-place
    to_remove = doc.xpath(
        "//script | //style | //noscript | //svg | //head "
        "| //*[local-name()='header' or local-name()='hidden' or local-name()='references' "
        "or local-name()='resources']"
    )
    for elem in to_remove:
        parent = elem.getparent()
        if parent is not None:
            parent.remove(elem)

    # Remove display:none elements frequently holding XBRL metadata
    for elem in doc.xpath("//*[@style]"):
        style = elem.get("style", "")
        if _HIDDEN_STYLE_RE.search(style):
            parent = elem.getparent()
            if parent is not None:
                parent.remove(elem)

    # Insert clean newlines after block elements and pipes between table cells
    block_tags = {
        "p", "div", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "br", "hr", "section",
    }
    cell_tags = {"td", "th"}

    lines: list[str] = []
    buf: list[str] = []

    def flush_buffer() -> None:
        if not buf:
            return
        line = _normalize_line(" ".join(buf))
        buf.clear()
        if line and line not in {"|", "-", "—"}:
            # Clean redundant table separators
            line = re.sub(r"\s*\|\s*(\|\s*)+", " | ", line).strip(" |")
            if line:
                lines.append(line)

    for event, elem in etree.iterwalk(doc, events=("start", "end")):
        tag = elem.tag
        if not isinstance(tag, str):
            continue
        local_tag = tag.rsplit("}", 1)[-1].lower()

        if event == "start":
            if elem.text and elem.text.strip():
                buf.append(elem.text)
        else:
            if local_tag in cell_tags:
                if buf and buf[-1] != "|":
                    buf.append("|")
            elif local_tag in block_tags:
                flush_buffer()
            if elem.tail and elem.tail.strip():
                buf.append(elem.tail)

    flush_buffer()

    # Group lines into SEC Item sections and estimate logical pages
    sections: list[ParsedSection] = []
    current_section = "Overview"
    current_lines: list[str] = []
    running_words = 0
    section_start_page = 1

    for line in lines:
        # Filter ultra-noisy pure XBRL taxonomy strings (e.g., "us-gaap:Revenues")
        if re.match(r"^(?:us-gaap|dei|srt|xbrli|iso4217):", line, re.IGNORECASE):
            continue
        # Skip standalone page numbers like "42" or "- 42 -"
        if re.match(r"^[-–—\s]*\d{1,4}[-–—\s]*$", line):
            continue

        heading = _detect_item_heading(line, form=form)
        if heading and len(current_lines) >= 3:
            sec_text = "\n".join(current_lines)
            sections.append(
                ParsedSection(
                    section=current_section,
                    text=sec_text,
                    start_page=section_start_page,
                )
            )
            current_section = heading
            current_lines = [line]
            section_start_page = max(1, running_words // words_per_page + 1)
        else:
            current_lines.append(line)

        running_words += len(line.split())

    if current_lines:
        sections.append(
            ParsedSection(
                section=current_section,
                text="\n".join(current_lines),
                start_page=section_start_page,
            )
        )

    full_text = _MULTI_NEWLINE_RE.sub("\n", "\n".join(s.text for s in sections)).strip()
    clean_bytes = len(full_text.encode("utf-8"))
    word_count = len(full_text.split())
    page_count = max(1, (word_count + words_per_page - 1) // words_per_page)

    return ParsedDocument(
        sections=sections,
        full_text=full_text,
        raw_bytes=raw_bytes,
        clean_bytes=clean_bytes,
        word_count=word_count,
        page_count=page_count,
    )


if __name__ == "__main__":
    sample_html = """
    <html>
        <h1>Apple Inc.</h1>
        <p>Revenue increased by 12%.</p>
        <p>Services revenue grew strongly.</p>
    </html>
    """
    print(parse_html(sample_html))
