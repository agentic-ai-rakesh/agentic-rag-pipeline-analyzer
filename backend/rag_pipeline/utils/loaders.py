"""
Document loaders for the RAG flow: turn a PDF, a .docx file or a web page into text.

    load_file(path)  .pdf (pdftotext) or .docx (Word XML, no extra packages)
    load_url(url)    an HTML page, or a link to a .pdf / .docx file

Each returns plain text with blank lines between paragraphs, so the paragraph
and recursive chunkers can see the document's structure.
"""

import re
import tempfile
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

import requests

from rag_pipeline.utils.chunks import load_pdf

SUPPORTED_EXTENSIONS = {".pdf", ".docx"}
MAX_DOWNLOAD_BYTES = 25 * 1024 * 1024

_WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
DOCX_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


class LoaderError(ValueError):
    """The source could not be read; the message says why, for the user."""


def load_docx(path):
    """Paragraph text of a .docx file (Word's document.xml), one paragraph per block."""
    try:
        with zipfile.ZipFile(path) as archive:
            xml = archive.read("word/document.xml")
    except (zipfile.BadZipFile, KeyError) as exc:
        raise LoaderError(f"{Path(path).name} is not a valid .docx file.") from exc

    paragraphs = []
    for paragraph in ElementTree.fromstring(xml).iter(f"{_WORD_NS}p"):
        parts = []
        for node in paragraph.iter():
            if node.tag == f"{_WORD_NS}t" and node.text:
                parts.append(node.text)
            elif node.tag in (f"{_WORD_NS}tab",):
                parts.append("\t")
            elif node.tag in (f"{_WORD_NS}br", f"{_WORD_NS}cr"):
                parts.append("\n")
        text = "".join(parts).strip()
        if text:
            paragraphs.append(text)
    return "\n\n".join(paragraphs)


def load_file(path, pdftotext_bin="pdftotext"):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            return load_pdf(path, pdftotext_bin)
        except Exception as exc:  # pdftotext missing or the PDF is damaged
            raise LoaderError(f"Could not read {path.name} as a PDF: {exc}") from exc
    if suffix == ".docx":
        return load_docx(path)
    raise LoaderError(f"Unsupported file type {suffix or '(none)'}; use .pdf or .docx.")


class _TextExtractor(HTMLParser):
    """Visible text of an HTML page, with blank lines between block elements."""

    SKIP = {"script", "style", "noscript", "svg", "head", "nav", "footer", "form"}
    BLOCKS = {"p", "div", "section", "article", "li", "tr", "br", "h1", "h2", "h3",
              "h4", "h5", "h6", "pre", "blockquote", "table", "ul", "ol"}

    def __init__(self):
        super().__init__()
        self.parts, self.skipping = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skipping += 1
        elif tag in self.BLOCKS:
            self.parts.append("\n\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skipping:
            self.skipping -= 1
        elif tag in self.BLOCKS:
            self.parts.append("\n\n")

    def handle_data(self, data):
        if not self.skipping:
            self.parts.append(data)

    def text(self):
        text = "".join(self.parts)
        text = re.sub(r"[ \t\r\f\v]+", " ", text)
        text = re.sub(r" *\n *", "\n", text)
        return re.sub(r"\n{3,}", "\n\n", text).strip()


def html_to_text(html):
    parser = _TextExtractor()
    parser.feed(html)
    return parser.text()


def load_url(url, pdftotext_bin="pdftotext"):
    """Download a URL and return (text, kind) where kind is html, pdf or docx."""
    if not re.match(r"^https?://", url, re.I):
        raise LoaderError("The URL must start with http:// or https://.")
    try:
        response = requests.get(
            url, timeout=30, stream=True, headers={"User-Agent": "rag-pipeline-analyzer/1.0"}
        )
        response.raise_for_status()
        content = b""
        for block in response.iter_content(64 * 1024):
            content += block
            if len(content) > MAX_DOWNLOAD_BYTES:
                raise LoaderError("The download is larger than 25 MB.")
    except requests.RequestException as exc:
        raise LoaderError(f"Could not download {url}: {exc}") from exc

    content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
    path_part = url.split("?")[0].lower()
    if content_type == "application/pdf" or path_part.endswith(".pdf") or content.startswith(b"%PDF"):
        kind = "pdf"
    elif content_type == DOCX_TYPE or path_part.endswith(".docx"):
        kind = "docx"
    else:
        kind = "html"

    if kind == "html":
        return html_to_text(content.decode(response.encoding or "utf-8", errors="replace")), kind
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"download.{kind}"
        path.write_bytes(content)
        return load_file(path, pdftotext_bin), kind
