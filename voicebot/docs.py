"""Context documents: text extraction (PDF / text files) and passage selection.

Small document sets go to the LLM whole. When the total is larger than the
budget (free-tier LLMs have tight per-request token limits), only the passages
most relevant to the current question are sent, picked with BM25.
"""

from __future__ import annotations

import io
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

TEXT_EXTS = {".txt", ".md", ".vtt", ".srt", ".csv", ".json"}
SUPPORTED_EXTS = TEXT_EXTS | {".pdf"}


@dataclass
class ContextDoc:
    name: str
    text: str
    pages: int | None = None
    excerpt: bool = False  # True when only selected passages are included


class ExtractError(Exception):
    pass


def extract(name: str, data: bytes) -> ContextDoc:
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        return _extract_pdf(name, data)
    if ext in TEXT_EXTS:
        for enc in ("utf-8-sig", "utf-16", "cp1252"):
            try:
                return ContextDoc(name, data.decode(enc))
            except UnicodeDecodeError:
                continue
        raise ExtractError("Could not decode the text file")
    raise ExtractError(f"Unsupported file type '{ext}'. Use PDF or {', '.join(sorted(TEXT_EXTS))}")


def _extract_pdf(name: str, data: bytes) -> ContextDoc:
    try:
        import fitz  # PyMuPDF (C-speed extraction, ~20x faster than pypdf on low-CPU hosts)
    except ImportError:
        fitz = None

    if fitz is not None:
        try:
            doc = fitz.open(stream=data, filetype="pdf")
            try:
                if doc.needs_pass and not doc.authenticate(""):
                    raise ExtractError("This PDF is password-protected")
                n_pages = len(doc)
                pages = []
                for i, page in enumerate(doc, 1):
                    text = (page.get_text("text") or "").strip()
                    if text:
                        pages.append(f"[page {i}]\n{text}")
            finally:
                doc.close()
        except ExtractError:
            raise
        except Exception as e:
            raise ExtractError(f"Could not read the PDF ({e})") from e
        body = "\n\n".join(pages)
        if len(body) < 20:
            raise ExtractError("No selectable text found - this looks like a scanned PDF (images only)")
        return ContextDoc(name, body, pages=n_pages)

    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as e:
                raise ExtractError("This PDF is password-protected") from e
        pages = []
        for i, page in enumerate(reader.pages, 1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(f"[page {i}]\n{text}")
    except PdfReadError as e:
        raise ExtractError(f"Could not read the PDF ({e})") from e
    body = "\n\n".join(pages)
    if len(body) < 20:
        raise ExtractError("No selectable text found - this looks like a scanned PDF (images only)")
    return ContextDoc(name, body, pages=len(reader.pages))


def load_dir(directory: Path) -> list[ContextDoc]:
    docs: list[ContextDoc] = []
    if directory.is_dir():
        for p in sorted(directory.iterdir()):
            if p.suffix.lower() in SUPPORTED_EXTS:
                try:
                    docs.append(extract(p.name, p.read_bytes()))
                except ExtractError:
                    pass
    return docs


# ----------------------------------------------------------- passage selection

_WORD = re.compile(r"\w+", re.UNICODE)
_STOP = set(
    "a an and are as at be but by did do does for from had has have how i in is it its last "
    "me my of on or our so that the their them then there these they this to was we were what "
    "when where which who why will with you your about can tell".split()
)


def _tokens(text: str) -> list[str]:
    return [t for t in _WORD.findall(text.lower()) if t not in _STOP and len(t) > 1]


def _chunks(doc: ContextDoc, size: int = 900) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", doc.text) if p.strip()]
    out, cur = [], ""
    for p in paras:
        while len(p) > size:  # very long paragraph: hard split
            out.append(p[:size])
            p = p[size:]
        if len(cur) + len(p) + 2 > size and cur:
            out.append(cur)
            cur = p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        out.append(cur)
    return out


def select(docs: list[ContextDoc], query: str, budget_chars: int) -> tuple[list[ContextDoc], bool]:
    """Return (docs to send, whether they were trimmed to excerpts)."""
    total = sum(len(d.text) for d in docs)
    if total <= budget_chars:
        return docs, False

    chunks = [(d, i, c) for d in docs for i, c in enumerate(_chunks(d))]
    toks = [_tokens(c) for _, _, c in chunks]
    q = set(_tokens(query))
    n = len(chunks)
    avg = sum(len(t) for t in toks) / max(1, n)
    df = Counter(w for t in toks for w in set(t))

    def bm25(t: list[str]) -> float:
        tf = Counter(t)
        s = 0.0
        for w in q:
            if w in tf:
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * 2.2 / (tf[w] + 1.2 * (0.25 + 0.75 * len(t) / max(1, avg)))
        return s

    scores = [bm25(t) for t in toks]
    # Rank by relevance; ties (e.g. a query in another language) fall back to document order.
    order = sorted(range(n), key=lambda i: (-scores[i], i))
    picked, used = [], 0
    for i in order:
        size = len(chunks[i][2])
        if used + size > budget_chars:
            continue
        picked.append(i)
        used += size
    picked.sort()  # keep reading order within each document

    by_doc: dict[str, list[str]] = {}
    for i in picked:
        d, _, c = chunks[i]
        by_doc.setdefault(d.name, []).append(c)
    excerpts = [ContextDoc(name, "\n\n[...]\n\n".join(parts), excerpt=True)
                for name, parts in by_doc.items()]
    return excerpts, True
