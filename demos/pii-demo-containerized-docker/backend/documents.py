"""
Documents in, redacted documents out.

Formats: .pdf (text layer or scanned), .docx, .txt, and .png/.jpg (wrapped
into a one-page PDF so they share the scanned-PDF path).

Two rules this module keeps, because each is how a redaction tool leaks:

  1. Redaction happens inside the original structure, never by rewriting the
     document from extracted text. PDF regions are removed with real redaction
     annotations (text deleted, image pixels under the box destroyed), DOCX
     text is replaced inside its runs so formatting survives.
  2. The output is read back afterwards (output_text / residual) and checked
     for every value that was meant to be gone. A PDF search that silently
     missed a line-wrapped name shows up here instead of in someone's inbox.

Scanned pages are OCR'd with Tesseract through PyMuPDF, which yields text and
word geometry in one pass; the boxes that black out a scanned page come from
OCR, never from coordinates a language model guessed.

pymupdf and python-docx are imported inside functions so the pure helpers
(_replace_in_runs, Document) import cleanly in test environments without them.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
from dataclasses import dataclass, field

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MIN_TEXT_PER_PAGE = 20          # below this a PDF page is treated as scanned
OCR_DPI = 300
OCR_LANG = os.getenv("PII_OCR_LANG", "eng")
TEXT_TYPES = {".pdf": "pdf", ".docx": "docx", ".txt": "txt", ".md": "txt",
              ".png": "image", ".jpg": "image", ".jpeg": "image"}
BOX_FILL = "█" * 8          # what a "black box" looks like in DOCX/TXT output


def _flags():
    """(extract, search) text flags with ligatures EXPANDED. PyMuPDF keeps
    typographic ligatures by default, so "Whitfield" set in most fonts
    extracts as "Whit\ufb01eld" and no exact match -- regex, model or search --
    ever hits it. Found on the generated samples; real PDFs do it constantly."""
    import pymupdf
    return (pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES,
            pymupdf.TEXTFLAGS_SEARCH & ~pymupdf.TEXT_PRESERVE_LIGATURES)


class DocumentError(ValueError):
    """Raised for input the demo cannot process; the message is shown as-is."""


@dataclass
class Page:
    index: int
    start: int                  # offset of this page's text in Document.text
    end: int
    ocr: bool = False
    width: float = 0.0          # PDF points
    height: float = 0.0


@dataclass
class Document:
    filename: str
    kind: str                   # pdf | docx | txt | image
    data: bytes                 # the original upload, untouched
    text: str = ""
    pages: list[Page] = field(default_factory=list)
    sha256: str = ""
    image_size: tuple[int, int] | None = None
    _pdf: object = None         # open pymupdf.Document for pdf/image kinds
    _ocr: dict = field(default_factory=dict)     # page index -> OCR TextPage
    # A TextPage holds only a weak reference to the Page it was built from, and
    # `doc[n]` hands out a new Page object each time. Without keeping the
    # original alive, the OCR layer dies with it: every later search on a
    # scanned page raised ReferenceError.
    _ocr_pages: dict = field(default_factory=dict)

    @property
    def has_pages(self) -> bool:
        return self.kind in ("pdf", "image")

    @property
    def scanned_pages(self) -> list[int]:
        return [p.index for p in self.pages if p.ocr]

    def page_of(self, offset: int) -> int | None:
        for p in self.pages:
            if p.start <= offset < p.end:
                return p.index
        return None

    def summary(self) -> dict:
        return {"filename": self.filename, "kind": self.kind, "chars": len(self.text),
                "pages": len(self.pages) or 1, "scanned_pages": self.scanned_pages,
                "has_pages": self.has_pages, "sha256": self.sha256}

    def close(self):
        self._ocr.clear()
        self._ocr_pages.clear()
        if self._pdf is not None:
            try:
                self._pdf.close()
            except Exception:
                pass
            self._pdf = None


# -- loading -----------------------------------------------------------------

def kind_for(filename: str) -> str:
    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in TEXT_TYPES:
        raise DocumentError(f"Unsupported file type '{ext or '(none)'}'. Use PDF, DOCX, TXT, PNG or JPG.")
    return TEXT_TYPES[ext]


def load(filename: str, data: bytes) -> Document:
    if len(data) > MAX_UPLOAD_BYTES:
        raise DocumentError(f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")
    kind = kind_for(filename)
    doc = Document(filename=os.path.basename(filename), kind=kind, data=data,
                   sha256=hashlib.sha256(data).hexdigest())
    if kind == "docx":
        doc.text = "\n".join(_docx_paragraph_texts(_open_docx(data)))
    elif kind == "txt":
        doc.text = data.decode("utf-8", errors="replace")
    else:
        _load_pdf_like(doc)
    if len(doc.text.strip()) < MIN_TEXT_PER_PAGE:
        raise DocumentError("No readable text found in this document, even after OCR.")
    return doc


def _load_pdf_like(doc: Document) -> None:
    import pymupdf
    if doc.kind == "image":
        img = pymupdf.open(stream=doc.data, filetype=os.path.splitext(doc.filename)[1].lstrip(".").lower())
        # Pixel size of the upload, not the page size in points: the output
        # PNG is rendered back at the resolution it came in at (it was coming
        # back at 72 dpi, labels unreadable).
        px = pymupdf.Pixmap(doc.data)
        doc.image_size = (px.width, px.height)
        pdf_bytes = img.convert_to_pdf()
        img.close()
        pdf = pymupdf.open("pdf", pdf_bytes)
    else:
        try:
            pdf = pymupdf.open(stream=doc.data, filetype="pdf")
        except Exception as e:
            raise DocumentError(f"Could not open PDF: {e}")
        if pdf.needs_pass:
            raise DocumentError("This PDF is password-protected.")
    doc._pdf = pdf
    parts, pos = [], 0
    extract, _ = _flags()
    for page in pdf:
        txt = page.get_text(flags=extract)
        ocr = False
        if len(txt.strip()) < MIN_TEXT_PER_PAGE:
            tp = _ocr_textpage(page)
            if tp is not None:
                doc._ocr[page.number] = tp
                doc._ocr_pages[page.number] = page
                txt = page.get_text(textpage=tp)
                ocr = True
        txt = txt.rstrip() + "\n"
        doc.pages.append(Page(page.number, pos, pos + len(txt), ocr, page.rect.width, page.rect.height))
        parts.append(txt)
        pos += len(txt) + 1
    doc.text = "\n".join(parts)


def _ocr_textpage(page):
    try:
        return page.get_textpage_ocr(flags=_flags()[1], language=OCR_LANG, dpi=OCR_DPI, full=True)
    except Exception:
        # Tesseract missing or failed: the page simply has no text, and load()
        # reports that clearly rather than pretending the page was empty.
        return None


def ocr_available() -> bool:
    try:
        import pymupdf
        return bool(pymupdf.get_tessdata())
    except Exception:
        return False


# -- DOCX helpers ------------------------------------------------------------

def _open_docx(data: bytes):
    from docx import Document as Docx
    try:
        return Docx(io.BytesIO(data))
    except Exception as e:
        raise DocumentError(f"Could not open DOCX: {e}")


def _iter_paragraphs(d):
    """Body, tables (nested too), and every header/footer variant."""
    def from_container(c):
        for p in c.paragraphs:
            yield p
        for t in getattr(c, "tables", []):
            for row in t.rows:
                for cell in row.cells:
                    yield from from_container(cell)
    yield from from_container(d)
    for s in d.sections:
        for part in (s.header, s.footer, s.first_page_header, s.first_page_footer,
                     s.even_page_header, s.even_page_footer):
            if part is not None and not part.is_linked_to_previous:
                yield from from_container(part)


def _runs(paragraph) -> list:
    """Runs in reading order, including those inside hyperlinks, which
    paragraph.runs alone skips."""
    from docx.text.hyperlink import Hyperlink
    out = []
    for item in paragraph.iter_inner_content():
        out.extend(item.runs if isinstance(item, Hyperlink) else [item])
    return out


def _docx_paragraph_texts(d) -> list[str]:
    # Merged table cells yield the same paragraph twice. Dedupe on the lxml
    # element itself, never id(): proxies are recreated on access, so ids get
    # reused and paragraphs (a header, say) were silently skipped.
    seen, out = set(), []
    for p in _iter_paragraphs(d):
        if p._p in seen:
            continue
        seen.add(p._p)
        out.append("".join(r.text for r in _runs(p)))
    return out


def find_intervals(text: str, targets: list[str]) -> list[tuple[int, int, str]]:
    """Non-overlapping (start, end, target) for every occurrence of every
    target, longest target first."""
    taken: list[tuple[int, int, str]] = []
    for t in sorted({t for t in targets if t}, key=len, reverse=True):
        for m in re.finditer(re.escape(t), text):
            a, b = m.span()
            if not any(s < b and a < e for s, e, _ in taken):
                taken.append((a, b, t))
    return sorted(taken)


def _replace_in_runs(run_texts: list[str], intervals: list[tuple[int, int, str]]) -> list[str]:
    """Replace [start, end) of the paragraph's joined text with a replacement,
    when a match may straddle several runs (Word splits text into runs at every
    formatting change, spell-check mark and edit session). The replacement
    lands in the run where the match starts, keeping that run's formatting;
    the matched characters are removed from every later run they spill into.

    This is the fix for the old demo's run-by-run replace, which left "Angela
    *Marie Thornton*" untouched whenever the bold started mid-name."""
    joined = "".join(run_texts)
    bounds, pos = [], 0
    for t in run_texts:
        bounds.append((pos, pos + len(t)))
        pos += len(t)
    out = []
    for rs, re_ in bounds:
        parts, cur = [], rs
        for s, e, repl in intervals:
            if e <= rs or s >= re_:
                continue
            if s >= rs:
                parts.append(joined[cur:s])
                parts.append(repl)
                cur = min(e, re_)
            else:
                cur = max(cur, min(e, re_))
        if cur < re_:
            parts.append(joined[cur:re_])
        out.append("".join(parts))
    return out


# -- redaction ---------------------------------------------------------------

@dataclass
class Output:
    data: bytes
    media_type: str
    filename: str
    pdf: bytes | None = None    # for images: the redacted page as PDF too
    not_found: list[str] = field(default_factory=list)
    metadata_scrubbed: bool = False


def redact(doc: Document, targets: dict[str, str], visual: list[dict], label_mode: bool) -> Output:
    """targets: text -> placeholder (e.g. '[NAME]'); visual: [{page, x0, y0, x1, y1}]
    normalised boxes (vision findings a human approved)."""
    stem, ext = os.path.splitext(doc.filename)
    name = f"redacted_{re.sub(r'[^A-Za-z0-9._-]', '_', stem)}"
    if doc.kind == "docx":
        return Output(_redact_docx(doc, targets, label_mode), DOCX_MIME, name + ".docx", metadata_scrubbed=True)
    if doc.kind == "txt":
        repl = [(a, b, targets[t] if label_mode else BOX_FILL) for a, b, t in find_intervals(doc.text, list(targets))]
        out = "".join(_replace_in_runs([doc.text], repl))
        return Output(out.encode("utf-8"), "text/plain; charset=utf-8", name + ".txt")
    pdf_bytes, not_found = _redact_pdf(doc, targets, visual, label_mode)
    if doc.kind == "image":
        png = render_png(pdf_bytes, 0, width_px=doc.image_size[0] if doc.image_size else None)
        return Output(png, "image/png", name + ".png", pdf=pdf_bytes, not_found=not_found, metadata_scrubbed=True)
    return Output(pdf_bytes, "application/pdf", name + ".pdf", not_found=not_found, metadata_scrubbed=True)


DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def _redact_docx(doc: Document, targets: dict[str, str], label_mode: bool) -> bytes:
    d = _open_docx(doc.data)
    seen = set()
    for p in _iter_paragraphs(d):
        if p._p in seen:
            continue
        seen.add(p._p)
        runs = _runs(p)
        texts = [r.text for r in runs]
        hits = find_intervals("".join(texts), list(targets))
        if not hits:
            continue
        new = _replace_in_runs(texts, [(a, b, targets[t] if label_mode else BOX_FILL) for a, b, t in hits])
        for r, t in zip(runs, new):
            if r.text != t:
                r.text = t
    # Core properties carry author names and are invisible in the page view.
    cp = d.core_properties
    for attr in ("author", "last_modified_by", "comments", "subject", "keywords", "title", "category"):
        try:
            setattr(cp, attr, "")
        except Exception:
            pass
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def quads_for(doc: Document, text: str) -> dict[int, list]:
    """page -> quads where `text` occurs, using the OCR text layer on scanned
    pages. Falls back to word-by-word when the phrase wraps across lines,
    which PyMuPDF's phrase search does not always bridge."""
    pdf = doc._pdf
    out: dict[int, list] = {}
    if pdf is None:
        return out
    extract, search = _flags()
    pages = [doc._ocr_pages.get(i) or pdf[i] for i in range(len(pdf))]
    check_tps: dict = {}      # alive only while `pages` holds their Page objects

    def find(page, needle):
        tp = doc._ocr.get(page.number)
        if tp is not None:
            quads = page.search_for(needle, quads=True, textpage=tp)
        else:
            quads = page.search_for(needle, quads=True, flags=search)
        if " " in needle or not quads:
            return quads
        # PyMuPDF search is a case-insensitive substring match: "CA" also hit
        # "MEDICAL" and "myocardial", "4471" would hit "BSC-4471882-A". For a
        # single token, keep only hits whose text is exactly the token and
        # whose neighbours are not letters or digits.
        if tp is None:
            if page.number not in check_tps:
                check_tps[page.number] = page.get_textpage(flags=search)   # ligatures expanded
            tp = check_tps[page.number]
        kept = [q for q in quads if _exact_token(page, q.rect, needle, tp)]
        if kept:
            return kept
        # Fail closed: if the filter threw away every hit but the token is
        # plainly on this page as a word, keep them all. Over-redacting a
        # neighbour is better than leaking the value (an over-strict version
        # of this check dropped "203.0.113.45" because of the full stop after it).
        bounded = r"(?<![0-9A-Za-z])" + re.escape(needle) + r"(?![0-9A-Za-z])"
        return quads if re.search(bounded, page.get_text(textpage=tp)) else kept

    needle = " ".join(text.split())          # extracted text may carry the line break
    for page in pages:
        quads = find(page, needle)
        if quads:
            out[page.number] = quads
    if out or " " not in needle:
        return out
    # Phrase not found anywhere: try each word that is specific enough not to
    # black out half the page (over-redacting a wrapped name beats leaking it).
    words = [w.strip(".,;:()-") for w in needle.split()]
    words = [w for w in words if len(w) >= 3 or any(c.isdigit() for c in w)]
    for page in pages:
        tp = doc._ocr.get(page.number)
        page_text = page.get_text(textpage=tp) if tp else page.get_text(flags=extract)
        if not words or not all(w in page_text for w in words):
            continue
        for w in words:
            out.setdefault(page.number, []).extend(find(page, w))
    return out


def _exact_token(page, rect, token: str, tp) -> bool:
    import pymupdf
    # Sample the middle band of the line only: a hit's rectangle overlaps the
    # lines above and below, and get_textbox would read them in too.
    h = rect.height
    y0, y1 = rect.y0 + h * 0.35, rect.y1 - h * 0.35
    inner = "".join(page.get_textbox(pymupdf.Rect(rect.x0, y0, rect.x1, y1), textpage=tp).split())
    if token not in inner:          # case-sensitive: drops "Ca" for "CA"; tolerates a touching "."
        return False
    pad = max(2.0, h * 0.4)
    wide = " ".join(page.get_textbox(pymupdf.Rect(rect.x0 - pad, y0, rect.x1 + pad, y1), textpage=tp).split())
    for m in re.finditer(re.escape(token), wide):
        a, b = m.span()
        if (a == 0 or not wide[a - 1].isalnum()) and (b == len(wide) or not wide[b].isalnum()):
            return True
    return False


def word_boxes(doc: Document, page: int) -> list[tuple]:
    """Normalised (x0, y0, x1, y1) of every word on a page, from the OCR layer
    on scanned pages."""
    if doc._pdf is None:
        return []
    p = doc._ocr_pages.get(page) or doc._pdf[page]
    tp = doc._ocr.get(page)
    W, H = p.rect.width, p.rect.height
    words = p.get_text("words", textpage=tp) if tp is not None else p.get_text("words", flags=_flags()[0])
    return [(w[0] / W, w[1] / H, w[2] / W, w[3] / H) for w in words]


def _area(doc: Document, pno: int, quad):
    """The rectangle to black out for a search hit. On OCR'd pages Tesseract's
    word boxes run a little tight, and the last letter of a word showed past
    the box ("Boulevar|d"); pad sideways by a fraction of the line height,
    well under the gap between words."""
    r = quad.rect
    if pno in doc._ocr:
        import pymupdf
        pad = r.height * 0.18
        r = pymupdf.Rect(r.x0 - pad, r.y0 - r.height * 0.06, r.x1 + pad, r.y1 + r.height * 0.06)
    return r


def boxes_for(doc: Document, text: str) -> list[dict]:
    """Normalised (0-1) rectangles for the UI's page overlay."""
    boxes = []
    for pno, quads in quads_for(doc, text).items():
        page = doc._pdf[pno]
        W, H = page.rect.width, page.rect.height
        for q in quads:
            r = _area(doc, pno, q)
            boxes.append({"page": pno, "x0": r.x0 / W, "y0": r.y0 / H, "x1": r.x1 / W, "y1": r.y1 / H})
    return boxes


def _one_box_per_spot(items: list[tuple]) -> list[tuple]:
    """Drop a redaction area that sits (almost) entirely inside a larger one --
    "Marchetti" inside "Josephine Adele Marchetti". The larger box already
    covers it, and drawing both doubles the label. Partial overlaps are kept:
    coverage beats tidiness."""
    rects = sorted(((a.rect if hasattr(a, "rect") else a, lbl) for a, lbl in items),
                   key=lambda it: it[0].width * it[0].height, reverse=True)
    kept: list[tuple] = []
    for r, lbl in rects:
        area = max(r.width * r.height, 1e-6)
        if any((r & k).width * (r & k).height >= 0.97 * area for k, _ in kept if (r & k).is_valid):
            continue
        kept.append((r, lbl))
    return kept


def _redact_pdf(doc: Document, targets: dict[str, str], visual: list[dict], label_mode: bool):
    import pymupdf
    plan: dict[int, list[tuple[object, str | None]]] = {}
    not_found = []
    for text, placeholder in sorted(targets.items(), key=lambda kv: len(kv[0]), reverse=True):
        hits = quads_for(doc, text)
        if not hits:
            not_found.append(text)
        for pno, quads in hits.items():
            plan.setdefault(pno, []).extend((_area(doc, pno, q), placeholder if label_mode else None) for q in quads)
    for box in visual:
        page = doc._pdf[box["page"]]
        W, H = page.rect.width, page.rect.height
        rect = pymupdf.Rect(box["x0"] * W, box["y0"] * H, box["x1"] * W, box["y1"] * H)
        plan.setdefault(box["page"], []).append((rect, "[SIGNATURE]" if label_mode else None))

    # Redact a fresh copy: the open document keeps its OCR text layers for the
    # UI and the output check, and must not be mutated.
    out = pymupdf.open("pdf", doc._pdf.tobytes())
    for pno, items in plan.items():
        page = out[pno]
        for area, label_text in _one_box_per_spot(items):
            # Label mode: white on the black box, sized to the box. At a fixed
            # 6pt the labels were barely legible, and a surname match inside a
            # full-name match stacked a second "[NAME]" on the same box.
            size = max(5.0, min(9.0, area.height * 0.7))
            if label_text:
                # Shrink to fit on one line; a box too narrow for a readable
                # label stays plain black rather than showing a wrapped stub.
                per_pt = pymupdf.get_text_length(label_text, fontname="helv", fontsize=1)
                size = min(size, (area.width - 2) / per_pt)
                if size < 4:
                    label_text, size = None, 6
            page.add_redact_annot(area, text=label_text, fontname="helv", fontsize=size, align=1,
                                  fill=(0, 0, 0), text_color=(1, 1, 1), cross_out=False)
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_PIXELS)
    out.set_metadata({})
    try:
        out.del_xml_metadata()
    except Exception:
        pass
    data = out.tobytes(garbage=4, deflate=True)
    out.close()
    return data, not_found


# -- reading output back -----------------------------------------------------

def output_text(doc: Document, out: Output) -> str:
    """Text of the redacted output, extracted the same way the input was --
    including OCR for scanned pages -- so the residual check sees what a
    recipient's tools would see."""
    if doc.kind == "docx":
        return "\n".join(_docx_paragraph_texts(_open_docx(out.data)))
    if doc.kind == "txt":
        return out.data.decode("utf-8", errors="replace")
    import pymupdf
    pdf = pymupdf.open("pdf", out.pdf if doc.kind == "image" else out.data)
    parts = []
    try:
        for page in pdf:
            if page.number in doc._ocr:
                tp = _ocr_textpage(page)
                parts.append(page.get_text(textpage=tp) if tp else "")
            else:
                parts.append(page.get_text(flags=_flags()[0]))
    finally:
        pdf.close()
    return "\n".join(parts)


def residual(doc: Document, out: Output, targets: list[str]) -> list[str]:
    """Targets still readable in the output. A single token must stand alone,
    the same rule the redaction uses: "67" inside an unredacted "1467552380" is
    not a leak of the age, and flagging it would cry wolf on a clean file."""
    squashed = re.sub(r"\s+", " ", output_text(doc, out))
    left = []
    for t in targets:
        t1 = re.sub(r"\s+", " ", t).strip()
        if not t1:
            continue
        if " " in t1:
            hit = t1 in squashed
        else:
            hit = re.search(r"(?<![0-9A-Za-z])" + re.escape(t1) + r"(?![0-9A-Za-z])", squashed) is not None
        if hit:
            left.append(t)
    return left


# -- page images for the UI --------------------------------------------------

def render_png(pdf_bytes_or_doc, page: int, zoom: float = 1.5, width_px: int | None = None) -> bytes:
    import pymupdf
    pdf = pdf_bytes_or_doc if isinstance(pdf_bytes_or_doc, pymupdf.Document) else pymupdf.open("pdf", pdf_bytes_or_doc)
    try:
        p = pdf[page]
        if width_px:
            zoom = width_px / p.rect.width
        return p.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False).tobytes("png")
    finally:
        if pdf is not pdf_bytes_or_doc:
            pdf.close()


def page_png(doc: Document, page: int, zoom: float = 1.5) -> bytes:
    return render_png(doc._pdf, page, zoom)
