"""Extract physical PDF pages and logical text sections."""
import re
from collections import Counter
from io import BytesIO
from pathlib import Path

import pymupdf

SUPPORTED = {".pdf", ".docx", ".txt", ".md", ".markdown"}


def extract(name: str, raw: bytes) -> list[tuple[int, str]]:
    """Keep original page numbers even when some pages are empty."""
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError("Choose a PDF, DOCX, TXT or Markdown file.")
    try:
        if ext == ".pdf":
            with pymupdf.open(stream=raw, filetype="pdf") as pdf:
                parts = [p.get_text(sort=True) for p in pdf]
        elif ext == ".docx":
            from docx import Document
            from docx.text.paragraph import Paragraph

            parts = [""]
            for block in Document(BytesIO(raw)).iter_inner_content():
                if isinstance(block, Paragraph):
                    if block.style.name.startswith("Heading") and parts[-1].strip():
                        parts.append("")
                    line = block.text
                else:
                    line = "\n".join(" | ".join(c.text for c in row.cells)
                                     for row in block.rows)
                parts[-1] += line + "\n"
        else:
            body = raw.decode("utf-8-sig")
            if "\x00" in body:
                raise ValueError("Binary text")
            parts = re.split(r"\f|(?=^#{1,6} )", body, flags=re.M) if ext != ".txt" else body.split("\f")
            parts = [p for p in parts if p.strip()]
    except ImportError:
        raise
    except Exception as exc:
        raise ValueError("Cannot read file. Check format, encryption or UTF-8 encoding.") from exc

    pages = [[re.sub(r"\s+", " ", line.strip()) for line in part.splitlines()
              if line.strip()] for part in parts]
    if ext == ".pdf" and len(pages) >= 3:
        for side in (0, -1):
            counts = Counter(p[side] for p in pages if len(p) >= 3)
            for p in pages:
                if len(p) >= 3 and len(p[side]) < 120 and counts[p[side]] > len(pages) / 2:
                    p.pop(side)
    result = [(n, "\n".join(p)) for n, p in enumerate(pages, 1) if p]
    if not result:
        raise ValueError("No readable text. Scanned pages need OCR first.")
    return result
