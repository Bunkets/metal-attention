"""Assemble book/pdf/metal-attention-book.pdf from the chapter PDFs.

1. Collect each chapter's glossary terms from its part3.typ (`#glossary(` ... `)`).
2. Find, for every term, the pages of every chapter PDF whose text mentions it
   (case-insensitive, whole-word-ish), reported as "chapter.page" — the page
   numbers printed in each chapter's footer.
3. Compile front matter (title page + contents) and the index with Typst.
4. Concatenate front matter, chapters, index into one PDF.
Run:  uv run python book/tools/build_book.py
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT / "book"
OUT = BOOK / "pdf" / "metal-attention-book.pdf"
TMP = BOOK / "tools" / "_build"

CHAPTERS = [
    (0, "ch00-roofline", "GPUs, Apple Silicon, and the Roofline"),
    (1, "ch01-first-kernels", "Writing Your First Metal Kernels"),
    (2, "ch02-attention", "Attention from Scratch"),
    (3, "ch03-flash-decoding", "Online Softmax and Flash Decoding"),
    (4, "ch04-paged-kv", "Paging the KV Cache"),
    (5, "ch05-quantized-kv", "Quantizing the Cache"),
    (6, "ch06-mla", "Multi-head Latent Attention"),
    (7, "ch07-kernel-to-model", "From Kernel to Model"),
]


def plain(term_markup: str) -> str:
    """Typst markup of a glossary term -> plain text for searching and display."""
    t = re.sub(r"\$[^$]*\$", "", term_markup)          # drop math
    t = t.replace("`", "").replace("*", "").replace("_", " ").replace("\\", "")
    t = re.sub(r"#\w+\([^)]*\)", "", t)
    return re.sub(r"\s+", " ", t).strip(" ,;:")


def glossary_terms(part3: Path) -> list[str]:
    lines = part3.read_text().splitlines()
    try:
        start = next(i for i, l in enumerate(lines) if l.startswith("#glossary("))
    except StopIteration:
        return []
    terms = []
    for l in lines[start + 1:]:
        if l.startswith(")"):
            break
        m = re.match(r"\s*\(\[(.+?)\],", l)
        if m:
            t = plain(m.group(1))
            if t:
                terms.append(t)
    return terms


def search_key(term: str) -> list[str]:
    """Searchable variants: the term, and the part before a parenthesis ("KV cache (key-value cache)")."""
    keys = {term.lower()}
    base = re.sub(r"\s*\(.*?\)\s*", " ", term).strip().lower()
    if base:
        keys.add(base)
    return [k for k in keys if len(k) >= 3]


def main() -> None:
    TMP.mkdir(exist_ok=True)
    chapters = [(n, d, t) for n, d, t in CHAPTERS if (BOOK / "pdf" / f"{d}.pdf").exists()]
    page_text: dict[int, list[str]] = {}
    page_counts = {}
    for n, d, _ in chapters:
        r = PdfReader(BOOK / "pdf" / f"{d}.pdf")
        page_counts[n] = len(r.pages)
        page_text[n] = [re.sub(r"\s+", " ", (p.extract_text() or "").replace("-\n", "")).lower() for p in r.pages]

    index: dict[str, set[tuple[int, int]]] = {}
    for n, d, _ in chapters:
        for term in glossary_terms(BOOK / d / "part3.typ"):
            hits = index.setdefault(term, set())
            for k in search_key(term):
                pat = re.compile(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])")
                for cn, pages in page_text.items():
                    for i, txt in enumerate(pages):
                        if pat.search(txt):
                            hits.add((cn, i + 1))
    # merge case-duplicates across chapters
    merged: dict[str, set] = {}
    for term, hits in index.items():
        key = term.lower()
        name = next((t for t in merged if t.lower() == key), term)
        merged.setdefault(name, set()).update(hits)

    def fmt(hits: set) -> str:
        hs = sorted(hits)
        if len(hs) > 12:   # keep entries readable: first pages per chapter
            per = {}
            for c, p in hs:
                per.setdefault(c, []).append(p)
            hs = [(c, p) for c, ps in per.items() for p in ps[:3]]
        return ", ".join(f"{c}.{p}" for c, p in hs)

    entries = sorted(((t, fmt(h)) for t, h in merged.items() if h), key=lambda e: e[0].lower())

    esc = lambda s: s.replace("\\", "\\\\").replace('"', '\\"')
    rows = ",\n".join(f'  ("{esc(t)}", "{esc(p)}")' for t, p in entries)
    toc = ",\n".join(f'  ({n}, "{esc(t)}", {page_counts[n]})' for n, _, t in chapters)
    (TMP / "front.typ").write_text(FRONT.replace("%TOC%", toc))
    (TMP / "index.typ").write_text(INDEX.replace("%ROWS%", rows))
    for name in ("front", "index"):
        subprocess.run(["typst", "compile", "--root", str(ROOT), str(TMP / f"{name}.typ"), str(TMP / f"{name}.pdf")],
                       check=True)

    w = PdfWriter()
    w.append(str(TMP / "front.pdf"))
    for n, d, t in chapters:
        w.append(str(BOOK / "pdf" / f"{d}.pdf"), outline_item=f"Chapter {n}: {t}")
    w.append(str(TMP / "index.pdf"), outline_item="Index of terms")
    with OUT.open("wb") as f:
        w.write(f)
    total = len(PdfReader(OUT).pages)
    print(f"wrote {OUT} ({total} pages, {len(entries)} index terms, chapters {[c[0] for c in chapters]})")


FRONT = r'''
#import "../../template.typ": accent, ink-2, sans-font, body-font
#set page(paper: "us-letter", margin: (x: 1.1in, y: 1.1in))
#set text(font: body-font, size: 11pt)
#align(center + horizon)[
  #text(font: sans-font, size: 34pt, weight: "bold")[metal-attention]
  #v(6pt)
  #text(font: sans-font, size: 15pt, fill: ink-2)[Attention kernels for Apple Silicon, built and measured from first principles]
  #v(28pt)
  #line(length: 40%, stroke: 1.2pt + accent)
  #v(28pt)
  #text(size: 11pt, fill: ink-2)[Eight chapters, one per milestone: roofline, first kernels, attention, flash decoding, \
  paged and quantized KV caches, multi-head latent attention, and a real model.]
  #v(40pt)
  #text(size: 9.5pt, fill: ink-2)[Every number in this book comes from a script in the repository, run on an Apple M2 \
  (8 GB) and saved under `results/`. Each chapter states the commit its code listings come from.]
]
#pagebreak()
#text(font: sans-font, size: 20pt, weight: "bold")[Contents]
#v(12pt)
#let toc = (
%TOC%
)
#{
  let start = 3  // title + contents pages precede chapter 0 in this PDF
  for (n, title, pages) in toc {
    grid(columns: (2.2em, 1fr, auto), column-gutter: 8pt,
      text(font: sans-font, weight: "bold")[#n], [#title #box(width: 1fr, repeat[.])],
      text(fill: ink-2)[PDF p. #start])
    v(4pt)
    start += pages
  }
  grid(columns: (2.2em, 1fr, auto), column-gutter: 8pt, [], [Index of terms #box(width: 1fr, repeat[.])],
    text(fill: ink-2)[PDF p. #start])
}
#v(16pt)
#text(size: 9pt, fill: ink-2)[Each chapter keeps its own page numbers; the index refers to pages as
_chapter.page_ (e.g. 3.12 = Chapter 3, page 12).]
'''

INDEX = r'''
#import "../../template.typ": sans-font, body-font, ink-2
#set page(paper: "us-letter", margin: (x: 1in, y: 1in), columns: 2)
#set text(font: body-font, size: 9pt)
#place(top, scope: "parent", float: true, text(font: sans-font, size: 20pt, weight: "bold")[Index of terms])
#let rows = (
%ROWS%
)
#for (t, p) in rows {
  block(below: 4pt, breakable: false)[#text(weight: "bold")[#t] #h(4pt) #text(fill: ink-2)[#p]]
}
'''

if __name__ == "__main__":
    main()
