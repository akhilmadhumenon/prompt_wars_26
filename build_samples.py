"""Helper: convert samples/*.txt into a sample DOCX (and optionally a PDF) so the
demo file picker has a real, parseable contract to upload.

Run once with `python build_samples.py`.
"""

from __future__ import annotations

from pathlib import Path

from docx import Document


def txt_to_docx(txt_path: Path, docx_path: Path) -> None:
    doc = Document()
    text = txt_path.read_text(encoding="utf-8")
    for line in text.split("\n"):
        if not line.strip():
            doc.add_paragraph("")
            continue
        if line.strip().isupper() and len(line.strip()) <= 80:
            p = doc.add_paragraph()
            run = p.add_run(line.strip())
            run.bold = True
        else:
            doc.add_paragraph(line)
    doc.save(str(docx_path))
    print(f"wrote {docx_path}")


if __name__ == "__main__":
    samples = Path(__file__).parent / "samples"
    for txt in samples.glob("*.txt"):
        out = txt.with_suffix(".docx")
        txt_to_docx(txt, out)
