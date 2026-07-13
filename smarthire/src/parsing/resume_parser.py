"""
resume_parser.py — extract raw text from an uploaded resume file
(PDF / DOCX / TXT), so the rest of the pipeline can work purely with text.
"""
from pathlib import Path
import io

import pdfplumber
import docx


def extract_text_from_pdf(file_bytes: bytes) -> str:
    text_parts = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


def extract_text_from_docx(file_bytes: bytes) -> str:
    document = docx.Document(io.BytesIO(file_bytes))
    return "\n".join(p.text for p in document.paragraphs)


def extract_text_from_txt(file_bytes: bytes) -> str:
    return file_bytes.decode("utf-8", errors="ignore")


def extract_resume_text(filename: str, file_bytes: bytes) -> str:
    """Dispatch to the right extractor based on file extension."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return extract_text_from_pdf(file_bytes)
    elif suffix == ".docx":
        return extract_text_from_docx(file_bytes)
    elif suffix in (".txt", ".md"):
        return extract_text_from_txt(file_bytes)
    else:
        raise ValueError(f"Unsupported file type: {suffix}. Please upload a PDF, DOCX, or TXT resume.")


if __name__ == "__main__":
    # Quick self-test with a generated in-memory DOCX
    import docx as docx_lib
    d = docx_lib.Document()
    d.add_paragraph("Python Developer with Django, Flask and SQL experience.")
    buf = io.BytesIO()
    d.save(buf)
    print(extract_resume_text("test.docx", buf.getvalue()))
