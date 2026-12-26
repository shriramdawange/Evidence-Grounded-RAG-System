from __future__ import annotations

import io

ALICE = {"X-API-Key": "dev-alice-key"}
BOB = {"X-API-Key": "dev-bob-key"}
ADMIN = {"X-API-Key": "dev-admin-key"}


def upload(client, headers, filename: str, data: bytes | str):
    """Uploads and returns the document record. Background processing runs inline in the test client."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    resp = client.post("/api/documents", headers=headers, files={"file": (filename, raw)})
    assert resp.status_code == 202, resp.text
    doc_id = resp.json()["id"]
    return client.get(f"/api/documents/{doc_id}", headers=headers).json()


def make_pdf(pages: list[str]) -> bytes:
    import pymupdf

    pdf = pymupdf.open()
    for text in pages:
        page = pdf.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = pdf.tobytes()
    pdf.close()
    return data


def make_docx(sections: dict[str, list[str]]) -> bytes:
    import docx

    document = docx.Document()
    for heading, paragraphs in sections.items():
        document.add_heading(heading, level=1)
        for para in paragraphs:
            document.add_paragraph(para)
    bio = io.BytesIO()
    document.save(bio)
    return bio.getvalue()
