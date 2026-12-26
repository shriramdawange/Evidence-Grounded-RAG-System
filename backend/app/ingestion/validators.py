from __future__ import annotations

import io
import os
import re
import zipfile
from pathlib import Path

from app.config import get_settings
from app.errors import AppError

MIME_BY_EXT = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "txt": "text/plain",
    "md": "text/markdown",
}


def sanitize_filename(name: str | None) -> str:
    base = os.path.basename(name or "untitled")
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", base).strip(" .")[:150]
    return base or "untitled"


def validate_upload(filename: str, data: bytes) -> str:
    """Validate extension, size and magic bytes. Returns the normalised extension."""
    settings = get_settings()
    if not data:
        raise AppError("The uploaded file is empty.", 422)
    if len(data) > settings.max_upload_bytes:
        raise AppError(f"File exceeds the {settings.max_upload_bytes // (1024 * 1024)} MB limit.", 413)
    ext = Path(filename or "").suffix.lower().lstrip(".")
    if ext not in settings.allowed_extensions:
        raise AppError(f"Unsupported file type '.{ext}'. Allowed: {', '.join(settings.allowed_extensions)}.", 415)

    if ext == "pdf":
        if not data[:5] == b"%PDF-":
            raise AppError("File content does not match PDF format.", 415)
    elif ext == "docx":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                if "word/document.xml" not in zf.namelist():
                    raise AppError("File content does not match DOCX format.", 415)
        except zipfile.BadZipFile as exc:
            raise AppError("File content does not match DOCX format.", 415) from exc
    else:  # txt / md
        if b"\x00" in data[:8192]:
            raise AppError("Binary content detected in a text file.", 415)
        try:
            data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AppError("Text files must be UTF-8 encoded.", 415) from exc
    return ext
