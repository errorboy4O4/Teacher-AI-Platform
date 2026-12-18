"""Upload limits, shared by the UI and the API.

File size protects the server. It does not bound LLM spend: Stage 3 makes one
call per ~12,000 characters, so a small text file can still be very expensive.
``max_document_words`` (enforced in ``app.parsing.router``) covers that.
"""

from __future__ import annotations

from app.config import settings

MB = 1024 * 1024


class UploadTooLarge(ValueError):
    pass


def check_upload_size(n_bytes: int) -> None:
    if n_bytes > settings.max_upload_mb * MB:
        raise UploadTooLarge(
            f"This file is {n_bytes / MB:.1f} MB; the limit is {settings.max_upload_mb} MB. "
            "Please upload a single chapter rather than a whole book, or a version "
            "without high-resolution images."
        )
