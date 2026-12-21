"""What a failure may say outside the server.

Stage errors reach progress events, run status and the manifest inside the
package. An OSError or a PDF library error names files on the server, so only
errors written for users pass through as they are; the rest are named by type,
and the full error is in the server log.
"""

from __future__ import annotations

from app.llm.client import LLMError

# ValueError covers refused documents, pydantic validation of model replies
# and JSON decoding: none of them carries a server path.
_SAFE = (ValueError, LLMError)
_MAX_CHARS = 300


def describe_failure(exc: BaseException) -> str:
    if isinstance(exc, _SAFE):
        text = str(exc)
        return text if len(text) <= _MAX_CHARS else text[: _MAX_CHARS - 1] + "…"
    return f"{type(exc).__name__} (details are in the server log)"
