"""Signed run state, carried by the browser between requests.

The server keeps nothing, so the state has to leave it. Signing it means a visitor
cannot edit it into free-form prompts on the owner's key, skip to another step, or
feed the decompressor anything this server did not write. It is not encrypted: it
holds the visitor's own chapter and the text generated from it.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import hmac
import json
import time
from typing import Any

from app.config import settings

VERSION = 1
MAX_AGE_SECONDS = 24 * 3600
MAX_TOKEN_BYTES = 4 * 1024 * 1024        # Vercel refuses bodies over 4.5 MB


class InvalidToken(ValueError):
    pass


def _key() -> bytes:
    """Derived one-way from the API key, so there is no second secret to set up.
    Every instance derives the same one. Mock runs have nothing to protect."""
    return hmac.new((settings.api_key or "mock").encode(), b"tkp-demo-state-v1",
                    hashlib.sha256).digest()


def _sign(body: str) -> str:
    return hmac.new(_key(), body.encode(), hashlib.sha256).hexdigest()


def seal(data: dict[str, Any]) -> str:
    raw = json.dumps({"v": VERSION, "iat": time.time(), "run": data},
                     ensure_ascii=False, separators=(",", ":")).encode()
    body = base64.urlsafe_b64encode(gzip.compress(raw, 6)).decode()
    if len(body) > MAX_TOKEN_BYTES:
        raise InvalidToken("This chapter is too large for the hosted demo.")
    return f"{body}.{_sign(body)}"


def unseal(token: str) -> dict[str, Any]:
    return unseal_with_age(token)[0]


def unseal_with_age(token: str) -> tuple[dict[str, Any], float]:
    """The run, and how many seconds ago this server issued the token."""
    body, _, signature = token.rpartition(".")
    if not body or not hmac.compare_digest(_sign(body).encode(), signature.encode()):
        raise InvalidToken("This run could not be verified. Please start again.")
    data = json.loads(gzip.decompress(base64.urlsafe_b64decode(body)))
    age = time.time() - data["iat"]
    if data["v"] != VERSION or age > MAX_AGE_SECONDS:
        raise InvalidToken("This run has expired. Please start again.")
    return data["run"], age
