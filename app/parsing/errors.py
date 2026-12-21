"""Errors a parser raises when a document is refused. Their messages are shown to users."""

from __future__ import annotations


class UnsupportedDocument(ValueError):
    pass


class TooManyWords(UnsupportedDocument):
    """Over the word cap. ``words`` is a lower bound when the parse stopped early."""

    def __init__(self, words: int, cap: int, *, stopped_early: bool = False) -> None:
        self.words, self.cap, self.stopped_early = words, cap, stopped_early
        counted = f"more than {cap:,}" if stopped_early else f"{words:,}"
        super().__init__(
            f"This document has {counted} words; the limit is {cap:,} words. "
            "Please upload a single chapter rather than a whole book."
        )
