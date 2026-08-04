"""The ten pipeline stages.

Each module exposes a single ``async def run(state, bus) -> None`` so the
orchestrator can treat them uniformly (and so any one of them can be unit
tested, replayed, or swapped for a different implementation).
"""
