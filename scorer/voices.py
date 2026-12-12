"""Within-staff voice separation, backed by `scorer._native`."""

from __future__ import annotations

from typing import List

from . import _native
from .types import QuantizedNote


def assign_voices_in_staves(notes: List[QuantizedNote]) -> None:
    """Assign `voice` in {1, 2} in-place for each note, grouped by `(staff, measure)`."""
    if not notes:
        return
    voices = _native.baseline_assign_voices_in_staves(notes)
    for n, v in zip(notes, voices):
        n.voice = int(v)
