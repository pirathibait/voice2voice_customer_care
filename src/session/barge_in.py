"""
Playback clock and barge-in truncation tracker.

The gateway calls `mark_audio_sent(chunk_ms)` for every audio chunk sent to
the caller, and `get_playback_offset_ms()` when a barge-in is detected so the
engine can truncate the conversation item at exactly the right audio offset.

This prevents the S2S model from assuming the caller heard words that were
actually cut off during playback.
"""

from __future__ import annotations

import asyncio
import time
from typing import Optional


class PlaybackTracker:
    """
    Tracks how many milliseconds of bot audio have been sent to the caller
    since the current response started.

    Thread-safe via asyncio (single-event-loop assumption).
    """

    def __init__(self, suppress_barge_in_ms: int = 200) -> None:
        """
        Args:
            suppress_barge_in_ms: Minimum ms played before barge-in is accepted.
                Prevents echo feedback during the initial audio ramp-up.
        """
        self._suppress_ms = suppress_barge_in_ms
        self._start_time: Optional[float] = None
        self._total_sent_ms: int = 0
        self._current_item_id: Optional[str] = None
        self._current_response_id: Optional[str] = None

    def start_response(self, item_id: str, response_id: str) -> None:
        """Call when the first audio delta for a new response arrives."""
        self._start_time = time.monotonic()
        self._total_sent_ms = 0
        self._current_item_id = item_id
        self._current_response_id = response_id

    def mark_audio_sent(self, chunk_ms: int) -> None:
        """Call after sending each audio chunk to the caller."""
        self._total_sent_ms += chunk_ms

    def get_playback_offset_ms(self) -> int:
        """Return ms of bot audio actually played before a barge-in event."""
        if self._start_time is None:
            return 0
        # Wall-clock elapsed is a better proxy than chunk counter alone
        # because network jitter can cause buffering on the client side.
        elapsed_ms = int((time.monotonic() - self._start_time) * 1000)
        # Use the minimum of sent bytes and wall-clock to be conservative
        return min(self._total_sent_ms, elapsed_ms)

    def barge_in_allowed(self) -> bool:
        """True once enough audio has played to avoid echo self-triggering."""
        return self._total_sent_ms >= self._suppress_ms

    def reset(self) -> None:
        """Reset after barge-in or response complete."""
        self._start_time = None
        self._total_sent_ms = 0
        self._current_item_id = None
        self._current_response_id = None

    @property
    def current_item_id(self) -> Optional[str]:
        return self._current_item_id

    @property
    def total_sent_ms(self) -> int:
        return self._total_sent_ms
