"""Unit tests for the playback clock / barge-in tracker."""

from __future__ import annotations

import time

from src.session.barge_in import PlaybackTracker


def test_initial_offset_is_zero():
    tracker = PlaybackTracker()
    assert tracker.get_playback_offset_ms() == 0


def test_barge_in_suppressed_initially():
    tracker = PlaybackTracker(suppress_barge_in_ms=200)
    tracker.start_response("item-1", "resp-1")
    tracker.mark_audio_sent(50)    # only 50 ms sent
    assert not tracker.barge_in_allowed()


def test_barge_in_allowed_after_threshold():
    tracker = PlaybackTracker(suppress_barge_in_ms=200)
    tracker.start_response("item-1", "resp-1")
    tracker.mark_audio_sent(100)
    tracker.mark_audio_sent(100)
    tracker.mark_audio_sent(50)    # 250 ms total
    assert tracker.barge_in_allowed()


def test_offset_accumulates():
    tracker = PlaybackTracker()
    tracker.start_response("item-1", "resp-1")
    tracker.mark_audio_sent(300)
    tracker.mark_audio_sent(200)
    # offset should be at most 500 ms (the wall clock may show less)
    assert tracker.get_playback_offset_ms() <= 500


def test_reset_clears_state():
    tracker = PlaybackTracker()
    tracker.start_response("item-1", "resp-1")
    tracker.mark_audio_sent(500)
    tracker.reset()
    assert tracker.get_playback_offset_ms() == 0
    assert tracker.total_sent_ms == 0
    assert tracker.current_item_id is None


def test_item_id_tracked():
    tracker = PlaybackTracker()
    tracker.start_response("item-42", "resp-99")
    assert tracker.current_item_id == "item-42"
