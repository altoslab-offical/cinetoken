"""Word-alignment fallback (2026-12-12): faster-whisper's find_alignment raised IndexError on one GTA stream window
and the whole ingest of 133 windows failed; the fallback times words evenly across their segment."""
from cinetoken.ingest import spread_words


def test_spread_words_covers_the_segment_evenly():
    ws = spread_words(" look at that car", 2.0, 4.0)
    assert [w.w.strip() for w in ws] == ["look", "at", "that", "car"]
    assert ws[0].start == 2.0 and ws[-1].end == 4.0 and all(abs((w.end - w.start) - 0.5) < 1e-6 for w in ws)


def test_spread_words_handles_empty_and_cjk_text():
    assert spread_words("  ", 0.0, 1.0) == []
    assert [w.w for w in spread_words("不行", 0.0, 1.0)] == ["不", "行"]
