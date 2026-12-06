from __future__ import annotations

import pytest

from cinetoken.model import Ingest, Media, Sentence


def _sent(i: int, src: str, start: float, end: float, text: str = "測試句子") -> Sentence:
    return Sentence(id=f"s{i:03d}", src=src, start=start, end=end, text=text)


@pytest.fixture
def ingest() -> Ingest:
    """A 60s talking-head source with 10 sentences, a b-roll with 3 scenes, an image, music."""
    sents = []
    t = 1.0
    for i in range(1, 11):
        d = 2.0 + (i % 3) * 0.8  # 2.0 / 2.8 / 3.6 s
        sents.append(_sent(i, "v_host", t, t + d))
        t += d + 0.6  # 0.6s pause between sentences
    return Ingest(
        media=[
            Media(id="v_host", kind="talk", path="/m/host.mp4", fingerprint="1:1", dur=60.0, has_video=True, has_audio=True, width=1920, height=1080, fps=30, speech_ratio=0.7),
            Media(id="b_city", kind="broll", path="/m/city.mp4", fingerprint="1:2", dur=12.0, has_video=True, has_audio=False, width=3840, height=2160, fps=30, scenes=[(0.0, 4.0), (4.0, 9.0), (9.0, 12.0)]),
            Media(id="img_doc", kind="image", path="/m/doc.png", fingerprint="1:3", dur=0.0, has_video=False, has_audio=False, width=1200, height=1600),
            Media(id="m_bed", kind="music", path="/m/bed.mp3", fingerprint="1:4", dur=120.0, has_video=False, has_audio=True),
        ],
        sentences=sents,
    )
