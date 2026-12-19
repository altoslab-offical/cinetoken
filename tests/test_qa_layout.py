"""Tests for C6 timeline layout collision & facecam-top QA gate."""

from __future__ import annotations

from cinetoken.model import Cut, Edit, Mg, Shot, VisRef, Anchor
from cinetoken.subsafe import c6_layout_clear
from cinetoken.timeline import Layer, Piece, Timeline, VSeg


def _tl(cam: str, aspect_wh: tuple[int, int] = (1080, 1920)) -> Timeline:
    w, h = aspect_wh
    layer = Layer(pieces=[Piece(media="m1", path="m1.mp4", kind="video", src_in=0.0, dur=2.0)], cam=cam, t0=0.0, shot_dur=2.0)
    return Timeline(
        fps=30, width=w, height=h, rig="streamer_comedy",
        voice=[], vsegs=[VSeg(index=0, row=1, frame_start=0, frames=60, layer=layer)],
        total_frames=60, shot_frames=[(0, 60)], shot_media=["m1"],
    )


def _shot(mg: Mg | None, mg3: list[Mg] | None = None, cam: str = "static") -> Shot:
    return Shot(row=1, at=Anchor(kind="gap", dur=2.0), vis=VisRef(kind="media", id="m1", t=0.0), cam=cam, cut=Cut(kind="hard"), mg=mg, mg3=list(mg3 or []))


def test_c6_catches_facecam_top_card_and_allows_low_flag():
    edit_bad = Edit(aspect="9:16", mode="variety-streamer", shots=[_shot(Mg(type="hook_pop", args=["WAIT", "WHAT"]), cam="static+facecam")])
    c_bad = c6_layout_clear(edit_bad, _tl("static+facecam"))
    assert c_bad.ok is False
    assert "facecam top frame" in c_bad.render()

    edit_ok = Edit(aspect="9:16", mode="variety-streamer", shots=[_shot(Mg(type="hook_pop", args=["WAIT", "WHAT", "low"]), cam="static+facecam")])
    c_ok = c6_layout_clear(edit_ok, _tl("static+facecam"))
    assert c_ok.ok is True


def test_c6_catches_same_shot_overlapping_graphics():
    edit = Edit(
        aspect="9:16",
        mode="shortform-viral",
        shots=[_shot(Mg(type="story_card", args=["", "SETUP"]), mg3=[Mg(type="meme_hook", args=["WHOA", "NOW"])])],
    )
    c = c6_layout_clear(edit, _tl("static"))
    assert c.ok is False
    assert "overlaps" in c.render()
