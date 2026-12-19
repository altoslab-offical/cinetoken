"""facecam (2026-12-12): the 9:16 stack frames the streamer's corner webcam, not the biggest face in the frame.

GTA 6 streams put big CG faces in the middle of the frame while Ray sits in a small fixed box in a corner; the old
finder picked the CG face. The webcam is the face that stays small, off the centre, at the same spot in most
sampled frames, inside a static inset."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np

from cinetoken import focus
from cinetoken.model import Ingest, Media
from cinetoken.render import _facecam_crop
from cinetoken.timeline import Layer, Piece, Timeline, VSeg

CAM_FACE = [0.13, 0.70, 0.03, 0.055]  # Ray: small, lower-left, never moves
CAM_BOX = (0.02, 0.58, 0.225, 0.25)  # the static webcam inset around him


def _big_face(i: int) -> list[float]:
    return [0.28 + 0.03 * i, 0.30 - 0.01 * i, 0.15, 0.27]  # a CG face, big, wandering through the middle


def _samples(n: int = 12, miss: set[int] = frozenset({3, 8})) -> list[list[list[float]]]:
    return [[_big_face(i)] + ([] if i in miss else [[CAM_FACE[0] + 0.004 * (i % 3), *CAM_FACE[1:]]]) for i in range(n)]


def test_webcam_face_is_the_small_corner_face_not_the_big_moving_one():
    x, y, w, h = focus.webcam_face(_samples())
    assert abs(x - CAM_FACE[0]) < 0.01 and abs(y - CAM_FACE[1]) < 0.01 and w < 0.05


def test_a_big_face_that_holds_still_in_the_middle_is_not_the_webcam():
    still = [[[0.40, 0.30, 0.16, 0.28]] for _ in range(12)]  # a long cutscene close-up
    assert focus.webcam_face(still) is None


def test_a_corner_face_seen_in_few_samples_is_not_the_webcam():
    assert focus.webcam_face(_samples(miss=set(range(9)))) is None


def _frames(n: int = 12, h: int = 135, w: int = 240, seed: int = 3, game: float = 1.0, cam=CAM_BOX, face=CAM_FACE,
            letterbox: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = (rng.random((n, h, w)) * game).astype(np.float32)  # gameplay: everything changes (game < 1: a dark night scene)
    x0, y0, bw, bh = (int(round(v * s)) for v, s in zip(cam, (w, h, w, h)))
    if letterbox:  # a cutscene's black bar runs from the webcam's lower edge to the frame's: static, no gap between
        f[:, y0 + bh:, :] = 0.0
    f[:, y0:y0 + bh, x0:x0 + bw] = 0.3  # the room behind Ray: static
    fx, fy = int(face[0] * w), int(face[1] * h)
    f[:, fy - 4:fy + 14, fx - 2:fx + 10] = rng.random((n, 18, 12))  # Ray moves inside the box
    return f


def test_inset_box_finds_the_static_webcam_rectangle():
    box = focus.inset_box(_frames(), CAM_FACE)
    assert box is not None
    for got, want in zip(box, CAM_BOX):
        assert abs(got - want) < 0.015, (box, CAM_BOX)


def test_inset_box_gives_up_when_nothing_is_static():
    rng = np.random.default_rng(1)
    assert focus.inset_box(rng.random((12, 135, 240)).astype(np.float32), CAM_FACE) is None


def test_crop_stays_inside_the_webcam_and_fits_the_top_band():
    lay = Layer(pieces=[], cam="static+facecam", t0=0.0, shot_dur=2.0, face=(0.145, 0.72), facebox=CAM_BOX)
    fw, fh, x, y = _facecam_crop(lay, 1920, 1080, 1080, 730)
    assert abs(fw / fh - 1080 / 730) < 0.02
    bx, by, bw, bh = (v * s for v, s in zip(CAM_BOX, (1920, 1080, 1920, 1080)))
    assert bx - 2 <= x and x + fw <= bx + bw + 2 and by - 2 <= y and y + fh <= by + bh + 2


def test_crop_without_a_webcam_keeps_the_old_lower_right_window():
    lay = Layer(pieces=[], cam="static+facecam", t0=0.0, shot_dur=2.0)
    fw, fh, x, y = _facecam_crop(lay, 1920, 1080, 1080, 730)
    assert (fw, x) == (576, int(0.84 * 1920 - 288) // 2 * 2) and y > 1080 / 2  # unchanged from before the inset


def test_aim_faces_sets_the_webcam_box_from_corner_crops(tmp_path, monkeypatch):
    """End to end over a real clip: aim_faces samples frames, detects faces in corner crops, maps them back."""
    W, H = 320, 180
    clip = tmp_path / "stream.mp4"
    x0, y0, bw, bh = (int(round(v * s)) for v, s in zip(CAM_BOX, (W, H, W, H)))
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"nullsrc=s={W}x{H}:r=10:d=20",
                    "-vf", f"geq=lum='random(1)*255':cb=128:cr=128,drawbox=x={x0}:y={y0}:w={bw}:h={bh}:color=gray:t=fill",
                    "-pix_fmt", "yuv420p", "-y", str(clip)], check=True)

    def fake_detect(paths):  # the real detector, per corner crop: faces whose centre lies in the crop
        out = {}
        for p in paths:
            m = re.search(r"_(\d+)_([a-z]{2})\.jpg$", str(p))
            i, corner = int(m.group(1)), m.group(2)
            cx0, cy0 = focus.CORNERS[corner]
            faces = []
            for f in [_big_face(i)] + ([] if i == 5 else [CAM_FACE]):
                c = (f[0] + f[2] / 2, f[1] + f[3] / 2)
                if cx0 <= c[0] < cx0 + focus.CORNER_W and cy0 <= c[1] < cy0 + focus.CORNER_H:
                    faces.append([(f[0] - cx0) / focus.CORNER_W, (f[1] - cy0) / focus.CORNER_H,
                                  f[2] / focus.CORNER_W, f[3] / focus.CORNER_H, 0.8, 0.5])
            out[str(p)] = faces
        return out

    monkeypatch.setattr("cinetoken.thumbpick.detect", fake_detect)
    ing = Ingest(media=[Media(id="v_s", kind="talk", path=str(clip), fingerprint="1", dur=20.0, has_video=True,
                              has_audio=False, width=W, height=H, fps=10.0)], sentences=[])
    lay = Layer(pieces=[Piece("v_s", str(clip), "video", 8.0, 3.0)], cam="static+facecam", t0=0.0, shot_dur=3.0)
    tl = Timeline(fps=30, width=1080, height=1920, rig="", voice=[], total_frames=90,
                  vsegs=[VSeg(index=0, row=0, frame_start=0, frames=90, layer=lay)])
    focus.aim_faces(tl, ing, tmp_path / "cache", log=lambda *_: None)
    assert lay.face is not None and abs(lay.face[0] - (CAM_FACE[0] + CAM_FACE[2] / 2)) < 0.01
    assert lay.facebox is not None
    for got, want in zip(lay.facebox, CAM_BOX):
        assert abs(got - want) < 0.03, (lay.facebox, CAM_BOX)


MOVED = [0.13, 0.25, 0.03, 0.055]  # the same webcam after the streamer drags it up the frame


def test_a_webcam_moved_mid_stream_gives_two_spots_in_time_order():
    samples = [[_big_face(i), CAM_FACE if i < 9 else MOVED] for i in range(12)]
    spots = focus.webcam_faces(samples)
    assert len(spots) == 2
    (a, hit_a), (b, hit_b) = spots
    assert abs(a[1] - CAM_FACE[1]) < 0.01 and abs(b[1] - MOVED[1]) < 0.01
    assert hit_a == [i < 9 for i in range(12)] and hit_b == [i >= 9 for i in range(12)]


def test_a_guest_beside_the_streamer_is_not_a_second_spot():
    guest = [0.06, 0.72, 0.024, 0.044]  # sits in the same webcam the whole time
    samples = [[_big_face(i), CAM_FACE] + ([guest] if i % 4 else []) for i in range(12)]
    assert len(focus.webcam_faces(samples)) == 1


def test_each_shot_takes_the_spot_seen_nearest_its_time():
    times = [float(t) for t in range(12)]
    hits = [[i < 9 for i in range(12)], [i >= 9 for i in range(12)]]
    assert focus.nearest_spot(hits, times, 2.4) == 0
    assert focus.nearest_spot(hits, times, 10.6) == 1
    assert focus.nearest_spot(hits, times, 8.4) == 0 and focus.nearest_spot(hits, times, 8.6) == 1


def test_facecam_captions_sit_on_the_seam_clear_of_both_faces():
    from cinetoken.captions import choose_slots

    L = {"band_h": 140, "ml": 60, "mr": 60, "fs": 88, "wrap_w": 9}
    ray = [0.40, 0.08, 0.2, 0.17, 0.9]  # the streamer in the top band
    cg = [0.25, 0.55, 0.22, 0.2, 0.9]  # a cutscene face in the game band, where the plain 9:16 slots sit
    stacked = choose_slots([(0.0, 0.5, "I'M DOING")], L, 1080, 1920, [[ray, cg]], stacked=[True])[0]
    assert abs(stacked - 0.40) < 1e-9
    assert choose_slots([(0.0, 0.5, "I'M DOING")], L, 1080, 1920, [[ray, cg]])[0] != 0.40  # other 9:16 shots unchanged


def test_facecam_captions_under_a_hook_card_drop_just_below_it():
    from cinetoken.captions import choose_slots

    L = {"band_h": 140, "ml": 60, "mr": 60, "fs": 88, "wrap_w": 9}
    cg = [0.25, 0.58, 0.22, 0.2, 0.9]
    hook = ((0.12, 0.42),)  # meme_hook covers the seam
    assert choose_slots([(0.0, 0.5, "GOOD SO FAR")], L, 1080, 1920, [[cg]], [hook], stacked=[True]) == [0.47]


def test_a_cutscene_face_while_the_streamer_looks_down_is_not_a_moved_webcam():
    """The webcam face goes undetected for a stretch (head down) while a mid-size CG face holds off-centre."""
    cg = [0.26, 0.37, 0.094, 0.167]  # 4x the webcam face: a dragged webcam keeps its scale
    samples = [[CAM_FACE] if i < 7 or i > 16 else [cg] for i in range(23)]
    assert len(focus.webcam_faces(samples)) == 1


def test_inset_box_finds_the_webcam_over_dark_night_gameplay():
    """Dark game footage barely changes in absolute terms (luma noise of 0.08), yet it moves and the room does not."""
    box = focus.inset_box(_frames(game=0.08), CAM_FACE)
    assert box is not None
    for got, want in zip(box, CAM_BOX):
        assert abs(got - want) < 0.015, (box, CAM_BOX)


SIDE_FACE = [0.11, 0.52, 0.03, 0.055]  # VyHNfZaoGaQ: the webcam sits mid-left, not in a corner
SIDE_BOX = (0.0, 0.43, 0.245, 0.24)


def test_aim_faces_finds_a_dim_webcam_on_the_left_edge_over_dark_gameplay(tmp_path, monkeypatch):
    """A pink-lit, dim face (low contrast) in a mid-left webcam over a night scene. The fake detector, like the real
    one, misses a face whose own contrast is low, so it is found only if the crops are contrast-stretched first."""
    from PIL import Image

    W, H = 320, 180
    clip = tmp_path / "night.mp4"
    bx, by, bw, bh = (int(round(v * s)) for v, s in zip(SIDE_BOX, (W, H, W, H)))
    fx, fy, fw, fh = (int(round(v * s)) for v, s in zip(SIDE_FACE, (W, H, W, H)))
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"nullsrc=s={W}x{H}:r=10:d=20",
                    "-vf", f"geq=lum='random(1)*50':cb=128:cr=128,"
                           f"drawbox=x={bx}:y={by}:w={bw}:h={bh}:color=0x1e1e1e:t=fill,"
                           f"drawbox=x={fx}:y={fy}:w={fw}:h={fh}:color=0x2e2e2e:t=fill,"
                           f"drawbox=x={fx}:y={fy + fh // 2}:w={fw}:h={fh - fh // 2}:color=0x1e1e1e:t=fill",
                    "-pix_fmt", "yuv420p", "-y", str(clip)], check=True)

    def fake_detect(paths):
        out = {}
        for p in paths:
            corner = re.search(r"_\d+_([a-z]{2})\.jpg$", str(p)).group(1)
            cx0, cy0 = focus.CORNERS[corner]
            f = SIDE_FACE
            x0, y0 = (f[0] - cx0) / focus.CORNER_W, (f[1] - cy0) / focus.CORNER_H
            x1, y1 = x0 + f[2] / focus.CORNER_W, y0 + f[3] / focus.CORNER_H
            faces = []
            if 0 <= x0 and x1 <= 1 and 0 <= y0 and y1 <= 1:
                im = np.asarray(Image.open(p).convert("L"), dtype=np.float32) / 255
                h, w = im.shape
                patch = im[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
                if patch.size and patch.std() >= 0.06:  # too flat to read as a face
                    faces.append([x0, y0, x1 - x0, y1 - y0, 0.8, 0.5])
            out[str(p)] = faces
        return out

    monkeypatch.setattr("cinetoken.thumbpick.detect", fake_detect)
    ing = Ingest(media=[Media(id="v_n", kind="talk", path=str(clip), fingerprint="1", dur=20.0, has_video=True,
                              has_audio=False, width=W, height=H, fps=10.0)], sentences=[])
    lay = Layer(pieces=[Piece("v_n", str(clip), "video", 8.0, 3.0)], cam="static+facecam", t0=0.0, shot_dur=3.0)
    tl = Timeline(fps=30, width=1080, height=1920, rig="", voice=[], total_frames=90,
                  vsegs=[VSeg(index=0, row=0, frame_start=0, frames=90, layer=lay)])
    focus.aim_faces(tl, ing, tmp_path / "cache", log=lambda *_: None)
    assert lay.facebox is not None, "webcam not found"
    assert abs(lay.face[0] - (SIDE_FACE[0] + SIDE_FACE[2] / 2)) < 0.01
    for got, want in zip(lay.facebox, SIDE_BOX):
        assert abs(got - want) < 0.03, (lay.facebox, SIDE_BOX)


def test_inset_box_under_a_letterbox_bar_takes_its_lower_edge_from_a_16_9_webcam():
    """Below the webcam, a cutscene's black bar is as still as the room: motion alone puts the lower edge at the frame
    bottom. A webcam is 16:9, so the edge that sits on the frame border is rebuilt from the other three."""
    cam = (0.0, 0.43, 0.24, 0.24)  # 57.6 x 32.4 px on 240 x 135: 16:9
    face = [0.11, 0.50, 0.03, 0.055]
    box = focus.inset_box(_frames(cam=cam, face=face, letterbox=True), face)
    assert box is not None
    for got, want in zip(box, cam):
        assert abs(got - want) < 0.015, (box, cam)


def test_a_face_window_spot_inside_another_spots_inset_joins_it():
    leaning = {"face": [0.15, 0.60, 0.03, 0.05], "box": [0.09, 0.54, 0.17, 0.2], "inset": False, "hit": [True] * 6 + [False] * 2}
    found = {"face": [0.10, 0.50, 0.03, 0.05], "box": [0.0, 0.43, 0.244, 0.244], "inset": True, "hit": [False] * 6 + [True] * 2}
    (cam,) = focus.merge_cams([leaning, found])
    assert cam["inset"] and cam["box"] == [0.0, 0.43, 0.244, 0.244] and all(cam["hit"])
    assert cam["face"] == [0.15, 0.60, 0.03, 0.05]  # seen more often: it centres the crop


def test_a_moved_webcam_outside_the_first_inset_stays_its_own_spot():
    first = {"face": [0.13, 0.70, 0.03, 0.05], "box": [0.02, 0.58, 0.225, 0.25], "inset": True, "hit": [True, False]}
    moved = {"face": [0.13, 0.25, 0.03, 0.05], "box": [0.02, 0.15, 0.225, 0.25], "inset": False, "hit": [False, True]}
    assert len(focus.merge_cams([first, moved])) == 2
