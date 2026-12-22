"""Tracked overlay repair with bounded retries and post-encode verification."""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from collections.abc import Mapping

import cv2
import numpy as np

from vidclean import encode as enc
from vidclean.probe import VideoInfo, probe_video
from vidclean.v4 import gates
from vidclean.v4.io import final_encode, iter_frames, read_frames


def _log(msg: str) -> None:
    print(f"[vidclean:v5] {msg}", flush=True)


class _PP:
    """Lazy single ProPainter instance (one MPS process at a time)."""

    _inst = None

    @classmethod
    def get(cls):
        if cls._inst is None:
            import os

            os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.45")
            os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.25")
            from vidclean.engines.tracked_dual import _MovingProPainterRunner

            cls._inst = _MovingProPainterRunner()
        return cls._inst

    @classmethod
    def release(cls) -> None:
        cls._inst = None
        from vidclean.bumper import _clear_mps

        _clear_mps()


def _shot_map(video: Path, info: VideoInfo) -> tuple[set[int], dict[int, int]]:
    cuts: set[int] = set()
    prev = None
    for i, fr in iter_frames(video, info):
        s = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev is not None and float(np.mean(np.abs(s - prev))) > 28.0:
            cuts.add(i)
        prev = s
    shot_of, sid = {}, 0
    n = i + 1 if prev is not None else 0
    for t in range(n):
        if t in cuts:
            sid += 1
        shot_of[t] = sid
    return cuts, shot_of


def _fill_stage(
    stage_in: Path, stage_out: Path, info: VideoInfo, masks: dict[int, np.ndarray], cuts: set[int],
    ctx: int = 8, batch: int = 96, chunk: int = 24, max_side: int = 640, stats: dict | None = None,
) -> int:
    """Single-pass streaming rolling-window fill -> lossless FFV1 pipe (bounds RAM, zero re-seeks)."""
    import subprocess

    from vidclean.v4.fill import fill_masked
    from vidclean.v4.io import apply_patches

    if not masks:
        shutil.copyfile(stage_in, stage_out)
        return 0
    stage_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = stage_out.with_name(stage_out.stem + ".partial" + stage_out.suffix)
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{info.width}x{info.height}", "-r", info.r_frame_rate,
        "-i", "pipe:0", "-i", str(stage_in), "-map", "0:v:0", "-map", "1:a?",
        *enc.build_encode_vf(info), *enc.build_video_encode_args(info, hw=False),
        *enc.build_audio_copy_args(info), str(tmp),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    frames: dict[int, np.ndarray] = {}
    crops_done: set[int] = set()
    next_emit = 0
    masked_set = set(masks)

    def _flush_range(core_lo: int, core_hi: int) -> None:
        core_set = set(range(core_lo, core_hi))
        sub = {t: masks[t] for t in range(core_lo, core_hi + ctx) if t in masked_set and t in frames}
        if sub:
            for t, pl in fill_masked(
                _PP.get(), frames, sub, cuts, chunk=chunk, ctx=ctx, max_side=max_side, only_frames=core_set, stats=stats,
            ).items():
                if pl:
                    crops_done.add(t)
                    _ = apply_patches  # frames already modified in place
        for t in range(core_lo, core_hi):
            if t in frames:
                proc.stdin.write(frames[t].tobytes())

    try:
        for t, fr in iter_frames(stage_in, info):
            frames[t] = fr
            # Fast pass-through when far from any masked frame (keeps RAM near zero)
            if not any(t2 in masked_set for t2 in range(next_emit, t + 1)):
                if t - next_emit >= ctx:
                    proc.stdin.write(frames[next_emit].tobytes())
                    del frames[next_emit]
                    next_emit += 1
                continue
            if t - next_emit + 1 >= batch + ctx:
                end_t = next_emit + batch
                _flush_range(next_emit, end_t)
                next_emit = end_t
                drop_before = next_emit - ctx
                for k in [k for k in frames if k < drop_before]:
                    del frames[k]
        last_t = max(frames) if frames else -1
        while next_emit <= last_t:
            end_t = min(last_t + 1, next_emit + batch)
            _flush_range(next_emit, end_t)
            next_emit = end_t
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"_fill_stage encode failed rc={proc.returncode}")
    tmp.replace(stage_out)
    return len(crops_done)


# ---------------------------------------------------------------- stages

def stage_logo(src: Path, out: Path, info: VideoInfo, work: Path) -> tuple[str, dict, dict | None, dict]:
    """S1: Huangguo floating logo + corner banners (tracked_dual) or anime glass pill (pill_dual)."""
    from vidclean.engines.tracked_dual import calibrate_and_track, calibrate_banners, run_tracked_dual
    from vidclean.pipeline import _has_pill_watermark

    if _has_pill_watermark(src, info):
        from vidclean.v4.pill_v4 import fill_pill_stage, pill_and_banner_masks

        cuts, _ = _shot_map(src, info)
        pill_m, ban_m, traj, meta = pill_and_banner_masks(src, info, work)
        mid = out.with_name("s1a_banner.mp4")
        _fill_stage(src, mid, info, ban_m, cuts, ctx=8, chunk=48, max_side=576)
        _PP.release()
        meta["subtitles"] = fill_pill_stage(_PP.get(), mid, out, info, pill_m, cuts)
        _log(f"pill stage subtitles: {meta['subtitles']['restored']}/{meta['subtitles']['frames']} restored, unresolved={len(meta['subtitles']['unresolved'])}")
        return "pill_v4_temporal", {}, traj, {"pill_meta": meta}
    banners = calibrate_banners(src)
    sprites, traj = calibrate_and_track(src, info, banners, work_dir=work)
    run_tracked_dual(
        src, out, info, hw=False, stride=2, logo_mode="propainter", banner_scale=0.60,
        banner_full_res=False, logo_lama="off", traj_cache_path=work / f"{src.stem}_traj.npz",
        brand_sweep=True, sweep_inpaint=False,
    )
    return "propainter", sprites, traj, banners


def stage_bumper(stage_in: Path, stage_out: Path, raw: Path, info: VideoInfo, windows: list[tuple[int, int]], cuts: set[int], work: Path) -> dict:
    """S2: fly-in orbs + centre bumper in ONE whole-window native-res ProPainter pass per occurrence."""
    from vidclean.v4.bumper_v4 import bumper_masks_v4
    from vidclean.v4.orb import detect_orb_tracks, track_masks

    masks, bdiag = bumper_masks_v4(raw, info, windows, pad_pre=22, pad_post=16)
    tracks, odiag = detect_orb_tracks(raw, info, windows)
    for tr in tracks:
        for t, m in track_masks(tr, info.height, info.width).items():
            masks[t] = np.maximum(masks.get(t, m), m)
    if not masks:
        from vidclean.bumper import remove_center_bumpers

        shutil.copyfile(stage_in, stage_out)
        legacy = remove_center_bumpers(raw, stage_out, info, work) if windows else False
        return {"mode": "legacy_single_occurrence", "patched": legacy, "bumper": bdiag, "orbs": odiag}
    n = _fill_stage(stage_in, stage_out, info, masks, cuts, ctx=10, chunk=32, max_side=512)
    return {"mode": "v4_agreement", "filled_frames": n, "bumper": bdiag, "orbs": odiag}


def _is_hit_covered(h: dict, locked: list) -> bool:
    x1, y1, x2, y2 = h["box"]
    for sp in locked:
        th, tw = sp.mask.shape
        for s in sp.segs:
            if not (s.t0 <= h["t"] <= s.t1):
                continue
            px, py = s.pos(h["t"])
            if px - 20 <= x1 and x2 <= px + tw + 20 and py - 20 <= y1 and y2 <= py + th + 20:
                return True
    return False


def _expand_seed_box(h: dict, raw_hits: list[dict], height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = h["box"]
    lh = max(12, y2 - y1)
    cx = 0.5 * (x1 + x2)
    block = [
        q for q in raw_hits
        if q["t"] == h["t"]
        and abs(0.5 * (q["box"][0] + q["box"][2]) - cx) < 90
        and abs(q["box"][1] - y1) < 1.2 * lh + 20
    ]
    bx1 = min(q["box"][0] for q in block)
    by1 = min(q["box"][1] for q in block)
    bx2 = max(q["box"][2] for q in block)
    by2 = max(q["box"][3] for q in block)
    if len(block) == 1:
        txt = h["text"]
        if re.search(r"\.(com|cn|tv|net)", txt, re.I):
            by1 = max(0, by1 - int(1.35 * lh))
        elif re.search(r"(荔枝|短剧|短劇|漫剧|漫劇|剧场|劇場)", txt):
            by2 = min(height, by2 + int(1.0 * lh))
    return (bx1, by1, bx2, by2)


def _discover_and_lock(stage_in: Path, info: VideoInfo, shot_of: dict[int, int], work: Path) -> list:
    from vidclean.v4.sprite_lock import discover_third_party, lock_sprite

    cache = work / "third_party_hits.json"
    if cache.exists():
        raw_hits = json.loads(cache.read_text())
    else:
        hits = discover_third_party(stage_in, info, step=6)
        raw_hits = [{"t": h.t, "text": h.text, "box": list(h.box), "flipped": h.flipped} for h in hits]
        cache.write_text(json.dumps(raw_hits, ensure_ascii=False))
    _log(f"third-party OCR discovery: {len(raw_hits)} hits")
    locked: list = []
    for h in sorted(raw_hits, key=lambda q: q["t"]):
        if _is_hit_covered(h, locked):
            continue
        box = _expand_seed_box(h, raw_hits, info.height)
        seed = read_frames(stage_in, info, {h["t"]})[h["t"]]
        sp = lock_sprite(
            stage_in, info, seed, box, shot_of,
            name=f"tp_{len(locked)}_{h['text'][:10]}",
            scan_cache=work / f"tp_scan_{len(locked)}.json",
        )
        if sp is None:
            _log(f"  hit f={h['t']} '{h['text']}' could not be sprite-locked (left to G3)")
            continue
        seg_desc = [(s.t0, s.t1, round(s.vx, 3), round(s.vy, 3), s.n_anchor, s.n_shots, "mir" if s.flipped else "fwd") for s in sp.segs]
        _log(f"  locked {sp.name}: segs={seg_desc}")
        locked.append(sp)
    return locked


class SpriteMasks(Mapping):
    """Store the trajectories once. Rasterize only the current sliding window."""
    def __init__(self, locked, info):
        self.locked, self.info = locked, info
        self.frames = {t for sp in locked for seg in sp.segs for t in range(seg.t0, seg.t1+1)}

    def __iter__(self):
        return iter(self.frames)

    def __len__(self):
        return len(self.frames)

    def __contains__(self,t):
        return t in self.frames

    def __getitem__(self,t):
        from vidclean.v4.sprite_lock import sprite_masks_for_frame
        if t not in self.frames:
            raise KeyError(t)
        out = np.zeros((self.info.height,self.info.width),np.uint8)
        for sp in self.locked:
            m = sprite_masks_for_frame(sp,t,*out.shape)
            if m is not None:
                np.maximum(out,m,out=out)
        return out


def stage_third_party(stage_in: Path, stage_out: Path, info: VideoInfo, shot_of: dict[int,int], cuts: set[int], work: Path, dilate_extra: int=0) -> tuple[list,dict]:
    locked = _discover_and_lock(stage_in,info,shot_of,work)
    if dilate_extra:
        for sp in locked:
            sp.mask=cv2.dilate(sp.mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*dilate_extra+1,)*2))
    stats={}
    n=_fill_stage(stage_in,stage_out,info,SpriteMasks(locked,info),cuts,stats=stats)
    return locked, {"n_locked":len(locked),"filled_frames":n,"fill":stats}


# ---------------------------------------------------------------- heal

def heal_masks_from_gates(
    rep: dict, info: VideoInfo, probes: list, sprite_masks: dict[str, np.ndarray], round_i: int
) -> dict[int, np.ndarray]:
    masks: dict[int, np.ndarray] = {}
    grow = 2 + 2 * round_i
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2)
    g2 = rep.get("g2_sprites", {}).get("sprites", {})
    g5_frames = [
        (int(f["frame"]), f.get("xy"))
        for f in rep.get("g5_temporal", {}).get("flags", [])
        if float(f.get("fter", 0.0)) >= 4.0 and float(f.get("e_in", 0.0)) >= 12.0
    ]
    for pr in probes:
        r = g2.get(pr.name)
        bad: set[int] = set()
        if r and not r["passed"]:
            bad.update(r["fail_frames"])
            for t_end in r["stack_fail_end_frames"]:
                bad.update(range(t_end - 15, t_end + 1))
        for tf, xy in g5_frames:
            if tf in pr.positions:
                x, y = pr.positions[tf]
                if not xy or (x - 16 <= xy[0] <= x + pr.tw + 16 and y - 16 <= xy[1] <= y + pr.th + 16):
                    bad.add(tf)
        if not bad:
            continue
        base = sprite_masks.get(pr.name)
        if base is None:
            continue
        if bool(getattr(pr, "flipped", False)):
            base = cv2.flip(base, 1)
        base = cv2.dilate(base, k)
        for t in {i for t0 in bad for i in range(t0 - 4, t0 + 5)}:
            if t not in pr.positions:
                continue
            x, y = pr.positions[t]
            ix, iy = int(round(x)), int(round(y))
            m = masks[t] if t in masks else np.zeros((info.height, info.width), np.uint8)
            bh, bw = base.shape
            xa, ya = max(0, ix), max(0, iy)
            xb, yb = min(info.width, ix + bw), min(info.height, iy + bh)
            if xb > xa and yb > ya:
                m[ya:yb, xa:xb] = np.maximum(m[ya:yb, xa:xb], base[ya - iy : yb - iy, xa - ix : xb - ix])
                masks[t] = m
    return masks


# ---------------------------------------------------------------- main

def _build_probes(work: Path, logo_mode: str, sprites: dict, traj, locked: list) -> tuple[list, dict]:
    probes: list = []
    sprite_masks: dict[str, np.ndarray] = {}
    for sp in locked:
        for pr in gates.SpriteProbe.from_locked(sp):
            probes.append(pr)
            sprite_masks[pr.name] = sp.mask
    pill_cache = work / "pill_track.npz"
    if str(logo_mode).startswith("pill") and pill_cache.exists():
        from vidclean.v4.pill_v4 import _read_track
        _bn,pills,ptraj=_read_track(pill_cache)
        for side, pl in pills.items():
            if pl.gx_full is None:
                continue
            pos = {t: (float(ptraj["x"][t]), float(ptraj["y"][t])) for t in range(len(ptraj["x"])) if str(ptraj["pill_side"][t]) == side}
            probes.append(gates.SpriteProbe(f"pill_{side}", pl.gx_full.astype(np.float32), pl.gy_full.astype(np.float32), pos))
            sprite_masks[f"pill_{side}"] = cv2.dilate(pl.mask, np.ones((13, 13), np.uint8))
    if sprites and isinstance(traj, dict) and "sprite_side" in traj:
        for pr in gates.SpriteProbe.from_tracked_dual(sprites, traj):
            probes.append(pr)
            a = sprites[pr.name[-1]].alpha
            sprite_masks[pr.name] = cv2.dilate(((a > 0.035).astype(np.uint8) * 255), np.ones((7, 7), np.uint8))
    return probes, sprite_masks


def _run_gates(stage: Path, src: Path, info: VideoInfo, windows: list, probes: list, cuts: set[int], work: Path, rnd: int, ocr_step: int) -> dict:
    g = {
        "g1_orb_bumper": gates.gate_orb_bumper(stage, info, windows) if windows else {"passed": True, "skipped": True},
        "g2_sprites": gates.gate_sprite_residue(stage, info, probes),
        "g3_ocr": gates.gate_ocr(stage, info, work / f"g3_ocr_r{rnd}.jpg", step=ocr_step),
    }
    dt = gates.gate_detail_temporal(src, stage, info, cuts=cuts)
    g["g4_detail"], g["g5_temporal"] = dt["detail"], dt["temporal"]
    return g


def _repair_masks(stage: Path, work: Path, info: VideoInfo, g: dict, probes: list, sprite_masks: dict, windows: list, cuts: set[int], rnd: int) -> dict:
    heal_m = heal_masks_from_gates(g, info, probes, sprite_masks, rnd)
    if not g["g1_orb_bumper"]["passed"] and windows:
        from vidclean.v4.orb import detect_orb_tracks, track_masks

        trs, _ = detect_orb_tracks(stage, info, windows)
        for tr in trs:
            for t, m in track_masks(tr, info.height, info.width, grow=1.5 + 0.2 * rnd, pad_px=9.0).items():
                heal_m[t] = np.maximum(heal_m.get(t, m), m)
    return heal_m


def _proof_picks(info: VideoInfo, windows: list, locked: list, last: dict) -> list:
    picks: list[tuple[int, tuple[int, int, int, int], str]] = []
    W, H = info.width, info.height
    for a, _ in windows:
        for t in range(max(0, a - 20), a + 11, 2):
            picks.append((t, (W // 4, 0, 3 * W // 4, H * 3 // 4), "bump"))
    for sp in locked:
        th, tw = sp.mask.shape
        for t, _, x, y in sorted(sp.anchors, key=lambda q: -q[1])[:6]:
            picks.append((t, (max(0, x - 40), max(0, y - 30), min(W, x + tw + 40), min(H, y + th + 30)), "3p"))
    for f in last["g4_detail"]["flags"][:6] + last["g5_temporal"]["flags"][:6]:
        picks.append((f["frame"], (0, 0, W, H), "flag"))
    if not picks:
        picks.append((0,(0,0,W,H),"overview"))
    return picks


def _logo_stage(src: Path, s1: Path, info: VideoInfo, work: Path, reuse: Path | None):
    if reuse is None or not reuse.exists():
        return stage_logo(src, s1, info, work)
    if reuse.resolve() != s1.resolve():
        shutil.copyfile(reuse, s1)
    if (work / "pill_track.npz").exists():
        return "pill_reused", {}, None, {}
    from vidclean.engines.tracked_dual import calibrate_and_track, calibrate_banners

    sprites, traj = calibrate_and_track(src, info, calibrate_banners(src), work_dir=work)
    return "reused", sprites, traj, {}


def _cleanup_intermediates(work: Path) -> int:
    """Remove superseded lossless stage videos once final_encode + G0 complete."""
    targets = [
        work / "s1a_banner.mp4",
        work / "s1_logo.mp4",
        work / "s3_bumper.mp4",
        work / "s4_thirdparty.mp4",
        *sorted(work.glob("s5_heal*.mp4")),
    ]
    removed = 0
    for p in targets:
        if p.exists():
            p.unlink()
            removed += 1
    return removed


def run_v4(
    src: Path, dst: Path, work: Path, *,
    max_heal: int = 1, ocr_step: int = 3, reuse_logo_stage: Path | None = None,
    keep_intermediates: bool = False,
) -> dict:
    from vidclean.bumper import detect_center_bumpers

    t_all = time.time()
    src, dst, work = src.resolve(), dst.resolve(), work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    from vidclean.v4.delivery import validate_paths, gate_encoded, write_report, validate_source
    from vidclean.v4.plates import fingerprint
    from vidclean.v4.repair import repair_windows
    from vidclean.v4.io import apply_patches
    validate_paths(src,dst)
    if max_heal < 0 or ocr_step < 1:
        raise ValueError("max_heal must be non-negative and ocr_step must be positive")
    report_root=work
    input_id=fingerprint(src)
    work=work/("v5-"+input_id[:24])
    work.mkdir(exist_ok=True)
    info = probe_video(src)
    validate_source(src, info)
    rep: dict = {"input": str(src), "output": str(dst), "stages": {}, "timing": {}}

    def tick(name: str, t0: float) -> None:
        rep["timing"][name] = round(time.time() - t0, 1)
        _log(f"{name} done in {rep['timing'][name]}s")

    with enc.lossless_intermediates():
        t0 = time.time()
        shot_path = work / "shots.json"
        if shot_path.is_file():
            shot_data = json.loads(shot_path.read_text())
            cuts = set(shot_data["cuts"])
            shot_of = dict(enumerate(shot_data["shot_of"]))
        else:
            cuts, shot_of = _shot_map(src, info)
            write_report(shot_path, {"cuts": sorted(cuts), "shot_of": list(shot_of.values())})
        rep["n_cuts"] = len(cuts)
        s1, s3, s4 = work / "s1_logo.mp4", work / "s3_bumper.mp4", work / "s4_thirdparty.mp4"
        checkpoint = work / "logo.json"
        cached = json.loads(checkpoint.read_text()) if checkpoint.is_file() else {}
        resume = reuse_logo_stage is None and s1.exists() and cached.get("sha256") == fingerprint(s1)
        logo_mode, sprites, traj, metadata = _logo_stage(src, s1, info, work, s1 if resume else reuse_logo_stage)
        if resume:
            metadata = cached.get("metadata", {})
        elif reuse_logo_stage is None:
            write_report(
                checkpoint, {"sha256": fingerprint(s1), "metadata": {"pill_meta": metadata.get("pill_meta", {})}}
            )
        rep["logo_cache_hit"] = resume
        _PP.release()
        rep["stages"]["logo"] = {"mode": logo_mode, "pill_meta": metadata.get("pill_meta", {})}
        tick("s1_logo", t0)

        t0 = time.time()
        windows = detect_center_bumpers(src, info.fps, int(round(info.duration * info.fps)))
        rep["bumper_windows"] = windows
        if windows:
            rep["stages"]["bumper"] = stage_bumper(s1, s3, src, info, windows, cuts, work)
        else:
            s3 = s1
            rep["stages"]["bumper"] = {"skipped": True}
        _PP.release()
        tick("s3_bumper_orbs", t0)

        t0 = time.time()
        tp_work = work / ("third-" + fingerprint(s3)[:24])
        tp_work.mkdir(exist_ok=True)
        locked, rep["stages"]["third_party"] = stage_third_party(s3, s4, info, shot_of, cuts, tp_work)
        tick("s4_third_party", t0)

        probes, sprite_masks = _build_probes(work, logo_mode, sprites, traj, locked)
        # Discover repairable problems on the lossless stage. OCR, optical flow
        # and the release decision belong to the final file, not every draft.
        stage = s4
        patches = {}
        _PP.release()
        if max_heal:
            t0 = time.time()
            draft = {
                "g1_orb_bumper": gates.gate_orb_bumper(stage, info, windows)
                if windows
                else {"passed": True, "skipped": True},
                "g2_sprites": gates.gate_sprite_residue(stage, info, probes),
            }
            rep["preflight"] = draft
            tick("repair_scan", t0)
            masks = _repair_masks(stage, work, info, draft, probes, sprite_masks, windows, cuts, 0)
            if masks:
                t0 = time.time()
                patches = repair_windows(_PP.get(), stage, info, masks, cuts, work / "patches")
                rep["repair_frames"] = len(patches)
                _PP.release()
                tick("repair_windows", t0)
    t0 = time.time()

    def compose(t, fr):
        return apply_patches(fr, patches[t]) if t in patches else fr

    final_encode(stage, src, dst, info, crf=15, preset="fast", transform=compose)
    tick("final_encode", t0)
    t0 = time.time()
    last = _run_gates(dst, src, info, windows, probes, cuts, work, 0, ocr_step)
    rep["gates_round0"] = last
    rep.update(gate_encoded(src, dst, info))
    rep["input_sha256"] = input_id
    tick("encoded_audit", t0)
    rep["proof_sheet"] = gates.build_proof_sheet(
        src, dst, info, _proof_picks(info, windows, locked, last), work / "g6_proof.jpg"
    )
    unresolved = rep["stages"]["logo"]["pill_meta"].get("subtitles", {}).get("unresolved", [])
    hard = (
        all(v["passed"] for v in last.values())
        and rep["g0_structure"]["passed"]
        and rep["grid_review"]["decode_complete"]
    )
    rep["verdict"] = (
        "FAIL" if not hard else ("REVIEW" if unresolved or not probes or not rep["grid_review"]["passed"] else "PASS")
    )
    rep["elapsed_s"] = round(time.time() - t_all, 1)
    if not keep_intermediates and rep["verdict"] == "PASS":
        rep["intermediates_removed"] = _cleanup_intermediates(work)
    write_report(report_root / "v4_report.json", rep)
    _log(f"VERDICT {rep['verdict']} in {rep['elapsed_s']}s -> {dst}")
    return rep
