"""M6 — 0-token, frame-exact V4 hard gates. Every gate returns {"passed": bool, ...}; any False => exit!=0.

G0 structure/fidelity : frame count, lag==0 (best-of ±1 on untouched tiles), untouched-tile PSNR.
G1 orb/bumper         : re-run the M1 tracker + bumper-cluster detector on the OUTPUT at step=1.
G2 sprite residue     : per-frame grad-NCC at the locked trajectory (>=0.22 fails) AND 15-frame
                        stacked NCC (catches faint ghosts invisible per-frame; >=0.12 fails).
G3 OCR                : step=3 forward + flipped Apple Vision OCR, Huangguo + third-party regex.
G4 detail             : Laplacian-variance retention of every changed region vs. its ring.
G5 temporal           : flow-compensated temporal error ratio (flow from RAW, so real mouth/eye
                        motion is compensated and only fill micro-flicker / halo remains).
"""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

from vidclean.probe import VideoInfo
from vidclean.v4.io import iter_frames


def _tile_psnr(a: np.ndarray, b: np.ndarray, grid: int = 4, keep: float = 0.6) -> float:
    h, w = a.shape[:2]
    vals = []
    for gy in range(grid):
        for gx in range(grid):
            ta = a[gy * h // grid : (gy + 1) * h // grid, gx * w // grid : (gx + 1) * w // grid].astype(np.float32)
            tb = b[gy * h // grid : (gy + 1) * h // grid, gx * w // grid : (gx + 1) * w // grid].astype(np.float32)
            mse = float(np.mean((ta - tb) ** 2))
            vals.append(99.0 if mse < 1e-6 else 10.0 * np.log10(255.0**2 / mse))
    vals.sort(reverse=True)
    return float(np.mean(vals[: max(1, int(len(vals) * keep))]))


def gate_structure(raw: Path, out: Path, info: VideoInfo, n_samples: int = 48) -> dict:
    from vidclean.probe import probe_video
    from vidclean.v4.io import count_frames

    n_raw, n_out = count_frames(raw), count_frames(out)
    oi = probe_video(out)
    if min(n_raw,n_out)<1 or (info.width,info.height)!=(oi.width,oi.height):
        return {"passed":False, "frames_raw":n_raw,"frames_out":n_out,"error":"empty or resized output"}
    margin=1 if min(n_raw,n_out)>2 else 0
    picks=set(np.linspace(margin,min(n_raw,n_out)-1-margin,n_samples,dtype=int).tolist())
    # Keep three frames instead of 144 full frames. Both decoders advance once.
    lags,psnrs=[],[]
    original=iter(iter_frames(raw,info))
    ring={}
    next_raw=0
    for i,f in iter_frames(out,oi,stop=max(picks)):
        if i>max(picks):
            break
        while next_raw<=i+margin:
            pair=next(original,None)
            if pair is None:
                return {"passed":False,"frames_raw":n_raw,"frames_out":n_out,"error":"incomplete reference decode"}
            ring[pair[0]]=pair[1]
            ring.pop(next_raw-3,None)
            next_raw+=1
        if i not in picks:
            continue
        sc={lag:_tile_psnr(ring[i+lag],f) for lag in range(-margin,margin+1)}
        lags.append(0 if sc[0]>=max(sc.values())-0.15 else max(sc,key=sc.get))
        psnrs.append(sc[0])
    if len(psnrs)!=len(picks):
        return {"passed":False,"frames_raw":n_raw,"frames_out":n_out,"error":"incomplete output decode"}
    lag_ok = all(lg == 0 for lg in lags)
    psnr = float(np.mean(psnrs))
    color_ok = all(not expected or expected == "unknown" or actual == expected for actual, expected in ((oi.color_space,info.color_space),(oi.color_range,info.color_range),(getattr(oi,"color_transfer",None),getattr(info,"color_transfer",None)),(getattr(oi,"color_primaries",None),getattr(info,"color_primaries",None))))
    return {
        "passed": bool(n_raw == n_out and lag_ok and psnr >= 42.0 and oi.has_audio == info.has_audio and color_ok),
        "frames_raw": n_raw, "frames_out": n_out, "lag_nonzero": int(sum(lg != 0 for lg in lags)),
        "untouched_psnr": round(psnr, 2), "min_psnr": round(float(np.min(psnrs)), 2),
        "color": [oi.color_space, oi.color_range], "audio": oi.has_audio,
    }


def gate_orb_bumper(out: Path, info: VideoInfo, bumper_windows: list[tuple[int, int]]) -> dict:
    from vidclean.bumper import _has_bumper_cluster
    from vidclean.brand_ocr import detect_strict_mango_emblems
    from vidclean.v4.orb import detect_orb_tracks

    tracks, diag = detect_orb_tracks(out, info, bumper_windows)
    want: set[int] = set()
    orb_want: set[int] = set()
    for a, b in bumper_windows:
        want.update(range(max(0, a - 100), b + 40))
        orb_want.update(range(max(0, a - 30), a + 16))
    bump_hits = []
    orb_icon_frames = []
    for i, fr in iter_frames(out, info, stop=max(want) if want else -1):
        if i in want:
            sm = cv2.resize(fr, (640, int(round(640 * info.height / info.width))), interpolation=cv2.INTER_AREA)
            if _has_bumper_cluster(sm):
                bump_hits.append(i)
        if i in orb_want and detect_strict_mango_emblems(fr):
            orb_icon_frames.append(i)
    return {
        "passed": not tracks and not bump_hits and not orb_icon_frames,
        "orb_tracks": diag["tracks"],
        "bumper_hit_frames": bump_hits,
        "orb_icon_frames": orb_icon_frames,
        "orb_frames": sorted({d.t for tr in tracks for d in tr.dets}),
    }


class SpriteProbe:
    """Generic residue probe: gradient template + per-frame top-left positions."""

    def __init__(
        self, name: str, tgx: np.ndarray, tgy: np.ndarray, positions: dict[int, tuple[float, float]],
        *, flipped: bool = False,
    ):
        self.name, self.tgx, self.tgy, self.positions = name, tgx, tgy, positions
        self.flipped = flipped
        self.th, self.tw = tgx.shape

    @classmethod
    def from_locked(cls, sp) -> list["SpriteProbe"]:
        from vidclean.v4.sprite_lock import _grad

        out: list[SpriteProbe] = []
        tpl_f = sp.tpl_gray.astype(np.float32)
        for fl, suffix, tpl in ((False, "fwd", tpl_f), (True, "mir", cv2.flip(tpl_f, 1))):
            pos = {t: s.pos(t) for s in sp.segs if bool(getattr(s, "flipped", False)) == fl for t in range(s.t0, s.t1 + 1)}
            if pos:
                gx, gy = _grad(tpl)
                out.append(cls(f"{sp.name}_{suffix}", gx, gy, pos, flipped=fl))
        return out

    @classmethod
    def from_tracked_dual(cls, sprites: dict, traj: dict) -> list["SpriteProbe"]:
        present = traj.get("present", traj["valid"])
        out = []
        for key, side_val in (("L", 0), ("R", 1)):
            sp = sprites.get(key)
            if sp is None:
                continue
            pos = {
                i: (float(traj["x"][i]), float(traj["y"][i]))
                for i in range(len(present))
                if present[i] and int(traj["sprite_side"][i]) == side_val
            }
            if pos:
                out.append(cls(f"huangguo_float_{key}", sp.gx.astype(np.float32), sp.gy.astype(np.float32), pos))
        return out


def gate_sprite_residue(out: Path, info: VideoInfo, probes: list[SpriteProbe], *, per_thr: float = 0.22, stack_thr: float = 0.12, stack_n: int = 15) -> dict:
    rep: dict = {"passed": True, "sprites": {}}
    frames_needed: dict[int, list[SpriteProbe]] = {}
    for pr in probes:
        for t in pr.positions:
            frames_needed.setdefault(t, []).append(pr)
    if not frames_needed:
        return rep
    acc: dict[str, dict] = {pr.name: {"per": [], "stack_buf": [], "stack": [], "fail_frames": []} for pr in probes}
    pad = 3
    for t, fr in iter_frames(out, info, stop=max(frames_needed)):
        if t not in frames_needed:
            continue
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        for pr in frames_needed[t]:
            th, tw = pr.th, pr.tw
            fx, fy = pr.positions[t]
            ix, iy = int(round(fx)), int(round(fy))
            x1, y1, x2, y2 = ix - pad, iy - pad, ix + tw + pad, iy + th + pad
            if x1 < 0 or y1 < 0 or x2 > info.width or y2 > info.height:
                continue  # partially off-frame: covered by the OCR gate
            sub = g[y1:y2, x1:x2]
            gx, gy = cv2.Sobel(sub, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(sub, cv2.CV_32F, 0, 1, ksize=3)
            v = float((0.5 * (cv2.matchTemplate(gx, pr.tgx, cv2.TM_CCOEFF_NORMED) + cv2.matchTemplate(gy, pr.tgy, cv2.TM_CCOEFF_NORMED))).max())
            a = acc[pr.name]
            a["per"].append(v)
            if v >= per_thr:
                a["fail_frames"].append(t)
            if a["stack_buf"] and a["stack_buf"][-1][0] != t - 1:
                a["stack_buf"] = []
            a["stack_buf"].append((t, sub))
            if len(a["stack_buf"]) == stack_n:
                st = np.mean(np.stack([s for _, s in a["stack_buf"]], 0), 0)
                gx, gy = cv2.Sobel(st, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(st, cv2.CV_32F, 0, 1, ksize=3)
                c = float((0.5 * (cv2.matchTemplate(gx, pr.tgx, cv2.TM_CCOEFF_NORMED) + cv2.matchTemplate(gy, pr.tgy, cv2.TM_CCOEFF_NORMED))).max())
                a["stack"].append((t, c))
                a["stack_buf"] = []
    for pr in probes:
        a = acc[pr.name]
        stack_fail = [t for t, c in a["stack"] if c >= stack_thr]
        ok = not a["fail_frames"] and not stack_fail
        rep["sprites"][pr.name] = {
            "passed": ok, "n": len(a["per"]),
            "per_max": round(max(a["per"]), 3) if a["per"] else None,
            "per_p99": round(float(np.percentile(a["per"], 99)), 3) if a["per"] else None,
            # Keep the complete evidence.  The old slice made the gate repair only
            # the first part of a long failure and hid the remainder from reports.
            "fail_frames": a["fail_frames"],
            "n_fail": len(a["fail_frames"]),
            "stack_max": round(max((c for _, c in a["stack"]), default=0.0), 3),
            "stack_fail_end_frames": stack_fail,
        }
        rep["passed"] = rep["passed"] and ok
    return rep


def _ocr_both(args: tuple[int, np.ndarray]) -> tuple[int, list[tuple[str, float, tuple[int, int, int, int], bool]], list[tuple[int, int, int, int]]]:
    from vidclean.brand_ocr import detect_strict_mango_emblems, ocr_frame

    t, fr = args
    w = fr.shape[1]
    res = []
    for flipped, img in ((False, fr), (True, cv2.flip(fr, 1))):
        for txt, conf, (x1, y1, x2, y2) in ocr_frame(img, max_side=1280):
            if flipped:
                x1, x2 = w - x2, w - x1
            res.append((txt, float(conf), (x1, y1, x2, y2), flipped))
    icons = [tuple(int(v) for v in b) for b in detect_strict_mango_emblems(fr)]
    return t, res, icons


def verify_ocr_positive_control() -> dict:
    """Fail-closed positive control proving Apple Vision OCR is live (not silently returning [])."""
    from vidclean.brand_ocr import ocr_frame

    ctrl = np.full((120, 520, 3), 255, np.uint8)
    cv2.putText(ctrl, "TEST 2026 HELLO", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
    try:
        items = ocr_frame(ctrl)
    except Exception as exc:
        return {"passed": False, "detected": [], "error": repr(exc)}
    detected = [t[0] for t in items]
    ok = any("TEST" in txt.upper() for txt in detected)
    return {
        "passed": ok,
        "detected": detected,
        "error": None if ok else "OCR_POSITIVE_CONTROL_EMPTY",
    }


def gate_ocr(
    out: Path,
    info: VideoInfo,
    out_jpg: Path,
    *,
    step: int = 3,
    workers: int = 4,
    check_control: bool = True,
) -> dict:
    from concurrent.futures import ProcessPoolExecutor

    from vidclean.brand_ocr import is_brand
    from vidclean.v4.sprite_lock import THIRD_PARTY_RE

    ctrl = verify_ocr_positive_control() if check_control else {"passed": True, "skipped": True}
    if not ctrl["passed"]:
        return {
            "passed": False,
            "error": ctrl.get("error") or "OCR_POSITIVE_CONTROL_FAILED",
            "ocr_positive_control": ctrl,
            "sampled": 0,
            "hit_count": 0,
            "hits": [],
            "icon_hits": 0,
            "icon_frames": [],
            "jpg": None,
        }

    hits, icon_hits, crops = [], [], []
    sampled = 0
    keep: dict[int, np.ndarray] = {}
    if workers <= 1:
        for t, fr in iter_frames(out, info):
            if t % step:
                continue
            sampled += 1
            keep[t] = fr
            _collect_ocr(_ocr_both((t, fr)), keep, hits, icon_hits, crops, is_brand, THIRD_PARTY_RE)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = []
            for t, fr in iter_frames(out, info):
                if t % step:
                    continue
                sampled += 1
                futs.append(ex.submit(_ocr_both, (t, fr)))
                keep[t] = fr
                while len(futs) > workers * 3:
                    _collect_ocr(futs.pop(0).result(), keep, hits, icon_hits, crops, is_brand, THIRD_PARTY_RE)
            for f in futs:
                _collect_ocr(f.result(), keep, hits, icon_hits, crops, is_brand, THIRD_PARTY_RE)
    if crops:
        while len(crops) % 4:
            crops.append(np.zeros_like(crops[0]))
        cv2.imwrite(str(out_jpg), np.vstack([np.hstack(crops[i : i + 4]) for i in range(0, len(crops), 4)]))
    return {
        "passed": not hits and not icon_hits,
        "ocr_positive_control": ctrl,
        "sampled": sampled,
        "hit_count": len(hits),
        "hits": hits,
        "icon_hits": len(icon_hits),
        "icon_frames": sorted({h["frame"] for h in icon_hits}),
        "jpg": str(out_jpg) if crops else None,
    }


def _collect_ocr(res, keep, hits, icon_hits, crops, is_brand, third_re) -> None:
    t, items, icons = res
    fr = keep.pop(t)
    h, w = fr.shape[:2]
    for txt, conf, (x1, y1, x2, y2), flipped in items:
        compact = re.sub(r"\s+", "", txt)
        if not compact or not (is_brand(compact) or third_re.search(compact)):
            continue
        hits.append({"frame": t, "text": compact, "conf": round(conf, 2), "box": [x1, y1, x2, y2], "flipped": flipped})
        if len(crops) < 16:
            cx1, cy1, cx2, cy2 = max(0, x1 - 40), max(0, y1 - 40), min(w, x2 + 40), min(h, y2 + 40)
            c = cv2.resize(fr[cy1:cy2, cx1:cx2], (360, 200))
            cv2.putText(c, f"f={t} {compact[:16]}", (4, 18), 0, 0.5, (0, 0, 255), 2)
            crops.append(c)
    for x1, y1, x2, y2 in icons:
        icon_hits.append({"frame": t, "box": [x1, y1, x2, y2]})
        if len(crops) < 16:
            cx1, cy1, cx2, cy2 = max(0, x1 - 40), max(0, y1 - 40), min(w, x2 + 40), min(h, y2 + 40)
            c = cv2.resize(fr[cy1:cy2, cx1:cx2], (360, 200))
            cv2.putText(c, f"ICON f={t}", (4, 18), 0, 0.5, (0, 128, 255), 2)
            crops.append(c)


def _changed_mask(raw: np.ndarray, out: np.ndarray) -> np.ndarray:
    d = np.max(cv2.absdiff(raw, out), axis=2)
    m = (d > 3).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m


def _ring_side_vars(lp: np.ndarray, ring: np.ndarray, comp: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(comp)
    if len(ys) == 0:
        return []
    y_min, y_max, x_min, x_max = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    yy, xx = np.indices(comp.shape)
    sides = (
        ring & (yy < y_min) & (xx >= x_min) & (xx <= x_max),
        ring & (yy > y_max) & (xx >= x_min) & (xx <= x_max),
        ring & (xx < x_min) & (yy >= y_min) & (yy <= y_max),
        ring & (xx > x_max) & (yy >= y_min) & (yy <= y_max),
    )
    return sorted(float(lp[sd].var()) for sd in sides if int(sd.sum()) >= 20)


def _check_detail(t: int, area: int, xy: list[int], mean_in: float, lp: np.ndarray, ring: np.ndarray, cin: np.ndarray, acc: dict) -> None:
    if area <= 400 or not (35.0 <= mean_in <= 235.0):
        return
    side_vars = _ring_side_vars(lp, ring, cin)
    if len(side_vars) != 4 or side_vars[1] <= 80.0:
        return
    ratio = float(lp[cin].var()) / side_vars[1]
    acc["worst_ratio"] = min(acc["worst_ratio"], ratio)
    if ratio >= 0.12:
        return
    item = {"frame": t, "ratio": round(ratio, 3), "area": area, "xy": xy, "tex_sides": sum(1 for v in side_vars if v > 80.0)}
    acc["detail_warn"].append(item)
    if ratio < 0.08:
        acc["detail"].append(item)


def _eval_components(
    t: int, m: np.ndarray, lap: np.ndarray, gray_o: np.ndarray, err: np.ndarray | None, err_r: np.ndarray | None, acc: dict,
) -> None:
    """Per changed-region component: robust 2nd-lowest cardinal-side Laplacian retention (G4) and
    min(RAW-flow, OUT-flow) temporal error vs ring (G5)."""
    n, lbl, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((5, 5), np.uint8)), connectivity=8)
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    for j in range(1, n):
        area = int(st[j, cv2.CC_STAT_AREA])
        if area < 150:
            continue
        x, y, bw, bh = (int(v) for v in st[j, :4])
        x1, y1 = max(0, x - 14), max(0, y - 14)
        x2, y2 = min(m.shape[1], x + bw + 14), min(m.shape[0], y + bh + 14)
        comp = (lbl[y1:y2, x1:x2] == j).astype(np.uint8)
        ring = (cv2.dilate(comp, k_ring) > 0) & (comp == 0)
        if int(ring.sum()) < 50:
            continue
        cin = comp > 0
        mean_in = float(gray_o[y1:y2, x1:x2][cin].mean())
        _check_detail(t, area, [x, y], mean_in, lap[y1:y2, x1:x2], ring, cin, acc)
        if err is None or err_r is None:
            continue
        e = err[y1:y2, x1:x2]
        er = err_r[y1:y2, x1:x2]
        e_in = float(e[cin].mean())
        fter = e_in / max(1.5, float(e[ring].mean()), float(er[ring].mean()))
        acc["worst_fter"] = max(acc["worst_fter"], fter)
        if fter > 2.2 and e_in > 5.0:
            acc["temporal"].append({"frame": t, "fter": round(fter, 2), "e_in": round(e_in, 1), "xy": [x, y]})


def _warp_err(cur: np.ndarray, prev_img: np.ndarray, fl: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    wp = cv2.remap(prev_img, gx + fl[:, :, 0], gy + fl[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.mean(np.abs(cur.astype(np.float32) - wp.astype(np.float32)), axis=2)


def _dis_flow_half(dis, cur_gray: np.ndarray, prev_gray: np.ndarray) -> np.ndarray:
    """Compute DIS optical flow at 0.5x resolution and upscale (~4x faster with intact region metrics)."""
    h, w = cur_gray.shape[:2]
    if w < 32 or h < 32:
        return dis.calc(cur_gray, prev_gray, None)
    w2, h2 = max(16, w // 2), max(16, h // 2)
    c2 = cv2.resize(cur_gray, (w2, h2), interpolation=cv2.INTER_AREA)
    p2 = cv2.resize(prev_gray, (w2, h2), interpolation=cv2.INTER_AREA)
    fl2 = dis.calc(c2, p2, None)
    fl = cv2.resize(fl2, (w, h), interpolation=cv2.INTER_LINEAR)
    fl[:, :, 0] *= float(w) / float(w2)
    fl[:, :, 1] *= float(h) / float(h2)
    return fl


def gate_detail_temporal(
    raw: Path, out: Path, info: VideoInfo, *, step: int = 1, max_flag: int = 0, cuts: set[int] | None = None,
) -> dict:
    """G4 + G5 in one synchronized pass over changed regions (min of RAW-flow & OUT-flow; skips G5 at cuts)."""
    cuts = cuts or set()
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    h, w = info.height, info.width
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    acc: dict = {"detail": [], "detail_warn": [], "temporal": [], "worst_ratio": 9.9, "worst_fter": 0.0, "n_eval": 0}
    prev = None  # (raw_gray, raw_bgr, out_bgr, out_gray)
    for (t, fr_r), (_, fr_o) in zip(iter_frames(raw, info), iter_frames(out, info)):
        g_r = cv2.cvtColor(fr_r, cv2.COLOR_BGR2GRAY)
        g_o = cv2.cvtColor(fr_o, cv2.COLOR_BGR2GRAY)
        m = _changed_mask(fr_r, fr_o)
        if t % step == 0 and int(m.sum()) >= 40:
            acc["n_eval"] += 1
            lap = cv2.Laplacian(g_o.astype(np.float32), cv2.CV_32F, ksize=3)
            err = err_r = None
            if prev is not None and t not in cuts:
                fl_r = _dis_flow_half(dis, g_r, prev[0])
                fl_o = _dis_flow_half(dis, g_o, prev[3])
                err = np.minimum(_warp_err(fr_o, prev[2], fl_r, gx, gy), _warp_err(fr_o, prev[2], fl_o, gx, gy))
                err_r = _warp_err(fr_r, prev[1], fl_r, gx, gy)
            _eval_components(t, m, lap, g_o, err, err_r, acc)
        prev = (g_r, fr_r, fr_o, g_o)
    d, dw, tf = acc["detail"], acc["detail_warn"], acc["temporal"]
    return {
        "detail": {
            "passed": len(d) <= max_flag, "flags": d, "warn_flags": dw,
            "n_flags": len(d), "n_warn": len(dw), "worst_ratio": round(acc["worst_ratio"], 3),
        },
        "temporal": {"passed": len(tf) <= max_flag, "flags": tf, "n_flags": len(tf), "worst_fter": round(acc["worst_fter"], 2)},
        "n_eval": acc["n_eval"],
    }


def build_temporal_diff_strip(
    raw: Path, out: Path, info: VideoInfo, picks: list[tuple[int, tuple[int, int, int, int], str]], out_jpg: Path,
    *, cols: int = 3,
) -> str:
    """Emit RAW | OUT | |OUT(t)-warp(OUT(t-1))|x6 heatmap tiles for shimmer / jelly visual QA."""
    if not picks:
        return ""
    want = {p[0] for p in picks} | {max(0, p[0] - 1) for p in picks}
    raw_f = {i: f for i, f in iter_frames(raw, info, stop=max(want)) if i in want}
    out_f = {i: f for i, f in iter_frames(out, info, stop=max(want)) if i in want}
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    tiles = []
    for t, (x1, y1, x2, y2), lab in picks:
        if t not in raw_f or t not in out_f or max(0, t - 1) not in out_f or max(0, t - 1) not in raw_f:
            continue
        cr_r = raw_f[t][y1:y2, x1:x2]
        cr_o = out_f[t][y1:y2, x1:x2]
        pr_r = raw_f[max(0, t - 1)][y1:y2, x1:x2]
        pr_o = out_f[max(0, t - 1)][y1:y2, x1:x2]
        if cr_r.size == 0 or cr_o.size == 0:
            continue
        h, w = cr_r.shape[:2]
        fl = dis.calc(cv2.cvtColor(cr_r, cv2.COLOR_BGR2GRAY), cv2.cvtColor(pr_r, cv2.COLOR_BGR2GRAY), None)
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        wp = cv2.remap(pr_o, gx + fl[:, :, 0], gy + fl[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        td = np.clip(np.mean(np.abs(cr_o.astype(np.float32) - wp.astype(np.float32)), axis=2) * 6.0, 0, 255).astype(np.uint8)
        hm = cv2.applyColorMap(td, cv2.COLORMAP_INFERNO)
        tw, th = 220, 150
        a = cv2.resize(cr_r, (tw, th), interpolation=cv2.INTER_CUBIC)
        b = cv2.resize(cr_o, (tw, th), interpolation=cv2.INTER_CUBIC)
        c = cv2.resize(hm, (tw, th), interpolation=cv2.INTER_CUBIC)
        cv2.putText(a, f"{lab} f{t} RAW", (3, 14), 0, 0.42, (0, 255, 255), 1)
        cv2.putText(b, "OUT", (3, 14), 0, 0.42, (0, 255, 0), 1)
        cv2.putText(c, "TDx6", (3, 14), 0, 0.42, (255, 255, 255), 1)
        tiles.append(np.hstack([a, b, c, np.full((th, 4, 3), 255, np.uint8)]))
    if not tiles:
        return ""
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return str(out_jpg)


def build_proof_sheet(raw: Path, out: Path, info: VideoInfo, picks: list[tuple[int, tuple[int, int, int, int], str]], out_jpg: Path, cols: int = 6) -> str:
    """G6: zoomed RAW|OUT pairs for (frame, roi, label) — high-density low-token visual audit."""
    if not picks:
        return ""
    want = {p[0] for p in picks}
    raw_f = {i: f for i, f in iter_frames(raw, info, stop=max(want)) if i in want}
    out_f = {i: f for i, f in iter_frames(out, info, stop=max(want)) if i in want}
    tiles = []
    for t, (x1, y1, x2, y2), lab in picks:
        if t not in raw_f or t not in out_f:
            continue
        a = cv2.resize(raw_f[t][y1:y2, x1:x2], (240, 160), interpolation=cv2.INTER_CUBIC)
        b = cv2.resize(out_f[t][y1:y2, x1:x2], (240, 160), interpolation=cv2.INTER_CUBIC)
        cv2.putText(a, f"{lab} f{t} RAW", (3, 14), 0, 0.42, (0, 255, 255), 1)
        cv2.putText(b, "OUT", (3, 14), 0, 0.42, (0, 255, 0), 1)
        tiles.append(np.hstack([a, b, np.full((160, 4, 3), 255, np.uint8)]))
    if not tiles:
        return ""
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return str(out_jpg)
