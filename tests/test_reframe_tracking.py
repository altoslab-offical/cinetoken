"""Tests for smooth subject-following 9:16 auto-reframe and camera track_x."""

from __future__ import annotations

from cinetoken import camera, reframe


def test_smooth_track_endpoints_filters_outlier_and_clamps_velocity():
    # Single spike at 0.95 should be dropped as outlier against median ~0.35
    fc0, fc1 = reframe.smooth_track_endpoints([0.30, 0.95, 0.34, 0.36, 0.40], dur=4.0)
    assert fc0 is not None and fc1 is not None
    assert 0.28 <= fc0 <= 0.36
    assert 0.34 <= fc1 <= 0.42

    # Very fast travel over 1s must clamp delta <= MAX_PAN_SPEED * 1.0
    p0, p1 = reframe.smooth_track_endpoints([0.10, 0.90], dur=1.0)
    assert p0 is not None and p1 is not None
    assert abs(p1 - p0) <= reframe.MAX_PAN_SPEED + 1e-3


def test_tracking_crop_and_subpixel_pan_chain():
    base = (1920, 1080, 0, 0)
    (bw, bh, bx, by), (u0, u1) = reframe.tracking_crop(base, 0.25, 0.75)
    assert bh == 1080
    assert bw > 810  # wider than static 3:4 window so pan has margin
    assert 0 <= bx <= 1920 - bw
    assert by == 0
    assert 0.0 <= u0 < u1 <= 1.0

    fc = camera.filter_chain("static", 3.0, 1080, 1920, track_x=(u0, u1))
    assert "format=yuv444p" in fc
    assert "exact=1" in fc
    assert "format=yuv420p" in fc
