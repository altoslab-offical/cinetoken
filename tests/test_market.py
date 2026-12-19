import json

from cinetoken import market as mk


def test_view_text_forms():
    assert mk.parse_views("Ray Finds Out She's Chinese! 💀, 20 thousand views - play Short") == 20000
    assert mk.parse_views("1.2M views") == 1200000
    assert mk.parse_views("1,234 views") == 1234
    assert mk.parse_views("3.4 million views - play Short") == 3400000
    assert mk.parse_views("no title here") is None


def _page(items):
    d = {"x": [{"shortsLockupViewModel": {"accessibilityText": f"{t}, {v} - play Short",
                                            "overlayMetadata": {"primaryText": {"content": t}},
                                            "onTap": {"innertubeCommand": {"reelWatchEndpoint": {"videoId": i}}}}} for i, t, v in items]}
    return f"<script>var ytInitialData = {json.dumps(d)};</script>"


def test_page_parse_and_lift_skip_the_newest():
    items = [(f"id{k}", f"T{k}", f"{(k + 1) * 1000} views") for k in range(14)]
    rows = mk.with_lift(mk.parse_shorts_page(_page(items)))
    assert len(rows) == 11 and rows[0]["id"] == "id3"                      # 3 newest are still climbing
    med = sorted(r["views"] for r in rows)[5]
    assert next(r for r in rows if r["views"] == med)["lift"] == 1.0


def test_title_features():
    f = mk.title_features("Ray Finds Out She's Chinese! 💀")
    assert f["name_first"] and f["exclaim"] and f["emoji"] == 1 and not f["has_number"]


def test_pick_caps_per_channel_and_filters_titles():
    rows = lambda h, base: [{"id": f"{h}{k}", "title": ("GTA 6 " if k % 2 else "Other game ") + str(k),
                             "views": 5000, "lift": base + k} for k in range(6)]
    data = {"g": {"@a": rows("a", 2), "@b": rows("b", 3)}}
    hits, _ = mk.pick(data, "g", n=8)
    assert sum(h["channel"] == "@a" for h in hits) == 2 and sum(h["channel"] == "@b" for h in hits) == 2
    hits, _ = mk.pick(data, "g", n=8, match="gta")
    assert hits and all("GTA" in h["title"] for h in hits)


def test_profile_median_resists_one_outlier(tmp_path, monkeypatch):
    from cinetoken import bench, project
    monkeypatch.setattr(project, "home", lambda: tmp_path)
    ms = [{"first_cut": v} for v in (1.0, 2.0, 2.5, 3.0, 24.0)]
    prof = bench.load_profile(bench.save_profile("t", ms, []).stem)
    r = prof["metrics"]["first_cut"]
    assert r["p50"] == 2.5 and r["mean"] > 6
    assert bench.target("first_cut", r)[1] < 4          # ceiling from the median, not the 6.5 s mean
    assert bench.center({"mean": 3.0}) == 3.0          # old profiles without p50 still work
