"""Full CLI flow on synthesized Mandarin talking-head media: ingest -> lint -> preview ->
patch (only the changed shot re-renders) -> final, with M1 acceptance checks."""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path

import pytest

from cinetoken.build import verify
from cinetoken.cli import main

pytestmark = pytest.mark.slow
HERE = Path(__file__).parent

EDIT = """v: 1
rig: docu_cold
aspect: "16:9"
bgm: m_bed|duck=carve
shots[6]{at,vis,cam,cut,mg,sfx}:
  s001,talk,push.f,hard,title:利率,_
  s002,b_city.2,pan.r,j.4,_,_
  s003,img_doc,push.s,hard,_,_
  s004,talk,punch,l.3,_,_
  s005,b_city.1,hand,hard,_,_
  s006,talk,pull.s,hard,_,_
"""


def run(capsys, *args) -> tuple[int, str]:
    code = main(list(args))
    out = capsys.readouterr()
    return code, out.out + out.err


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    import shutil
    import sys

    if not shutil.which("say"):  # the fixture's speech comes from macOS `say`; the product itself does not need it
        pytest.skip("test media needs macOS `say` for speech (Windows/Linux CI skips this end-to-end flow)")
    sys.path.insert(0, str(HERE))
    from make_media import make

    media = make(HERE / ".media")
    root = tmp_path_factory.mktemp("proj")
    return root, media


def test_full_flow(project, capsys, monkeypatch):
    root, media = project
    monkeypatch.setenv("CINETOKEN_HOME", str(root / "home"))
    monkeypatch.chdir(root)
    code, out = run(capsys, "ingest", str(media), "--model", "tiny", "--lang", "zh")
    assert code == 0, out
    manifest = (root / "manifest.toon").read_text()
    assert re.search(r"talk\[6\]\{id,dur,gap,text\}", manifest), manifest
    assert "b_city.3" in manifest and "img_doc" in manifest and "m_bed" in manifest

    edit = root / "edit.cine"
    edit.write_text(EDIT)
    code, out = run(capsys, "lint", str(edit))
    assert code == 0, out
    assert "W199" not in out and "I201" in out  # title -> hook_title is rendered now

    code, out = run(capsys, "preview", str(edit), "--verify")
    assert code == 0, out
    v = json.loads(out.split("verify: ")[1].splitlines()[0])
    assert v["frames_ok"] and abs(v["video_s"] - v["audio_s"]) < 1 / 30
    assert (root / "renders/sheets/sheet_01.png").exists()

    t0 = time.time()
    code, out = run(capsys, "patch", str(edit), "3", "s003,b_city.3,pull.f,hard,_,_")
    patch_s = time.time() - t0
    assert code == 0, out
    stats = json.loads(out.split("stats: ")[1].splitlines()[0])
    assert stats["rendered_rows"] == [3] and stats["segments_cached"] == 5
    assert patch_s < 10, patch_s

    code, out = run(capsys, "patch", str(edit), "3", "s003,b_cty,pul.f,hard,_,_")
    assert code == 1 and "pull_fast" in out  # one-line fix suggestion in canonical spelling
    assert "s003,b_city.3,pull" in edit.read_text() and "pul.f" not in edit.read_text()  # rejected patch leaves the file alone

    code, out = run(capsys, "render", str(edit), "--verify")
    assert code == 0, out
    final = root / "renders/final.mp4"
    v = verify(final, json.loads(out.split("stats: ")[1].splitlines()[0])["frames"])
    assert v["frames_ok"]
    assert abs(v["I"] + 14) <= 0.5 and v["TP"] <= -1.0, v
