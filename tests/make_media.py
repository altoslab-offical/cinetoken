"""Synthesize a small, realistic media folder for end-to-end tests (macOS `say` for speech).

host.mp4  talking-head stand-in: moving test pattern + Mandarin (zh_TW) speech with pauses
city.mp4  b-roll with 3 hard scene changes, no audio
doc.png   still image (portrait, exercises cover-crop)
bed.wav   music bed
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT = (
    "大家好，今天我們來談談利率。[[slnc 700]]"
    "聯準會在上一季維持利率不變。[[slnc 650]]"
    "但是市場對通膨的預期正在改變。[[slnc 800]]"
    "很多投資人開始把資金轉向債券。[[slnc 600]]"
    "這背後其實藏著一個很少人注意的風險。[[slnc 900]]"
    "我們接下來一個一個拆解。"
)
VOICE = "Flo (中文（台灣）)"


def ff(*args: str) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def make(out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    if (out / "host.mp4").exists():
        return out
    if not shutil.which("say"):
        raise RuntimeError("macOS `say` is required to synthesize speech")
    aiff = out / "speech.aiff"
    subprocess.run(["say", "-v", VOICE, "-o", str(aiff), SCRIPT], check=True)
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(aiff)], capture_output=True, text=True, check=True).stdout)
    total = dur + 1.5
    ff("-f", "lavfi", "-i", f"testsrc2=s=1920x1080:r=30:d={total}", "-i", str(aiff),
       "-filter_complex", "[1:a]adelay=800:all=1,apad[a]", "-map", "0:v", "-map", "[a]", "-t", f"{total}",
       "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-colorspace", "bt709",
       "-color_primaries", "bt709", "-color_trc", "bt709", "-c:a", "aac", "-b:a", "192k", str(out / "host.mp4"))
    aiff.unlink()
    ff("-f", "lavfi", "-i", "mandelbrot=s=1280x720:r=30", "-f", "lavfi", "-i", "life=s=1280x720:r=30:mold=10:ratio=0.2:death_color=#203040:life_color=#e0c070",
       "-f", "lavfi", "-i", "cellauto=s=1280x720:r=30:rule=110",
       "-filter_complex", "[0]trim=0:4,setpts=PTS-STARTPTS,format=yuv420p[a];[1]trim=0:5,setpts=PTS-STARTPTS,scale=1280:720,format=yuv420p[b];[2]trim=0:3,setpts=PTS-STARTPTS,scale=1280:720,format=yuv420p[c];[a][b][c]concat=n=3:v=1:a=0[v]",
       "-map", "[v]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", str(out / "city.mp4"))
    ff("-f", "lavfi", "-i", "colorchart=patch_size=100x100:preset=reference", "-frames:v", "1", "-vf", "scale=600:800", str(out / "doc.png"))
    ff("-f", "lavfi", "-i", "sine=f=220:d=40", "-f", "lavfi", "-i", "sine=f=277:d=40", "-f", "lavfi", "-i", "sine=f=330:d=40",
       "-f", "lavfi", "-i", "anoisesrc=c=pink:a=0.05:d=40",
       "-filter_complex", "[0][1][2][3]amix=inputs=4:normalize=0,volume=0.25,tremolo=f=2:d=0.3,aformat=channel_layouts=stereo",
       "-ar", "48000", str(out / "bed.wav"))
    return out


if __name__ == "__main__":
    print(make(Path(sys.argv[1] if len(sys.argv) > 1 else "tests/.media")))
