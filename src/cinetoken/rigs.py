"""Director rigs: one `rig:` line expands into grade, grain, pacing and mix settings."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Grade:
    """Parameters of the procedural LUT (see lut.py). Identity when all defaults."""

    wb: tuple[float, float, float] = (1.0, 1.0, 1.0)  # per-channel gain
    exposure: float = 0.0  # added in display space before the curve
    contrast: float = 0.0  # 0 = none, blends toward a smoothstep S-curve
    lift: float = 0.0  # raises blacks (matte)
    shoulder: float = 0.0  # 0..1 highlight roll-off strength
    saturation: float = 1.0
    shadow_tint: tuple[float, float, float] = (0.0, 0.0, 0.0)
    highlight_tint: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Rig:
    name: str
    grade: Grade
    grain: float  # 0 disables; noise strength c0s = grain*100
    bgm_gain_db: float = -16.0  # music bed level before ducking
    carve_db: float = 7.0  # target depth of the 300 Hz-3 kHz carve under speech
    sfx_per_min: int = 8  # lint W104 density ceiling
    pace: str = "tight"
    # pacing targets used by lint (learn-style writes these from reference videos)
    asl: float = 0.0  # target average shot length, 0 = no target
    max_hold: float = 6.0  # W101: longest still shot without a visual change
    hook_asl: float = 2.8  # W120: average shot length in the first 15 s
    cv_min: float = 0.25  # W102: rhythm must vary at least this much
    vignette: float = 0.0  # 0..1 strength
    room_tone_db: float = -62.0  # constant room tone under everything (dBFS RMS); -inf disables
    theme: str = "essay"  # motion-graphics theme
    extra: dict = field(default_factory=dict)


RIGS: dict[str, Rig] = {
    "identity": Rig("identity", Grade(), grain=0.0),
    "docu_cold": Rig(
        "docu_cold",
        Grade(
            wb=(0.97, 1.0, 1.04),
            contrast=0.18,
            lift=0.02,
            shoulder=0.3,
            saturation=0.82,
            shadow_tint=(-0.015, 0.0, 0.02),
            highlight_tint=(0.008, 0.0, -0.008),
        ),
        grain=0.07,
    ),
    "clean_bright": Rig(
        "clean_bright",
        Grade(exposure=0.03, contrast=0.08, saturation=1.06, shoulder=0.2),
        grain=0.0,
        bgm_gain_db=-15.0,
    ),
    "print_warm": Rig(
        "print_warm",
        Grade(
            wb=(1.04, 1.0, 0.94),
            contrast=0.22,
            lift=0.025,
            shoulder=0.45,
            saturation=0.9,
            shadow_tint=(0.0, 0.008, 0.018),
            highlight_tint=(0.025, 0.008, -0.02),
        ),
        grain=0.09,
    ),
    "fin_contrast": Rig(
        "fin_contrast",
        Grade(contrast=0.32, saturation=0.95, shoulder=0.25, shadow_tint=(-0.008, 0.0, 0.01)),
        grain=0.05,
        sfx_per_min=10,
    ),
}

RIGS.update({
    "essay_noir": Rig(
        "essay_noir",
        Grade(wb=(0.985, 1.0, 1.02), contrast=0.22, lift=0.012, shoulder=0.35, saturation=0.86,
              shadow_tint=(-0.006, 0.0, 0.012), highlight_tint=(0.006, 0.002, -0.004)),
        grain=0.09, bgm_gain_db=-18.0, carve_db=8.0, sfx_per_min=9, asl=3.6, max_hold=5.5, hook_asl=2.8,
        cv_min=0.3, vignette=0.35, theme="essay",
    ),
    "cinemastix_3a_noir": Rig(
        "cinemastix_3a_noir",
        Grade(wb=(0.99, 1.0, 1.015), contrast=0.2, lift=0.006, shoulder=0.4, saturation=0.88,
              shadow_tint=(-0.004, 0.0, 0.01), highlight_tint=(0.008, 0.003, -0.004)),
        grain=0.06, bgm_gain_db=-17.0, carve_db=9.0, sfx_per_min=14, asl=3.4, max_hold=7.0, hook_asl=2.8,
        cv_min=0.3, vignette=0.15, theme="essay", extra={"vo_run_max": 25.0, "line_every": (3, 5)},
    ),
    "essay_warm": Rig(
        "essay_warm",
        Grade(wb=(1.035, 1.0, 0.95), contrast=0.2, lift=0.02, shoulder=0.45, saturation=0.92,
              shadow_tint=(0.0, 0.006, 0.016), highlight_tint=(0.022, 0.008, -0.018)),
        grain=0.08, bgm_gain_db=-18.0, carve_db=8.0, sfx_per_min=8, asl=4.0, max_hold=5.5, cv_min=0.3,
        vignette=0.25, theme="essay",
    ),
    "thriller_dark": Rig(
        "thriller_dark",
        Grade(wb=(0.98, 1.0, 1.03), exposure=-0.02, contrast=0.34, lift=0.0, shoulder=0.3, saturation=0.8,
              shadow_tint=(-0.02, 0.004, 0.025), highlight_tint=(0.02, 0.006, -0.015)),
        grain=0.12, bgm_gain_db=-17.0, carve_db=8.0, sfx_per_min=12, asl=3.1, max_hold=5.0, hook_asl=2.4,
        cv_min=0.35, vignette=0.45, theme="thriller",
    ),
    "studio_clean": Rig(
        "studio_clean",
        Grade(exposure=0.01, contrast=0.14, saturation=1.0, shoulder=0.25),
        grain=0.0, bgm_gain_db=-17.0, sfx_per_min=8, asl=4.2, max_hold=6.0, cv_min=0.25, theme="clean",
    ),
})

PACE = {
    # pad_pre/post: breath kept around each sentence; merge_gap: source gaps shorter than
    # this stay continuous instead of being cut out.
    "tight": {"pad_pre": 0.06, "pad_post": 0.10, "merge_gap": 0.12},
    "natural": {"pad_pre": 0.12, "pad_post": 0.22, "merge_gap": 0.45},
}


# ---------------------------------------------------------------- rig files (learn-style)

def _rig_dirs():
    from .project import home

    return [home() / "rigs"]


def _load_rig_file(path) -> Rig:
    """`*.rig.toon` -> Rig. Unknown keys are kept in `extra`; grade/mix keys override the base."""
    import dataclasses

    import toon_format

    doc = toon_format.decode(path.read_text())
    base = RIGS.get(str(doc.get("base", "essay_noir")), RIGS["essay_noir"])
    grade = dataclasses.replace(base.grade, **{k: (tuple(v) if isinstance(v, list) else float(v)) for k, v in (doc.get("grade") or {}).items() if k in Grade.__dataclass_fields__})
    kw = {}
    for sect in ("pace", "mix", "look"):
        for k, v in (doc.get(sect) or {}).items():
            if k in Rig.__dataclass_fields__ and k not in ("name", "grade", "extra"):
                kw[k] = type(getattr(base, k))(v)
    return dataclasses.replace(base, name=str(doc.get("rig", path.name.split(".")[0])), grade=grade, extra=doc, **kw)


def get_rig(name: str) -> Rig:
    if name in RIGS:
        return RIGS[name]
    for d in _rig_dirs():
        p = d / f"{name}.rig.toon"
        if p.exists():
            return _load_rig_file(p)
    raise KeyError(name)


def rig_names() -> list[str]:
    names = list(RIGS)
    for d in _rig_dirs():
        if d.is_dir():
            names += sorted(p.name[: -len(".rig.toon")] for p in d.glob("*.rig.toon"))
    return names
