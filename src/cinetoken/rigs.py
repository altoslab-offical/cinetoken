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
    # Genre-customized modern rigs (Walter Murch / Bruce Block / Bordwell pacing & color grammar)
    "imax_scifi_epic": Rig(
        "imax_scifi_epic",
        Grade(wb=(0.98, 1.0, 1.03), contrast=0.26, lift=0.008, shoulder=0.48, saturation=0.90,
              shadow_tint=(-0.012, 0.002, 0.022), highlight_tint=(0.022, 0.010, -0.016)),
        grain=0.04, bgm_gain_db=-17.0, carve_db=9.0, sfx_per_min=11, asl=3.8, max_hold=6.5, hook_asl=2.4,
        cv_min=0.3, vignette=0.18, theme="imax_gold", extra={"vo_run_max": 25.0, "line_every": (3, 5)},
    ),
    "a24_folk_horror": Rig(
        "a24_folk_horror",
        Grade(wb=(1.02, 0.99, 0.93), exposure=-0.02, contrast=0.30, lift=0.028, shoulder=0.40, saturation=0.78,
              shadow_tint=(-0.006, 0.006, 0.010), highlight_tint=(0.028, 0.010, -0.022)),
        grain=0.11, bgm_gain_db=-18.0, carve_db=9.0, sfx_per_min=10, asl=4.1, max_hold=6.5, hook_asl=2.6,
        cv_min=0.35, vignette=0.42, theme="horror_crimson", extra={"vo_run_max": 25.0, "line_every": (3, 5)},
    ),
    "blockbuster_kinetic": Rig(
        "blockbuster_kinetic",
        Grade(wb=(0.985, 1.0, 1.02), contrast=0.32, lift=0.004, shoulder=0.35, saturation=0.98,
              shadow_tint=(-0.016, 0.004, 0.024), highlight_tint=(0.020, 0.006, -0.014)),
        grain=0.03, bgm_gain_db=-16.0, carve_db=9.0, sfx_per_min=16, asl=2.6, max_hold=5.0, hook_asl=1.8,
        cv_min=0.35, vignette=0.14, theme="kinetic_steel", extra={"vo_run_max": 22.0, "line_every": (2, 4)},
    ),
    "satire_clinical": Rig(
        "satire_clinical",
        Grade(wb=(0.97, 1.01, 1.03), exposure=0.01, contrast=0.22, lift=0.012, shoulder=0.32, saturation=0.84,
              shadow_tint=(-0.010, 0.008, 0.014), highlight_tint=(0.006, 0.008, -0.006)),
        grain=0.04, bgm_gain_db=-17.0, carve_db=9.0, sfx_per_min=12, asl=3.3, max_hold=6.0, hook_asl=2.3,
        cv_min=0.3, vignette=0.12, theme="clinical_cyan", extra={"vo_run_max": 25.0, "line_every": (3, 5)},
    ),
    "neo_noir_mystery": Rig(
        "neo_noir_mystery",
        Grade(wb=(0.97, 1.005, 1.02), exposure=-0.03, contrast=0.36, lift=0.008, shoulder=0.32, saturation=0.72,
              shadow_tint=(-0.014, 0.010, 0.016), highlight_tint=(0.016, 0.006, -0.014)),
        grain=0.10, bgm_gain_db=-18.0, carve_db=9.0, sfx_per_min=12, asl=3.2, max_hold=6.0, hook_asl=2.2,
        cv_min=0.32, vignette=0.46, theme="noir_amber", extra={"vo_run_max": 25.0, "line_every": (3, 5)},
    ),
    # Decade / era visual emulation rigs (1970s - 2020s)
    "era_1970s_celluloid": Rig(
        "era_1970s_celluloid",
        Grade(wb=(1.05, 1.0, 0.91), contrast=0.20, lift=0.035, shoulder=0.52, saturation=0.86,
              shadow_tint=(0.010, 0.006, -0.008), highlight_tint=(0.030, 0.014, -0.024)),
        grain=0.14, bgm_gain_db=-18.0, carve_db=8.5, sfx_per_min=8, asl=4.4, max_hold=6.5, hook_asl=3.0,
        cv_min=0.3, vignette=0.30, theme="vintage_sepia", extra={"vo_run_max": 25.0},
    ),
    "era_1980s_neon": Rig(
        "era_1980s_neon",
        Grade(wb=(0.94, 0.99, 1.08), contrast=0.30, lift=0.008, shoulder=0.35, saturation=1.18,
              shadow_tint=(-0.024, 0.022, 0.048), highlight_tint=(0.045, -0.015, 0.032)),
        grain=0.09, bgm_gain_db=-16.5, carve_db=9.0, sfx_per_min=13, asl=3.0, max_hold=5.5, hook_asl=2.2,
        cv_min=0.32, vignette=0.26, theme="neon_80s", extra={"vo_run_max": 25.0},
    ),
    "era_1990s_bleach": Rig(
        "era_1990s_bleach",
        Grade(wb=(0.97, 1.01, 1.00), exposure=0.08, contrast=0.34, lift=0.018, shoulder=0.32, saturation=0.62,
              shadow_tint=(-0.012, 0.014, 0.008), highlight_tint=(0.015, 0.015, -0.008)),
        grain=0.11, bgm_gain_db=-17.0, carve_db=9.0, sfx_per_min=12, asl=2.9, max_hold=5.5, hook_asl=2.1,
        cv_min=0.34, vignette=0.34, theme="bleach_90s", extra={"vo_run_max": 25.0},
    ),
    "era_2000s_digital": Rig(
        "era_2000s_digital",
        Grade(wb=(0.95, 1.0, 1.06), contrast=0.28, lift=0.006, shoulder=0.30, saturation=0.88,
              shadow_tint=(-0.018, 0.002, 0.026), highlight_tint=(0.004, 0.006, 0.008)),
        grain=0.03, bgm_gain_db=-16.5, carve_db=9.0, sfx_per_min=13, asl=3.0, max_hold=5.5, hook_asl=2.1,
        cv_min=0.32, vignette=0.22, theme="steel_00s", extra={"vo_run_max": 25.0},
    ),
    "era_2020s_anamorphic": Rig(
        "era_2020s_anamorphic",
        Grade(wb=(0.995, 1.0, 1.01), contrast=0.24, lift=0.004, shoulder=0.50, saturation=0.96,
              shadow_tint=(-0.008, 0.002, 0.014), highlight_tint=(0.014, 0.006, -0.010)),
        grain=0.025, bgm_gain_db=-16.5, carve_db=9.0, sfx_per_min=14, asl=3.1, max_hold=5.5, hook_asl=2.0,
        cv_min=0.3, vignette=0.16, theme="imax_gold", extra={"vo_run_max": 25.0},
    ),
    "ironframe_science": Rig(
        "ironframe_science",
        Grade(wb=(0.98, 1.0, 1.03), contrast=0.18, lift=0.005, shoulder=0.30, saturation=1.08,
              shadow_tint=(-0.010, 0.004, 0.018), highlight_tint=(0.0, 0.006, 0.010)),
        grain=0.015, bgm_gain_db=-19.0, carve_db=9.0, sfx_per_min=10, asl=4.2, max_hold=7.0, hook_asl=2.8,
        cv_min=0.3, vignette=0.12, theme="ironframe_cyan",
    ),
    "streamer_comedy": Rig(
        "streamer_comedy",
        Grade(wb=(1.01, 1.0, 0.98), contrast=0.14, lift=0.01, shoulder=0.22, saturation=1.18,
              shadow_tint=(-0.006, -0.004, 0.014), highlight_tint=(0.016, 0.012, -0.008)),
        grain=0.0, bgm_gain_db=-18.0, carve_db=9.5, sfx_per_min=18, asl=2.6, max_hold=5.5, hook_asl=1.8,
        cv_min=0.32, vignette=0.06, theme="streamer_chaos", extra={"vo_run_max": 25.0, "line_every": (2, 4)},
    ),
    "framevault_essay_v2": Rig(
        "framevault_essay_v2",
        Grade(wb=(0.992, 1.0, 1.012), contrast=0.14, lift=0.016, shoulder=0.44, saturation=0.92,
              shadow_tint=(-0.004, 0.002, 0.008), highlight_tint=(0.012, 0.005, -0.008)),
        grain=0.030, bgm_gain_db=-17.0, carve_db=9.5, sfx_per_min=10, asl=3.8, max_hold=6.5, hook_asl=2.3,
        cv_min=0.30, vignette=0.07, theme="imax_gold", extra={"vo_run_max": 24.0, "line_every": (3, 5)},
    ),
    "shade_on_essay_v2": Rig(
        "shade_on_essay_v2",
        Grade(wb=(0.992, 1.0, 1.012), contrast=0.14, lift=0.016, shoulder=0.44, saturation=0.92,
              shadow_tint=(-0.004, 0.002, 0.008), highlight_tint=(0.012, 0.005, -0.008)),
        grain=0.030, bgm_gain_db=-17.0, carve_db=9.5, sfx_per_min=10, asl=3.8, max_hold=6.5, hook_asl=2.3,
        cv_min=0.30, vignette=0.07, theme="imax_gold", extra={"vo_run_max": 24.0, "line_every": (3, 5)},
    ),
    "framevault_trailer_short": Rig(
        "framevault_trailer_short",
        Grade(wb=(0.988, 1.0, 1.020), contrast=0.30, lift=0.004, shoulder=0.38, saturation=0.94,
              shadow_tint=(-0.012, 0.003, 0.020), highlight_tint=(0.018, 0.007, -0.012)),
        grain=0.025, bgm_gain_db=-15.5, carve_db=9.5, sfx_per_min=20, asl=1.8, max_hold=4.0, hook_asl=1.4,
        cv_min=0.32, vignette=0.16, theme="imax_gold", extra={"vo_run_max": 12.0, "line_every": (1, 3)},
    ),
    "shade_on_trailer_short": Rig(
        "shade_on_trailer_short",
        Grade(wb=(0.988, 1.0, 1.020), contrast=0.30, lift=0.004, shoulder=0.38, saturation=0.94,
              shadow_tint=(-0.012, 0.003, 0.020), highlight_tint=(0.018, 0.007, -0.012)),
        grain=0.025, bgm_gain_db=-15.5, carve_db=9.5, sfx_per_min=20, asl=1.8, max_hold=4.0, hook_asl=1.4,
        cv_min=0.32, vignette=0.16, theme="imax_gold", extra={"vo_run_max": 12.0, "line_every": (1, 3)},
    ),
    "framevault_marvel_v3": Rig(
        "framevault_marvel_v3",
        Grade(wb=(0.996, 1.0, 1.004), contrast=0.05, lift=0.005, shoulder=0.22, saturation=0.98,
              shadow_tint=(0.0, 0.0, 0.003), highlight_tint=(0.0, 0.0, 0.0)),
        grain=0.0, bgm_gain_db=-16.0, carve_db=9.5, sfx_per_min=14, asl=3.2, max_hold=5.5, hook_asl=2.0,
        cv_min=0.30, vignette=0.06, theme="imax_gold", extra={"vo_run_max": 24.0, "line_every": (2, 4)},
    ),
    "shade_on_marvel_v3": Rig(
        "shade_on_marvel_v3",
        Grade(wb=(0.996, 1.0, 1.004), contrast=0.05, lift=0.005, shoulder=0.22, saturation=0.98,
              shadow_tint=(0.0, 0.0, 0.003), highlight_tint=(0.0, 0.0, 0.0)),
        grain=0.0, bgm_gain_db=-16.0, carve_db=9.5, sfx_per_min=14, asl=3.2, max_hold=5.5, hook_asl=2.0,
        cv_min=0.30, vignette=0.06, theme="imax_gold", extra={"vo_run_max": 24.0, "line_every": (2, 4)},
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
