"""Workflow-portable settings. No paths, downloads or executable expressions."""

import json
import math

FAMILIES = ["auto", "moss_image", "flux", "flux2", "wan2.1", "qwen_image", "generic"]
DEFAULT = {
    "architecture": "auto",
    "progressive": True,
    "scales": "0.5,0.75,1",
    "transitions": "0.3,0.6",
    "correction": True,
    "min_side": 16,
    "cfg_cache": True,
    "cfg_interval": 2,
    "features": True,
    "leading": 2,
    "trailing": 2,
    "reuse": 1,
    "fresh_start": 2,
    "fresh_end": 3,
    "fallback": "warn",
    "statistics": True,
}
FAST = {"scales": "0.375,0.5625,0.75,1", "transitions": "0.4,0.633333,0.8"}
PRESETS = {
    "Balanced": DEFAULT,
    "Quality": dict(DEFAULT, features=False, fresh_end=6, fresh_start=3),
    "Fast": dict(DEFAULT, **FAST, cfg_interval=3, fresh_end=1),
    "Extreme": dict(
        DEFAULT, **FAST, cfg_interval=4, reuse=2, fresh_start=1, fresh_end=1
    ),
}
RANGES = {
    "min_side": (2, 256),
    "cfg_interval": (2, 32),
    "leading": (1, 64),
    "trailing": (1, 64),
    "reuse": (1, 16),
    "fresh_start": (1, 64),
    "fresh_end": (1, 64),
}


def parse(overrides, preset_json=""):
    values = dict(DEFAULT, **overrides)
    if preset_json.strip():
        if len(preset_json) > 4096:
            raise ValueError("DeusSPEED preset exceeds 4096 characters")
        obj = json.loads(preset_json)
        if not isinstance(obj, dict):
            raise ValueError("Expected a JSON object")
        values.update(obj)
    if set(values) != set(DEFAULT):
        raise ValueError(
            "Unexpected DeusSPEED settings: " + str(set(values) - set(DEFAULT))
        )
    for key, value in values.items():
        if type(value) is not type(DEFAULT[key]):
            raise ValueError("Wrong type for " + key)
        if key in RANGES and not RANGES[key][0] <= value <= RANGES[key][1]:
            raise ValueError(f"{key} outside {RANGES[key]}")
    if values["architecture"] not in FAMILIES or values["fallback"] not in (
        "warn",
        "error",
    ):
        raise ValueError("Invalid architecture or fallback")
    scales, times = schedule(values)
    for seq in (scales, times):
        if any(not math.isfinite(x) or not 0 < x <= 1 for x in seq) or seq != sorted(
            set(seq)
        ):
            raise ValueError("Use strictly increasing fractions in (0, 1]")
    if (
        not 2 <= len(scales) <= 8
        or scales[-1] != 1
        or len(times) != len(scales) - 1
        or times[-1] >= 1
    ):
        raise ValueError("Use 2–8 scales ending at 1 and one fewer transition below 1")
    return values


def schedule(p):
    return [[float(x) for x in p[k].split(",")] for k in ("scales", "transitions")]
