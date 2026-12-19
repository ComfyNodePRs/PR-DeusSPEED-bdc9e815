"""DeusSPEED • training-free sampler acceleration."""

import json

from .engine import wrapper
from .settings import DEFAULT, FAMILIES, PRESETS, RANGES, parse


def patch(model, settings):
    from comfy.patcher_extension import WrappersMP

    result = model.clone()
    key = WrappersMP.SAMPLER_SAMPLE
    result.remove_wrappers_with_key(key, "DeusSPEED")
    result.add_wrapper_with_key(key, "DeusSPEED", wrapper(settings))
    return result


class Basic:
    CATEGORY = "DeusSPEED"
    FUNCTION = "apply"
    RETURN_TYPES = ("MODEL",)
    DESCRIPTION = "Connect before KSampler. Use Euler and a full denoise for progressive resolution."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "profile": (list(PRESETS),),
                "enabled": ("BOOLEAN", {"default": True}),
            }
        }

    def apply(self, model, profile="Balanced", enabled=True):
        return (patch(model, parse(PRESETS[profile])) if enabled else model,)


TIPS = {
    "architecture": "Auto reads the model configuration. Generic disables block and resolution adapters.",
    "scales": "Fractions of each side. End at 1.",
    "transitions": "Fractions of total steps at which to expand. One fewer than scales.",
    "correction": "Rescale latent and time at grid changes. Leave enabled for flow sampling.",
    "min_side": "Minimum spatial side in latent cells, bounded by the target.",
    "cfg_interval": "Refresh the guidance difference every N calls outside protected steps.",
    "reuse": "Maximum consecutive feature reuses before refreshing the middle blocks.",
    "fresh_start": "Fully evaluated steps at the beginning of each grid.",
    "fresh_end": "Fully evaluated steps at the end of the trajectory.",
    "leading": "Always compute this many blocks at the start of the selected stack.",
    "trailing": "Always compute this many blocks at the end of the selected stack.",
    "fallback": "Warn and disable unsupported features or stop with an error.",
}


class Advanced(Basic):
    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "preset_json")
    DESCRIPTION = "Independent optimizations. JSON overrides matching widgets. Connect the string to Show Text to share settings."

    @classmethod
    def INPUT_TYPES(cls):
        inputs = {"model": ("MODEL",)}
        for key, value in DEFAULT.items():
            options = {"default": value}
            if key in TIPS:
                options["tooltip"] = TIPS[key]
            kind = {str: "STRING", int: "INT", bool: "BOOLEAN"}[type(value)]
            if key in RANGES:
                options.update(min=RANGES[key][0], max=RANGES[key][1])
            if key == "architecture":
                kind = FAMILIES
            if key == "fallback":
                kind = ["warn", "error"]
            inputs[key] = (kind, options)
        return {
            "required": inputs,
            "optional": {
                "preset_json": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Optional JSON overrides. Clear to use only the controls.",
                    },
                )
            },
        }

    def apply(self, model, preset_json="", **widgets):
        settings = parse(widgets, preset_json)
        return patch(model, settings), json.dumps(settings, separators=(",", ":"))


NODE_CLASS_MAPPINGS = {"DeusSPEED": Basic, "DeusSPEEDAdvanced": Advanced}
NODE_DISPLAY_NAME_MAPPINGS = {
    "DeusSPEED": "DeusSPEED",
    "DeusSPEEDAdvanced": "DeusSPEED Advanced",
}
