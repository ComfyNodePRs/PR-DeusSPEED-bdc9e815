"""ComfyUI integration. All mutable state is owned by a single sampling call."""

import copy
import logging

import torch

from .spectral import euler, layout

LOG = logging.getLogger("DeusSPEED")
HOOK = "sampler_calc_cond_batch_function"
STACKS = {
    "moss_image": ("layers", "single_block", ("img",)),
    "flux": ("single_blocks", "single_block", ("img",)),
    "flux2": ("single_blocks", "single_block", ("img",)),
    "qwen_image": ("transformer_blocks", "double_block", ("img", "txt")),
    "wan2.1": ("blocks", "double_block", ("img",)),
}


def warn(p, reason):
    if p["fallback"] == "error":
        raise ValueError("DeusSPEED: " + reason)
    LOG.warning("DeusSPEED: %s", reason)


class Run:
    def __init__(self, p, steps):
        self.p, self.steps = p, steps
        self.i = self.local = -1
        self.shape = self.delta = None
        self.cache = {}
        self.cfg_skips = self.block_skips = 0
        self.grids = []

    def advance(self, shape):
        self.i += 1
        if shape != self.shape:
            self.shape, self.local, self.delta = shape, -1, None
            self.cache.clear()
            self.grids.append(tuple(shape[-2:]))
        self.local += 1
        self.protected = (
            self.local < self.p["fresh_start"]
            or self.i >= self.steps - self.p["fresh_end"]
        )
        self.hit = (
            not self.protected
            and (self.local - self.p["fresh_start"] + 1) % (self.p["reuse"] + 1) != 0
        )

    def calc(self, args):
        from comfy.samplers import calc_cond_batch

        x, sigma = args["input"], args["sigma"]
        self.advance(x.shape)
        conds = args["conds"]
        use_cfg = self.p["cfg_cache"] and len(conds) == 2 and conds[1] is not None
        skip = (
            use_cfg
            and not self.protected
            and self.delta is not None
            and (self.local - self.p["fresh_start"] + 1) % self.p["cfg_interval"] != 0
        )
        selected = [conds[0], None] if skip else conds
        out = calc_cond_batch(args["model"], selected, x, sigma, args["model_options"])
        if use_cfg:
            # Comfy gives denoised x0 estimates. Cache the difference per unit sigma.
            t = sigma.reshape(-1, *([1] * (x.ndim - 1)))
            if skip:
                self.cfg_skips += 1
                return [out[0], out[0] - self.delta * t]
            self.delta = (out[0] - out[1]) / t.clamp_min(1e-8)
        return out

    def patch(self, network, family, opts):
        spec = STACKS.get(family)
        if not spec or not hasattr(network, spec[0]):
            return warn(self.p, "no compatible feature stack, disabling feature reuse")
        attr, kind, keys = spec
        start = self.p["leading"]
        end = len(getattr(network, attr)) - self.p["trailing"]
        if end <= start:
            return warn(
                self.p, "protected blocks cover this stack, disabling feature reuse"
            )
        replacements = {}
        for i in range(start, end):
            replacements[kind, i] = self.block(i, start, end, keys)
        opts["patches_replace"] = {
            **opts.get("patches_replace", {}),
            "dit": replacements,
        }

    def block(self, i, start, end, keys):
        def replace(args, extra):
            o = args["transformer_options"]
            # Negative and positive can be batched together or evaluated separately.
            key = (
                tuple(o.get("cond_or_uncond", ())),
                tuple(o.get("uuids", ())),
                tuple((args[k].shape, args[k].dtype, args[k].device) for k in keys),
            )
            if i == start:
                self.reuse = self.hit and key in self.cache
                if not self.reuse:
                    self.anchor = {k: args[k].clone() for k in keys}
            if self.reuse:
                self.block_skips += 1
                if i == start:
                    return {k: args[k] + self.cache[key][k] for k in keys}
                return {k: args[k] for k in keys}
            result = extra["original_block"](args)
            if i == end - 1:
                self.cache[key] = {k: result[k] - self.anchor[k] for k in keys}
                self.anchor = None
            return result

        return replace


def incompatible(guider, options, mask):
    if mask is not None or options.get("context_handler") or options.get("multigpu"):
        return True
    if any(
        options.get(k)
        for k in (
            HOOK,
            "sampler_cfg_function",
            "sampler_pre_cfg_function",
            "sampler_post_cfg_function",
        )
    ):
        return True
    tr = options.get("transformer_options", {})
    if tr.get("patches_replace", {}).get("dit") or any(
        k in tr for k in ("easycache", "teacache")
    ):
        return True
    for branch in guider.conds.values():
        if not branch:
            continue
        if len(branch) != 1:
            return True
        c = branch[0]
        if any(
            c.get(k) is not None
            for k in (
                "area",
                "mask",
                "control",
                "hooks",
                "gligen",
                "timestep_start",
                "timestep_end",
                "reference_latents",
            )
        ):
            return True
        if set(c.get("model_conds", {})) & {
            "ref_kv",
            "ref_latents",
            "c_concat",
            "concat_latent_image",
        }:
            return True
    return False


def wrapper(p):
    def execute(executor, *args, **kwargs):
        from comfy import samplers
        from comfy.k_diffusion import sampling
        from comfy.model_sampling import CONST

        def bypass(reason):
            warn(p, reason + " — using original sampling")
            return executor(*args, **kwargs)

        if len(args) != 8 or kwargs or len(executor.wrappers) != 1:
            return bypass("unsupported sampler wrapper combination")
        guider, sigmas, extra, callback, noise, latent, mask, disable = args
        sampler = executor.class_obj
        fn = getattr(sampler, "sampler_function", None)
        if type(sampler) is not samplers.KSAMPLER or fn not in (
            sampling.sample_euler,
            sampling.sample_euler_ancestral,
            sampling.sample_dpmpp_2m,
        ):
            return bypass("requires Euler, Euler ancestral or DPM++ 2M")
        if type(guider) is not samplers.CFGGuider or noise.ndim not in (4, 5):
            return bypass("unsupported guider or latent")
        options = extra["model_options"].copy()
        if incompatible(guider, options, mask):
            return bypass("complex conditioning or conflicting hooks")
        steps = len(sigmas) - 1
        if steps <= p["fresh_start"] + p["fresh_end"]:
            return bypass("too few steps for this profile")
        model = guider.inner_model
        family = getattr(model.model_config, "unet_config", {}).get(
            "image_model", "generic"
        )
        if p["architecture"] != "auto":
            family = p["architecture"]
        run = Run(p, steps)
        tr = options["transformer_options"] = options.get(
            "transformer_options", {}
        ).copy()
        if p["features"]:
            run.patch(model.diffusion_model, family, tr)
        options[HOOK] = run.calc
        inner_args = (
            guider,
            sigmas,
            dict(extra, model_options=options),
            callback,
            noise,
            latent,
            mask,
            disable,
        )
        target = executor
        if p["progressive"]:
            packed = family in ("moss_image", "flux2")
            align = 1 if packed else 2
            ms = model.model_sampling
            allowed = (
                family in STACKS
                and fn is sampling.sample_euler
                and not sampler.extra_options
                and isinstance(ms, CONST)
                and abs(float(sigmas[0]) - 1) < 1e-5
                and float(sigmas[-1]) == 0
                and bool((sigmas[:-1] > sigmas[1:]).all())
                and (latent is None or not bool(torch.count_nonzero(latent)))
                and all(n % align == 0 for n in noise.shape[-2:])
                and (not packed or noise.size(1) == 128)
            )
            if allowed:
                grids = layout(noise.shape, steps, p, align)
                if grids[0] != grids[-1]:
                    local = copy.copy(sampler)
                    local.sampler_function = euler(grids, packed, p["correction"])
                    target = local.sample
                else:
                    warn(p, "latent already at minimum size, using full resolution")
            else:
                warn(
                    p,
                    "progression requires compatible empty full-denoise flow latent and plain Euler, using full resolution",
                )
        result = target(*inner_args)
        if p["statistics"]:
            LOG.info(
                "DeusSPEED | %s | grids %s | %d/%d negative passes and %d block calls skipped",
                family,
                run.grids,
                run.cfg_skips,
                steps,
                run.block_skips,
            )
        return result

    return execute
