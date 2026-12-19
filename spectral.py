"""Spatial DCT expansion for rectified-flow Euler trajectories."""

import math

import torch
from tqdm.auto import trange

from .settings import schedule


def layout(shape, steps, settings, alignment):
    scales, transitions = schedule(settings)
    starts = [0] + [min(steps - 1, round(x * steps)) for x in transitions]
    result = []
    for i in range(steps):
        scale = scales[max(j for j, start in enumerate(starts) if i >= start)]
        result.append(
            tuple(
                min(
                    n,
                    alignment
                    * max(
                        math.ceil(settings["min_side"] / alignment),
                        round(n * scale / alignment),
                    ),
                )
                for n in shape[-2:]
            )
        )
    return result


def unpack(x):
    # Channel order is [channel, dy, dx], unlike pixel_shuffle with other pack orders.
    b, c, *rest, h, w = x.shape
    z = x.reshape(b, c // 4, 2, 2, -1, h, w).permute(0, 1, 4, 5, 2, 6, 3)
    return z.reshape(b, c // 4, *rest, 2 * h, 2 * w)


def pack(x):
    b, c, *rest, h, w = x.shape
    z = x.reshape(b, c, -1, h // 2, 2, w // 2, 2).permute(0, 1, 4, 6, 2, 3, 5)
    return z.reshape(b, c * 4, *rest, h // 2, w // 2)


class Spectrum:
    def __init__(self, noise, packed):
        self.packed = packed
        self.bases = {}
        self.initial = self.forward(noise)

    def basis(self, n):
        if n not in self.bases:
            v = torch.arange(n, device=self.device, dtype=torch.float32)
            m = torch.cos((math.pi / n) * v[:, None] * (v[None, :] + 0.5)) * math.sqrt(
                2 / n
            )
            m[0] *= math.sqrt(0.5)
            self.bases[n] = m
        return self.bases[n]

    def forward(self, x):
        self.device = x.device
        z = (unpack(x) if self.packed else x).float()
        return self.basis(z.size(-2)) @ z @ self.basis(z.size(-1)).T

    def expand(self, x, hw, sigma):
        h, w = (v * (2 if self.packed else 1) for v in hw)
        bands = self.initial[..., :h, :w] * sigma
        if x is not None:
            low = self.forward(x)
            bands[..., : low.size(-2), : low.size(-1)] = low
        y = self.basis(h).T @ bands @ self.basis(w)
        return pack(y) if self.packed else y


def euler(grids, packed, correction):
    def sample(model, x, sigmas, extra_args=None, callback=None, disable=None):
        spectrum = Spectrum(x, packed)
        ones = x.new_ones([x.size(0)])
        dtype = x.dtype
        for i in trange(len(grids), disable=disable):
            t = sigmas[i]
            if i == 0:
                x = spectrum.expand(None, grids[i], 1).to(dtype)
            elif grids[i] != grids[i - 1]:
                ratio = math.sqrt(math.prod(grids[i]) / math.prod(grids[i - 1]))
                gain = ratio / (1 + (ratio - 1) * t) if correction else 1
                x = (spectrum.expand(x, grids[i], t) * gain).to(dtype)
                t = t * gain
            clean = model(x, t * ones, **(extra_args or {}))
            if callback:
                callback(
                    {
                        "x": x,
                        "i": i,
                        "sigma": sigmas[i],
                        "sigma_hat": t,
                        "denoised": clean,
                    }
                )
            x = x + (x - clean) / t * (sigmas[i + 1] - t)
        return x

    return sample
