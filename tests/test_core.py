"""Run from the package directory with python -m unittest discover -s tests."""

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("deusspeed_test", ROOT / "__init__.py")
pkg = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pkg
spec.loader.exec_module(pkg)
sp = sys.modules[spec.name + ".spectral"]


class Core(unittest.TestCase):
    def test_presets(self):
        for name, settings in pkg.PRESETS.items():
            self.assertEqual(
                pkg.parse({}, (ROOT / "presets" / (name + ".json")).read_text()),
                settings,
            )
        for bad in (
            '{"reuse":0}',
            '{"features":1}',
            '{"bad":1}',
            "[]",
            '{"scales":"NaN,0.8,1"}',
            '{"transitions":"0.8,0.6"}',
        ):
            with self.assertRaises(ValueError):
                pkg.parse({}, bad)
        self.assertIsNone(pkg.Basic().apply(None, enabled=False)[0])

    def test_expansion(self):
        for shape in ((1, 128, 8, 12), (2, 4, 3, 8, 12)):
            x = torch.randn(shape)
            self.assertTrue(torch.equal(x, sp.pack(sp.unpack(x))))
            for packed in (True, False):
                s = sp.Spectrum(x, packed)
                lo = s.expand(None, (4, 6), 1)
                torch.testing.assert_close(
                    s.expand(lo, (8, 12), 1), x, atol=2e-5, rtol=1e-4
                )

    def test_euler(self):
        sigmas = torch.linspace(1, 0, 13)
        for shape in ((1, 128, 32, 48), (1, 4, 3, 32, 48)):
            grids = sp.layout(shape, 12, pkg.DEFAULT, 2)
            visits = []

            def model(x, t, visits=visits):
                visits.append(tuple(x.shape[-2:]))
                return x

            y = sp.euler(grids, shape[1] == 128, True)(
                model, torch.randn(shape), sigmas, disable=True
            )
            self.assertEqual(visits, grids)
            self.assertEqual(tuple(y.shape), shape)
            self.assertTrue(torch.isfinite(y).all())

    def test_features(self):
        for family, (attr, kind, keys) in pkg.engine.STACKS.items():
            run = pkg.engine.Run(pkg.DEFAULT, 12)
            opts = {}
            run.patch(SimpleNamespace(**{attr: range(8)}), family, opts)

            def call(branch, keys=keys, opts=opts, kind=kind):
                data = {k: torch.zeros(2) for k in keys}
                for i in range(2, 6):

                    def op(a):
                        return {k: a[k] + 1 + branch for k in keys}

                    data = opts["patches_replace"]["dit"][kind, i](
                        dict(data, transformer_options={"cond_or_uncond": [branch]}),
                        {"original_block": op},
                    )
                return data["img"][0].item()

            for _ in range(3):
                run.advance((1, 4, 32, 32))
                self.assertEqual((call(0), call(1)), (4, 8))
            self.assertEqual(run.block_skips, 8)
            run.advance((1, 4, 64, 64))
            self.assertFalse(run.cache)
            self.assertFalse(run.hit)

    def test_guidance(self):
        from unittest.mock import patch

        run = pkg.engine.Run(pkg.DEFAULT, 8)

        def fake(model, branches, x, t, options):
            return [x + 2 * t, x - t if branches[1] is not None else x]

        with patch.dict(
            sys.modules, {"comfy.samplers": SimpleNamespace(calc_cond_batch=fake)}
        ):
            for i in range(8):
                x = torch.ones(1, 4, 2, 2)
                t = torch.tensor([1 - i / 8])
                a, b = run.calc(
                    {
                        "model": None,
                        "input": x,
                        "sigma": t,
                        "conds": [1, 2],
                        "model_options": {},
                    }
                )
                torch.testing.assert_close(a - b, torch.ones_like(x) * 3 * t)
        self.assertEqual(run.cfg_skips, 2)

    def test_fallback(self):
        g = SimpleNamespace(conds={"positive": [{}]})
        self.assertFalse(pkg.engine.incompatible(g, {}, None))
        self.assertTrue(pkg.engine.incompatible(g, {}, True))
        self.assertTrue(
            pkg.engine.incompatible(g, {"sampler_cfg_function": True}, None)
        )
        g.conds["positive"] = [{"reference_latents": [1]}]
        self.assertTrue(pkg.engine.incompatible(g, {}, None))
        with self.assertRaises(ValueError):
            pkg.engine.warn({"fallback": "error"}, "invalid")

    def test_graphs(self):
        for f in (ROOT / "example_workflows").glob("*.json"):
            graph = json.loads(f.read_text())
            nodes = {n["id"]: n for n in graph["nodes"]}
            for lid, src, a, dst, b, kind in graph["links"]:
                self.assertIn(lid, nodes[src]["outputs"][a]["links"])
                self.assertEqual(
                    nodes[dst]["inputs"][b],
                    dict(nodes[dst]["inputs"][b], link=lid, type=kind),
                )
            node = nodes[4]
            self.assertIn(node["type"], pkg.NODE_CLASS_MAPPINGS)
            if node["type"] == "DeusSPEEDAdvanced":
                self.assertEqual(
                    node["widgets_values"], list(pkg.DEFAULT.values()) + [""]
                )


if __name__ == "__main__":
    unittest.main()
