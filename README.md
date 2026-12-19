# DeusSPEED

![DeusSPEED wordmark beside a running fox in orange, ivory and violet brushstrokes](assets/banner.png)

**Three ways to speed up a diffusion workflow. One MODEL connection.**

Start with **Balanced**. If you want to tune the trade-off yourself, **DeusSPEED Advanced** exposes the resolution schedule, guidance refresh and transformer cache independently. Both nodes take a MODEL and return a patched clone. Your original model stays available for side-by-side comparisons.

![Four watercolor illustrations from the same starting noise. The fox, fruit, and teapot change as acceleration increases.](assets/comparison.jpg)

*Native MOSS-Image SFT, Euler, simple schedule, 30 steps, CFG 5, fixed noise and conditioning. Top left is the unmodified sampler. Look at the size of the fox and count the lemons. Even with the same seed, the approximation can change a composition.*

## How much faster?

On one 1024 × 1024 MOSS-Image SFT INT8 ConvRot scene, **Balanced cut sampling time by 59%**. All profiles used 30 Euler steps, the simple schedule and CFG 5. These figures are the ratio of mean sampling times over two warmed passes in reverse order. They exclude loading, text encoding and VAE decoding.

| Profile | Speedup over standard Euler |
| --- | ---: |
| Quality | 1.76× |
| Balanced | 2.42× |
| Fast | 4.04× |
| Extreme | 5.76× |

The test used ComfyUI's native sampler with the accelerated Comfy Kitchen backend enabled. The illustration above is from an earlier run of the same scene. One seed cannot establish a quality ranking or predict speedups on other models.

## Start here

1. Extract the release so that `ComfyUI/custom_nodes/DeusSPEED/__init__.py` exists. Alternatively, use ComfyUI Manager's **Install via Git URL** with `https://github.com/MetzeVanDeus/DeusSPEED.git`, where permitted by your Manager settings.
2. Restart ComfyUI and search for **DeusSPEED**. It uses the PyTorch and tqdm dependencies already in ComfyUI. No installer, training, weights, external service or separate runtime required.
3. Insert the node after your model loader and model LoRAs, before **KSampler**. Leave the prompt, latent, VAE and seed connections alone.
4. For a first test, use an empty latent, **Euler**, **simple**, denoise **1.0**, 30 steps and **Balanced**. Use your checkpoint's usual CFG. Switch `enabled` off to compare with the original.
5. Check the ComfyUI console for the actual latent grids, skipped negative evaluations and skipped transformer block calls. Node caching can return an existing result if nothing changed. Change the seed between timing runs.

**Example workflows** • [MOSS Basic](example_workflows/MOSS-Basic.json) · [MOSS Advanced](example_workflows/MOSS-Advanced.json)

Open a workflow and select your own MOSS SFT diffusion model, compatible text encoder and Flux 2 VAE in the loaders. See the [MOSS project](https://github.com/OpenMOSS/MOSS-Image/tree/main/comfyui) for native model setup. Examples use Preview Image. The comparison above used fixed precomputed prompt embeddings to isolate sampling. The native encoder in the examples can give different images.

## Choose a profile

| Profile | Side lengths | Guidance refresh | Middle-block reuse | Fresh final steps |
| --- | --- | --- | --- | --- |
| Quality | 50%, 75%, 100% | Every 2 | Off | 6 |
| **Balanced** | 50%, 75%, 100% | Every 2 | Up to 1 step | 3 |
| Fast | 37.5%, 56.25%, 75%, 100% | Every 3 | Up to 1 step | 1 |
| Extreme | 37.5%, 56.25%, 75%, 100% | Every 4 | Up to 2 steps | 1 |

These are starting points. Use Quality for sensitive details and Extreme for initial exploration. For a clean comparison, use the original sampler with the node disabled. No profile changes the requested number of sampler updates. Cached updates use approximate predictions.

## Compatibility

| Model | Status | Feature reuse |
| --- | --- | --- |
| Native MOSS-Image SFT | Tested with ComfyUI's Python sampling path | Joint image and text stack |
| FLUX.1 and FLUX.2 | Experimental | Single-stream blocks |
| Qwen-Image | Experimental | Joint image and text updates |
| Wan 2.1 text-to-video | Experimental | Video stack, spatial expansion only |
| Other architectures | Best effort | Guidance reuse only with ordinary positive and negative branches |

Use a recent ComfyUI build with sampler wrappers. The tested revision is [3345662](https://github.com/Comfy-Org/ComfyUI/commit/3345662d7ab15b79fad722a618152b8d3d4dc7a7). Older model implementations may lack the necessary block hooks. Only MOSS has been exercised with actual weights. Experimental paths can fail or change output quality.

- **Progression** needs plain Euler and a supported rectified-flow trajectory from 1 to 0 with an empty latent. Euler ancestral and DPM++ 2M can use caching at full resolution. Other samplers bypass the node.
- **Guidance reuse** needs a negative branch. At CFG 1, ordinary ComfyUI skips it already. Distilled and very short schedules may gain little or nothing.
- **Complex workflows** with masks, controls, references, scheduled or regional conditioning, other sampler wrappers or conflicting guidance hooks can bypass acceleration. Avoid stacking with other caches. Unknown custom hooks are not guaranteed to be detected.
- **Memory** can increase from cached activations and the initial noise spectrum. Turn off feature reuse first if memory is tight. Full-size final steps still need to fit.
- **Fallback** defaults to warning and disabling unsupported paths. Strict mode raises instead. Runtime errors are surfaced, and failed generations are never silently rerun.

## Advanced controls

| Control | Effect |
| --- | --- |
| architecture | Auto reads the model configuration. Generic keeps only guidance reuse. Force a family only when the latent layout and block interface match. |
| progressive | Enables spatial spectral expansion. Turn off to isolate caching. |
| scales / transitions | Comma-separated side fractions and transition fractions of total steps. For example, `0.5,0.75,1` with `0.3,0.6` means 9, 9 and 12 steps on a 30-step trajectory. Both lists must increase. |
| min_side | Lower bound in latent cells, capped by target dimensions. Rounding can collapse adjacent stages. |
| correction | Adjust the latent and incoming flow time at each expansion. Leave on unless comparing the math. |
| cfg_cache / cfg_interval | Reuse the last guidance difference between fresh evaluations. Increase the interval for more reuse. |
| features / leading / trailing | Cache the middle stack residual. Leading and trailing counts protect blocks at the two ends of the selected stack. |
| reuse | Maximum consecutive cached feature steps. Each branch and batch layout has a separate cache. |
| fresh_start / fresh_end | Protect the first steps of **each grid** and the last steps of the entire trajectory. Increasing either is a good first response to poor lettering or fine detail. |
| fallback / statistics | Choose warn or error for compatibility checks. Print work counters at completion. |
| preset_json | Paste a [preset](presets/) or a partial JSON object. Provided keys override widgets until cleared. Connect the STRING output to a text viewer to copy the resolved settings. |

Try `{"features":false,"cfg_cache":false}` for progression alone, or `{"progressive":false,"features":false}` for guidance alone. The node never reads an arbitrary file from a workflow.

## Under the hood

The sampler starts with the low frequencies of the supplied noise. A spatial orthonormal DCT preserves the current low bands and fills new bands from the original spectrum at the current noise level. For a linear grid ratio r and flow time t, the expansion multiplies both state and incoming time by r / (1 + (r − 1)t). The next Euler target stays on the original schedule. Packed MOSS and FLUX.2 latents are unpacked before the transform. Each grid change clears the caches.

Guidance reuse stores the difference of denoised predictions divided by sigma. Feature reuse saves the change across a contiguous group of transformer blocks. On a hit, those blocks are skipped and the saved change is added to the new input. Each sampling invocation owns its caches. No weights are modified or saved.

This implementation uses fixed schedules and dense attention. It does not implement sparse attention, adaptive cache thresholds or a fitted spectrum. The research behind the design includes [SPEED](https://github.com/howardhx/speed), [Coarse-to-Sparse Diffusion](https://weiweiwu007.github.io/c2s/), [First Block Cache](https://huggingface.co/docs/diffusers/api/cache) and [work on guidance errors in rendered text](https://arxiv.org/abs/2611.25382). See also [ComfyUI-SPEED](https://github.com/ruwwww/ComfyUI-SPEED) for a dedicated spectral sampler.

## Contributing a preset

Share the JSON, model family, sampler, scheduler, steps, CFG, dimensions and a matched baseline. Check your images and workflow metadata before posting. Please identify experimental configurations clearly.

Run `python -m unittest discover -s tests` from this folder for the CPU checks.

## License

DeusSPEED's original code is available under the [MIT License](LICENSE). Keep the copyright and license notice with copies or substantial portions of the code.

[ComfyUI](https://github.com/Comfy-Org/ComfyUI/blob/master/LICENSE) is distributed separately under GPL-3.0. Dependencies and model weights retain their own licenses.
