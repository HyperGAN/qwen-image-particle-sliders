> **Historical output-only profile memory planning:** training **108 GiB VRAM / 32 GiB host RAM** (512×512, B=2, BF16 frozen; FP32 routed adapter/critic); sampling **52 GiB VRAM / 32 GiB host RAM** (512×512). See [MEMORY.md](MEMORY.md) for checkpointed/phase variants, attention fallback and exact limits. These are conservative calculated budgets, not measured peaks.

> Fresh `qwen-slider-train` uses **particle-joint2-r16-v1**, the current leaderboard winner, on Particle Sliders Core 0.18.1, ParticleGAN 0.18.1 and the stock unified_v20 objective. One shared 256×4 cloud and one shared width-384 mixing net drive rank-16 branches (alpha 8, zero-initialized up) on every block's Q/K/V/O projections. The joint2 critic reads each native position's [candidate, target, neutral] triplet in one spectrally normalized encoder and scores `0.5 * (J(c, t, n) - J(t, c, n))`, mean-pooled, so the target itself scores exactly zero (sigma 0.15, response scale 1). Qwen supplies native VAE velocities as `[B,C,1,H,W]`. The trainer removes only the singleton frame axis for target, neutral and student, giving the stock image penalty `[B,C,H,W]`. We verified two CPU updates, FULL continuation and RAW latent replay on a tiny QwenImage21 transformer initialized from random weights; that check predates the joint2 port and used the cycle28 profile. Pretrained effect quality and memory remain unmeasured.

Use the `qwen-joint2-image` lifecycle for new jobs. The `qwen-anima-v2-image` lifecycle and `--profile anima-2b-v2` select the archived cycle28 recipe. Each Joint2 slider owns its shared mixing network and must be used individually.

- **RAW inference** reads the saved profile. The current CLI accepts the exact [0.16.2 cycle28 writer](https://github.com/HyperGAN/qwen-image-particle-sliders/tree/92e5c59027edec1a894abb432b94fd40f619b3c4) and reviewed 0.17.0 cycle28 and Joint2 writers. The product and shared source hashes, formulation, model identity, target list and tensor checks still apply.
- **FULL resume** requires the producing revision and dependency pins. Keep the original core and ParticleGAN 0.16.0 environment for the previous `qwen` lifecycle, native `--profile legacy` and corresponding RAW/FULL files. The preceding Anima V2 lifecycle `qwen-anima-v2` retains its original five-dimensional FULL/RAW readers.

The older five-dimensional route failed above 8,192 coordinates. The corrected field completed a stock update on 9,248 coordinates from a 544×544 random-weight fixture. To reproduce a historical environment, install [the previous product revision](https://github.com/HyperGAN/qwen-image-particle-sliders/tree/75d9fb44f442f64cc620eb30acf4ca0c39e85b50) in a separate environment.

For the common session/CLI interface, see [LIFECYCLE.md](LIFECYCLE.md).
The scoped RAW inference owner supports [scheduled strength](SCOPED.md#scheduled-strength)
and an opt-in [activation gate](SCOPED.md#activation-dependent-strength) on the native Euler sampler.
The separate [HyperGAN develop/HNDL 0.10 candidate API](docs/hypergan-hndl-candidate.md)
is a distinct prerelease distribution for an isolated environment. Canonical wheels
exclude candidate modules and locks. CI checks the canonical package. The
separate HNDL candidate has its own CPU tests.

# Particle Sliders for Qwen-Image 2.1

**Saved finished-output recommendation:** use the existing **Warm Amber
G0.012 RAW32** checkpoint in its captured native profile (four-case mean
ON−OFF **0.0027492051012814045**). No additional fresh confirmation is required.
See [the scope and exact options](docs/finished-output-learning-rates.md) and
[portable comparison](docs/finished-output-rate.json). This is a source-bound
research result, not a migration or new qualification of the default cohort.


**Built with Qwen.** A separate HyperGAN product for the official
[`Qwen/Qwen-Image-2.1`](https://huggingface.co/Qwen/Qwen-Image-2.1) checkpoint,
using `QwenImage21Pipeline` and the pinned shared
[`particle-sliders-core`](https://github.com/HyperGAN/particle-sliders/tree/8b5bdc5fa12877ebf9cf4a87b2dbb8f7c60c4c03/packages/particle-sliders-core).

The training CLI uses the shared `AnimaV2Game` and the native Qwen response adapter. It trains all Q/K/V/O branches and the shared 256×4 particle bank on spatial VAE velocity fields.
Inference uses the same raw trained maps/particles and the native Qwen pipeline at strengths
**0–1**; strength zero bypasses hooks exactly. There is no MSE training loop or
copied GAN engine.

For existing RAW and FULL artifacts, use their producing source revision and dependency pins. The [0.11.1 cohort](https://github.com/HyperGAN/qwen-image-particle-sliders/tree/0dd0365689320f46b651f575194138fbc5c5313d) records the previous default.

The [published source archive](https://github.com/HyperGAN/qwen-image-particle-sliders/blob/7ea24d2072324bb707e0f7ceb6e5f30d048dff19/README.md) records the earlier CPU and CUDA
qualifications. Pretrained image quality and convergence remain unqualified for
the current source.
This product targets base 2.1, not older Qwen-Image, Edit/Layered, or 2.1 Turbo.
Image-conditioned training, other CFG values, ComfyUI and ordinary-LoRA distillation
are outside this initial release.

## Licensing

Qwen-Image 2.1 uses the **Qwen RESEARCH LICENSE AGREEMENT**, for research/evaluation
and non-commercial use. Commercial model usage requires a separate upstream license.
This differs from licenses of earlier Qwen models. Read
[QWEN-RESEARCH-LICENSE.txt](QWEN-RESEARCH-LICENSE.txt) and [NOTICE](NOTICE).
The original integration code is Apache-2.0; it does not relicense the model or trained
Qwen derivatives. Retain upstream terms, notices and “Built with Qwen” attribution
when distributing trained adapters. No base model weights are included.

## Install

Python 3.11 or 3.12. Install compatible PyTorch **>=2.13** and torchvision **>=0.28** builds for
your machine first, then install the package (including exact core, ParticleGAN and
Diffusers source pins):

```bash
python -m venv .venv
source .venv/bin/activate
# CPU validation; use your selected CUDA wheel index for real model work.
python -m pip install 'torch==2.16.0' 'torchvision==0.29.2' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev]'
```

The official model documents Transformers >=5.17 and Diffusers source support.
Qwen3-VL processor loading also requires torchvision, including its video processor
even for text-to-image use. Install torch/torchvision together from the same wheel
index for your CPU or CUDA runtime. This product tests Transformers 5.17.0 and pins
Diffusers to `1d5d056…`.
Source/model identities, weight sizes, file hashes and licenses are in
[backend.lock.json](backend.lock.json) and [PROVENANCE.md](PROVENANCE.md).

## Bounded, offline CPU validation

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  qwen-slider-train --dummy --steps 4 --outdir outputs/dummy
qwen-slider-infer --dummy --adapter outputs/dummy/adapter.safetensors \
  --prompt 'A ceramic cup on a wooden table.' --strength 1 \
  --out outputs/dummy/latents.pt
python -m pytest -q
```

`--dummy` uses the actual two-block `QwenImage21Transformer2DModel`, native
block-causal attention and native pipeline/Euler scheduler, with random weights and
synthetic masked text embeddings. Its processor is a minimal initialization stub;
real tokenization and Qwen3-VL encoding are not tested. A separate test adds an
actual tiny randomly initialized VAE and verifies the native RGBA/PNG output path.
The dummy CLI downloads nothing, runs on CPU, and caps training/inference to four
steps at 32×32.
Every export records `tiny-native-random-weights-synthetic-text`; real inference
rejects these artifacts. The `.pt` dummy output contains packed synthetic latents.

## Resources and official snapshots

Check resources before downloading or loading:

```bash
qwen-slider-preflight --cache-dir /ml2/qwen-sliders/cache --device cuda:0
```

The pinned snapshot has **33,115,613,408 weight bytes (30.84 GiB)**, plus processor
and configuration files. Initial conservative policies require 45 GiB free download
storage, 16 GiB available host RAM for a CUDA load, and 38 GiB free on the selected
GPU. A CPU FP32 full load requires 80 GiB available RAM. These are **unmeasured
headroom policies**, not fit claims. Activations, resolution and gradients can require
more. Shared GPU jobs must retain their own resources; the loader does not choose an
idle GPU, stop processes, quantize weights or download anything by default.
The bounded 128×128 checks measured up to 9.62 GiB peak process RSS and 30.45 GiB
reserved GPU memory; these measurements do not establish headroom for larger runs.

Stage the exact official snapshot in `/ml2/models/Qwen-Image-2.1`. The loader checks
all load-relevant file sizes and SHA256s, including every weight shard, before loading.
Extra loadable files are rejected to prevent an unverified variant being selected.
For an explicitly permitted pinned download, replace `--model-dir` with
`--allow-hub --cache-dir /ml2/qwen-sliders/cache`. Resource checks happen before download.
CUDA loading uses native `device_map="cuda"` and `low_cpu_mem_usage=True` inside the
selected device context, streaming shards directly to that GPU instead of first
staging the whole pipeline on CPU. The package's preflight command itself is offline
and downloads nothing. The [official model CPU-offload example](https://github.com/QwenLM/Qwen-Image-2.1#memory-optimization)
is another inference option, but its initial CPU staging and training hook behavior
are not part of this loader.

## Training

The example card trains warm light from three neutral/positive pairs plus two
identical-prompt controls. The paired profiles (joint2, and archived Anima V2) use a fixed response scale of 1 and include the identical-prompt controls in training. Customize
[configs/warm-light.json](configs/warm-light.json), retaining at least two pairs.

```bash
qwen-slider-train --model-dir /ml2/models/Qwen-Image-2.1 --device cuda:0 \
  --prompts configs/warm-light.json --height 512 --width 512 \
  --trajectory-steps 40 --records-per-pair 2 --batch 2 --steps 1600 \
  --gradient-checkpointing --outdir /ml2/qwen-sliders/warm-light
```

The native neutral trajectory supplies matched latent/time states; the positive
teacher is evaluated at those same states. Training and inference both use native
CFG=1 with KV caching disabled. Native packing uses unpatched 64-channel latents,
model time is scheduler time/1000, and dynamic timestep shifting follows the pinned
scheduler. Teachers are captured on CPU with at most 128 retained records. The shared game
uses native `[1,C,1,H,W]` response fields and balanced row sampling; its batch must
be at least two. Fresh training uses ParticleGAN’s stock unified_v20 with the joint2 comparator critic; archived cycle28 runs used the paired-form critic. `--g-lr` overrides the recipe base learning rate, including derived critic/prior rates. The historical `--profile legacy` in its pinned environment also supported `bispf`, `bispf_optimized` and an optional HNDL critic.
See [FORMULATION.md](FORMULATION.md) for the native response and shared game contract.

`train.jsonl` can be tailed. `adapter.safetensors` and its JSON sidecar contain the
raw trained routed maps/particles and strict provenance. `training.pt` contains the shared game's raw maps, actual particles, critic,
optimizers, penalty/prior state, independent RNG streams and balanced sampler state,
without extra EMA state. Current lifecycle configurations also set `ema_decay=None`;
use RAW evaluation and `selection="raw"` exports, without EMA comparisons.
New v3 training checkpoints reject historical EMA/v2 and
former gmix training packets; reproduce those with their original checkout. Existing EMA inference artifacts retain their original format and source-pinned
reader; use their original checkout.
Installed API source hashes and the actual recipe are recorded; an objective/source
change requires a new cohort.

Mark a no-edit control with identical neutral and positive prompts. Training checks
that its captured target velocity matches the neutral velocity. FULL checkpoints
and adapter exports bind the training source hashes. For runs made before these
checks, use the [previous source revision](https://github.com/HyperGAN/qwen-image-particle-sliders/tree/2c84f23f0acf5a00f48dbfb85fbec06412c72995)
or the specific checkout recorded for your run.

Keep `--steps` fixed across resume because it defines the PG recipe schedule.
Use `--stop-after` for a planned interruption, then resume with the same options:

```bash
qwen-slider-train <original options> --steps 1600 --stop-after 800 --outdir /ml2/qwen-sliders/warm-light
qwen-slider-train <original options> --steps 1600 \
  --resume /ml2/qwen-sliders/warm-light/training.pt --outdir /ml2/qwen-sliders/warm-light
```

Use the same resume command if the run reached its full budget and release of
`adapter.safetensors`, `adapter.json`, or `run.json` was interrupted. The CLI verifies
the saved FULL, recipe, and log, then finishes RAW publication at the saved step.

Anima V2 CPU tests compare the uninterrupted and resumed RAW tensors. Historical checks cover both PG presets from the earlier cohort. This does not establish equivalence across
hardware or runtime changes. Resume uses `weights_only=True`; inference uses
safetensors. The former CUDA proof is retained as historical evidence only.

## Inference

```bash
qwen-slider-infer --model-dir /ml2/models/Qwen-Image-2.1 --device cuda:0 \
  --adapter /ml2/qwen-sliders/warm-light/adapter.safetensors \
  --prompt 'A ceramic cup on a wooden table.' --strength 0.75 \
  --seed 42 --height 512 --width 512 --steps 40 --out warm-light.png
```

Dimensions must be multiples of 32. Output is PNG to retain the pipeline's native
RGBA channels. Strength changes each nonlinear residual; it does not promise linear
interpolation in image space. The exporter is a routed particle artifact, not an
ordinary LoRA and cannot be loaded through `pipe.load_lora_weights()`.

The CI workflow installs pinned source dependencies on CPU, runs native/unit tests,
builds a wheel, then installs and exercises the wheel outside the source tree.
It never downloads base weights. Real-model acceptance checks remain in
[docs/real-model-validation.md](https://github.com/HyperGAN/qwen-image-particle-sliders/blob/7ea24d2072324bb707e0f7ceb6e5f30d048dff19/docs/real-model-validation.md).

Learning-rate controls and preserved defaults: [LEARNING-RATES.md](LEARNING-RATES.md).

A separate [strict staged native candidate](native-strict/README.md) prepares
CPU encoder conditioning followed by CUDA BF16 DiT+VAE experiments. Its source
and tiny CPU checks do not qualify pretrained execution or learning rates.


## Previewing a freshly saved joint2 slider

Fresh `qwen-slider-train` fits apply Export v2 to `adapter.safetensors` and
write `adapter.safetensors.export-v2.json` with its SHA-256, FULL digest and
calibration result. Preserve both files for inference. A continuation uses
the unmodified weights in `training.pt` and keeps its recorded export policy.

To review a native session before closing it, use the helper below. It saves
the FULL first, calibrates once on the frozen training velocities, verifies
every portable RAW tensor and makes the session inference-only. The export
directory needs space for one temporary session RAW. Keep the adjacent
`.export-policy.json` when resuming the session FULL.

```python
from qwen_image_sliders.preview import export_and_preview

export_and_preview(session, "gray.pt", checkpoint="gray-full.pt")
for strength in (0.0, 1.0):
    images = session.render(
        prompt="a photograph of a red bicycle", seed=14, strength=strength,
        height=256, width=256, steps=20, output_type="pil",
    )
    images[0].save(f"bicycle-{strength}.png")
```

Use the standard inference entry for another process or a previously saved
file. The calibrated path has a CPU fixture comparing preview and reload.

### Earlier local resource check before Export v2

The original RAW preview and a fresh worker reproduced all six RGB outputs byte for byte.
A single RTX A6000 ran BF16 joint2 with four training pairs, three records
per six-step trajectory, batch two, gradient checkpointing and 24 updates.
Each run saved the slider, sampled three previously unseen prompts at
strength zero and one with 20 denoising steps at 256 × 256, and also
rendered them with the slider removed. Zero matched the unloaded model
on all three seeds in each run.

| Replay path | CPU quota | Host cgroup cap | PyTorch cap | First update | Preparation | Fit and save | Replay | Active total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh worker after admission refusal | 2 | 10 GiB | 35 GiB | 172.84 s | 164.87 s | 133.56 s | 176.35 s | 474.78 s |
| Producing session | 1 | 4 GiB | 33 GiB | 158.38 s | 149.91 s | 143.64 s | 31.93 s | 325.48 s |

First update starts at local launch and overlaps the phase totals. The
first job saved correctly, then lacked free memory to load a second
pipeline. Its row adds both processes and excludes the gap between them.
Reopening took 141.72 s in the fresh process and 4.94 s in the producing
session. These are separate fits with different host limits. A further
131.85 s fresh-worker parity check of the second file is separate from
both totals.

The producing session reserved up to 31,774 MiB during training and
31,920 MiB during replay. Sampling the process with nvidia-smi saw
32,250 MiB. The host cgroup hit its cap including reclaimable pages with
swap disabled and no OOM events. These are local test limits on a larger
host and GPU. Keep the loader admission checks above, including the
38 GiB free GPU requirement. Resolution, sequence length and batch size
can raise both peaks. There is no Modal price or smaller physical card
qualification in this test.

Average per-pixel channel range fell by 53.63% in the producing session.
All three images moved toward grayscale. Mean paired CLIP image cosine
was 0.919. The car changed shape and detail and some red remained in the
bird. Three images provide a direction check only. The
[trial record](docs/local-image-boxes.json) includes the seeds, individual
scores, time breakdown, resource limits and hashes.

## Opt-in cached fresh initialization

The additional Python API in [FRESH95.md](FRESH95.md) starts a deliberately new
cohort from authenticated, already-completed native PreparedResponse data and
provides strict new-profile FULL resume and RAW inference. Four installed CPU
software checks passed with one tiny update; native cache availability,
pretrained/CUDA/full-image execution and public packaging remain unqualified.
Existing entrypoints, saved recommendations, rate defaults and cohorts keep
their original behavior.

## Merge sliders

Install `.[merge]` in this product’s native environment. Create a signed union of
compatible exports against the same frozen model and target configuration.

```sh
particle-slider-merge --model qwen-image --slider first.pt 0.8 --slider second.pt -0.3 --out combined.safetensors
```

The command also accepts stable native `.safetensors` pairs. Use `qwen-slider-infer --adapter combined.safetensors` with the usual prompt, model and output settings. The output stores each constituent once and preserves its own projection. Its size follows the total unique input weights.
