# Shared game and native Qwen wiring

Fresh `qwen-slider-train` and the `qwen-joint2-image` lifecycle use the shared `Joint2Game` (`particle-joint2-r16-v1`) on Particle Sliders Core 0.17.0 and ParticleGAN 0.17.0. Every block receives a rank-16 shared-net branch (own down, width-16 router and zero-initialized up, alpha 8) on each native Q/K/V/O projection. The branches share one 256×4 cloud and one width-384 mixing net. The game compares the student's native response to the matched positive teacher with the neutral response as common context. The joint2 critic's width-128 encoder with fixed stateless spectral norm reads each native spatial position's [candidate, target, neutral] triplet and scores `0.5 * (mean J(c, t, n) - mean J(t, c, n))`, exactly zero at the target and odd under the swap. Archived `anima-2b-v2` runs (`qwen-anima-v2-image`, `qwen-anima-v2`) used rank-16, width-96 cycle28 branches, the `AnimaV2Game` and the paired-form critic; their FULLs and RAWs record product source digests, so they resume and replay with the product revision that wrote them. The stock unified_v17 game owns noise, optimizers and penalty. Sigma is 0.15, response scale is 1 and training uses RAW weights. Qwen model and sampler calls retain their native singleton frame axis. The game receives the same target, neutral and student coordinates as BCHW for the stock separable image penalty above 8,192 dimensions. The product records the profile in RAW and FULL, and FULL resume and single RAW inference select its reader automatically.

## Historical PG 0.16.0 profile

The following section documents `--profile legacy` and the `qwen` lifecycle in their original environment.

The public training command executes `particle_sliders.engine.ConditionalParticleGAN`.
`QwenImage21ResponseAdapter`, `ResponseRow`, `image_condition_features` and
`ConditionalReadoutCritic` come from the product's native bindings and the installed shared core. There is no product
implementation of adversarial losses, penalties, prior regularization, optimizers,
row sampling or checkpoint restoration.

The architecture still uses `winning_formulation().bridge()` for each routed
attention-output residual and its 128x4 particle bank. The architecture stamp's
historical gmix training fields do not select the new game. The actual objective
is the released ParticleGAN 0.16.0 Unified v17 recipe by default. The CLI
also supports explicit `bispf` and `bispf_optimized` selections. `--g-lr` overrides the public recipe's **base learning rate**, including
its derived critic and prior rates. The resolved recipe is recorded in exports
and bound in checkpoints. No reconstruction/MSE loss or legacy FormulationGame
runs through the training CLI.

The native pipeline supplies bounded captured neutral-trajectory states. Its own
scheduler controls timestep shifting and its own packing controls spatial geometry.
The product retains exact neutral/positive text encodings, masks (including `None`)
and raw scheduler times. The shared adapter reversibly restores a true
`[1,C,1,H,W]` VAE field, then evaluates the neutral-conditioned student and frozen
positive teacher at the same latent/time. No rank-eight error sketch remains.
Variable text prefix lengths retain their individual native forwards. Only
text-to-image, CFG=1 and uncached native attention are supported.

The shared game adds the normalized native student-minus-target field to Gaussian
reference samples and applies the released adversarial losses and public critic
penalty. The native field reaches that penalty without arbitrary reshaping. A
median positive noncontrol edit RMS supplies the fixed response scale. Identical
prompt controls remain training rows but do not dilute scale calibration. At least
two nondegenerate edit records are required. The critic receives globally checked
full-conditioning sketches plus time/CFG/strength coordinates from the shared API.

Generator and critic use the shared balanced row samplers and independent stored
RNG streams. The exact participating particle Parameter is registered once in the
shared adapter network and reused by every routed hook and the public prior. Only
FP32 adapter/particle and critic leaves enter optimizers; the base stays frozen.
Native checkpointing captures each forward's adapter context through the shared
checkpoint helper, including repeated backward. The product restores checkpoint
functions/flags and removes its hooks on both success and failure.

Training uses a fixed `--steps` recipe budget. `--stop-after` writes a resumable
checkpoint before that budget is exhausted; resume retains the same budget and
configuration. The shared checkpoint binds recipe, all native rows/conditions,
source/runtime/model identity, optimizer and penalty state, row coverage and RNG.
The product trains, evaluates and exports raw current weights. Select
`ema_decay=None` in lifecycle configurations. The installed upstream recipe
owns the optimizer and its rates.

Raw safetensors exports contain the exact trained adapter and particle parameters,
separate from full resumable checkpoints. Inference
loads the exported maps and particles into the same hooked bank, then uses the
native Qwen pipeline. Strength zero bypasses each hook exactly; positive strength
adds that fraction of the nonlinear residual. This is not an ordinary LoRA.

The inference artifact/protocol remains v2; new raw-only training checkpoints use
`qwen-native-engine-training-v1`. Historical EMA/v2 training packets require their
original source checkout, as do old source-pinned inference artifacts. Older
gmix/sketch artifacts and checkpoints are rejected rather than relabeled. Historical CUDA measurements in this repository
belong to the former pinned implementation. Current pretrained GPU execution, full sampler,
quality and convergence acceptance remain unqualified.
