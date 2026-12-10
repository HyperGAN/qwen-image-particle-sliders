"""Paired native recipes on Qwen-Image 2.1's frozen native Q/K/V/O and spatial velocity.

Fresh training uses the joint2 winner (``particle-joint2-r16-v1``): shared-net
rank-16 branches with one shared width-384 mixing net, the joint2 comparator
critic and ``Joint2Game``. Archived ``anima-2b-v2`` (cycle28) RAW/FULL keep
their own branch, critic and engine.
"""

from importlib.metadata import version
from pathlib import Path

import torch
from torch import nn

from .adapters import AdapterBank
from .checkpoint import shared_api_identity
from .contracts import FORMAT, digest, file_digest, lock
from .contracts import PROTOCOL as LEGACY_PROTOCOL
from .image_bindings import QwenImage21ResponseAdapter
from .runtime import Runtime as LegacyRuntime
from .runtime import preflight, require_resources, verify_snapshot

JOINT2_PROFILE = "particle-joint2-r16-v1"
CYCLE28_PROFILE = "anima-2b-v2"
PROFILE = JOINT2_PROFILE  # fresh default
PROFILES = (JOINT2_PROFILE, CYCLE28_PROFILE)
CYCLE28_PROTOCOL = dict(
    LEGACY_PROTOCOL,
    id="qwen-image21-cycle28-paired-form-v1",
    calibration="fixed response_scale=1",
    engine="particle_sliders.anima_v2_game.AnimaV2Game",
)
JOINT2_PROTOCOL = dict(
    LEGACY_PROTOCOL,
    id="qwen-image21-joint2-r16-v1",
    calibration="fixed response_scale=1",
    engine="particle_sliders.joint2_game.Joint2Game",
)
PROTOCOLS = {JOINT2_PROFILE: JOINT2_PROTOCOL, CYCLE28_PROFILE: CYCLE28_PROTOCOL}
PROTOCOL = PROTOCOLS[PROFILE]
CRITICS = {JOINT2_PROFILE: "joint2", CYCLE28_PROFILE: "paired-form"}
PROJECTIONS = ("to_q", "to_k", "to_v", "to_out.0")


def require_profile(profile=PROFILE):
    """Return the core module of a paired profile: joint2 for fresh runs, anima_v2 for archived ones."""
    if profile == JOINT2_PROFILE:
        from particle_sliders import joint2 as module

        releases = (module.PG_VERSION,)
    elif profile == CYCLE28_PROFILE:
        from particle_sliders import anima_v2 as module

        releases = ("0.16.2", "0.17.0")
    else:
        raise ValueError(f"Unknown Qwen paired profile {profile!r}")
    if version("particlegan") not in releases or module.PROFILE != profile:
        raise RuntimeError(
            f"Qwen {profile} requires its pinned core profile and ParticleGAN {' or '.join(releases)}"
        )
    return module


def engine(profile=PROFILE):
    """The stock game class of a paired profile."""
    if profile == JOINT2_PROFILE:
        from particle_sliders.joint2_game import Joint2Game

        return Joint2Game
    from particle_sliders.anima_v2_game import AnimaV2Game

    require_profile(profile)
    return AnimaV2Game


def make_critic(profile, channels, device):
    """The profile's paired critic over native BC... fields (channel axis 1)."""
    winner = require_profile(profile)
    cls = winner.JointComparatorCritic if profile == JOINT2_PROFILE else winner.PairedFormCritic
    return cls(channels, channel_axis=1).to(device)


class Runtime(LegacyRuntime):
    def __init__(self, model_dir=None, *, allow_hub=False, cache_dir=None, device="cpu"):
        require_profile()
        if not model_dir and not (allow_hub and cache_dir):
            raise ValueError(
                "provide --model-dir, or explicitly permit a pinned download with --allow-hub --cache-dir"
            )
        report = preflight(cache_dir, device)
        require_resources(report, download=not model_dir, device=device)
        spec = lock()["model"]
        if not model_dir:
            from huggingface_hub import snapshot_download

            model_dir = snapshot_download(
                spec["repository"],
                revision=spec["revision"],
                cache_dir=str(cache_dir),
                allow_patterns=list(spec["files"]),
            )
        directory = verify_snapshot(model_dir)
        from diffusers import QwenImage21Pipeline

        self.device = torch.device(device)
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        load_options = {"torch_dtype": dtype, "local_files_only": True, "low_cpu_mem_usage": True}
        if self.device.type == "cuda":
            # Native device placement streams verified shards to the selected GPU.
            # Do not first materialize the entire 30.84 GiB pipeline on CPU.
            with torch.cuda.device(self.device):
                self.pipe = QwenImage21Pipeline.from_pretrained(
                    str(directory),
                    device_map="cuda",
                    **load_options,
                )
        else:
            self.pipe = QwenImage21Pipeline.from_pretrained(str(directory), **load_options).to(self.device)
        if self.pipe.config.sample_sigmas is not None:
            raise ValueError("this backend targets the base 2.1 checkpoint, not a Turbo sampling schedule")
        self.pipe.set_progress_bar_config(disable=True)
        for component in (self.pipe.transformer, self.pipe.text_encoder, self.pipe.vae):
            component.eval().requires_grad_(False)
        self.base_identity = {
            "model_id": spec["repository"],
            "revision": spec["revision"],
            "manifest_sha256": file_digest(Path(__file__).with_name("backend.lock.json")),
        }


class Bank(AdapterBank):
    def __init__(self, model, profile=PROFILE):
        from diffusers import QwenImage21Transformer2DModel

        winner = require_profile(profile)
        if not isinstance(model, QwenImage21Transformer2DModel):
            raise TypeError("Expected a QwenImage21Transformer2DModel")
        nn.Module.__init__(self)
        self.names = [
            f"transformer_blocks.{i}.attn.{projection}"
            for i in range(model.config.num_layers)
            for projection in PROJECTIONS
        ]
        modules = dict(model.named_modules())
        if not self.names or any(not isinstance(modules.get(name), nn.Linear) for name in self.names):
            raise ValueError("Expected native Qwen-Image 2.1 Q/K/V/O projections in every block")
        self.profile = profile
        if profile == JOINT2_PROFILE:
            # One shared width-384 mixing net, registered and saved once here.
            self.net = winner.shared_net()
            self.layers = nn.ModuleList(
                [
                    winner.SharedNetBranch(modules[name].in_features, modules[name].out_features, self.net)
                    for name in self.names
                ]
            )
        else:
            self.layers = nn.ModuleList(
                [
                    winner.Cycle28Branch(modules[name].in_features, modules[name].out_features)
                    for name in self.names
                ]
            )
        self.strength = 0.0
        self.particle_shape = (winner.PARTICLES, winner.PARTICLE_DIM)
        object.__setattr__(self, "_particles", None)
        self.handles = []
        try:
            for index, name in enumerate(self.names):
                self.handles.append(modules[name].register_forward_hook(self._hook(index)))
        except BaseException:
            self.close()
            raise


class NativeResponse(QwenImage21ResponseAdapter):
    def __init__(self, runtime, bank, particles):
        super().__init__(runtime, bank, particles, model_identity=runtime.base_identity)
        # The native flat optimizer owns exactly these parameters. Expose their
        # executable branches to the shared game's structural check.
        self.slider = bank

    def metadata(self):
        result = super().metadata()
        result["conditioning_features"] = "matched absolute target and neutral native fields"
        result["profile"] = self.slider.profile
        return result


def metadata(runtime, bank):
    from particle_sliders import initialization

    if bank.profile == JOINT2_PROFILE:
        from particle_sliders import joint2 as profile_module
        from particle_sliders import joint2_game as game_module
    else:
        from particle_sliders import anima_v2 as profile_module
        from particle_sliders import anima_v2_game as game_module
    package = Path(__file__).parent

    def native(cfg):
        return {k: v for k, v in cfg.items() if not k.startswith("_")}

    api = shared_api_identity()
    for module in (profile_module, game_module, initialization):
        api["sources"][module.__name__] = file_digest(module.__file__)
    return {
        "format": FORMAT,
        "profile": bank.profile,
        "base": runtime.base_identity,
        "targets": bank.names,
        "model_config_sha256": digest(native(runtime.model.config)),
        "scheduler_config_sha256": digest(native(runtime.pipe.scheduler.config)),
        "shared_api": api,
        "product_sources": {
            name: file_digest(package / name)
            for name in (
                "cycle28.py",
                "image_bindings.py",
                "teachers.py",
                "checkpoint.py",
                "train.py",
                "runtime.py",
            )
        },
        "diffusers_commit": lock()["diffusers"]["commit"],
        "formulation": profile_module.geometry(),
        "protocol": PROTOCOLS[bank.profile],
        "validation_kind": runtime.validation_kind,
        "quality_validated": False,
        "attribution": "Built with Qwen",
    }


def build_game(runtime, records, *, seed, steps, batch, rates, fresh=True, profile=CYCLE28_PROFILE):
    """The original five-dimensional route; archived cycle28 FULL resume only by default."""
    from .teachers import checked_edit_rms
    from .train import response_rows

    winner = require_profile(profile)
    game_class = engine(profile)
    torch.manual_seed(seed)
    signal = [
        checked_edit_rms(row["target"], row["neutral"], row["control"])
        for row in records
        if not row["control"]
    ]
    if sum(rms > 1e-8 for rms in signal) < 2:
        raise ValueError("Qwen training requires two nondegenerate noncontrol edits")
    bank = Bank(runtime.model, profile).to(runtime.device)
    try:
        particles = winner.shared_particles(device=runtime.device)
        adapter = NativeResponse(runtime, bank, particles)
        prepared = [adapter.prepare(row) for row in response_rows(runtime, records)]
        target = torch.cat([row.target for row in prepared])
        neutral = torch.cat([row.neutral for row in prepared])
        critic = make_critic(profile, target.shape[1], runtime.device)
        if fresh:
            owner = nn.Module()
            owner.add_module("adapter", bank)
            owner.register_parameter("particles", particles)
            initialization = winner.initialize_fresh(
                owner,
                critic,
                seed=seed,
                cohort_id=profile,
                source_identity=runtime.base_identity,
                particles=particles,
            )
        else:
            initialization = None
        game = game_class(
            adapter,
            prepared,
            critic,
            conditions=winner.pair_condition(target, neutral),
            particles=particles,
            response_domain="continuous_field",
            response_scale=winner.RESPONSE_SCALE,
            sigma=winner.SIGMA,
            preset=winner.PRESET,
            total_steps=steps,
            batch_size=batch,
            seed=seed,
            recipe_overrides=rates,
            sampling="balanced",
        )
        game.fresh_initialization = initialization
        # No rows, controls included, contribute to the fixed response scale.
        game.normalization_records = 0
        return game
    except BaseException:
        bank.close()
        raise
