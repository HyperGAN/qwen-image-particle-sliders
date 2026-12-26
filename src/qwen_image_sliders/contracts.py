"""Pinned identities and formulation contracts for model-specific artifacts."""

import hashlib
import json
import math
from importlib.resources import files

from particle_sliders import gmix_formulation
from particle_sliders.engine import DEFAULT_PRESET as DEFAULT_RECIPE

TRAINING_PRESETS = (DEFAULT_RECIPE, "bispf", "bispf_optimized")
FORMAT = "qwen-image21-routed-particle-engine-v2"
PROTOCOL = {
    "id": "qwen-image21-t2i-native-velocity-engine-v2",
    "true_cfg_scale": 1.0,
    "use_kv_cache": False,
    "prediction": "native-flow-velocity",
    "response": "native-spatial-VAE-field-[1,C,1,H,W]",
    "objective": "g_adv+public_prior;d_adv+public_penalty",
    "engine": "particle_sliders.engine.ConditionalParticleGAN",
    "calibration": "median-noncontrol-positive-edit-rms",
    "trained_strength": 1.0,
    "strength_range": [0.0, 1.0],
    "image_conditioning": False,
}


def lock():
    # Native checkpoints bind the entire original model manifest by SHA-256.
    # Keep its bytes stable while pinning the installed engine independently.
    package = files(__package__)
    manifest = package.joinpath("backend.lock.json").read_bytes()
    installed = json.loads(package.joinpath("installed-core.json").read_bytes())
    if hashlib.sha256(manifest).hexdigest() != installed["manifest_sha256"]:
        raise ValueError("Qwen runtime pin does not match the frozen model manifest")
    pins = json.loads(manifest)
    pins["core"]["commit"] = installed["commit"]
    pins["core"]["source_sha256"].update(installed["source_sha256"])
    return pins


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def digest(data):
    return hashlib.sha256(canonical(data).encode()).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def formulation(*, batch=1, g_lr=None, lr=None, declared=None):
    from .core_profile import require_current_core
    from .learning_rates import resolve_alias

    g_lr = resolve_alias(lr=lr, g_lr=g_lr).get("lr")
    require_current_core()
    # The routed-particle-engine-v2 format is the gmix architecture with its raw overlay.
    # Core 0.18.1's winning_formulation() is joint2; gmix_formulation() is that stamp.
    stamp = gmix_formulation()
    config = stamp.as_dict()
    if declared is not None:
        # Recover tuple fields serialized in JSON; require() rejects all other drift.
        config = {k: tuple(declared[k]) if isinstance(v, tuple) else declared[k] for k, v in config.items()}
    else:
        if batch < 1:
            raise ValueError("batch must be positive")
        config["adv_batch"] = int(batch)
        if g_lr is not None:
            if not math.isfinite(g_lr) or g_lr <= 0:
                raise ValueError("g-lr must be finite and positive")
            config["g_lr"] = float(g_lr)
    stamp.require(config)
    return stamp, config


def formulation_record(stamp, declared):
    return json.loads(
        canonical(
            {
                "architecture_id": stamp.architecture_id,
                "formulation_id": stamp.formulation_id,
                "provisional": bool(stamp.formulation_provisional),
                "declared": declared,
            }
        )
    )


def validate_shape(height, width):
    if height < 32 or width < 32 or height % 32 or width % 32:
        raise ValueError("Qwen-Image 2.1 height and width must be positive multiples of 32")


def validate_strength(strength):
    if not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("the shared unipolar formulation supports strength in [0, 1]")
