"""Versioned lifecycle so historical qwen RAW/FULL retain their inference requirements."""

from particle_sliders.inference import InferenceBackend
from particle_sliders.lifecycle import Backend, Binding

from . import cycle28, inference, lifecycle
from .contracts import validate_shape
from .learning_rates import resolve_alias
from .teachers import paired_records, validate_pairs

BACKEND_NAME = "qwen-anima-v2"


def validate(options, *, profile=cycle28.CYCLE28_PROFILE):
    if set(options) - (lifecycle._TRAIN | lifecycle._RUNTIME | {"dummy", "base_precision", "ema_decay"}):
        raise ValueError("Unknown Qwen training option")
    critic_kind = cycle28.CRITICS[profile]
    if (
        options.get("preset", "unified_v17") != "unified_v17"
        or options.get("critic_kind", critic_kind) != critic_kind
    ):
        raise ValueError(f"{profile} uses unified_v17 and its {critic_kind} critic")
    from particle_sliders.weight_policy import require_no_weight_ema

    require_no_weight_ema(options.get("ema_decay"))
    validate_pairs(options["rows"])
    batch, seed = options.get("batch", 2), options.get("seed", 7)
    if (
        type(batch) is not int
        or not 2 <= batch <= 512
        or type(seed) is not int
        or not 0 <= seed < 2**63 - 100
    ):
        raise ValueError("Invalid Qwen batch or seed")
    steps = options.get("steps", 4)
    if type(steps) is not int or steps < 1:
        raise ValueError("Qwen training needs a positive number of updates")
    validate_shape(options.get("height", 32), options.get("width", 32))
    records, trajectory = options.get("records_per_pair", 2), options.get("trajectory_steps", 4)
    if not 1 <= records <= trajectory or len(options["rows"]) * records > 128:
        raise ValueError("Invalid Qwen teacher record budget")
    for key in ("dummy", "gradient_checkpointing"):
        if type(options.get(key, False)) is not bool:
            raise ValueError(key + " must be a boolean")
    if options.get("base_precision", lifecycle._base_precision(options)) != lifecycle._base_precision(
        options
    ):
        raise ValueError("Qwen base precision differs from its native device")
    rates(options)


def rates(options):
    return resolve_alias(**{key: options.get(key) for key in ("lr", "g_lr", "d_lr_mult", "prior_lr_mult")})


def runtime_for(options):
    if options.get("dummy"):
        if options.get("device", "cpu") != "cpu" or any(key in options for key in ("model_dir", "cache_dir")):
            raise ValueError("The Qwen fixture requires CPU and accepts no download or model paths")
        from .tiny import TinyRuntime

        return TinyRuntime(options.get("seed", 7))
    return cycle28.Runtime(**{key: v for key, v in options.items() if key in lifecycle._RUNTIME})


def prepare(options, *, runtime=None, admission=None, fresh=True):
    validate(options)
    runtime = runtime if runtime is not None else runtime_for(options)
    lifecycle._validate_runtime(runtime, options)
    restore = lifecycle._runtime_cleanup(runtime)
    frequencies = runtime.model.pos_embed.freqs
    game = None
    try:
        with lifecycle._observation(runtime):
            records = paired_records(
                runtime,
                options["rows"],
                seed=options.get("seed", 7),
                **{
                    k: options.get(k, v)
                    for k, v in (
                        ("height", 32),
                        ("width", 32),
                        ("trajectory_steps", 4),
                        ("records_per_pair", 2),
                    )
                },
            )
        if options.get("gradient_checkpointing"):
            runtime.model.enable_gradient_checkpointing()
        game = cycle28.build_game(
            runtime,
            records,
            seed=options.get("seed", 7),
            batch=options.get("batch", 2),
            steps=options.get("steps", 4),
            rates=rates(options),
            fresh=fresh,
            profile=cycle28.CYCLE28_PROFILE,
        )
        spec = specification(game.backend, runtime, dummy=options.get("dummy", False))
    except BaseException:
        if game is not None:
            game.backend.adapter.close()
        restore()
        raise
    finally:
        runtime.model.pos_embed.freqs = frequencies

    def close():
        try:
            game.backend.adapter.close()
        finally:
            restore()

    def render(*, prompt, strength, seed, images=None, **native):
        defaults = {
            "height": options.get("height", 32),
            "width": options.get("width", 32),
            "steps": options.get("trajectory_steps", 4),
            "output_type": "latent" if options.get("dummy") else "pil",
        }
        return lifecycle._render_native(
            runtime,
            game.network,
            defaults,
            prompt=prompt,
            strength=strength,
            seed=seed,
            images=images,
            **native,
        )

    def before_update(context):
        lifecycle._validate_runtime(runtime, options)
        return admission(context) if admission else True

    return Binding(
        game,
        close,
        render,
        inference=spec,
        before_update=before_update,
        observation=lambda: lifecycle._observation(runtime),
    )


def specification(native, runtime, *, dummy):
    profile = {"dummy": dummy, "base_precision": str(runtime.model.dtype).removeprefix("torch.")}
    if dummy:
        profile["fixture_seed"] = runtime.base_identity["fixture_seed"]
    return INFERENCE.specification(
        native,
        model_identity=inference._model_identity(runtime),
        protocol=cycle28.CYCLE28_PROTOCOL["id"],
        configuration=profile,
    )


def prepare_inference(options, spec):
    from particle_sliders.inference import InferenceBinding, native_identity

    inference.validate(options, spec)
    local = inference._options(options, spec)
    runtime = runtime_for(dict(local, seed=spec.configuration.get("fixture_seed", 7)))
    lifecycle._validate_runtime(runtime, local)
    restore = lifecycle._runtime_cleanup(runtime)
    bank = None
    try:
        bank = cycle28.Bank(runtime.model, cycle28.CYCLE28_PROFILE).to(runtime.device)
        particles = cycle28.require_profile(cycle28.CYCLE28_PROFILE).shared_particles(device=runtime.device)
        native = cycle28.NativeResponse(runtime, bank, particles)
        identity = native_identity(
            native, model_identity=inference._model_identity(runtime), protocol=cycle28.CYCLE28_PROTOCOL["id"]
        )
    except BaseException:
        if bank is not None:
            bank.close()
        restore()
        raise

    def close():
        try:
            bank.close()
        finally:
            restore()

    def render(*, prompt, strength, seed, images=None, **request):
        defaults = {
            "height": 32 if local["dummy"] else 512,
            "width": 32 if local["dummy"] else 512,
            "steps": 4 if local["dummy"] else 40,
            "output_type": "latent" if local["dummy"] else "pil",
        }
        return lifecycle._render_native(
            runtime,
            native.network,
            defaults,
            prompt=prompt,
            strength=strength,
            seed=seed,
            images=images,
            **request,
        )

    return InferenceBinding(
        native.network, identity, close, render=render, observation=lambda: lifecycle._observation(runtime)
    )


BACKEND = Backend(
    BACKEND_NAME, lifecycle.capabilities({}), prepare, validate, lifecycle.capabilities, lifecycle.preflight
)
INFERENCE = InferenceBackend(
    BACKEND_NAME,
    inference.capabilities({}),
    prepare_inference,
    inference.validate,
    response=False,
    configure_capabilities=inference.capabilities,
    preflight=inference.preflight,
)
