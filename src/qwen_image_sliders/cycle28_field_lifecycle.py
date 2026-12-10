"""BCHW lifecycle for the paired profiles. Archived sessions retain their original source-bound factory.

``qwen-anima-v2-image`` replays archived cycle28 BCHW sessions; fresh jobs use
``qwen-joint2-image`` (joint2_field_lifecycle), built from the same functions.
"""

from contextlib import ExitStack
from functools import partial

from particle_sliders.inference import InferenceBackend, InferenceBinding, native_identity
from particle_sliders.lifecycle import Backend, Binding

from . import cycle28, cycle28_field, inference, lifecycle
from .cycle28_lifecycle import rates, runtime_for, validate
from .teachers import paired_records

BACKEND_NAME = "qwen-anima-v2-image"
PROFILE = cycle28.CYCLE28_PROFILE


def _renderer(runtime, network, *, height, width, steps, dummy):
    defaults = {
        "height": height,
        "width": width,
        "steps": steps,
        "output_type": "latent" if dummy else "pil",
    }
    return partial(lifecycle._render_native, runtime, network, defaults)


def prepare(options, *, runtime=None, admission=None, fresh=True, profile=PROFILE, inference_backend=None):
    validate(options, profile=profile)
    inference_backend = INFERENCE if inference_backend is None else inference_backend
    runtime = runtime if runtime is not None else runtime_for(options)
    lifecycle._validate_runtime(runtime, options)
    height, width = options.get("height", 32), options.get("width", 32)
    trajectory = options.get("trajectory_steps", 4)
    seed, dummy = options.get("seed", 7), options.get("dummy", False)
    with ExitStack() as resources:
        resources.callback(lifecycle._runtime_cleanup(runtime))
        frequencies = runtime.model.pos_embed.freqs
        try:
            with lifecycle._observation(runtime):
                records = paired_records(
                    runtime,
                    options["rows"],
                    seed=seed,
                    height=height,
                    width=width,
                    trajectory_steps=trajectory,
                    records_per_pair=options.get("records_per_pair", 2),
                )
            if options.get("gradient_checkpointing"):
                runtime.model.enable_gradient_checkpointing()
            game = cycle28_field.build_game(
                runtime,
                records,
                seed=seed,
                batch=options.get("batch", 2),
                steps=options.get("steps", 4),
                rates=rates(options),
                fresh=fresh,
                profile=profile,
            )
            resources.callback(game.backend.adapter.close)
        finally:
            runtime.model.pos_embed.freqs = frequencies
        configuration = {"dummy": dummy, "base_precision": lifecycle._base_precision(options)}
        if dummy:
            configuration["fixture_seed"] = runtime.base_identity["fixture_seed"]
        spec = inference_backend.specification(
            game.backend,
            model_identity=inference._model_identity(runtime),
            protocol=cycle28.PROTOCOLS[profile]["id"],
            configuration=configuration,
        )

        def before_update(context):
            lifecycle._validate_runtime(runtime, options)
            return admission(context) if admission else True

        return Binding(
            game,
            resources.pop_all().close,
            _renderer(runtime, game.network, height=height, width=width, steps=trajectory, dummy=dummy),
            inference=spec,
            before_update=before_update,
            observation=partial(lifecycle._observation, runtime),
        )


def prepare_inference(options, spec, *, profile=PROFILE):
    inference.validate(options, spec)
    local = inference._options(options, spec)
    runtime = runtime_for(dict(local, seed=spec.configuration.get("fixture_seed", 7)))
    lifecycle._validate_runtime(runtime, local)
    dummy = local["dummy"]
    with ExitStack() as resources:
        resources.callback(lifecycle._runtime_cleanup(runtime))
        bank = cycle28.Bank(runtime.model, profile).to(runtime.device)
        resources.callback(bank.close)
        particles = cycle28.require_profile(profile).shared_particles(device=runtime.device)
        native = cycle28_field.ImageResponse(runtime, bank, particles)
        identity = native_identity(
            native,
            model_identity=inference._model_identity(runtime),
            protocol=cycle28.PROTOCOLS[profile]["id"],
        )
        size = 32 if dummy else 512
        return InferenceBinding(
            native.network,
            identity,
            resources.pop_all().close,
            render=_renderer(
                runtime, native.network, height=size, width=size, steps=4 if dummy else 40, dummy=dummy
            ),
            observation=partial(lifecycle._observation, runtime),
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
