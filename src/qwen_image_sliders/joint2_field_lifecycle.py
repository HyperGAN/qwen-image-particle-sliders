"""Fresh BCHW lifecycle on the joint2 winner (particle-joint2-r16-v1)."""

from functools import partial

from particle_sliders.inference import InferenceBackend
from particle_sliders.lifecycle import Backend

from . import cycle28, cycle28_field_lifecycle, inference, lifecycle
from .cycle28_lifecycle import rates, runtime_for  # noqa: F401  (CLI and tests read these here)
from .cycle28_lifecycle import validate as _validate

BACKEND_NAME = "qwen-joint2-image"
PROFILE = cycle28.JOINT2_PROFILE
validate = partial(_validate, profile=PROFILE)


def prepare(options, *, runtime=None, admission=None, fresh=True):
    return cycle28_field_lifecycle.prepare(
        options,
        runtime=runtime,
        admission=admission,
        fresh=fresh,
        profile=PROFILE,
        inference_backend=INFERENCE,
    )


def prepare_inference(options, spec):
    return cycle28_field_lifecycle.prepare_inference(options, spec, profile=PROFILE)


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
