"""Review the just-exported joint2 adapter without reloading the frozen pipeline."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from particle_sliders.inference import read_inference

from .joint2_field_lifecycle import BACKEND_NAME


def _require_training(session):
    if session.config.backend != BACKEND_NAME:
        raise ValueError("Expected a Qwen joint2 image session")
    if session.inference_only:
        raise ValueError("The session is already in inference mode")


def _checked_preview(session, artifact):
    """Compare every tensor before switching formats for the session reader."""
    artifact = Path(artifact)
    saved = read_inference(artifact)
    expected = session.export_inference(selection="raw")
    if saved["sha256"] != expected["sha256"]:
        raise ValueError("The saved RAW differs from the current training session")
    del expected
    with TemporaryDirectory(dir=artifact.parent) as work:
        path = Path(work) / "review.pt"
        session.export(path, selection="raw")
        review = torch.load(path, map_location="cpu", weights_only=True)
        state = review["payload"]["adapter"]["network"]
        tensors = saved["network"]
        if state.keys() != tensors.keys() or any(
            state[key].dtype != value.dtype or not torch.equal(state[key], value)
            for key, value in tensors.items()
        ):
            raise ValueError("Session and portable RAW tensors differ")
        return review


def load_saved_preview(session, artifact):
    """Preview a low-level uncalibrated session snapshot from session.export_inference."""
    _require_training(session)
    session.load_inference(_checked_preview(session, artifact))


def export_and_preview(session, artifact, *, checkpoint):
    """Save FULL, then export and preview exactly one calibrated portable adapter."""
    from particle_sliders.execution.session_worker import policy_path, receipt_path, save_checkpoint
    from particle_sliders.export_v2 import EXPORT_V2, write_receipt

    from .core_profile import require_current_core
    from .delivery import delivery_weights

    _require_training(session)
    require_current_core()
    artifact, checkpoint = Path(artifact), Path(checkpoint)
    paths = (checkpoint, policy_path(checkpoint), artifact, receipt_path(artifact))
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Use separate paths for the Qwen FULL and delivery")
    saved = save_checkpoint(session, checkpoint, EXPORT_V2)
    with delivery_weights(session.binding, session.config.options) as receipt:
        session.export_inference(artifact, selection="raw")
        review = _checked_preview(session, artifact)
    proof = write_receipt(
        artifact, dict(receipt, training_sha256=saved["sha256"], completed_steps=saved["completed_steps"])
    )
    # Loading inside the export scope would restore the pre-calibration weights on exit.
    session.load_inference(review)
    return proof
