"""Review the just-exported joint2 adapter without reloading the frozen pipeline."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from particle_sliders.inference import read_inference

from .joint2_field_lifecycle import BACKEND_NAME


def load_saved_preview(session, artifact):
    """Switch the producing session to inference after validating its saved RAW.

    Call after session.export_inference(artifact) and before closing the session.
    Core's session reader expects its own manifest, so keep a temporary session
    export alongside the portable file. Compare every tensor before loading it.
    No extra checkpoint or model cache survives this call. Use open_inference
    for other sessions, older adapters or a fresh model load.
    """
    if session.config.backend != BACKEND_NAME:
        raise ValueError("Expected a Qwen joint2 image session")
    if session.inference_only:
        raise ValueError("The session is already in inference mode")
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
        session.load_inference(review)
