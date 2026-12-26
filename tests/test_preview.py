from pathlib import Path

import pytest
import torch
from particle_sliders.inference import open_inference
from particle_sliders.lifecycle import SessionConfig, UnsupportedOperation

from qwen_image_sliders import joint2_field_lifecycle as joint2
from qwen_image_sliders.preview import export_and_preview, load_saved_preview


@pytest.mark.parametrize("calibrated", [False, True])
def test_preview_reloads_saved_weights_and_matches_a_fresh_session(tmp_path, calibrated):
    config = SessionConfig(
        joint2.BACKEND_NAME,
        "saved-preview-roundtrip",
        dummy=True,
        steps=2,
        height=32,
        width=32,
        trajectory_steps=2,
        records_per_pair=1,
        rows=[
            {"neutral": "a red cup", "positive": "a shiny red cup"},
            {"neutral": "a blue bowl", "positive": "a shiny blue bowl"},
        ],
    )
    request = {
        "prompt": "a yellow vase",
        "height": 32,
        "width": 32,
        "seed": 19,
        "steps": 2,
        "output_type": "latent",
    }
    stale, raw = (Path(tmp_path) / name for name in ("stale.pt", "raw.pt"))
    levels = (0.0, 1.0)
    with joint2.BACKEND.open(config) as session:
        session.train(stop_after=1)
        session.export_inference(stale)
        session.train()
        with pytest.raises(ValueError, match="differs from"):
            load_saved_preview(session, stale)
        assert not session.inference_only
        if calibrated:
            from particle_sliders.execution.session_worker import export_policy, policy_path
            from particle_sliders.export_v2 import EXPORT_V2, verify_receipt
            from particle_sliders.lifecycle import read_packet

            full = tmp_path / "training.pt"
            initial = session.checkpoint()["sha256"]
            proof = export_and_preview(session, raw, checkpoint=full)
            assert proof == verify_receipt(raw)
            assert proof["report"]["num_sites"] == 8
            assert read_packet(full)["sha256"] == initial
            assert export_policy(None, full) == EXPORT_V2
        else:
            session.export_inference(raw)
            load_saved_preview(session, raw)
        assert session.inference_only
        with pytest.raises(UnsupportedOperation):
            session.train()
        with pytest.raises(ValueError, match="already"):
            load_saved_preview(session, raw)
        preview = [session.render(**request, strength=s) for s in levels]
    extras = {full, policy_path(full), tmp_path / "raw.pt.export-v2.json"} if calibrated else set()
    assert set(tmp_path.iterdir()) == {stale, raw} | extras
    with open_inference(raw, backend=joint2.INFERENCE) as fresh:
        for strength, expected in zip(levels, preview):
            assert torch.equal(fresh.render(**request, strength=strength), expected)
