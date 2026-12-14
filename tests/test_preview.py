from pathlib import Path

import pytest
import torch
from particle_sliders.inference import open_inference
from particle_sliders.lifecycle import SessionConfig, UnsupportedOperation

from qwen_image_sliders import joint2_field_lifecycle as joint2
from qwen_image_sliders.preview import load_saved_preview


def test_preview_reloads_saved_weights_and_matches_a_fresh_session(tmp_path):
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
        session.export_inference(raw)
        with pytest.raises(ValueError, match="differs from"):
            load_saved_preview(session, stale)
        assert not session.inference_only
        load_saved_preview(session, raw)
        assert session.inference_only
        with pytest.raises(UnsupportedOperation):
            session.train()
        with pytest.raises(ValueError, match="already"):
            load_saved_preview(session, raw)
        preview = [session.render(**request, strength=s) for s in levels]
    assert set(tmp_path.iterdir()) == {stale, raw}
    with open_inference(raw, backend=joint2.INFERENCE) as fresh:
        for strength, expected in zip(levels, preview):
            assert torch.equal(fresh.render(**request, strength=strength), expected)
