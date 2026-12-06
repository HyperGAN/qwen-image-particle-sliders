"""CPU native QwenImage21 fixture with the same paired teacher capture as full weights."""

import json

import torch
from safetensors.torch import load_file

from qwen_image_sliders import merge_infer, train_cli
from qwen_image_sliders.checkpoint import read_metadata


def test_default_cli_full_resume_and_native_raw(tmp_path):
    torch.set_num_threads(1)
    common = ["--dummy", "--seed", "17", "--steps", "2", "--outdir", str(tmp_path / "fit")]
    train_cli.main([*common, "--stop-after", "1"])
    full = tmp_path / "fit/training.pt"
    train_cli.main([*common, "--resume", str(full)])
    packet = torch.load(full, weights_only=True)
    meta = packet["metadata"]
    signature = packet["game"]["config"]
    assert (meta["profile"], signature["pg_version"], signature["sigma"], signature["response_scale"]) == (
        "anima-2b-v2",
        "0.16.2",
        0.15,
        1.0,
    )
    assert meta["formulation"]["spectral_norm"] and len(meta["targets"]) == 8
    assert [json.loads(x)["step"] for x in (tmp_path / "fit/train.jsonl").read_text().splitlines()] == [1, 2]
    raw = tmp_path / "fit/adapter.safetensors"
    assert read_metadata(raw)["training"]["completed_steps"] == 2
    assert tuple(load_file(str(raw))["particles"].shape) == (256, 4)
    latents = []
    for name, strength in [("off", "0"), ("on", "1"), ("repeat", "1")]:
        output = tmp_path / (name + ".pt")
        merge_infer.main(
            [
                "--dummy",
                "--adapter",
                str(raw),
                "--prompt",
                "a cobalt lantern",
                "--strength",
                strength,
                "--steps",
                "2",
                "--out",
                str(output),
            ]
        )
        latents.append(torch.load(output, weights_only=True)["latents"])
    assert torch.equal(latents[1], latents[2])
    assert not torch.equal(latents[0], latents[1])


def test_scoped_native_training_and_inference_use_the_same_profile():
    from particle_sliders.inference import open_inference
    from particle_sliders.lifecycle import SessionConfig

    from qwen_image_sliders.cycle28_lifecycle import BACKEND, BACKEND_NAME, INFERENCE

    config = SessionConfig(
        BACKEND_NAME,
        "random-qwen-image-fixture",
        dummy=True,
        steps=2,
        records_per_pair=1,
        trajectory_steps=2,
        height=32,
        width=32,
        rows=[
            {"neutral": "a red cup", "positive": "a shiny red cup"},
            {"neutral": "a blue bowl", "positive": "a shiny blue bowl"},
        ],
    )
    request = {
        "prompt": "amber pottery",
        "seed": 11,
        "height": 32,
        "width": 32,
        "steps": 2,
        "strength": 1.0,
        "output_type": "latent",
    }
    with BACKEND.open(config) as session:
        session.train(stop_after=2)
        expected = session.render(**request)
        packet = session.export_inference(selection="raw")
    assert packet["specification"]["backend"] == BACKEND_NAME
    with open_inference(packet, backend=INFERENCE) as replay:
        assert torch.equal(replay.render(**request), expected)
