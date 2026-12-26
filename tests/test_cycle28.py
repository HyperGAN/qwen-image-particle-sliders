"""CPU native QwenImage21 fixture with the same paired teacher capture as full weights."""

import json
from hashlib import sha256

import pytest
import torch
from safetensors.torch import load_file

from qwen_image_sliders import merge_infer, train_cli
from qwen_image_sliders.checkpoint import read_metadata


def test_default_cli_full_resume_and_native_raw(tmp_path):
    from particle_sliders.export_v2 import EXPORT_V2, verify_receipt

    torch.set_num_threads(1)
    common = ["--dummy", "--seed", "17", "--steps", "2", "--outdir", str(tmp_path / "fit")]
    assert train_cli.main([*common, "--stop-after", "1"]) is None
    full = tmp_path / "fit/training.pt"
    assert train_cli.main([*common, "--resume", str(full)]) is None
    packet = torch.load(full, weights_only=True)
    meta = packet["metadata"]
    signature = packet["game"]["config"]
    assert (meta["profile"], signature["pg_version"], signature["sigma"], signature["response_scale"]) == (
        "particle-joint2-r16-v1",
        "0.18.1",
        0.15,
        1.0,
    )
    assert meta["formulation"]["spectral_norm"] and len(meta["targets"]) == 8
    assert meta["formulation"]["critic"] == "joint2" and meta["formulation"]["shared_net"]
    assert meta["protocol"]["engine"] == "particle_sliders.joint2_game.Joint2Game"
    assert packet["run_config"]["training_field"] == "native-single-image-BCHW-v1"
    assert packet["run_config"]["export_policy"] == EXPORT_V2
    assert len(signature["response_shape"]) == 3
    assert [json.loads(x)["step"] for x in (tmp_path / "fit/train.jsonl").read_text().splitlines()] == [1, 2]
    raw = tmp_path / "fit/adapter.safetensors"
    assert read_metadata(raw)["training"]["completed_steps"] == 2
    assert read_metadata(raw)["training"]["export_policy"] == EXPORT_V2
    receipt = verify_receipt(raw)
    assert receipt["completed_steps"] == 2 and receipt["full_sha256"] == sha256(full.read_bytes()).hexdigest()
    # A terminal FULL repairs missing delivery proof without replaying updates.
    (tmp_path / "fit/adapter.safetensors.export-v2.json").unlink()
    with pytest.raises(FileNotFoundError, match="export-v2"):
        merge_infer.main(
            ["--dummy", "--adapter", str(raw), "--prompt", "cup", "--out", str(tmp_path / "bad.pt")]
        )
    train_cli.main([*common, "--resume", str(full)])
    assert verify_receipt(raw) == receipt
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


@pytest.mark.parametrize("module", ["joint2_field_lifecycle", "cycle28_field_lifecycle"])
def test_scoped_native_training_and_inference_use_the_same_profile(module):
    from importlib import import_module

    from particle_sliders.inference import open_inference
    from particle_sliders.lifecycle import SessionConfig

    lifecycle = import_module("qwen_image_sliders." + module)
    BACKEND, BACKEND_NAME, INFERENCE = lifecycle.BACKEND, lifecycle.BACKEND_NAME, lifecycle.INFERENCE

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


def test_merged_raw_keeps_each_cycle28_cloud_and_signed_projection(tmp_path):
    from particle_slider_merging.task import merge

    from qwen_image_sliders import cycle28
    from qwen_image_sliders.checkpoint import save_adapter
    from qwen_image_sliders.merge_provider import merge as provider
    from qwen_image_sliders.tiny import TinyRuntime

    runtime = TinyRuntime(11)
    probe = torch.randn(1, 4, 32)
    sources, contributions = [], []
    strengths = (0.75, -0.25)
    for index, strength in enumerate(strengths):
        torch.manual_seed(100 + index)
        bank = cycle28.Bank(runtime.model, cycle28.CYCLE28_PROFILE)
        try:
            particles = cycle28.require_profile(cycle28.CYCLE28_PROFILE).shared_particles()
            with torch.no_grad():
                for branch in bank.layers:
                    branch.up.weight.normal_(std=0.05)
                contributions.append([branch(probe, particles) * strength for branch in bank.layers])
            path = tmp_path / f"source-{index}.safetensors"
            save_adapter(path, bank.state_dict(), particles, cycle28.metadata(runtime, bank))
            sources.append((path, strength))
        finally:
            bank.close()
    merged = tmp_path / "merged.safetensors"
    merge("qwen-image", sources, merged, provider=provider)
    with provider.open_inference(merged, operation="render") as native:
        for i, branch in enumerate(native.bank.layers):
            assert torch.equal(branch(probe, native.particles), contributions[0][i] + contributions[1][i])


def test_merge_refuses_joint2_shared_net_adapters(tmp_path):
    from particle_slider_merging.task import merge

    from qwen_image_sliders import cycle28
    from qwen_image_sliders.checkpoint import save_adapter
    from qwen_image_sliders.merge_provider import merge as provider
    from qwen_image_sliders.tiny import TinyRuntime

    runtime = TinyRuntime(11)
    sources = []
    for index in range(2):
        bank = cycle28.Bank(runtime.model)
        try:
            assert bank.profile == cycle28.JOINT2_PROFILE
            assert {id(branch.net) for branch in bank.layers} == {id(bank.net)}
            particles = cycle28.require_profile().shared_particles()
            path = tmp_path / f"joint2-{index}.safetensors"
            save_adapter(path, bank.state_dict(), particles, cycle28.metadata(runtime, bank))
            sources.append((path, 0.5))
        finally:
            bank.close()
    with pytest.raises(ValueError, match="joint2 shared-net"):
        merge("qwen-image", sources, tmp_path / "merged.safetensors", provider=provider)


def test_stock_large_image_penalty_on_native_qwen_fields(monkeypatch):
    from particlegan._unified_v20 import penalty

    from qwen_image_sliders import joint2_field_lifecycle

    torch.set_num_threads(2)
    calls = []
    original = penalty._separable_image_unit_perturbation

    def record_image_probe(value, phase, *, salt):
        calls.append(tuple(value.shape))
        return original(value, phase, salt=salt)

    monkeypatch.setattr(penalty, "_separable_image_unit_perturbation", record_image_probe)
    options = {
        "dummy": True,
        "height": 544,
        "width": 544,
        "trajectory_steps": 2,
        "records_per_pair": 1,
        "steps": 1,
        "seed": 7,
        "rows": [
            {"neutral": "red cup", "positive": "shiny red cup"},
            {"neutral": "blue bowl", "positive": "glossy bowl"},
        ],
    }
    binding = joint2_field_lifecycle.prepare(options)
    try:
        game = binding.game
        row = game.rows[0]
        assert row.row.latent.shape == (1, 8, 1, 34, 34)
        assert game.response_shape == (1, 8, 34, 34)
        assert row.target.numel() == 9248
        # The model still consumes and returns its own tensor layout. Compare
        # every prepared target, neutral and generated coordinate with that path.
        from qwen_image_sliders.cycle28 import NativeResponse

        for field, condition in (("target", row.row.positive), ("neutral", row.row.neutral)):
            with torch.no_grad():
                native = NativeResponse._response(game.backend, row.row, condition=condition, scale=0)
            assert torch.equal(getattr(row, field).unsqueeze(2), native)
        with torch.no_grad():
            native = NativeResponse._response(game.backend, row.row, scale=1)
            assert torch.equal(game.backend.generated(row).unsqueeze(2), native)
        report = game.step()
        assert calls and all(shape[1:] == (8, 34, 34) for shape in calls)
        assert report["step"] == 1 and 0 < report["d_pen"] < float("inf")
    finally:
        binding.close()


def test_pre_field_cycle28_cli_full_and_raw_keep_original_reader(tmp_path):
    from qwen_image_sliders import cycle28, cycle28_lifecycle
    from qwen_image_sliders.teachers import load_prompts
    from qwen_image_sliders.train import _write_training

    torch.set_num_threads(1)
    opts = {
        "rows": load_prompts(None),
        "seed": 7,
        "steps": 2,
        "batch": 2,
        "device": "cpu",
        "dummy": True,
        "height": 32,
        "width": 32,
        "trajectory_steps": 4,
        "records_per_pair": 2,
        "gradient_checkpointing": False,
        "preset": "unified_v20",
        "critic_kind": "paired-form",
    }
    saved = tmp_path / "original"
    binding = cycle28_lifecycle.prepare(opts)
    try:
        game = binding.game
        config = dict(
            opts, recipe_overrides=cycle28_lifecycle.rates(opts), initialization=game.fresh_initialization
        )
        meta = cycle28.metadata(game.backend.runtime, game.backend.adapter)
        _write_training(game, meta, config, saved, None, 1)
        game.step()
        expected = {key: value.detach().clone() for key, value in game.network.state_dict().items()}
    finally:
        binding.close()
    cli = ["--dummy", "--steps", "2", "--outdir", str(saved), "--resume", str(saved / "training.pt")]
    assert train_cli.main(cli) is None
    packet = torch.load(saved / "training.pt", weights_only=True)
    assert "training_field" not in packet["run_config"]
    assert "export_policy" not in packet["run_config"]
    assert not (saved / "adapter.safetensors.export-v2.json").exists()
    assert len(packet["game"]["config"]["response_shape"]) == 4
    assert expected.keys() == packet["game"]["network"].keys()
    assert all(torch.equal(value, packet["game"]["network"][key]) for key, value in expected.items())
    merge_infer.main(
        [
            "--dummy",
            "--adapter",
            str(saved / "adapter.safetensors"),
            "--prompt",
            "blue bowl",
            "--out",
            str(tmp_path / "archive.pt"),
        ]
    )
    assert torch.isfinite(torch.load(tmp_path / "archive.pt", weights_only=True)["latents"]).all()


@pytest.mark.parametrize("backend_name", ["qwen-joint2-image", "qwen-anima-v2-image"])
def test_current_paired_raw_loads_through_installed_cli(tmp_path, backend_name):
    from particle_sliders.lifecycle import SessionConfig, backend

    from qwen_image_sliders import cycle28
    from qwen_image_sliders.checkpoint import save_adapter
    from qwen_image_sliders.teachers import load_prompts

    config = SessionConfig(
        backend_name, "qwen-load", dummy=True, steps=2, seed=17, rows=load_prompts(None)[:2]
    )
    path = tmp_path / "adapter.safetensors"
    with backend(config.backend).open(config) as session:
        game = session.game
        assert game.signature["pg_version"] == "0.18.1"
        assert game.recipe.effective_critic_formulation == "unified_v20"
        bank = game.backend.adapter
        save_adapter(path, bank.state_dict(), game.prior.z, cycle28.metadata(game.backend.runtime, bank))
    output = tmp_path / "latents.pt"
    merge_infer.main(
        ["--dummy", "--adapter", str(path), "--prompt", "blue bowl", "--out", str(output), "--steps", "2"]
    )
    assert read_metadata(path)["shared_api"]["particlegan_version"] == "0.18.1"
    latents = torch.load(output, weights_only=True)["latents"]
    assert latents.numel() > 0 and torch.isfinite(latents).all()


@pytest.mark.parametrize(
    "profile,release",
    [
        ("anima-2b-v2", "0.16.2"),
        ("anima-2b-v2", "0.17.0"),
        ("anima-2b-v2", "0.18.0"),
        ("particle-joint2-r16-v1", "0.17.0"),
        ("particle-joint2-r16-v1", "0.18.0"),
    ],
)
def test_archived_paired_identity_accepts_only_the_recorded_drift(profile, release):
    import copy

    from qwen_image_sliders import cycle28
    from qwen_image_sliders.cycle28_archive import _JOINT2_ARCHIVED, ARCHIVED, expected_for

    current = {
        "profile": profile,
        "shared_api": {"package_version": "0.18.1", "particlegan_version": "0.18.1", "sources": {}},
        "product_sources": {"cycle28.py": "current"},
        "formulation": {"preset": "unified_v20"},
    }
    current["shared_api"]["sources"]["particle_sliders.reference"] = "current"
    stored = copy.deepcopy(current)
    writers = ARCHIVED if profile == cycle28.CYCLE28_PROFILE else _JOINT2_ARCHIVED
    writer = next(record for record in writers if record["shared_api", "particlegan_version"] == release)
    for (*parents, leaf), value in writer.items():
        node = stored
        for key in parents:
            node = node[key]
        node[leaf] = value
    assert expected_for(current, stored) == stored
    other = copy.deepcopy(stored)
    other["shared_api"]["particlegan_version"] = "0.16.2" if release == "0.17.0" else "0.17.0"
    assert expected_for(current, other) is current
    other = copy.deepcopy(stored)
    other["shared_api"]["sources"]["particle_sliders.engine"] = "0" * 64
    assert expected_for(current, other) is current
    other = copy.deepcopy(stored)
    other["product_sources"]["cycle28.py"] = "0" * 64
    assert expected_for(current, other) is current
    other = copy.deepcopy(stored)
    other["formulation"]["preset"] = "unified_v17" if release == "0.18.0" else "unified_v20"
    assert expected_for(current, other) is current
    other_profile = cycle28.JOINT2_PROFILE if profile == cycle28.CYCLE28_PROFILE else cycle28.CYCLE28_PROFILE
    other = dict(stored, profile=other_profile)
    assert expected_for(dict(current, profile=other_profile), other)["product_sources"] == {
        "cycle28.py": "current"
    }
