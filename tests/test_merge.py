import torch
from particle_slider_merging.task import merge

from qwen_image_sliders.adapters import AdapterBank
from qwen_image_sliders.checkpoint import metadata, save_adapter
from qwen_image_sliders.contracts import formulation
from qwen_image_sliders.merge_provider import merge as provider
from qwen_image_sliders.tiny import TinyRuntime


def test_signed_native_union_and_zero_strength(tmp_path):
    runtime = TinyRuntime(7)
    stamp, declared = formulation()
    weights = (0.8, -0.3)
    probe = torch.randn(
        2, 3, runtime.model.config.num_attention_heads * runtime.model.config.attention_head_dim
    )
    sources, expected = [], []
    for seed, weight in enumerate(weights, 19):
        torch.manual_seed(seed)
        bank = AdapterBank(runtime.model, stamp)
        particles = torch.randn(*bank.particle_shape)
        try:
            for layer in bank.layers:
                torch.nn.init.normal_(layer.up.weight)
            path = tmp_path / f"adapter-{seed}.safetensors"
            save_adapter(path, bank.state_dict(), particles, metadata(runtime, bank, stamp, declared))
            sources.append((path, weight))
            expected.append([layer(probe, particles).detach() for layer in bank.layers])
        finally:
            bank.close()
    output = tmp_path / "merged.safetensors"
    merge("qwen-image", sources, output)
    with provider.open_inference(output, operation="render") as merged:
        for index, branch in enumerate(merged.bank.layers):
            torch.testing.assert_close(
                branch(probe, merged.particles),
                weights[0] * expected[0][index] + weights[1] * expected[1][index],
                rtol=0,
                atol=0,
            )
        request = {
            "prompt": "a red cup",
            "seed": 7,
            "height": 32,
            "width": 32,
            "steps": 2,
            "output_type": "latent",
        }
        off = merged.render(**request, strength=0)
        on = merged.render(**request, strength=0.5)
    assert not torch.equal(off, on)
    vanilla = runtime.sample(
        runtime.encode(request["prompt"]), **{k: v for k, v in request.items() if k != "prompt"}
    )
    torch.testing.assert_close(off, vanilla, atol=0, rtol=0)


def test_native_v2_exports_through_the_merge_command(tmp_path):
    from test_lifecycle_ownership import config

    from qwen_image_sliders.lifecycle import BACKEND
    from qwen_image_sliders.merge_infer import main as sample

    paths = [tmp_path / name for name in ("first.pt", "second.pt")]
    with BACKEND.open(config(ema_decay=None)) as training:
        for step, path in enumerate(paths, 1):
            training.train(stop_after=step)
            training.export_inference(path)
    output = tmp_path / "combined.safetensors"
    merge("qwen-image", [(paths[0], 0.75), (paths[1], -0.25)], output)
    for strength in (0, 1):
        target = tmp_path / f"latents-{strength}.pt"
        sample(
            [
                "--adapter",
                str(output),
                "--prompt",
                "a red cup",
                "--dummy",
                "--steps",
                "2",
                "--strength",
                str(strength),
                "--out",
                str(target),
            ]
        )
    off, on = [
        torch.load(tmp_path / f"latents-{strength}.pt", weights_only=True)["latents"] for strength in (0, 1)
    ]
    assert torch.isfinite(on).all() and not torch.equal(off, on)
