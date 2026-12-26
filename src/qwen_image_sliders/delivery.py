"""Joint2 delivery. Keep the source-pinned legacy and cycle28 writer in train.py unchanged."""

import json

import torch
from huggingface_hub.utils import WeakFileLock
from particle_sliders.export_v2 import EXPORT_V2, export_weights, write_receipt
from particle_sliders.lifecycle import atomic_json, atomic_save

from .checkpoint import save_adapter
from .contracts import file_digest
from .train import _check_history, _existing_output, step_context


def delivery_weights(binding, options):
    # Each neutral prompt contributes several native trajectory positions.
    groups = [row["neutral"] for row in options["rows"] for _ in range(options.get("records_per_pair", 2))]
    game = binding.game
    # The flat optimizer ParameterList shares the hooked Bank's actual leaves.
    return export_weights(
        game, adapter=game.backend.adapter, groups=groups, observation=binding.observation
    )


def write_delivery(binding, meta, config, outdir, resume, stop):
    game = binding.game
    config = dict(config, export_policy=EXPORT_V2, delivery_source_sha256=file_digest(__file__))
    identity = dict(schema="qwen-native-engine-training-v1", metadata=meta, run_config=config)
    full, raw = outdir / "training.pt", outdir / "adapter.safetensors"
    proof = outdir / "adapter.safetensors.export-v2.json"
    outdir.mkdir(parents=True, exist_ok=True)
    with WeakFileLock(outdir / ".qwen-training.lock", timeout=1):
        existing = _existing_output(outdir, resume)
        if proof.is_symlink() or (proof.exists() and (not existing or not proof.is_file())):
            raise ValueError("Unexpected Qwen export receipt in the output directory")
        first = 1
        if resume:
            state = torch.load(resume, map_location=game.device, weights_only=True)
            if any(state.get(k) != value for k, value in identity.items()):
                raise ValueError("Resume base, objective, source, prompts or fixed training budget differs")
            completed = state["game"]["completed_steps"]
            final_export = not existing and completed == stop == config["steps"]
            if completed >= stop and not final_export:
                raise ValueError("resume stop-after must exceed the completed checkpoint step")
            if existing:
                first = _check_history(outdir, state)
            else:
                first = None if final_export else completed + 1
            game.load_state_dict(state["game"])
            del state

        stats = None
        with (outdir / "train.jsonl").open("a", buffering=1) as stream:
            while game.completed_steps < stop:
                stats = step_context(game)
                stream.write(json.dumps(stats) + "\n")
                print(json.dumps(stats), flush=True)
        snapshot = game.state_dict()
        atomic_save(full, dict(identity, game=snapshot))
        training = dict(
            config,
            completed_steps=game.completed_steps,
            export="raw",
            ema=None,
            normalization_records=game.normalization_records,
            controls_excluded_from_normalization=True,
            response_scale=game.response_scale,
            recipe=snapshot["config"]["recipe"],
        )
        del snapshot
        exported = dict(meta, training=training)
        with delivery_weights(binding, config) as receipt:
            save_adapter(raw, game.backend.adapter.state_dict(), game.backend.particles, exported)
        write_receipt(raw, dict(receipt, full_sha256=file_digest(full), completed_steps=game.completed_steps))
        atomic_json(outdir / "run.json", dict(metadata=exported, last=stats, first_logged_step=first))
