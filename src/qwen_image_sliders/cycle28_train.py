"""Train Qwen-Image 2.1's native velocity pairs with the joint2 winner (particle-joint2-r16-v1)."""

import argparse
from pathlib import Path

import torch

from . import cycle28, cycle28_field, cycle28_field_lifecycle, cycle28_lifecycle, joint2_field_lifecycle
from .teachers import load_prompts
from .train import _existing_output, _write_training


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        choices=(*cycle28.PROFILES, "legacy"),
        help="fresh default: particle-joint2-r16-v1; anima-2b-v2 resumes archived cycle28 FULL; "
        "use legacy in its pinned environment",
    )
    parser.add_argument("--dummy", action="store_true")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--allow-hub", action="store_true")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--preset", choices=["unified_v20"], default="unified_v20")
    parser.add_argument("--critic", choices=sorted(set(cycle28.CRITICS.values())))
    for key in ("g-lr", "lr", "d-lr-mult", "prior-lr-mult"):
        parser.add_argument("--" + key, type=float)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--trajectory-steps", type=int, default=40)
    parser.add_argument("--records-per-pair", type=int, default=2)
    parser.add_argument("--outdir", type=Path, default=Path("outputs/warm-light"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    args = parser.parse_args(argv)
    if args.stop_after is not None and not 1 <= args.stop_after <= args.steps:
        parser.error("--stop-after must be within the fixed update budget")
    previous = None
    if args.resume:
        previous = torch.load(args.resume, map_location="cpu", weights_only=True, mmap=True)
        saved = previous["metadata"].get("profile")
        if args.profile is not None and args.profile != saved:
            parser.error("--profile differs from the FULL checkpoint's saved profile")
        args.profile = saved
    profile = args.profile or cycle28.PROFILE
    if profile not in cycle28.PROFILES:
        parser.error("legacy runs use qwen-slider-train in their pinned environment")
    critic_kind = cycle28.CRITICS[profile]
    if args.critic not in (None, critic_kind):
        parser.error(f"{profile} uses its {critic_kind} critic")
    opts = dict(
        rows=load_prompts(args.prompts),
        seed=args.seed,
        batch=args.batch,
        steps=args.steps,
        device=args.device,
        dummy=args.dummy,
        height=args.height,
        width=args.width,
        trajectory_steps=args.trajectory_steps,
        records_per_pair=args.records_per_pair,
        gradient_checkpointing=args.gradient_checkpointing,
        preset=args.preset,
        critic_kind=critic_kind,
        **{
            key: getattr(args, key)
            for key in ("lr", "g_lr", "d_lr_mult", "prior_lr_mult")
            if getattr(args, key) is not None
        },
    )
    if args.dummy:
        if args.allow_hub or args.model_dir or args.cache_dir or args.device != "cpu":
            parser.error("--dummy requires CPU and accepts no download options")
        opts.update(height=32, width=32, trajectory_steps=4, steps=min(args.steps, 4))
    lifecycle = joint2_field_lifecycle if profile == cycle28.JOINT2_PROFILE else cycle28_field_lifecycle
    if previous is not None:
        recorded_field = previous["run_config"].get("training_field")
        if recorded_field is None and profile == cycle28.CYCLE28_PROFILE:
            lifecycle = cycle28_lifecycle
        elif recorded_field != cycle28_field.FIELD:
            raise ValueError("Unknown Qwen training field in FULL checkpoint")
    lifecycle.validate(opts)
    cycle28.require_profile(profile)
    deliver = (
        profile == cycle28.JOINT2_PROFILE if previous is None else "export_policy" in previous["run_config"]
    )
    if deliver:
        from .core_profile import require_current_core
        from .delivery import write_delivery

        if profile != cycle28.JOINT2_PROFILE:
            raise ValueError("Qwen Export v2 requires the joint2 image profile")
        require_current_core()
    _existing_output(args.outdir, args.resume)
    runtime = (
        None
        if args.dummy
        else cycle28.Runtime(
            args.model_dir, allow_hub=args.allow_hub, cache_dir=args.cache_dir, device=args.device
        )
    )
    binding = lifecycle.prepare(opts, runtime=runtime, fresh=not args.resume)
    try:
        game = binding.game
        meta = cycle28.metadata(game.backend.runtime, game.backend.adapter)
        init = game.fresh_initialization
        if previous is not None:
            init = previous["run_config"]["initialization"]
            del previous
        config = dict(opts, recipe_overrides=lifecycle.rates(opts), initialization=init)
        if lifecycle is not cycle28_lifecycle:
            config["training_field"] = cycle28_field.FIELD
        stop = min(opts["steps"], args.stop_after or opts["steps"])
        if deliver:
            write_delivery(binding, meta, config, args.outdir, args.resume, stop)
        else:
            _write_training(game, meta, config, args.outdir, args.resume, stop)
    finally:
        binding.close()
