"""Route a merged adapter through the same qwen-slider-infer command."""

import argparse
import sys
from pathlib import Path


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    from .infer import main as single

    first = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    first.add_argument("--adapter", type=Path)
    candidate = first.parse_known_args(argv)[0].adapter
    if candidate is None or not candidate.is_file():
        return single(argv)
    from safetensors import SafetensorError

    from .checkpoint import read_metadata

    try:
        v2 = read_metadata(candidate).get("profile") in ("anima-2b-v2", "particle-joint2-r16-v1")
    except (ValueError, SafetensorError):
        v2 = False
    if v2:
        from .cycle28_infer import main

        return main(argv)
    try:
        from particle_slider_merging.union import is_union
    except ImportError:
        return single(argv)
    if not is_union(candidate):
        return single(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dummy", action="store_true")
    args = parser.parse_args(argv)
    if args.dummy and (args.model_dir is not None or args.device != "cpu" or args.out.suffix != ".pt"):
        parser.error("dummy inference uses CPU and requires a .pt output")
    if not args.dummy and (not args.model_dir or args.out.suffix.lower() != ".png"):
        parser.error("native merged inference requires a staged --model-dir and a .png output")
    from .merge_provider import merge

    options = {"device": args.device}
    if args.model_dir:
        options["model_dir"] = str(args.model_dir)
    if args.cache_dir:
        options["cache_dir"] = str(args.cache_dir)
    native = {
        "prompt": args.prompt,
        "steps": min(args.steps, 4) if args.dummy else args.steps,
        "height": 32 if args.dummy else args.height,
        "width": 32 if args.dummy else args.width,
    }
    output_type = "latent" if args.dummy else "pil"
    with merge.open_inference(
        args.adapter,
        options=options,
        operation="render",
        strength=args.strength,
        output_type=output_type,
        native_request=native,
    ) as session:
        result = session.render(seed=args.seed, strength=args.strength, output_type=output_type, **native)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.dummy:
        import torch

        torch.save({"latents": result}, args.out)
    else:
        (result[0] if isinstance(result, list) else result).save(args.out)
    print(args.out)
