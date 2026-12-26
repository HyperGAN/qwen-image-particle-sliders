"""Recover publication of the installed trainer's completed FULL checkpoint."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub.utils import WeakFileLock
from particle_sliders.lifecycle import atomic_json
from safetensors import SafetensorError

from . import train
from .checkpoint import read_metadata
from .contracts import file_digest


def _published_step(export, checkpoint):
    training = export.get("training", {})
    step = training.get("completed_steps")
    if (
        type(step) is not int
        or not 1 <= step <= checkpoint["game"]["completed_steps"]
        or any(export.get(key) != value for key, value in checkpoint["metadata"].items())
        or any(training.get(key) != value for key, value in checkpoint["run_config"].items())
    ):
        raise ValueError("Existing publication belongs to a different Qwen checkpoint or recipe.")
    return step


def _history(outdir, completed, receipt, published):
    first = previous = last = None
    with (outdir / "train.jsonl").open() as log:
        for line in log:
            last = json.loads(line)
            step = last.get("step") if isinstance(last, dict) else None
            if type(step) is not int or step < 1 or (previous is not None and step != previous + 1):
                raise ValueError("Training log contains a gap or duplicate step.")
            if first is None:
                first = step
            if step == published and last != receipt["last"]:
                raise ValueError("Training log differs from its published receipt.")
            previous = step
    empty_export = previous is None and published == completed and receipt["last"] is None
    if not empty_export and previous != completed:
        raise ValueError("Training log does not end at the completed FULL checkpoint.")
    if receipt is not None and (
        first != receipt.get("first_logged_step", first)
        or (published is not None and first is not None and published < first)
    ):
        raise ValueError("Training log does not start at the step recorded by its published receipt.")
    return first, last


def _recover(argv, outdir, checkpoint, state, owner):
    completed = state["game"]["completed_steps"]
    receipt_path = outdir / "run.json"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.is_file() else None
    published = _published_step(receipt["metadata"], state) if receipt is not None else None
    first, last = _history(outdir, completed, receipt, published)
    with TemporaryDirectory(dir=outdir, prefix=".qwen-recovery-") as staging:
        stage = Path(staging)
        # The source-pinned trainer already validates and exports a final FULL into
        # an empty directory. Use the same options, native owner and exact reader.
        owner([*argv, "--resume", str(checkpoint), "--outdir", staging])
        restored = json.loads((stage / "run.json").read_text())
        metadata = restored["metadata"]
        if _published_step(metadata, state) != completed or restored["last"] is not None:
            raise ValueError("Qwen export recovery requires a completed FULL and zero new optimizer steps.")

        raw = outdir / "adapter.safetensors"
        sidecar = outdir / "adapter.json"
        if raw.is_file():
            try:
                previous_metadata = read_metadata(raw)
            except SafetensorError:
                previous_metadata = None  # The prior process can die during the tensor write.
            if (
                previous_metadata is not None
                and _published_step(previous_metadata, state) == completed
                and file_digest(raw) != file_digest(stage / raw.name)
            ):
                raise ValueError("Existing RAW differs from the completed Qwen checkpoint.")
        if sidecar.is_file():
            try:
                previous_metadata = json.loads(sidecar.read_text())
            except json.JSONDecodeError:
                previous_metadata = None  # The original sidecar write can also be interrupted.
            if (
                previous_metadata is not None
                and _published_step(previous_metadata, state) == completed
                and previous_metadata != metadata
            ):
                raise ValueError("Existing adapter metadata differs from the completed Qwen checkpoint.")
        recovered = {"metadata": metadata, "last": last, "first_logged_step": first}
        if published == completed and receipt != recovered:
            raise ValueError("Existing receipt differs from the completed Qwen checkpoint.")
        if "export_policy" in state["run_config"]:
            from particle_sliders.export_v2 import verify_receipt, write_receipt

            calibration = verify_receipt(stage / raw.name)
            if calibration["completed_steps"] != completed:
                raise ValueError("Recovered Qwen export does not match the completed step.")
        for destination in (raw, sidecar):
            staged = stage / destination.name
            if destination.is_file() and file_digest(destination) == file_digest(staged):
                continue
            with staged.open("rb") as stream:
                os.fsync(stream.fileno())
            os.replace(staged, destination)
        if "export_policy" in state["run_config"]:
            # The retained FULL need not serialize to the same bytes as its temporary copy.
            calibration.pop("sha256")
            write_receipt(raw, dict(calibration, full_sha256=file_digest(checkpoint)))
        if receipt != recovered:
            atomic_json(receipt_path, recovered)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    routing = argparse.ArgumentParser(add_help=False)
    routing.add_argument("--outdir", type=Path, default=Path("outputs/warm-light"))
    routing.add_argument("--resume", type=Path)
    routing.add_argument("--profile", choices=("legacy", "anima-2b-v2", "particle-joint2-r16-v1"))
    args, _ = routing.parse_known_args(argv)
    profile = args.profile
    if args.resume and args.resume.is_file():
        state = torch.load(args.resume, map_location="cpu", weights_only=True, mmap=True)
        saved = state["metadata"].get("profile", "legacy")
        if profile and profile != saved:
            raise ValueError("Qwen FULL training profile differs from --profile")
        profile = saved
        del state
    if profile == "legacy":
        profile_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        profile_parser.add_argument("--profile")
        _, argv = profile_parser.parse_known_args(argv)
        owner = train.main
    else:
        from .cycle28_train import main as owner
    if "-h" in argv or "--help" in argv:
        return owner(argv)
    checkpoint = args.outdir / "training.pt"
    if args.resume is not None and checkpoint.is_file() and args.resume.is_file():
        with WeakFileLock(args.outdir / ".qwen-training.lock", timeout=1):
            for name in (
                "training.pt",
                "train.jsonl",
                "adapter.safetensors",
                "adapter.json",
                "run.json",
                "adapter.safetensors.export-v2.json",
            ):
                path = args.outdir / name
                if path.is_symlink() or (path.exists() and not path.is_file()):
                    raise ValueError("Training artifacts in the output directory must be regular files.")
            if not checkpoint.samefile(args.resume) and file_digest(checkpoint) != file_digest(args.resume):
                raise ValueError(
                    "The output directory contains a different checkpoint. Resume into a new directory."
                )
            state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
            if (
                state.get("schema") == "qwen-native-engine-training-v1"
                and state["game"]["completed_steps"] == state["run_config"]["steps"]
            ):
                return _recover(argv, args.outdir, checkpoint, state, owner)
    return owner(argv)


if __name__ == "__main__":
    main()
