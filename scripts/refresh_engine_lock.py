"""Refresh the canonical delivery runtime from the exact installed public core/PG release.

Historical cohort locks and the isolated HyperGAN/HNDL candidate are immutable.
"""

import argparse
import hashlib
import importlib
import json
from importlib import metadata
from pathlib import Path


def closure(package):
    root = Path(importlib.import_module(package).__file__).resolve().parent
    return {
        path.relative_to(root.parent).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-commit", required=True)
    args = parser.parse_args()
    core = metadata.distribution("particle-sliders-core")
    direct = json.loads(core.read_text("direct_url.json") or "{}")
    if core.version != "0.18.1" or direct.get("vcs_info", {}).get("commit_id") != args.core_commit:
        raise ValueError("install the exact reviewed public VCS core0.18.1 commit first")
    if metadata.version("particlegan") != "0.18.1":
        raise ValueError("install released ParticleGAN0.18.1 first")
    root = Path(__file__).resolve().parents[1]
    package = root / "src/qwen_image_sliders"
    manifest = (root / "backend.lock.json").read_bytes()
    if (package / "backend.lock.json").read_bytes() != manifest:
        raise ValueError("packaged Qwen model manifest differs")
    document = json.loads(manifest)
    if document["particlegan"]["source_sha256"] != closure("particlegan"):
        raise ValueError("delivery must retain the recorded ParticleGAN release")
    original = document["core"]["source_sha256"]
    sources = closure("particle_sliders") | closure("concept_slider_core")
    if original.keys() - sources.keys():
        raise ValueError("delivery pin cannot remove files from the recorded engine")
    delivery = {
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "commit": args.core_commit,
        "source_sha256": {k: v for k, v in sorted(sources.items()) if original.get(k) != v},
    }
    (package / "installed-core.json").write_text(json.dumps(delivery, indent=2) + "\n")


if __name__ == "__main__":
    main()
