"""Regenerate the active modern lock from the one reviewed immutable core tree."""

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import tomllib
import zipfile
from pathlib import Path

TARGET = "e61aea24da8bbc427b04c779f0d628afd45303ed"
PREFIX = "packages/particle-sliders-core/"


def regenerate(repository, wheel, destination):
    def git(*arguments):
        return subprocess.check_output(["git", *arguments], cwd=repository)

    if git("rev-parse", "HEAD").decode().strip() != TARGET:
        raise ValueError("the core checkout must be at the exact reviewed commit")
    if git("diff", "--name-only", TARGET, "--", PREFIX).strip():
        raise ValueError("the core package must have no tracked changes before lock generation")
    document = git("show", TARGET + ":" + PREFIX + "pyproject.toml")
    metadata = tomllib.loads(document.decode())
    entries = git("ls-tree", "-r", "--name-only", TARGET, PREFIX + "src").decode().splitlines()
    sources = {}
    for path in entries:
        relative = path.removeprefix(PREFIX + "src/")
        if relative.split("/", 1)[0] not in {"particle_sliders", "concept_slider_core"}:
            raise ValueError("unreviewed core runtime package root: " + relative)
        sources[relative] = hashlib.sha256(git("show", TARGET + ":" + path)).hexdigest()
    with zipfile.ZipFile(wheel) as archive:
        actual = {
            name: hashlib.sha256(archive.read(name)).hexdigest()
            for name in archive.namelist()
            if name.split("/", 1)[0] in {"particle_sliders", "concept_slider_core"}
        }
    if any(sources.get(path) != digest for path, digest in actual.items()):
        raise ValueError("the built core wheel differs from the reviewed Git sources")
    git_paths = sorted(sources)
    sources = actual
    release = json.loads(git("show", TARGET + ":" + PREFIX + "src/particle_sliders/engine_release.json"))
    hypergan_commit = "47bddd1bc639cdd84f25c035a70e336f0608bfa3"
    host = "hypergan[components] @ git+https://github.com/HyperGAN/HyperGAN.git@" + hypergan_commit
    if host not in metadata["project"]["dependencies"] or release["version"] != "0.18.0":
        raise ValueError("core release or HyperGAN component provider differs")
    previous = json.loads(destination.read_text())
    record = {
        **previous,
        "schema": "qwen-hypergan-hndl-candidate-v2",
        "profile": "qwen-image21-hypergan-hndl-engine-v1",
        "product_version": "0.3.0a3",
        "core_commit": TARGET,
        "core_version": metadata["project"]["version"],
        "particlegan_version": release["version"],
        "hypergan_commit": hypergan_commit,
        "core_roots": ["concept_slider_core", "particle_sliders"],
        "core_src_tree": git("rev-parse", TARGET + ":" + PREFIX + "src").decode().strip(),
        "core_git_src_paths": git_paths,
        "core_source_sha256": dict(sorted(sources.items())),
        "core_source_closure_sha256": hashlib.sha256(
            json.dumps(sources, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "core_pyproject_sha256": hashlib.sha256(document).hexdigest(),
        "core_wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        "core_wheel_build": {
            "source_date_epoch": int(git("show", "-s", "--format=%ct", TARGET)),
            "setuptools": importlib.metadata.version("setuptools"),
            "purpose": "Reproducible local qualification artifact; not a published release.",
        },
        "qualification": "CPU software candidate; native model and GPU qualification remain product-specific.",
        "previous_preview": previous["previous_preview"],
    }
    destination.write_text(json.dumps(record, indent=2) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-checkout", type=Path, required=True)
    parser.add_argument("--core-wheel", type=Path, required=True)
    arguments = parser.parse_args()
    destination = Path(__file__).resolve().parents[1] / "src/qwen_image_sliders/hypergan-hndl.lock.json"
    result = regenerate(arguments.core_checkout, arguments.core_wheel, destination)
    print(
        json.dumps(
            {
                "core_commit": result["core_commit"],
                "runtime_files": len(result["core_source_sha256"]),
                "closure_sha256": result["core_source_closure_sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
