"""Use the original PG 0.9.5 Qwen strict factory for historical RAW unions."""

from particle_slider_merging.image_projections import native_image_provider


def _archive(packet):
    from importlib.metadata import version
    from qwen_image_strict.inference import BACKEND
    from qwen_image_strict.provenance import verify_sources

    spec = packet["specification"]
    recorded = spec["configuration"]["execution"]["sources"]
    if (
        version("particlegan") != "0.9.5"
        or recorded != verify_sources()
        or recorded.get("base_commit") != "a0090e51a819adaae2890038767dd39c9a231928"
        or recorded.get("core", {}).get("commit") != "3dd672a7f9b8c169daef90fd63e4bb42b9ddc423"
        or spec["factory_sources"] != BACKEND._sources()
    ):
        raise ValueError("Qwen historical RAW requires its original PG 0.9.5 strict sources")
    return spec


merge = native_image_provider("qwen-image-pg095", ("qwen-image-native-strict",), "qwen", identity=_archive)
