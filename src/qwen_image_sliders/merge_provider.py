"""Native Qwen 2.1 merge and sampling, alongside the original single-file reader."""

from contextlib import ExitStack

from particle_slider_merging.image_projections import install_branches, native_image_provider
from particle_slider_merging.union import open_union, read_manifest, write_union

MODEL = "qwen-image"
_BACKENDS = ("qwen", "qwen-anima-v2", "qwen-anima-v2-image")
_RAW = native_image_provider(MODEL, _BACKENDS, "qwen")


def _stable(path):
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(str(path), framework="np") as f:
            return "qwen_image_sliders" in (f.metadata() or {})
    except (ValueError, OSError, SafetensorError):
        return False


def _identity(path, model):
    import torch
    from safetensors.torch import load_file

    from .adapters import RoutedProjection
    from .checkpoint import read_metadata
    from .contracts import PROTOCOL, formulation, formulation_record

    if not _stable(path):
        from particle_slider_merging.native import raw_identity

        return raw_identity(path, _BACKENDS)
    meta = read_metadata(path)
    modern = meta.get("profile") in ("anima-2b-v2", "particle-joint2-r16-v1")
    if modern:
        from . import cycle28

        if meta["profile"] == cycle28.JOINT2_PROFILE:
            # Every joint2 branch routes through its own slider's shared mixing net;
            # the shared branch installer copies per-branch state only.
            raise ValueError("Merging joint2 shared-net Qwen adapters is not supported yet")
    protocol = cycle28.PROTOCOLS[meta["profile"]] if modern else PROTOCOL
    if meta["protocol"] != protocol or meta.get("attribution") != "Built with Qwen":
        raise ValueError("Expected a native Qwen-Image 2.1 adapter")
    state = load_file(str(path))
    targets = meta["targets"]
    first = state["bank.layers.0.down.weight"]
    if first.ndim != 2 or first.shape[1] < 1 or not targets:
        raise ValueError("Invalid Qwen projection width or targets")
    width = first.shape[1]
    if modern:
        winner = cycle28.require_profile(cycle28.CYCLE28_PROFILE)
        names = [
            f"transformer_blocks.{i}.attn.{part}"
            for i in range(len(targets) // 4)
            for part in cycle28.PROJECTIONS
        ]
        release = meta["shared_api"]["particlegan_version"]
        if meta["formulation"] != winner.geometry(pg_version=release) or names != targets:
            raise ValueError("Invalid Qwen cycle28 formulation or placement")
        with torch.device("meta"):
            projection = winner.Cycle28Branch(width, width)
        shape = (winner.PARTICLES, winner.PARTICLE_DIM)
    else:
        stamp, declared = formulation(declared=meta["formulation"]["declared"])
        if meta["formulation"] != formulation_record(stamp, declared) or targets != [
            f"transformer_blocks.{i}.attn.to_out.0" for i in range(len(targets))
        ]:
            raise ValueError("Unsupported Qwen formulation or target order")
        with torch.device("meta"):
            projection = RoutedProjection(torch.nn.Linear(width, width), stamp)
        shape = (declared["parts"], declared["particle_dim"])
    wanted = {
        f"bank.layers.{i}.{key}": tuple(t.shape)
        for i in range(len(targets))
        for key, t in projection.state_dict().items()
    }
    wanted["particles"] = shape
    if {key: tuple(t.shape) for key, t in state.items()} != wanted:
        raise ValueError("Invalid native Qwen projection/particle schema")
    if any(v.dtype != torch.float32 or not torch.isfinite(v).all() for v in state.values()):
        raise ValueError("Native Qwen slider values must be finite FP32")
    # Runtime, targets and routing geometry identify the cohort. Training step,
    # teacher and optimizer can legitimately differ across two fitted sliders.
    cohort = {
        k: meta[k]
        for k in (
            "format",
            "base",
            "targets",
            "model_config_sha256",
            "scheduler_config_sha256",
            "shared_api",
            "product_sources",
            "diffusers_commit",
            "protocol",
            "validation_kind",
        )
    }
    if modern:
        cohort["profile"] = meta["profile"]
    else:
        cohort["core_commit"] = meta["core_commit"]
    cohort["tensor_shapes"] = wanted
    return cohort


def merge(request):
    if request["model"] != MODEL:
        raise ValueError("Expected qwen-image")
    return write_union(request, validate=_identity)


def _open(path, **kwargs):
    cohort = read_manifest(path, model=MODEL)["cohort"]
    if "tensor_shapes" not in cohort:
        return _RAW.open_inference(path, **kwargs)
    if kwargs.get("operation", "render") != "render":
        raise ValueError("Native Qwen safetensors inference provides image rendering")
    return StableSession(path, kwargs.get("options") or {})


merge.open_inference = _open


class StableSession:
    """Own one Qwen runtime and independently loaded branches across renders."""

    def __init__(self, artifact, options, runtime=None):
        import torch

        from .adapters import AdapterBank
        from .checkpoint import load_adapter, metadata, read_metadata
        from .contracts import formulation, formulation_record
        from .cycle28_archive import expected_for

        self.stack = ExitStack()
        try:
            leaves = self.stack.enter_context(open_union(artifact, model=MODEL))
            meta = read_metadata(leaves[0][0])
            modern = meta.get("profile") == "anima-2b-v2"  # joint2 unions are refused at merge time
            if modern:
                from . import cycle28
            if runtime is None:
                if meta["validation_kind"] == "tiny-native-random-weights-synthetic-text":
                    from .tiny import TinyRuntime

                    if options.get("device", "cpu") != "cpu" or options.get("model_dir"):
                        raise ValueError("The fixture adapter requires its original CPU fixture")
                    runtime = TinyRuntime(meta["base"]["fixture_seed"])
                else:
                    from .runtime import Runtime

                    if not options.get("model_dir"):
                        raise ValueError("A staged Qwen model_dir is required")
                    loader = cycle28.Runtime if modern else Runtime
                    runtime = loader(
                        options["model_dir"],
                        allow_hub=False,
                        cache_dir=options.get("cache_dir"),
                        device=options.get("device", "cpu"),
                    )
            self.runtime = runtime
            if modern:
                self.bank = cycle28.Bank(runtime.model, cycle28.CYCLE28_PROFILE).to(runtime.device)
            else:
                stamp, declared = formulation(declared=meta["formulation"]["declared"])
                self.bank = AdapterBank(runtime.model, stamp).to(runtime.device)
            self.stack.callback(self.bank.close)
            expected = (
                cycle28.metadata(runtime, self.bank)
                if modern
                else metadata(runtime, self.bank, stamp, declared)
            )
            self.particles = torch.empty(self.bank.particle_shape, device=runtime.device)
            # The original product reader verifies every stored tensor and the
            # model/config/source hashes. Load the primary source last so its
            # mutable bank and cloud are live when the projection hooks run.
            from safetensors.torch import load_file

            states = []
            for path, _ in leaves:
                expected_i = expected
                if modern:
                    expected_i = expected_for(expected, read_metadata(path))
                else:
                    declared_i = read_metadata(path)["formulation"]["declared"]
                    expected_i = dict(expected, formulation=formulation_record(stamp, declared_i))
                load_adapter(path, self.bank, self.particles, expected_i)
                states.append(load_file(str(path)))
            primary = states[0]
            self.bank.load_state_dict({k[5:]: v for k, v in primary.items() if k.startswith("bank.")})
            self.particles.copy_(primary["particles"])
            self.stack.callback(
                install_branches(
                    {f"bank.layers.{i}": layer for i, layer in enumerate(self.bank.layers)},
                    states,
                    [weight for _, weight in leaves],
                    particles_key="particles",
                )
            )
        except BaseException:
            self.close()
            raise

    def render(
        self,
        *,
        prompt,
        strength=1.0,
        seed=42,
        height=512,
        width=512,
        steps=40,
        output_type="pil",
        images=None,
    ):
        import torch

        from .contracts import validate_shape, validate_strength

        validate_shape(height, width)
        validate_strength(strength)
        if images is not None or steps < 1:
            raise ValueError("Expected a text-to-image Qwen request with positive steps")
        with self.bank.active(self.particles, strength), torch.no_grad():
            return self.runtime.sample(
                self.runtime.encode(prompt),
                seed=seed,
                height=height,
                width=width,
                steps=steps,
                output_type=output_type,
            )

    def close(self):
        self.stack.close()
        self.runtime = self.bank = self.particles = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
