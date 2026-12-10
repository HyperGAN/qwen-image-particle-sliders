"""Qwen's native single-image response at the released ParticleGAN BCHW boundary."""

import torch
from torch import nn

from . import cycle28
from .teachers import checked_edit_rms
from .train import response_rows

FIELD = "native-single-image-BCHW-v1"


class ImageResponse(cycle28.NativeResponse):
    def _response(self, row, **kwargs):
        native = super()._response(row, **kwargs)
        if native.ndim != 5 or native.shape[2] != 1:
            raise ValueError("Expected Qwen's native single-image [B,C,1,H,W] velocity")
        return native.squeeze(2)

    def metadata(self):
        result = super().metadata()
        result["response_coordinates"] = FIELD
        return result


def build_game(runtime, records, *, seed, steps, batch, rates, fresh=True, profile=cycle28.PROFILE):
    """Fresh runs train the joint2 winner; archived cycle28 FULL resume with profile=anima-2b-v2."""
    winner = cycle28.require_profile(profile)
    game_class = cycle28.engine(profile)
    torch.manual_seed(seed)
    if (
        sum(
            checked_edit_rms(row["target"], row["neutral"], False) > 1e-8
            for row in records
            if not row["control"]
        )
        < 2
    ):
        raise ValueError("Qwen training requires two nondegenerate noncontrol edits")
    bank = cycle28.Bank(runtime.model, profile).to(runtime.device)
    try:
        particles = winner.shared_particles(device=runtime.device)
        adapter = ImageResponse(runtime, bank, particles)
        prepared = [adapter.prepare(row) for row in response_rows(runtime, records)]
        target = torch.cat([row.target for row in prepared])
        neutral = torch.cat([row.neutral for row in prepared])
        critic = cycle28.make_critic(profile, target.shape[1], runtime.device)
        initialization = None
        if fresh:
            owner = nn.Module()
            owner.add_module("adapter", bank)
            owner.register_parameter("particles", particles)
            initialization = winner.initialize_fresh(
                owner,
                critic,
                seed=seed,
                cohort_id=profile,
                source_identity=runtime.base_identity,
                particles=particles,
            )
        game = game_class(
            adapter,
            prepared,
            critic,
            conditions=winner.pair_condition(target, neutral),
            particles=particles,
            total_steps=steps,
            batch_size=batch,
            seed=seed,
            recipe_overrides=rates,
        )
        game.fresh_initialization = initialization
        game.normalization_records = 0
        return game
    except BaseException:
        bank.close()
        raise
