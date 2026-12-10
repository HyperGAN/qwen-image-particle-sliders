"""Qwen's native single-image response at the released ParticleGAN BCHW boundary."""

from functools import partial

from . import cycle28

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


# Fresh runs train the joint2 winner; archived cycle28 FULL resume with profile=anima-2b-v2.
build_game = partial(cycle28.build_game, profile=cycle28.PROFILE, response=ImageResponse)
