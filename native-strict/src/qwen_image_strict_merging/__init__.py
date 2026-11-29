"""Merge strict Qwen exports with their original execution and prompt profiles."""

from particle_slider_merging.image_projections import native_image_provider

merge = native_image_provider("qwen-image-native-strict", ("qwen-image-native-strict",), "qwen")
