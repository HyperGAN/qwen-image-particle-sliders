"""Opt-in QwenImage21 staged native source; release/historical cohorts remain separate."""
BASE="c6c66d7c0d573bb5866a68ceb818f4fc7e88d7b2"
CORE="e61aea24da8bbc427b04c779f0d628afd45303ed"
DIFFUSERS="1d5d056ecff3a8c1d887a7dd1aa66ca4a0323458"
BACKEND_NAME="qwen-image-native-strict"
COHORT="qwen-image21-staged-strict-native-engine-v1"
PROFILES={"bfloat16":"qwen-image21-cpu-bf16-pread-encoder-cuda-bf16-dit-vae-math-v2", "float32":"qwen-image21-cpu-fp32-pread-encoder-rounded-bf16-cuda-bf16-dit-vae-math-v2"}
