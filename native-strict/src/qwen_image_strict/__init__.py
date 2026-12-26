"""Opt-in QwenImage21 staged native source; release/historical cohorts remain separate."""
BASE="6b35a69722e7065f295425c0ed26eee53b32e956"
CORE="9e3a89867cf98109c0cc8e8ef7800449697bfdd9"
DIFFUSERS="1d5d056ecff3a8c1d887a7dd1aa66ca4a0323458"
BACKEND_NAME="qwen-image-native-strict"
COHORT="qwen-image21-staged-strict-native-engine-v1"
PROFILES={"bfloat16":"qwen-image21-cpu-bf16-pread-encoder-cuda-bf16-dit-vae-math-v2", "float32":"qwen-image21-cpu-fp32-pread-encoder-rounded-bf16-cuda-bf16-dit-vae-math-v2"}
