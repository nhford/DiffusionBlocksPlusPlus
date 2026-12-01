#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple train -c configs/ablation-base.yaml -n ablation-base
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple train -c configs/ablation-no-freq-fix.yaml -n ablation-no-freq-fix
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple train -c configs/ablation-per-token.yaml -n ablation-per-token
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple train -c configs/ablation-no-timestep.yaml -n ablation-no-timestep
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple train -c configs/ablation-train-embedding-all-blocks.yaml -n ablation-train-embedding-all-blocks
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple train -c configs/ablation-block.yaml -n ablation-block-16
uv run -m diffusion_blocks_plus_plus.deploy_llama train -c configs/ablation-non-dit.yaml -n ablation-train-non-dit
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple train -c configs/ablation-high-noise.yaml -n ablation-high-noise
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple train -c configs/ablation-high-noise-block.yaml -n ablation-high-noise-block
