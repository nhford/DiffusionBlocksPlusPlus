#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-base -c configs/ablation-base.yaml --load-ckpt outputs/ablation-base/checkpoint
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-no-freq-fix -c configs/ablation-no-freq-fix.yaml --load-ckpt outputs/ablation-no-freq-fix/checkpoint
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-per-token -c configs/ablation-per-token.yaml --load-ckpt outputs/ablation-per-token/checkpoint
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-no-timestep -c configs/ablation-no-timestep.yaml --load-ckpt outputs/ablation-no-timestep/checkpoint
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-train-embedding-all-blocks -c configs/ablation-train-embedding-all-blocks.yaml --load-ckpt outputs/ablation-train-embedding-all-blocks/checkpoint
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-block -c configs/ablation-block.yaml --load-ckpt outputs/ablation-block-16/checkpoint
uv run -m diffusion_blocks_plus_plus.deploy_llama test -n test-non-dit -c configs/ablation-non-dit.yaml --load-ckpt outputs/ablation-train-non-dit/checkpoint
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-high-noise -c configs/ablation-high-noise.yaml --load-ckpt outputs/ablation-high-noise/checkpoint
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-high-noise-block -c configs/ablation-high-noise-block.yaml --load-ckpt outputs/ablation-high-noise-block/checkpoint
