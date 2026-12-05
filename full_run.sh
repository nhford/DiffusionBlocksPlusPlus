#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple train -c configs/ablation-original.yaml -n ablation-original
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-original -c configs/ablation-original.yaml --load-ckpt outputs/ablation-original/checkpoint

uv run -m diffusion_blocks_plus_plus.deploy_llama train -c configs/ablation-non-dit.yaml -n ablation-train-non-dit
uv run -m diffusion_blocks_plus_plus.deploy_llama test -n test-non-dit -c configs/ablation-non-dit.yaml --load-ckpt outputs/ablation-train-non-dit/checkpoint

uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple train -c configs/ablation-no-freq-fix.yaml -n ablation-no-freq-fix
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-no-freq-fix -c configs/ablation-no-freq-fix.yaml --load-ckpt outputs/ablation-no-freq-fix/checkpoint

uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple train -c configs/ablation-uniform.yaml -n ablation-uniform
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-uniform -c configs/ablation-uniform.yaml --load-ckpt outputs/ablation-uniform/checkpoint

uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple train -c configs/ablation-no-timestep.yaml -n ablation-no-timestep
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-no-timestep -c configs/ablation-no-timestep.yaml --load-ckpt outputs/ablation-no-timestep/checkpoint

uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple train -c configs/ablation-train-embedding-all-blocks.yaml -n ablation-train-embedding-all-blocks
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-train-embedding-all-blocks -c configs/ablation-train-embedding-all-blocks.yaml --load-ckpt outputs/ablation-train-embedding-all-blocks/checkpoint

uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple train -c configs/ablation-block.yaml -n ablation-block-16
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-block-dpmpp_2m-8 -c configs/block-sweep/dpmpp_2m-8.yaml --load-ckpt outputs/ablation-block-16/checkpoint
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-block-dpmpp_2m-64 -c configs/block-sweep/dpmpp_2m-64.yaml --load-ckpt outputs/ablation-block-16/checkpoint
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-block-dpmpp_2s-8 -c configs/block-sweep/dpmpp_2s-8.yaml --load-ckpt outputs/ablation-block-16/checkpoint
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-block-dpmpp_2s-64 -c configs/block-sweep/dpmpp_2s-64.yaml --load-ckpt outputs/ablation-block-16/checkpoint
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-block-karras_euler-8 -c configs/block-sweep/karras_euler-8.yaml --load-ckpt outputs/ablation-block-16/checkpoint
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-block-karras_euler-64 -c configs/block-sweep/karras_euler-64.yaml --load-ckpt outputs/ablation-block-16/checkpoint
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-block-karras_heun-8 -c configs/block-sweep/karras_heun-8.yaml --load-ckpt outputs/ablation-block-16/checkpoint
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-block-karras_heun-64 -c configs/block-sweep/karras_heun-64.yaml --load-ckpt outputs/ablation-block-16/checkpoint
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-block-karras_midpoint-8 -c configs/block-sweep/karras_midpoint-8.yaml --load-ckpt outputs/ablation-block-16/checkpoint
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-block-karras_midpoint-64 -c configs/block-sweep/karras_midpoint-64.yaml --load-ckpt outputs/ablation-block-16/checkpoint

uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple train -c configs/ablation-sequential-blocks.yaml -n ablation-sequential-blocks
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-sequential-blocks -c configs/ablation-sequential-blocks.yaml --load-ckpt outputs/ablation-sequential-blocks/checkpoint

uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple train -c configs/ablation-no-loss-weighting.yaml -n ablation-no-loss-weighting
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n test-no-loss-weighting -c configs/ablation-no-loss-weighting.yaml --load-ckpt outputs/ablation-no-loss-weighting/checkpoint

uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n kv-cache-memory-baseline -c configs/kv-cache-memory-baseline.yaml --load-ckpt outputs/ablation-base/checkpoint
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n kv-cache-memory-uniform -c configs/kv-cache-memory-uniform.yaml --load-ckpt outputs/ablation-uniform/checkpoint
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n kv-cache-memory-baseline-16 -c configs/kv-cache-memory-baseline-16.yaml --load-ckpt outputs/ablation-base/checkpoint
uv run -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test -n kv-cache-memory-uniform-16 -c configs/kv-cache-memory-uniform-16.yaml --load-ckpt outputs/ablation-uniform/checkpoint
