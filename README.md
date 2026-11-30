# DiffusionBlocks (ICLR 2026)

<div align="center">
<img alt="overview" src="./overview.jpg" title="overview">
</div>

> We propose **_DiffusionBlocks_**, a principled framework that partitions transformers into independently trainable blocks, reducing memory requirements proportionally while maintaining competitive performance across diverse architectures and tasks.

This is an official implementation of _[DiffusionBlocks](https://arxiv.org/abs/2506.14202)_ on image classification using Vision Transformers (ViT).

## Installation

Please install [uv](https://docs.astral.sh/uv/getting-started/installation/). Then, run:

```bash
# Install dependencies
uv sync

# make sure to login huggingface and wandb
uv run huggingface-cli login
uv run wandb login
```

On macOS, `uv sync` skips `flash-attn`, which requires a supported GPU build
environment. The project does not directly import it, so it is not needed for
installation on a Mac. On Linux, it remains installed by default and requires
a compatible CUDA toolkit (including `nvcc`).

We conducted our experiments in the following environment: Python Version 3.12 and CUDA Version 12.2 H100.

## Training

The model checkpoints are saved in `logs` folder.

**Baseline (ViT):**

```bash
uv run python -m src.diffusion_blocks_plus_plus.deploy_vit train cifar100 --model_type vit
```

**DiffusionBlocks:**

```bash
uv run python -m src.diffusion_blocks_plus_plus.deploy_vit train cifar100 --model_type dblock
```

- **NOTE:** the total epochs in DiffusionBlocks is multiplied by the number of blocks to align the total number of iterations with the baseline as one step in DiffusionBlocks corresponds to training for one block.

<details>

In the base setting, we don't reply on techniques such as heavy data augmentation. In case you want to see the performance with heavy data augmentation and learning rate scheduler, run as follows:

**Baseline (ViT):**

```bash
BATCH_SIZE=128
EPOCHS=1000
POSTFIX="-rand-augment"
WARMUP_STEPS=3900
MODEL_TYPE="dblock"
srun uv run python -m src.diffusion_blocks_plus_plus.deploy_vit train cifar100 \
    --model_type $MODEL_TYPE \
    --batch_size $BATCH_SIZE --num_epochs $EPOCHS --postfix=$POSTFIX \
    --scheduler_type cosine_with_min_lr --num_warmup_steps $WARMUP_STEPS --lr 5e-4 \
    --scheduler_specific_kwargs '{"min_lr": 5e-5}' \
    --add_rand_aug
```

**DiffusionBlocks:**

```bash
BATCH_SIZE=128
EPOCHS=1000
POSTFIX="-rand-augment"
WARMUP_STEPS=$((3900 * 3)) # 3 indicates the number of blocks
MODEL_TYPE="dblock"
srun uv run python -m src.diffusion_blocks_plus_plus.deploy_vit train cifar100 \
    --model_type $MODEL_TYPE \
    --batch_size $BATCH_SIZE --num_epochs $EPOCHS --postfix=$POSTFIX \
    --scheduler_type cosine_with_min_lr --num_warmup_steps $WARMUP_STEPS --lr 5e-4 \
    --scheduler_specific_kwargs '{"min_lr": 5e-5}' \
    --add_rand_aug
```

</details>

## Evaluation

**Baseline (ViT):**

```bash
CKPT_PATH="logs/path-to-last.ckpt"
uv run python -m src.diffusion_blocks_plus_plus.deploy_vit test cifar100 --model_type vit --ckpt_path $CKPT
```

**DiffusionBlocks:**

```bash
CKPT_PATH="logs/path-to-last.ckpt"
uv run python -m src.diffusion_blocks_plus_plus.deploy_vit test cifar100 --model_type dblock --ckpt_path $CKPT
```

Set `--num_inference_steps` to use more inference steps with an existing
checkpoint. Keep `--num_blocks` equal to the block count used during training;
the inference step count is independent and defaults to that block count.

```bash
uv run main.py test cifar100 --model_type dblock \
    --ckpt_path "$CKPT_PATH" --num_blocks 3 --num_inference_steps 12
```

## Llama generation quality

Run autoregressive generation and MAUVE scoring together with `test`:

```bash
uv run python -m diffusion_blocks_plus_plus.deploy_ar_dit_simple test \
    --load-ckpt path/to/checkpoint \
    --config path/to/config.yaml
```

The command defaults to 1,000 held-out prompts, five 50-token generations per
prompt, and a 50-token reference continuation. It writes the JSONL generations
and MAUVE result under `inference_results/llama/`. Use `--n-prompts`,
`--n-generations`, `--prompt-len`, `--ref-len`, `--gen-len`, `--output`, or
`--mauve-output` to change those defaults. MAUVE options are `--mauve-device`,
`--mauve-max-len`, and `--mauve-scale`.
MAUVE uses GPT-2 Large features, scaling factor 0.2, text limit 1,024, automatic
buckets, and seed 25 by default. Generation uses seed 0 by default; use the same
`--seed` when comparing model runs.

Generation uses the checkpoint's configured `bd3_lm_block_size`, denoising one
block at a time. Prompt lengths must be divisible by the block size; the default
32-token prompt aligns with common block sizes such as 1, 8, and 16.

To score generations produced elsewhere, save JSONL records with a `reference`
and either `generation` or a list of `generations`, then run:

```bash
uv run python -m diffusion_blocks_plus_plus.mauve_eval \
    -i inference_results/llama/vanilla-generations.jsonl
```

## Development

**Formatting and Linting**
To format the code, run

```sh
uv run ruff format
```

**Testing**
To test the code, run

```sh
uv run pytest -v
```

## Acknowledgement

The implementation of Vision Transformer in [vit.py](./vit.py) is based on [HuggingFace Transformers](https://github.com/huggingface/transformers). And, the implementation of EDM is based on [Stability-AI/generative-models](https://github.com/Stability-AI/generative-models).  
We are grateful for their work.

## Citation

To cite our work, please use the following BibTeX:

```bibtex
@inproceedings{shing2026diffusionblocks,
  title     = {DiffusionBlocks: Block-wise Neural Network Training via Diffusion Interpretation},
  author.   = {Makoto Shing and Masanori Koyama and Takuya Akiba},
  booktitle = {The Fourteenth International Conference on Learning Representations},
  year      = {2026},
  url       = {https://openreview.net/forum?id=pwVSmK71cS}
}
```
