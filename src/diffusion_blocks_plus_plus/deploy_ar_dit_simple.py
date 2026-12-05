import argparse
import gc
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pandas
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR, LRScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer
from transformers.modeling_outputs import CausalLMOutputWithPast

import wandb

from .llama.attention_masks import (
    build_bd3lm_train_attention_mask,
    mask_to_pos,
)
from .llama.config import (
    LlamaDiTRunConfig,
    LlamaTestConfig,
    LlamaTrainConfig,
    load_config,
    save_config,
)
from .llama.data import (
    build_lambdas,
    load_data,
    prepare_training_batch,
)
from .llama.decoding import generate
from .llama.model import LlamaDiTForCausalLM
from .llama.noise_level_manager import NoiseLevelDistribution, edm_loss_weight
from .llama.samplers import sample
from .llama.vram_tracker import MemoryTracker
from .mauve_eval import score_file


def train_step(
    model: LlamaDiTForCausalLM,
    block_idx: int,
    batch: dict,
    device: torch.device,
    noise_schedule: NoiseLevelDistribution,
    train_config: LlamaTrainConfig,
    optimizer: AdamW,
    memory_tracker: MemoryTracker,
) -> dict:
    """Run one forward/backward/optimizer step of one block on one batch.

    Does not step the LR scheduler. Returns the metrics row for the step,
    including the learning rate the step used.
    """
    lambda_min, lambda_max = (
        model.block_boundaries[block_idx],
        model.block_boundaries[block_idx + 1],
    )
    batch_size, sequence_length = batch["input_ids"].shape

    memory_tracker.reset()
    memory_tracker.measure_mem_weights(block_idx)
    memory_tracker.begin_forward()

    token_ids = batch["input_ids"].to(device)
    assert isinstance(token_ids, torch.Tensor)
    assert token_ids.shape == (batch_size, sequence_length)

    masked_positions = batch["attention_mask"].to(device)
    assert isinstance(masked_positions, torch.Tensor)
    assert masked_positions.shape == (batch_size, sequence_length)

    features, position_ids, lambdas, attention, labels, labels_mask = (
        prepare_training_batch(
            input_ids=token_ids,
            input_embeddings=model.embed_input_ids(token_ids),
            token_mask=masked_positions,
            block_lambda_min=lambda_min,
            block_lambda_max=lambda_max,
            distribution=noise_schedule,
            bd3_lm_block_size=train_config.bd3_lm_block_size,
        )
    )

    outputs: CausalLMOutputWithPast = model(
        inputs_embeds=features,
        attention_mask=attention,
        position_ids=position_ids,
        lam=build_lambdas(features, lambdas, model.timestep_conditioning),
        block_idx=block_idx,
        logits_to_keep=sequence_length - 1,
        use_liger=True,
        labels=labels[:, sequence_length - 1 :],
    )

    memory_tracker.measure_mem_act()

    loss = outputs.loss
    assert isinstance(loss, torch.Tensor)
    assert loss.shape == (batch_size, sequence_length - 1)
    noisy_mask = labels_mask[:, sequence_length - 1 :]

    if train_config.use_loss_weighting:
        weights = edm_loss_weight(lambdas)[:, None].to(loss.dtype)
        weighted_loss = (loss * weights * noisy_mask).sum() / noisy_mask.sum()
        weighted_loss.backward()
        loss = (loss * noisy_mask).sum() / noisy_mask.sum()  # For logging
    else:
        loss = (loss * noisy_mask).sum() / noisy_mask.sum()
        loss.backward()

    memory_tracker.measure_mem_grad(block_idx)

    current_lr = optimizer.param_groups[0]["lr"]
    optimizer.step()

    memory_tracker.measure_mem_optim()

    optimizer.zero_grad()

    return {"loss": loss.item(), "lr": current_lr, **memory_tracker.as_dict()}


def log_train_row(block_idx: int, step: int, row: dict) -> None:
    if wandb.run is None:
        return
    prefix = f"train/block_{block_idx}"
    wandb.log(
        {
            f"{prefix}/step": step,
            f"{prefix}/loss": row["loss"],
            f"{prefix}/lr": row["lr"],
            **{f"vmem/{prefix}/{k}": v for k, v in row.items() if k.startswith("mem_")},
        }
    )


def train_block(
    model: LlamaDiTForCausalLM,
    block_idx: int,
    dataloader: DataLoader,
    device: torch.device,
    noise_schedule: NoiseLevelDistribution,
    train_config: LlamaTrainConfig,
    optimizer: AdamW,
    scheduler: LRScheduler,
    step_offset: int,
):
    model.train()

    memory_tracker = MemoryTracker(model, optimizer, device)

    results = []

    progress = tqdm(dataloader, leave=False, desc="Batch")
    for batch_idx, batch in enumerate(progress):
        row = train_step(
            model,
            block_idx,
            batch,
            device,
            noise_schedule,
            train_config,
            optimizer,
            memory_tracker,
        )
        scheduler.step()
        row = {"batch_idx": batch_idx, **row}
        results.append(row)
        log_train_row(block_idx, step_offset + batch_idx, row)
        progress.set_postfix({"loss": row["loss"]})
    return results


def train_all_blocks_per_batch(
    model: LlamaDiTForCausalLM,
    dataloader: DataLoader,
    device: torch.device,
    noise_schedule: NoiseLevelDistribution,
    train_config: LlamaTrainConfig,
) -> list[dict]:
    """Train with the block loop innermost: epoch > batch > block.

    Requires every block resident on the device (offloading disabled). The
    embedding and all blocks share one optimizer, so the embedding is trained
    on every block. The LR scheduler steps once per batch, so the LR schedule
    counts batches exactly as in the block-outermost loop.
    """
    model.train()
    for param in model.input_embedding.parameters():
        param.requires_grad_(True)

    optimizer = AdamW(
        [
            *model.input_embedding.parameters(),
            *(p for block in model.blocks for p in block.parameters()),
        ],
        lr=train_config.learning_rate,
    )
    scheduler = LambdaLR(
        optimizer=optimizer,
        lr_lambda=lambda step: min((step + 1) / train_config.warmup_steps, 1.0),
    )
    memory_tracker = MemoryTracker(model, optimizer, device)

    results = []
    for epoch_idx in tqdm(range(train_config.num_epochs), leave=False, desc="Epoch"):
        progress = tqdm(dataloader, leave=False, desc="Batch")
        for batch_idx, batch in enumerate(progress):
            for block_idx in tqdm(range(model.num_blocks), leave=False, desc="Block"):
                row = train_step(
                    model,
                    block_idx,
                    batch,
                    device,
                    noise_schedule,
                    train_config,
                    optimizer,
                    memory_tracker,
                )
                row = {"block_idx": block_idx, "batch_idx": batch_idx, **row}
                results.append(row)
                log_train_row(block_idx, epoch_idx * len(dataloader) + batch_idx, row)
            scheduler.step()
            progress.set_postfix({"loss": row["loss"]})
    return results


def train_model(
    model: LlamaDiTForCausalLM,
    dataloader: DataLoader,
    device: torch.device,
    noise_schedule: NoiseLevelDistribution,
    train_config: LlamaTrainConfig,
) -> list[dict]:
    print(
        f"Training model on {len(dataloader.dataset)} samples for {train_config.num_epochs} epochs."  # type: ignore[reportArgumentType]
    )

    results = []

    if wandb.run is not None:
        for block_idx in range(model.num_blocks):
            # Each block gets its own charts, plotted against its own step.
            wandb.define_metric(f"train/block_{block_idx}/step")
            wandb.define_metric(
                f"train/block_{block_idx}/*",
                step_metric=f"train/block_{block_idx}/step",
            )

    if train_config.concurrent_blocks:
        model.disable_offloading = True
        model.set_primary_device(device)
        return train_all_blocks_per_batch(
            model, dataloader, device, noise_schedule, train_config
        )

    for block_idx in tqdm(range(model.num_blocks), desc="Block"):
        model.set_primary_device(device)
        model.set_loaded_block(block_idx)

        train_embedding = (
            not train_config.train_embedding_first_block_only or block_idx == 0
        )
        for param in model.input_embedding.parameters():
            param.requires_grad_(train_embedding)

        optimizer = AdamW(
            model.block_parameters(block_idx, train_embedding),
            lr=train_config.learning_rate,
        )

        scheduler = LambdaLR(
            optimizer=optimizer,
            lr_lambda=lambda step: min((step + 1) / train_config.warmup_steps, 1.0),
        )

        for epoch_idx in tqdm(
            range(train_config.num_epochs), leave=False, desc="Epoch"
        ):
            block_results = train_block(
                model=model,
                block_idx=block_idx,
                dataloader=dataloader,
                device=device,
                noise_schedule=noise_schedule,
                train_config=train_config,
                optimizer=optimizer,
                scheduler=scheduler,
                step_offset=epoch_idx * len(dataloader),
            )
            results += [{"block_idx": block_idx, **row} for row in block_results]

    return results


@torch.no_grad
def evaluate_model(
    model: LlamaDiTForCausalLM,
    dataloader: DataLoader,
    device: torch.device,
    noise_schedule: NoiseLevelDistribution,
    test_config: LlamaTestConfig,
):
    """Predict every token in a dataset using NTP and return the accuracy."""
    model.disable_offloading = test_config.disable_offloading
    model.set_primary_device(device)

    # We know the dataset has a length
    print(f"Evaluating model on {len(dataloader.dataset)} samples.")  # type: ignore[reportArgumentType]

    num_examples = 0
    num_correct = 0

    progress = tqdm(dataloader, desc="Batch")
    for batch_idx, batch in enumerate(progress):
        batch_size, sequence_length = batch["input_ids"].shape

        token_ids = batch["input_ids"].to(device)
        assert isinstance(token_ids, torch.Tensor)
        assert token_ids.shape == (batch_size, sequence_length)

        masked_positions = batch["attention_mask"].to(device)
        assert isinstance(masked_positions, torch.Tensor)
        assert masked_positions.shape == (batch_size, sequence_length)

        clean_embeddings = model.embed_input_ids(token_ids[:, :-1])
        assert clean_embeddings.shape == (
            batch_size,
            sequence_length - 1,
            clean_embeddings.shape[2],
        )

        noisy_embeddings = torch.randn_like(clean_embeddings)

        attention_mask = build_bd3lm_train_attention_mask(
            masked_positions, test_config.bd3_lm_block_size
        )
        assert attention_mask.shape == (
            batch_size,
            1,
            sequence_length * 2 - 2,
            sequence_length * 2 - 2,
        )

        position_ids = mask_to_pos(masked_positions)
        position_ids = torch.cat([position_ids[:, :-1], position_ids[:, 1:]], dim=1)
        assert position_ids.shape == (batch_size, (sequence_length - 1) * 2)

        @torch.no_grad
        def get_logits(
            noisy_embeddings: torch.Tensor,
            lam: float,
            *,
            clean_embeddings=clean_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            sequence_length=sequence_length,
        ) -> torch.Tensor:
            """Get the logit predictions for an embedding's denoised embedding."""
            model.eval()

            inputs_embeds = torch.cat([clean_embeddings, noisy_embeddings], dim=1)

            lambda_tensor = build_lambdas(
                inputs_embeds,
                lam,
                model.timestep_conditioning,
            )

            outputs: CausalLMOutputWithPast = model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                lam=lambda_tensor,
                logits_to_keep=sequence_length - 1,
            )

            logits = outputs.logits
            assert logits is not None
            return logits

        @torch.no_grad
        def data_prediction(noisy_embeddings: torch.Tensor, lam: float) -> torch.Tensor:
            """Predict the clean embedding from a constant variance input."""
            noisy_logits = get_logits(noisy_embeddings, lam)
            return model.embed_output_logits(noisy_logits)

        lambdas = noise_schedule.get_discrete_lambdas(test_config.eval_num_steps)
        noisy_embeddings = sample(
            noisy_embeddings, lambdas, data_prediction, sampler=test_config.sampler
        )
        lambda_final = lambdas[-1]
        predictions = get_logits(noisy_embeddings, lambda_final).argmax(-1)
        assert predictions.shape == (batch_size, (sequence_length - 1))

        correct = predictions == token_ids[:, 1:]
        prediction_targets = masked_positions[:, 1:] & masked_positions[:, :-1]
        correct = correct & prediction_targets

        num_correct += correct.sum().item()
        num_examples += prediction_targets.sum().item()

        progress.set_postfix({"acc": num_correct / num_examples})
        if wandb.run is not None:
            wandb.log(
                {
                    "eval/batch_idx": batch_idx,
                    "eval/running_acc": num_correct / num_examples,
                }
            )

    if wandb.run is not None and num_examples > 0:
        wandb.summary["eval/acc"] = num_correct / num_examples


@torch.no_grad()
def generate_and_score(
    model,
    dataloader: DataLoader,
    tokenizer,
    device: torch.device,
    noise_schedule: NoiseLevelDistribution,
    test_config: LlamaTestConfig,
    *,
    output_path: Path,
    mauve_output: Path | None = None,
) -> None:
    """Generate continuations from held-out prefixes, save JSONL, and score it."""

    torch.manual_seed(test_config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(test_config.seed)
    model.disable_offloading = test_config.disable_offloading
    model.set_primary_device(device)
    model.eval()

    required_tokens = test_config.prompt_tokens + test_config.reference_tokens
    records = []
    kv_cache_bytes = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    for batch in tqdm(dataloader, desc="Generating"):
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        eligible = attention_mask.sum(dim=1) >= required_tokens
        input_ids = input_ids[eligible]
        if not len(input_ids):
            continue
        input_ids = input_ids[: test_config.num_prompts - len(records)]
        prompt_ids = input_ids[:, : test_config.prompt_tokens]
        reference_ids = input_ids[:, test_config.prompt_tokens : required_tokens]
        prompt_ids_device = prompt_ids.to(device)
        prompt_mask = torch.ones_like(prompt_ids_device)
        expanded_ids = prompt_ids_device.repeat_interleave(
            test_config.num_generations, dim=0
        )
        expanded_mask = prompt_mask.repeat_interleave(
            test_config.num_generations, dim=0
        )
        kv_cache = {}
        generated = generate(
            model,
            expanded_ids,
            expanded_mask,
            noise_schedule,
            max_new_tokens=test_config.generation_tokens,
            block_size=test_config.bd3_lm_block_size,
            num_steps=test_config.eval_num_steps,
            sampler=test_config.sampler,
            temperature=test_config.temperature,
            kv_cache=kv_cache,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=pad_token_id,
        )
        kv_cache_bytes = max(
            kv_cache_bytes,
            sum(
                tensor.nbytes
                for cache in kv_cache.values()
                for tensor in (*cache.key_cache, *cache.value_cache)
            ),
        )

        for row_idx, (prompt, reference) in enumerate(
            zip(prompt_ids, reference_ids, strict=True)
        ):
            continuations = generated[
                row_idx * test_config.num_generations : (row_idx + 1)
                * test_config.num_generations,
                test_config.prompt_tokens :,
            ]
            records.append(
                {
                    "prompt": tokenizer.decode(
                        prompt.tolist(), skip_special_tokens=True
                    ),
                    "reference": tokenizer.decode(
                        reference.tolist(), skip_special_tokens=True
                    ),
                    "generations": [
                        tokenizer.decode(ids.tolist(), skip_special_tokens=True)
                        for ids in continuations
                    ],
                }
            )
        if len(records) >= test_config.num_prompts:
            break

    if not records:
        raise ValueError(
            f"No test examples contain {required_tokens} valid tokens; "
            "reduce test_config.prompt_tokens or test_config.reference_tokens."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Saved {len(records)} prompt records to {output_path}")

    memory = {"test/kv_cache_bytes": kv_cache_bytes}
    if device.type == "cuda":
        memory["test/peak_memory_bytes"] = torch.cuda.max_memory_allocated(device)
    if wandb.run is not None:
        wandb.log(memory)
        wandb.summary.update(memory)

    model.to("meta")
    gc.collect()
    torch.cuda.empty_cache()

    result = score_file(
        output_path,
        mauve_output,
        mauve_device=test_config.mauve_device,
        mauve_max_text_length=test_config.mauve_max_text_length,
        mauve_scaling_factor=test_config.mauve_scaling_factor,
    )
    if wandb.run is not None:
        metrics = {
            "test/mauve": result["mauve"],
            "test/frontier_integral": result["frontier_integral"],
            "test/reference_examples": result["reference_examples"],
            "test/generation_examples": result["generation_examples"],
        }
        wandb.log(metrics)
        wandb.summary.update(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="deploy_ar_dit_simple.py")

    parser.add_argument("action")
    parser.add_argument("-i", "--load-ckpt")
    parser.add_argument("-o", "--save-ckpt")
    parser.add_argument("-l", "--log-path")
    parser.add_argument("-c", "--config")
    parser.add_argument("--wandb-name")
    parser.add_argument("-n", "--name")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mauve-output", type=Path)

    args = parser.parse_args()

    if args.action not in ["train", "evaluate", "test"]:
        raise ValueError("Must choose train, evaluate, or test")
    action = args.action

    if args.name is not None:
        default_output_path = Path.cwd() / "outputs" / args.name
    else:
        default_output_path = (
            Path.cwd() / "outputs" / f"run-{datetime.now():%Y-%m-%d_%H-%M-%S}"
        )

    config_save_path = default_output_path / "config.yaml"

    checkpoint_save_path = default_output_path / "checkpoint"
    if args.save_ckpt is not None:
        checkpoint_save_path = Path(args.save_ckpt)

    checkpoint_load_path = args.load_ckpt

    metrics_save_path = default_output_path / "metrics.csv"
    if args.log_path is not None:
        metrics_save_path = Path(args.log_path)

    if action in ["evaluate", "test"] and checkpoint_load_path is None:
        raise ValueError("Must provide model for evaluation or testing")

    run_config = LlamaDiTRunConfig()
    if args.config is not None:
        run_config = load_config(args.config)
    elif action == "test" and checkpoint_load_path is not None:
        checkpoint_config = Path(checkpoint_load_path).parent / "config.yaml"
        if checkpoint_config.exists():
            run_config = load_config(checkpoint_config)

    if action in {"train", "evaluate", "test"}:
        config = asdict(run_config)
        wandb.init(
            project="dblocks-tinystories",
            job_type=action,
            name=args.wandb_name or args.name,
            config=config,
        )

    train_dataloader, test_dataloader = load_data(
        run_config.data_config, load_train=action != "test"
    )

    noise_schedule = NoiseLevelDistribution(**asdict(run_config.noise_config))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if checkpoint_load_path is None:
        # Block boundaries must follow the configured noise distribution.
        run_config.model_config.block_boundaries = noise_schedule.get_block_lambdas(
            run_config.model_config.num_blocks
        )
        model = LlamaDiTForCausalLM(run_config.model_config)
    else:
        model = LlamaDiTForCausalLM.from_pretrained(checkpoint_load_path)

    if action == "train":
        if run_config.train_config is None:
            raise ValueError("train_config must not be none when training")
        assert train_dataloader is not None
        results_dict = train_model(
            model=model,
            dataloader=train_dataloader,
            device=device,
            noise_schedule=noise_schedule,
            train_config=run_config.train_config,
        )

        model.save_pretrained(checkpoint_save_path, max_shard_size="1GB")

        Path(metrics_save_path).parent.mkdir(parents=True, exist_ok=True)
        pandas.DataFrame(results_dict).to_csv(metrics_save_path)

        config_save_path.parent.mkdir(parents=True, exist_ok=True)
        save_config(config_save_path, run_config)

    if action == "evaluate":
        if run_config.test_config is None:
            raise ValueError("test_config must not be none when testing")

        evaluate_model(
            model=model,
            dataloader=test_dataloader,
            device=device,
            noise_schedule=noise_schedule,
            test_config=run_config.test_config,
        )

    if action == "test":
        if run_config.test_config is None:
            raise ValueError("test_config must not be none when testing")
        if (
            run_config.train_config is not None
            and run_config.train_config.bd3_lm_block_size
            != run_config.test_config.bd3_lm_block_size
        ):
            raise ValueError("Training and test block sizes must match")
        tokenizer = AutoTokenizer.from_pretrained(
            run_config.data_config.tokenizer_config.name
        )
        tokenizer.padding_side = run_config.data_config.tokenizer_config.padding_side
        output_path = args.output or (
            Path("inference_results/llama")
            / f"{args.name or Path(checkpoint_load_path).parent.name}-generations.jsonl"
        )
        generate_and_score(
            model,
            test_dataloader,
            tokenizer,
            device,
            noise_schedule,
            run_config.test_config,
            output_path=output_path,
            mauve_output=args.mauve_output,
        )

    if action in ["train", "evaluate", "test"]:
        wandb.finish()
