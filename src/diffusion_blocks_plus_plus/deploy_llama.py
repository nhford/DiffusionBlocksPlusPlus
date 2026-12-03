import argparse
import gc
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pandas
import torch
from liger_kernel.transformers import apply_liger_kernel_to_llama
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, LlamaForCausalLM

import wandb

from .llama.config import (
    LlamaDiTRunConfig,
    LlamaTestConfig,
    LlamaTrainConfig,
    load_config,
    save_config,
)
from .llama.data import load_data
from .mauve_eval import score_file


def train_model(
    model: LlamaForCausalLM,
    dataloader: DataLoader,
    device: torch.device,
    train_config: LlamaTrainConfig,
) -> list[dict]:
    print(
        f"Training model on {len(dataloader.dataset)} samples for {train_config.num_epochs} epochs."  # type: ignore[reportArgumentType]
    )
    model.to(device)  # type: ignore[reportArgumentType]
    model.train()

    optimizer = AdamW(model.parameters(), lr=train_config.learning_rate)
    scheduler = LambdaLR(
        optimizer=optimizer,
        lr_lambda=lambda step: min((step + 1) / train_config.warmup_steps, 1.0),
    )

    results = []
    for epoch_idx in tqdm(range(train_config.num_epochs), desc="Epoch"):
        progress = tqdm(dataloader, leave=False, desc="Batch")
        for batch_idx, batch in enumerate(progress):
            token_ids = batch["input_ids"].to(device)
            masked_positions = batch["attention_mask"].to(device)

            # Ignore padded targets. HF shifts the labels internally, and the
            # Liger-patched forward fuses the lm_head with the cross entropy so
            # the full logits tensor is never materialized.
            labels = token_ids.masked_fill(masked_positions == 0, -100)
            loss = model(
                input_ids=token_ids, attention_mask=masked_positions, labels=labels
            ).loss
            loss.backward()

            current_lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            step = epoch_idx * len(dataloader) + batch_idx
            results.append({"step": step, "loss": loss.item()})
            if wandb.run is not None:
                wandb.log(
                    {
                        "train/step": step,
                        "train/loss": loss.item(),
                        "train/lr": current_lr,
                    }
                )
            progress.set_postfix({"loss": loss.item()})
    return results


@torch.no_grad
def evaluate_model(
    model: LlamaForCausalLM,
    dataloader: DataLoader,
    device: torch.device,
):
    """Predict every token in a dataset using NTP and return the accuracy."""
    model.to(device)  # type: ignore[reportArgumentType]
    model.eval()

    # We know the dataset has a length
    print(f"Evaluating model on {len(dataloader.dataset)} samples.")  # type: ignore[reportArgumentType]

    num_examples = 0
    num_correct = 0

    progress = tqdm(dataloader, desc="Batch")
    for batch_idx, batch in enumerate(progress):
        token_ids = batch["input_ids"].to(device)
        masked_positions = batch["attention_mask"].to(device)

        logits = model(input_ids=token_ids, attention_mask=masked_positions).logits
        predictions = logits[:, :-1].argmax(-1)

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
    model: LlamaForCausalLM,
    dataloader: DataLoader,
    tokenizer,
    device: torch.device,
    test_config: LlamaTestConfig,
    *,
    output_path: Path,
    mauve_output: Path | None = None,
) -> None:
    """Generate continuations from held-out prefixes, save JSONL, and score it."""

    torch.manual_seed(test_config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(test_config.seed)
    model.to(device)  # type: ignore[reportArgumentType]
    model.eval()

    required_tokens = test_config.prompt_tokens + test_config.reference_tokens
    records = []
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
        expanded_ids = prompt_ids.to(device).repeat_interleave(
            test_config.num_generations, dim=0
        )
        expanded_mask = torch.ones_like(expanded_ids)
        generated = model.generate(
            input_ids=expanded_ids,
            attention_mask=expanded_mask,
            max_new_tokens=test_config.generation_tokens,
            do_sample=test_config.temperature > 0,
            temperature=test_config.temperature
            if test_config.temperature > 0
            else None,
            top_k=None,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=pad_token_id,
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
    parser = argparse.ArgumentParser(prog="deploy_llama.py")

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

    wandb.init(
        project="dblocks-tinystories",
        job_type=action,
        name=args.wandb_name if args.wandb_name is not None else args.name,
        config=asdict(run_config),
    )

    train_dataloader, test_dataloader = load_data(
        run_config.data_config, load_train=action != "test"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Patch HF Llama (RMSNorm, RoPE, SwiGLU, fused linear cross entropy)
    # before the model is instantiated. Liger's kernels require a GPU.
    if device.type == "cuda":
        apply_liger_kernel_to_llama(
            rope=True,
            rms_norm=True,
            swiglu=True,
            cross_entropy=False,
            fused_linear_cross_entropy=True,
        )

    if checkpoint_load_path is None:
        model = LlamaForCausalLM(run_config.model_config)
    else:
        model = LlamaForCausalLM.from_pretrained(checkpoint_load_path)

    if action == "train":
        if run_config.train_config is None:
            raise ValueError("train_config must not be none when training")
        assert train_dataloader is not None
        results_dict = train_model(
            model=model,
            dataloader=train_dataloader,
            device=device,
            train_config=run_config.train_config,
        )

        model.save_pretrained(checkpoint_save_path, max_shard_size="1GB")

        Path(metrics_save_path).parent.mkdir(parents=True, exist_ok=True)
        pandas.DataFrame(results_dict).to_csv(metrics_save_path)

        config_save_path.parent.mkdir(parents=True, exist_ok=True)
        save_config(config_save_path, run_config)

    if action == "evaluate":
        evaluate_model(
            model=model,
            dataloader=test_dataloader,
            device=device,
        )

    if action == "test":
        if run_config.test_config is None:
            raise ValueError("test_config must not be none when testing")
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
            run_config.test_config,
            output_path=output_path,
            mauve_output=args.mauve_output,
        )

    wandb.finish()
