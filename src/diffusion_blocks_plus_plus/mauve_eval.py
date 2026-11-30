"""Score JSONL Llama generations against references with MAUVE."""

import argparse
import json
from pathlib import Path

import mauve

LLAMA_RESULTS_DIR = Path("inference_results/llama")
MAUVE_FEATURIZER = "gpt2-large"
MAUVE_SEED = 25


def load_pairs(path: str) -> tuple[list[str], list[str]]:
    records = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    references = [record["reference"] for record in records]
    generations = []
    for record in records:
        outputs = record.get("generations", record.get("generation"))
        generations.extend(outputs if isinstance(outputs, list) else [outputs])
    return references, generations


def score_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    mauve_device: int = -1,
    mauve_max_text_length: int = 1024,
    mauve_scaling_factor: float = 0.2,
) -> dict:
    references, generations = load_pairs(str(input_path))
    result = mauve.compute_mauve(
        p_text=references,
        q_text=generations,
        num_buckets="auto",
        featurize_model_name=MAUVE_FEATURIZER,
        device_id=mauve_device,
        max_text_length=mauve_max_text_length,
        mauve_scaling_factor=mauve_scaling_factor,
        seed=MAUVE_SEED,
        verbose=True,
    )
    print(f"MAUVE: {result.mauve:.6f}")
    print(f"Frontier integral: {result.frontier_integral:.6f}")
    print(f"References: {len(references)}")
    print(f"Generations: {len(generations)}")

    output_path = (
        Path(output_path)
        if output_path
        else (LLAMA_RESULTS_DIR / f"{Path(input_path).stem}_mauve.json")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "input": str(input_path),
        "reference_examples": len(references),
        "generation_examples": len(generations),
        "mauve": result.mauve,
        "frontier_integral": result.frontier_integral,
        "mauve_device": mauve_device,
        "mauve_featurizer": MAUVE_FEATURIZER,
        "mauve_max_text_length": mauve_max_text_length,
        "mauve_scaling_factor": mauve_scaling_factor,
        "mauve_seed": MAUVE_SEED,
    }
    output_path.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Results saved to {output_path}")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Score saved Llama generations against references with MAUVE."
    )
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="JSONL records with reference and generation fields",
    )
    parser.add_argument(
        "--mauve-device",
        type=int,
        default=-1,
        help="MAUVE featurization device (-1 for CPU, 0 or higher for CUDA)",
    )
    parser.add_argument("--mauve-max-len", type=int, default=1024)
    parser.add_argument("--mauve-scale", type=float, default=0.2)
    parser.add_argument(
        "-o",
        "--output",
        help="result JSON path (default: inference_results/llama/<input>_mauve.json)",
    )
    args = parser.parse_args()
    score_file(
        args.input,
        args.output,
        mauve_device=args.mauve_device,
        mauve_max_text_length=args.mauve_max_len,
        mauve_scaling_factor=args.mauve_scale,
    )


if __name__ == "__main__":
    main()
