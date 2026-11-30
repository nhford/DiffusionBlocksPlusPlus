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


def main():
    parser = argparse.ArgumentParser(
        description="Score saved Llama generations against references with MAUVE."
    )
    parser.add_argument(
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
    parser.add_argument("--mauve-max-text-length", type=int, default=1024)
    parser.add_argument("--mauve-scaling-factor", type=float, default=0.2)
    parser.add_argument(
        "--output",
        help="result JSON path (default: inference_results/llama/<input>_mauve.json)",
    )
    args = parser.parse_args()

    references, generations = load_pairs(args.input)
    result = mauve.compute_mauve(
        p_text=references,
        q_text=generations,
        num_buckets="auto",
        featurize_model_name=MAUVE_FEATURIZER,
        device_id=args.mauve_device,
        max_text_length=args.mauve_max_text_length,
        mauve_scaling_factor=args.mauve_scaling_factor,
        seed=MAUVE_SEED,
        verbose=True,
    )
    print(f"MAUVE: {result.mauve:.6f}")
    print(f"Frontier integral: {result.frontier_integral:.6f}")
    print(f"References: {len(references)}")
    print(f"Generations: {len(generations)}")

    output_path = (
        Path(args.output)
        if args.output
        else LLAMA_RESULTS_DIR / f"{Path(args.input).stem}_mauve.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            {
                "input": args.input,
                "reference_examples": len(references),
                "generation_examples": len(generations),
                "mauve": result.mauve,
                "frontier_integral": result.frontier_integral,
                "mauve_device": args.mauve_device,
                "mauve_featurizer": MAUVE_FEATURIZER,
                "mauve_max_text_length": args.mauve_max_text_length,
                "mauve_scaling_factor": args.mauve_scaling_factor,
                "mauve_seed": MAUVE_SEED,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
