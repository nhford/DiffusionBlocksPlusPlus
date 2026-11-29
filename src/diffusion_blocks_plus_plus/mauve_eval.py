"""Score llama generations both reference and dblocks against references with MAUVE.
   Requires JSONL format:
   ```json
    {"prompt":"Once upon a time","reference":"...human text...","generation":"...model text..."}
   ```
   
Examples:
    uv run python -m diffusion_blocks_plus_plus.mauve_eval score \
        --input results/generations.jsonl
"""

import argparse
import json
from pathlib import Path

import mauve

LLAMA_RESULTS_DIR = Path("inference_results/llama")


def load_pairs(path: str) -> tuple[list[str], list[str]]:
    records = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return (
        [record["reference"] for record in records],
        [record["generation"] for record in records],
    )


def main():
    parser = argparse.ArgumentParser(
        description="Score saved Llama generations against references with MAUVE."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    score_parser = subparsers.add_parser("score", help="score a JSONL generations file")
    score_parser.add_argument(
        "--input",
        required=True,
        help="JSONL records with reference and generation fields",
    )
    score_parser.add_argument(
        "--mauve-device",
        type=int,
        default=-1,
        help="MAUVE featurization device (-1 for CPU, 0 or higher for CUDA)",
    )
    score_parser.add_argument("--mauve-max-text-length", type=int, default=256)
    score_parser.add_argument(
        "--output",
        help="result JSON path (default: inference_results/llama/<input>_mauve.json)",
    )
    args = parser.parse_args()

    if args.command == "score":
        references, generations = load_pairs(args.input)
        result = mauve.compute_mauve(
            p_text=references,
            q_text=generations,
            device_id=args.mauve_device,
            max_text_length=args.mauve_max_text_length,
            verbose=True,
        )
        print(f"MAUVE: {result.mauve:.6f}")
        print(f"Frontier integral: {result.frontier_integral:.6f}")
        print(f"Examples: {len(references)}")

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
                    "examples": len(references),
                    "mauve": result.mauve,
                    "frontier_integral": result.frontier_integral,
                    "mauve_device": args.mauve_device,
                    "mauve_max_text_length": args.mauve_max_text_length,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
