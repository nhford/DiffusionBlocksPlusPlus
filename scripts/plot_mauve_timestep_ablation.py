"""Bar chart of MAUVE vs. amount of timestep embedding applied (transparent PDF)."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "inference_results" / "llama"
OUT = ROOT / "figures" / "mauve_timestep_embedding.pdf"

# Ordered from least to most timestep embedding applied.
VARIANTS = [
    ("No timestep", "ablation-no-timestep"),
    ("No Freq. Fix", "ablation-no-freq-fix"),
    ("Unnormalized\nTimesteps", "ablation-unnormalized-timesteps"),
    ("Base", "ablation-base"),
    ("Embedding\non Clean", "ablation-uniform"),
]


def load_mauve(name: str) -> float:
    with open(RESULTS / f"{name}-generations_mauve.json") as f:
        return json.load(f)["mauve"]


def main() -> None:
    labels = [label for label, _ in VARIANTS]
    scores = [load_mauve(name) for _, name in VARIANTS]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, scores, width=0.65, color=plt.get_cmap("tab10").colors[: len(labels)])
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_ylabel("MAUVE score")
    ax.set_title("MAUVE vs. Timestep Embedding")
    ax.set_ylim(min(scores) - 0.05, 1.0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, transparent=True)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
