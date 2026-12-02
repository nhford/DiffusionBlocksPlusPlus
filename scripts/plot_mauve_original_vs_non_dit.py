"""Bar chart: original (DiT, concurrent) vs. non-DiT."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "inference_results" / "llama"
OUT = ROOT / "figures" / "mauve_original_vs_non_dit.pdf"

VARIANTS = [
    ("DiT", "ablation-no-offloading"),
    ("Non-DiT", "ablation-train-non-dit"),
]


def load_mauve(name: str) -> float:
    with open(RESULTS / f"{name}-generations_mauve.json") as f:
        return json.load(f)["mauve"]


def main() -> None:
    labels = [v[0] for v in VARIANTS]
    scores = [load_mauve(v[1]) for v in VARIANTS]

    fig, ax = plt.subplots(figsize=(4.5, 4))
    bars = ax.bar(labels, scores, width=0.55, color=plt.get_cmap("tab10").colors[: len(labels)])
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_ylabel("MAUVE score")
    ax.set_title("MAUVE vs. Model Architecture")
    ax.set_ylim(0, 1.05)
    ax.spines[["top", "right"]].set_visible(False)
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, transparent=True)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
