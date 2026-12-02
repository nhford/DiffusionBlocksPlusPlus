"""Bar chart: our embedding-training method vs. original concurrent embedding training."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "inference_results" / "llama"
OUT = ROOT / "figures" / "mauve_embedding_training.pdf"

VARIANTS = [
    ("Concurrent\n(Original)", "ablation-no-offloading"),
    ("Independent\n(Naive)", "ablation-train-embedding-all-blocks"),
    ("Ours", "ablation-base"),
]


def load_mauve(name: str) -> float:
    with open(RESULTS / f"{name}-generations_mauve.json") as f:
        return json.load(f)["mauve"]


def main() -> None:
    labels = [v[0] for v in VARIANTS]
    scores = [load_mauve(v[1]) for v in VARIANTS]

    fig, ax = plt.subplots(figsize=(6.5, 4))
    bars = ax.bar(labels, scores, width=0.55, color=plt.get_cmap("tab10").colors[: len(labels)])
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_ylabel("MAUVE score")
    ax.set_title("MAUVE vs. Embedding Training Method")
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
