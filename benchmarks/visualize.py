"""Draw charts from saved benchmark results (needs ``pip install -e ".[plot]"``).

    python -m benchmarks.visualize --results benchmarks/results --output docs/images
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
# Colour follows the method in every chart.
COLORS = {"graph_memory": "#257de0", "truncate": "#f47230", "extractive": "#00b894"}
LABELS = {"graph_memory": "Graph memory", "truncate": "Keep newest text", "extractive": "Extractive summary"}


def _style(ax: Any, title: str, subtitle: str) -> None:
    ax.set_title(f"{title}\n", loc="left", color=INK, fontsize=12, fontweight="bold")
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)


def budget_chart(quality: dict, path: Path, plt: Any) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.0), facecolor=SURFACE)
    for method, color in COLORS.items():
        rows = [r for r in quality["budget_sweep"] if r["method"] == method]
        ax.plot([r["budget"] for r in rows], [100 * r["retention"] for r in rows],
                color=color, linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE, label=LABELS[method])
    ax.set_ylim(0, 105)
    ax.set_xticks(sorted({r["budget"] for r in quality["budget_sweep"]}))
    ax.set_xlabel("Token budget for the context", color=MUTED)
    ax.set_ylabel("Gold facts retained (%)", color=MUTED)
    _style(ax, "Facts retained at equal token budgets",
           "Core set: 11 scripted conversations the extraction rules were developed on")
    ax.legend(frameon=False, labelcolor=INK, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def version_chart(quality: dict, original: dict, path: Path, plt: Any) -> None:
    def value(res: dict, dataset: str, metric: str) -> float:
        row = next(r for r in res[dataset]["aggregate"] if r["method"] == "graph_memory")
        return 100 * row[metric]

    groups = [("Fact retention\ncore set", "core", "retention"), ("Update accuracy\ncore set", "core", "update_accuracy"),
              ("Fact retention\nfree phrasing (untuned)", "stress", "retention")]
    fig, ax = plt.subplots(figsize=(7.2, 4.0), facecolor=SURFACE)
    for offset, res, color, label in ((-0.17, original, "#b8b8b8", "Original version"),
                                      (0.17, quality, COLORS["graph_memory"], "Current version")):
        xs = [i + offset for i in range(len(groups))]
        ys = [value(res, d, m) for _, d, m in groups]
        ax.bar(xs, ys, width=0.31, color=color, label=label)
        for x, y in zip(xs, ys, strict=True):
            ax.text(x, y + 1.5, f"{y:.0f}%", ha="center", color=INK, fontsize=9)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    _style(ax, "Better on covered phrasing, still weak on free phrasing",
           "Local rules only, no LLM. Rules were developed on the core set and not tuned on the other.")
    ax.legend(frameon=False, labelcolor=INK, loc="upper right", bbox_to_anchor=(1, 0.92))
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    ap.add_argument("--output", type=Path, default=Path("docs/images"))
    args = ap.parse_args()
    try:
        import matplotlib
    except ImportError:
        raise SystemExit('Charts need matplotlib: pip install -e ".[plot]"') from None
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    quality = json.loads((args.results / "quality.json").read_text(encoding="utf-8"))
    original = json.loads((args.results / "original" / "quality.json").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    budget_chart(quality, args.output / "retention_by_budget.png", plt)
    version_chart(quality, original, args.output / "before_after.png", plt)
    print(f"Wrote 2 charts to {args.output}")


if __name__ == "__main__":
    main()
