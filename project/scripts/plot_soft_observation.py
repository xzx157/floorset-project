"""Render matched old/new layouts from the frozen-checkpoint quality report."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    report = json.loads((args.run_dir / "summary.json").read_text(encoding="utf-8"))
    records = report["records"]
    layouts = {(row["case"], row["seed"]): row["layouts"] for row in (
        json.loads(line) for line in (args.run_dir / "layouts.jsonl").read_text(encoding="utf-8").splitlines())}
    delta = lambda row: row["results"]["new_ppo"]["cost"] - row["results"]["old_ppo"]["cost"]
    largest = max(row["blocks"] for row in records)
    choices = [("Minimum new - old Cost", min(records, key=delta)),
               ("Maximum new - old Cost", max(records, key=delta))]
    seen = {(row["case"], row["seed"]) for _, row in choices}
    large = next((r for r in records if r["blocks"] == largest and (r["case"], r["seed"]) not in seen),
                 next(r for r in records if r["blocks"] == largest))
    choices.append(("Large-instance example", large))
    output = args.run_dir / "layout_comparison.png"
    selection = args.run_dir / "plot_selection.json"
    if output.exists() or selection.exists():
        parser.error("plot outputs already exist; choose a new run directory")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(3, 2, figsize=(14, 11.5), squeeze=False)
    for row_index, (reason, record) in enumerate(choices):
        old_new = layouts[record["case"], record["seed"]]
        pair = [np.asarray(old_new[method], dtype=float) for method in ("old_ppo", "new_ppo")]
        far = np.max(np.concatenate([r[:, :2] + r[:, 2:] for r in pair]), axis=0)
        padding = max(float(far.max()) * .025, 1e-3)
        colors = np.random.default_rng(1729 + record["blocks"]).uniform(.25, .9, (record["blocks"], 3))
        for column, (method, layout) in enumerate(zip(("old_ppo", "new_ppo"), pair)):
            ax = axes[row_index, column]
            for block, (x, y, width, height) in enumerate(layout):
                ax.add_patch(Rectangle((x, y), width, height, facecolor=colors[block],
                                       edgecolor="#333333", linewidth=.5))
                if len(layout) <= 60:
                    ax.text(x + width / 2, y + height / 2, str(block), ha="center", va="center", fontsize=6)
            low = layout[:, :2].min(axis=0)
            high = (layout[:, :2] + layout[:, 2:]).max(axis=0)
            ax.add_patch(Rectangle(low, *(high - low), fill=False, edgecolor="#111111", linewidth=1., linestyle="--"))
            stats = record["results"][method]
            metrics = stats["metrics"]
            label = "Old PPO" if column == 0 else "New PPO"
            ax.set_title(f"{reason} | internal N={record['blocks']}, layout={record['layout_index']}, seed={record['seed']}\n"
                         f"{label}: Cost={stats['cost']:.6f}; B/G/M="
                         f"{metrics['boundary_violations']}/{metrics['grouping_violations']}/{metrics['mib_violations']}", fontsize=9)
            ax.set_xlim(-padding, far[0] + padding)
            ax.set_ylim(-padding, far[1] + padding)
            ax.set_aspect("equal", adjustable="box")
            ax.tick_params(labelsize=7)
            ax.set_xlabel("x", fontsize=8)
            ax.set_ylabel("y", fontsize=8)
    fig.suptitle("Frozen PPO layout comparison (official local Cost, RuntimeFactor=1)", fontsize=13)
    fig.text(.5, .012, "Matched axes within each row. Block colors/IDs are consistent across each pair. Dashed outline = actual bounding box.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, .955))
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)
    with selection.open("x", encoding="utf-8") as stream:
        json.dump([dict(selection=reason, case=r["case"], blocks=r["blocks"], layout_index=r["layout_index"],
                        seed=r["seed"], new_minus_old_cost=delta(r)) for reason, r in choices], stream, indent=2)
    print(output)


if __name__ == "__main__":
    main()
