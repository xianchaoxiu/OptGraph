"""Heatmap of error detection by verification method, from the results of verification_study.py.

    python experiments/plot_verification_study.py --output <figure.pdf>

Needs matplotlib and a Chinese font (Noto Serif CJK by default).
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

RESULTS = Path(__file__).resolve().parent / "verification_study_results" / "summary.json"
FONT = Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc")
FAULTS = {
    "drop_constraint": "遗漏约束", "flip_inequality": "不等号反向", "relax_equality": "等式写成不等式",
    "wrong_rhs": "右端项错误", "drop_objective_term": "遗漏目标项", "flip_objective": "目标方向写反",
    "relax_integrality": "遗漏整数要求",
}
MECHANISMS = {
    "status": "求解状态", "obj5": "目标值\n(5%)", "obj": "目标值\n(严格)", "feas": "约束核验",
    "obj+feas": "目标值+\n约束核验", "multi5": "多组数据", "inert": "参数影响\n(无参考)",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summary", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font", type=Path, default=FONT)
    args = parser.parse_args()

    font_manager.fontManager.addfont(str(args.font))
    family = font_manager.FontProperties(fname=str(args.font)).get_name()
    plt.rcParams.update({"font.family": [family], "pdf.fonttype": 42, "font.size": 9})
    groups = json.loads(args.summary.read_text(encoding="utf-8"))["groups"]
    rows = [groups[f"confirmed/{fault}"] for fault in FAULTS]
    rates = [[row[mechanism]["pct"] for mechanism in MECHANISMS] for row in rows]

    colors = LinearSegmentedColormap.from_list("blue", ["#f7f9fc", "#cde2fb", "#86b6ef", "#2a78d6", "#104281"])
    figure, axes = plt.subplots(figsize=(6.3, 3.3))
    image = axes.pcolormesh(rates, cmap=colors, vmin=0, vmax=100, edgecolors="white", linewidth=2)
    axes.invert_yaxis()
    for i, row in enumerate(rates):
        for j, rate in enumerate(row):
            axes.text(j + 0.5, i + 0.5, f"{rate:.1f}", ha="center", va="center", color="white" if rate > 62 else "#1a1a19")
    axes.set_xticks([j + 0.5 for j in range(len(MECHANISMS))], list(MECHANISMS.values()))
    axes.set_yticks([i + 0.5 for i in range(len(FAULTS))], [f"{name} ({row['count']})" for name, row in zip(FAULTS.values(), rows)])
    axes.xaxis.tick_top()
    axes.tick_params(length=0)
    axes.spines[:].set_visible(False)
    bar = figure.colorbar(image, ax=axes, fraction=0.025, pad=0.015)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label("发现率 (%)", fontsize=8)
    figure.tight_layout(pad=0.3)
    figure.savefig(args.output)


if __name__ == "__main__":
    main()
