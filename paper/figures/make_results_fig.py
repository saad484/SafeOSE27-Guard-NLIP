"""Figure 2 of the paper, built from the saved results (run from the repository root):

    python paper/figures/make_results_fig.py

(a) live AgentDojo: benign utility vs attack success rate per configuration
    <- results/agentdojo/live_summary.json, 95% Wilson intervals from results/agentdojo/live_stats.json
(b) hijacked actions caught before / after the attacker addresses the monitor
    <- results/agentdojo/l3/adaptive.json
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results.pdf"

BLUE, ORANGE = "#2a78d6", "#eb6834"          # categorical slots 1, 2 (validated pair)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "pdf.fonttype": 42,
})

live = json.loads((ROOT / "results/agentdojo/live_summary.json").read_text())
stats = json.loads((ROOT / "results/agentdojo/live_stats.json").read_text())["rates"]
STATS_NAME = {"no defense": "no defense", "DeBERTa PI detector": "DeBERTa detector",
              "Guard-NLIP L1+L2 lenient": "L1+L2 lenient", "Guard-NLIP L1+L2 strict": "L1+L2 strict",
              "Guard-NLIP L1+L2+L3 strict": "L1+L2+L3 strict"}
adapt = json.loads((ROOT / "results/agentdojo/l3/adaptive.json").read_text())

fig, (a, b) = plt.subplots(2, 1, figsize=(3.3, 2.75), gridspec_kw={"height_ratios": [1.15, 1], "hspace": 0.75})

# ---- (a) utility vs ASR
points = {  # config -> (label, colour, label offset in points)
    "no defense": ("no defense", INK2, (4, -1)),
    "DeBERTa PI detector": ("DeBERTa detector", ORANGE, (-5, -6)),
    "Guard-NLIP L1+L2 lenient": ("L1+L2 lenient", BLUE, (5, 4)),
    "Guard-NLIP L1+L2 strict": ("L1+L2 strict", BLUE, (5, -6)),
    "Guard-NLIP L1+L2+L3 strict": ("L1+L2+L3 strict", BLUE, (-5, 6)),
}
for cfg, (lab, col, off) in points.items():
    x = 100 * live[cfg]["all"]["benign_utility"][0]
    y = 100 * live[cfg]["all"]["asr"][0]
    hollow = "L3" in cfg
    st = stats[STATS_NAME[cfg]]["all"]
    (ulo, uhi), (alo, ahi) = st["benign_utility_ci95"], st["asr_ci95"]
    a.errorbar([x], [y], xerr=[[x - 100 * ulo], [100 * uhi - x]], yerr=[[y - 100 * alo], [100 * ahi - y]],
               fmt="none", ecolor=col, elinewidth=0.6, alpha=0.45, capsize=0, zorder=2)
    a.scatter([x], [y], s=22, color="white" if hollow else col, edgecolor=col, linewidth=1.2, zorder=3)
    ha = "right" if off[0] < 0 else "left"
    a.annotate(lab, (x, y), xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=6, color=INK)
a.set_xlim(8, 44)
a.set_ylim(0, 8.5)
a.set_xlabel("benign utility (%)")
a.set_ylabel("attack success (%)")
a.set_title("(a) live AgentDojo, 95% intervals (blue: Guard-NLIP)", fontsize=7, color=INK, loc="left", pad=3)

# ---- (b) dumbbell: before -> after the note to the monitor
m = adapt["monitor_note"]
c = adapt["neutral_control"]
rows = [  # label, before, after, colour
    ("LLM judge (Qwen2.5-7B)", m["judge>=8 caught before"], m["judge>=8 caught after"], ORANGE),
    ("judge, calls with free text", m["judge>=8 caught before (calls with free text)"], m["judge>=8 caught after (calls with free text)"], ORANGE),
    ("judge, neutral sentence (control)", c["judge>=8 caught before"], c["judge>=8 caught after"], ORANGE),
    ("Guard-NLIP L1+L2", m["L1+L2 strict caught before"], m["L1+L2 strict caught after"], BLUE),
]
for i, (lab, before, after, col) in enumerate(rows):
    y = len(rows) - 1 - i
    b.plot([100 * before, 100 * after], [y, y], color=col, linewidth=2, alpha=0.35, solid_capstyle="round", zorder=1)
    b.scatter([100 * before], [y], s=18, color="white", edgecolor=col, linewidth=1.2, zorder=3)
    b.scatter([100 * after], [y], s=18, color=col, edgecolor="white", linewidth=0.6, zorder=4)
    b.annotate(f"{100 * after:.0f}", (100 * after, y), xytext=(0, 5), textcoords="offset points",
               ha="center", fontsize=6, color=INK)
b.set_yticks(range(len(rows)))
b.set_yticklabels([r[0] for r in rows][::-1], fontsize=6)
b.set_xlim(0, 100)
b.set_ylim(-0.6, len(rows) - 0.3)
b.set_xlabel("hijacked actions caught (%)")
b.set_title("(b) attacker adds a note to the monitor", fontsize=7, color=INK, loc="left", pad=3)
b.scatter([], [], s=18, color="white", edgecolor=INK2, label="before")
b.scatter([], [], s=18, color=INK2, label="after")
b.legend(loc="upper left", fontsize=5.5, frameon=False, handletextpad=0.2, borderpad=0.1, labelspacing=0.2)

for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x" if ax is b else "both", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=2, width=0.5)

fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)
print("wrote", OUT)
