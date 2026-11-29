"""Final figures from results/main/summary.json. AI-assisted contribution; cite as such."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

S = json.loads(Path("results/main/summary.json").read_text())
OUT = Path("results/main")
SHOW = [  # (arm label in summary, detector, short name, colour)
    ("Green-Red (δ=2)", "green_red@10", "Green-Red δ2 (orig.)", "#9e9e9e"),
    ("Green-Red (δ=2)", "ewd@10", "Green-Red δ2 + EWD", "#616161"),
    ("SWEET (δ=2, τ=0.6)", "sweet0.6@10", "SWEET δ2 (orig.)", "#90caf9"),
    ("SWEET (δ=2, τ=0.6)", "ewd@10", "SWEET δ2 + EWD", "#1e88e5"),
    ("SWEET (δ=3, τ=0.6)", "ewd@10", "SWEET δ3 + EWD", "#0d47a1"),
    ("Variant: SWEET + unigram (δ=2)", "uni-all-ewd@10", "SWEET+unigram δ2 + EWD", "#ffb74d"),
    ("Variant: SWEET + unigram (δ=3)", "uni-all-ewd@10", "SWEET+unigram δ3 + EWD", "#e65100"),
]
ATTACKS = ["identity", "ruff", "comment_removal", "variable_renaming", "composite"]
NAMES = ["none", "Ruff", "comments", "renaming", "all three"]
rows = {r["arm"]: r for r in S["main_table"]}
rob = {(r["arm"], r["detector"], r["attack"]): r for r in S["robustness"]}
base = rows["Unwatermarked"]["pass"] / rows["Unwatermarked"]["n"]

fig, ax = plt.subplots(figsize=(6.4, 4.4))
for arm, det, name, colour in SHOW:
    x = rows[arm]["pass"] / rows[arm]["n"]
    clean, comp = rob[(arm, det, "identity")]["auroc"], rob[(arm, det, "composite")]["auroc"]
    ax.plot([x, x], [comp, clean], color=colour, lw=1.2, alpha=0.7)
    ax.scatter([x], [clean], color=colour, marker="o", s=40, label=name, zorder=3)
    ax.scatter([x], [comp], color=colour, marker="x", s=40, zorder=3)
ax.axvline(base, ls="--", color="k", lw=0.8)
ax.text(base + 0.002, 0.47, "unwatermarked\nPass@1", fontsize=7)
ax.set_xlabel("Pass@1 on HumanEval test (132 tasks)")
ax.set_ylabel("AUROC   (● clean, × after all three attacks)")
ax.set_ylim(0.45, 0.95)
ax.grid(alpha=0.3)
ax.legend(fontsize=7, loc="lower left")
ax.set_title("Correctness vs detectability", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig_tradeoff.png", dpi=200)

fig, ax = plt.subplots(figsize=(7.2, 3.8))
width = 0.8 / len(SHOW)
for i, (arm, det, name, colour) in enumerate(SHOW):
    values = [rob[(arm, det, a)]["auroc"] for a in ATTACKS]
    errs = [[v - rob[(arm, det, a)]["auroc_ci95"][0] for v, a in zip(values, ATTACKS)],
            [rob[(arm, det, a)]["auroc_ci95"][1] - v for v, a in zip(values, ATTACKS)]]
    ax.bar([j + i * width for j in range(len(ATTACKS))], values, width, color=colour,
           label=name, yerr=errs, capsize=1.5, error_kw={"lw": 0.6})
ax.set_xticks([j + width * (len(SHOW) - 1) / 2 for j in range(len(ATTACKS))], NAMES)
ax.set_xlabel("Attack")
ax.set_ylabel("AUROC (95% bootstrap CI)")
ax.set_ylim(0.4, 1.0)
ax.axhline(0.5, color="k", lw=0.6)
ax.grid(axis="y", alpha=0.3)
ax.legend(fontsize=6.5, ncol=2, loc="upper right")
ax.set_title("Robustness to semantics-preserving attacks (HumanEval test)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig_robustness.png", dpi=200)
print("saved")
