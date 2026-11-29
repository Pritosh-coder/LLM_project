"""Combine the per-setting summaries (analyze_setting.py) into tables and one figure.

  python scripts/main_experiment/cross_setting.py  ->  docs/experiments/cross_setting/

AI-assisted contribution; cite as such.
"""

from __future__ import annotations

import json
from pathlib import Path

SETTINGS = [
    ("opencoder-humaneval", "OpenCoder / HumanEval", Path("results/main")),
    ("qwen-humaneval", "Qwen / HumanEval", Path("results/main_qwen_humaneval")),
    ("opencoder-mbpp", "OpenCoder / MBPP", Path("results/main_opencoder_mbpp")),
    ("qwen-mbpp", "Qwen / MBPP", Path("results/main_qwen_mbpp")),
]
OUT = Path("docs/experiments/cross_setting")
ATTACK_NAMES = {"identity": "clean", "ruff": "Ruff format", "comment_removal": "comments removed",
                "variable_renaming": "renaming", "composite": "all three",
                "llm_paraphrase": "LLM paraphrase"}
KEY_DETECTORS = [  # (arm source, detector, short label)
    ("green_red_d2", "green_red@10", "Green-Red, original z"),
    ("green_red_d2", "ewd@10", "Green-Red, EWD"),
    ("sweet_d2_t0.6", "sweet0.6@10", "SWEET δ2, original"),
    ("sweet_d2_t0.6", "ewd@10", "SWEET δ2, EWD"),
    ("sweet_d3_t0.6", "ewd@10", "SWEET δ3, EWD"),
    ("sweet_d3_t0.6_uni", "uni-all-none@10", "Context-free δ3, plain z"),
    ("sweet_d3_t0.6_uni", "uni-all-ewd-np@10", "Context-free δ3, EWD no prompt"),
    ("sweet_d3_t0.6_uni", "uni-all-ewd@10", "Context-free δ3, EWD"),
]


def load():
    found = []
    for key, label, folder in SETTINGS:
        path = folder / "setting_summary.json"
        if path.exists():
            found.append((key, label, json.loads(path.read_text())))
    return found


def arm(summary, source):
    return next((a for a in summary["arms"] if a["source"] == source), None)


def detector(summary, source, name):
    entry = arm(summary, source)
    return next((d for d in (entry or {}).get("detectors", []) if d["detector"] == name), None)


def render(found) -> str:
    out = ["# Results across models and benchmarks (test split of each)\n"]
    out.append("Test tasks: " + ", ".join(f"{label} {s['n_test']}" for _, label, s in found)
               + ". τ = 0.6 frozen from the OpenCoder/HumanEval validation sweep.\n")

    out.append("## Functionality: Pass@1 and syntax-error rate\n")
    out.append("| Arm | " + " | ".join(label for _, label, _ in found) + " |")
    out.append("|---|" + "---|" * len(found))
    sources = ["unwatermarked", "green_red_d2", "sweet_d2_t0.6", "sweet_d3_t0.6",
               "sweet_d3_t0.6_uni", "human"]
    for source in sources:
        cells, name = [], source
        for _, _, s in found:
            a = arm(s, source)
            if a is None:
                cells.append("–")
                continue
            name = a["arm"]
            cell = f"{a['pass'] / a['n']:.1%}"
            if "mcnemar" in a:
                cell += f" (p={a['mcnemar']['p_value']:.2f})"
            cell += f", syntax err {a['syntax_error']:.1%}"
            cells.append(cell)
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    out.append("\np = exact McNemar test against unwatermarked on the same tasks.\n")

    attacks = [a for a in ATTACK_NAMES if any(a in s["attacks"] for _, _, s in found)]
    for _, label, s in found:
        out.append(f"## {label}: AUROC (TPR at calibrated 1% FPR) by attack\n")
        present = [a for a in attacks if a in s["attacks"]]
        out.append("| Detector | needs | mean z | " + " | ".join(ATTACK_NAMES[a] for a in present)
                   + " |")
        out.append("|---|---|---|" + "---|" * len(present))
        for source, name, short in KEY_DETECTORS:
            d = detector(s, source, name)
            if d is None:
                continue
            cells = []
            for a in present:
                m = d["attacks"].get(a)
                cells.append(f"{m['auroc']:.3f} ({m['tpr_at_cal']:.2f})" if m else "–")
            out.append(f"| {short} | {d['needs']} | {d['mean_z']:.2f} | " + " | ".join(cells)
                       + " |")
        out.append("")

    out.append("## Paired task-level bootstrap of ΔAUROC (2000 resamples)\n")
    out.append("| Setting | A − B | attack | Δ AUROC [95% CI] | p |")
    out.append("|---|---|---|---|---|")
    short = {(s, d): label for s, d, label in KEY_DETECTORS}
    for _, label, s in found:
        for p in s["paired"]:
            a = short.get(tuple(p["a"]), "/".join(p["a"]))
            b = short.get(tuple(p["b"]), "/".join(p["b"]))
            out.append(f"| {label} | {a} − {b} | {ATTACK_NAMES[p['attack']]} | "
                       f"{p['diff']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] | "
                       f"{p['p']:.3f} |")
    return "\n".join(out) + "\n"


def plot(found, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = [("green_red_d2", "green_red@10", "Green-Red (key only)", "#9aa3ad"),
             ("sweet_d2_t0.6", "sweet0.6@10", "SWEET original", "#d9a441"),
             ("sweet_d2_t0.6", "ewd@10", "SWEET + EWD", "#5b8fd1"),
             ("sweet_d3_t0.6_uni", "uni-all-none@10", "Context-free (key only)", "#8cc084"),
             ("sweet_d3_t0.6_uni", "uni-all-ewd@10", "Context-free + EWD", "#2f7d4a")]
    attacks = ["identity", "variable_renaming", "composite", "llm_paraphrase"]
    fig, axes = plt.subplots(1, len(found), figsize=(3.4 * len(found), 3.4), sharey=True)
    axes = axes if len(found) > 1 else [axes]
    for ax, (_, label, s) in zip(axes, found):
        present = [a for a in attacks if a in s["attacks"]]
        width = 0.8 / len(shown)
        for k, (source, name, legend, colour) in enumerate(shown):
            d = detector(s, source, name)
            values = [d["attacks"][a]["auroc"] if d and a in d["attacks"] else 0 for a in present]
            xs = [i + (k - (len(shown) - 1) / 2) * width for i in range(len(present))]
            ax.bar(xs, values, width, color=colour, label=legend)
        ax.axhline(0.5, color="#666", lw=0.7, ls="--")
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels([ATTACK_NAMES[a].replace(" ", "\n") for a in present], fontsize=7)
        ax.set_title(label, fontsize=9)
        ax.set_ylim(0.4, 1.0)
    axes[0].set_ylabel("AUROC (watermarked vs unwatermarked + human)")
    axes[-1].legend(fontsize=6, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main() -> None:
    found = load()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tables.md").write_text(render(found))
    (OUT / "summaries.json").write_text(json.dumps({k: s for k, _, s in found}, indent=2))
    plot(found, OUT / "fig_cross_setting.png")
    print(render(found))


if __name__ == "__main__":
    main()
