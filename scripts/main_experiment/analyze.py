"""Build the report tables from results/main/scores.jsonl.

Protocol:
* Hyperparameters (SWEET threshold, detector min tokens) are chosen on the
  32 validation tasks only; all reported numbers are on the 132 test tasks.
* Negatives: unwatermarked model output and human canonical solutions.
* Abstentions (too few scored tokens) rank lowest in AUROC and are never flagged.
* Operating point: z > 2.326, the 1% one-sided N(0,1) cutoff. The empirical
  FPR on test negatives is reported next to it, together with the null diagnostics.

AI-assisted contribution; cite as such.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_humaneval_rows, read_jsonl, split_tasks  # noqa: E402

from code_watermarking.evaluation.statistics import (  # noqa: E402
    auroc_bootstrap, exact_mcnemar, null_diagnostics, wilson_interval,
)
from code_watermarking.evaluation.watermark_metrics import (  # noqa: E402
    evaluate_detection,
)

Z_1PCT = 2.326
ATTACKS = ("identity", "ruff", "comment_removal", "variable_renaming", "composite")


def index(records):
    table = defaultdict(dict)
    for record in records:
        table[(record["source"], record["attack"])][record["task_id"]] = record
    return table


def z_of(record, detector):
    if record is None or record.get("status") != "ok" or record.get("scores") is None:
        return None
    return record["scores"].get(detector)


def calibrated_cut(table, detector, validation):
    """1% FPR cutoff from a normal fit to clean validation negatives, frozen for test.

    mu + 2.326 * sigma; more stable than an empirical 1% quantile of 64 negatives,
    and it absorbs a shifted null (e.g. the unigram detectors).
    """
    negatives = [z_of(table[(source, "identity")].get(t), detector)
                 for source in ("unwatermarked", "human") for t in validation]
    scored = [z for z in negatives if z is not None]
    if len(scored) < 10:
        return Z_1PCT
    return statistics.fmean(scored) + Z_1PCT * statistics.pstdev(scored)


def detection(table, positive, negatives, detector, tasks, attack="identity", cut=None):
    labels, scores = [], []
    for source, label in [(positive, 1)] + [(n, 0) for n in negatives]:
        for task in tasks:
            labels.append(label)
            scores.append(z_of(table[(source, attack)].get(task), detector))
    metrics = evaluate_detection(labels, scores, threshold=Z_1PCT)
    if cut is not None:
        cal = evaluate_detection(labels, scores, threshold=cut)
        metrics["cal_threshold"] = cut
        metrics["tpr_at_cal"] = cal["tpr_at_threshold"]
        metrics["fpr_at_cal"] = cal["fpr_at_threshold"]
    pos = [s if s is not None else -99.0 for s, y in zip(scores, labels) if y == 1]
    neg = [s if s is not None else -99.0 for s, y in zip(scores, labels) if y == 0]
    metrics["auroc_ci95"] = auroc_bootstrap(pos, neg, samples=1000)["ci95"]
    return metrics


def pass_list(table, source, tasks, attack="identity"):
    return [bool(table[(source, attack)].get(t, {}).get("passed")) for t in tasks]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", type=Path, default=Path("results/main/scores.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("results/main"))
    args = parser.parse_args()

    table = index(read_jsonl(args.scores))
    validation, test = split_tasks(list(load_humaneval_rows()))
    sources = sorted({source for source, _ in table})
    summary = {"n_validation": len(validation), "n_test": len(test)}

    # --- 1. SWEET threshold selection (validation only) -------------------
    base_pass = sum(pass_list(table, "unwatermarked", validation))
    sweep = []
    for source in sorted(s for s in sources if re.fullmatch(r"sweet_d2_t[0-9.]+", s)):
        tau = float(source.split("_t")[1])
        for m in (10, 20):
            detector = f"sweet{tau:g}@{m}"
            covered = [t for t in validation if t in table[(source, "identity")]]
            if len(covered) < len(validation):
                continue
            metrics = detection(table, source, ["unwatermarked", "human"], detector, validation)
            sweep.append({
                "tau": tau, "min_tokens": m, "auroc": metrics["auroc"],
                "pass": sum(pass_list(table, source, validation)), "base_pass": base_pass,
                "coverage": metrics["coverage_positive"],
            })
    eligible = [row for row in sweep if row["pass"] >= base_pass - 1] or sweep
    chosen = max(eligible, key=lambda row: (row["auroc"], -row["tau"])) if eligible else None
    summary["sweet_sweep_validation"] = sweep
    summary["sweet_chosen"] = chosen

    # Min-token choice for Green-Red / EWD (validation).
    def best_m(source, family):
        if not all(t in table[(source, "identity")] for t in validation):
            return 20
        return max((10, 20), key=lambda m: detection(
            table, source, ["unwatermarked", "human"], f"{family}@{m}", validation)["auroc"])

    # --- 2. Main table (test) ---------------------------------------------
    arms = []
    if any(s == "green_red_d2" for s in sources):
        arms.append(("Green-Red (δ=2)", "green_red_d2", ["green_red", "ewd"]))
    if chosen:
        t = f"{chosen['tau']:g}"
        arms += [
            (f"SWEET (δ=2, τ={t})", f"sweet_d2_t{t}", [f"sweet{t}", "ewd"]),
            (f"SWEET (δ=3, τ={t})", f"sweet_d3_t{t}", [f"sweet{t}", "ewd"]),
            ("Variant: SWEET + unigram (δ=2)", f"sweet_d2_t{t}_uni",
             ["uni-all-ewd", f"uni-all-t{t}"]),
            ("Variant: SWEET + unigram (δ=3)", f"sweet_d3_t{t}_uni",
             ["uni-all-ewd", f"uni-all-t{t}"]),
            ("Ablation: SWEET + invariant mask (δ=2)", f"sweet_d2_t{t}_minvariant",
             ["ctx-invariant-ewd", f"ctx-invariant-t{t}"]),
            ("Ablation: SWEET + unigram + invariant mask (δ=2)", f"sweet_d2_t{t}_uni_minvariant",
             ["uni-invariant-ewd", f"uni-invariant-t{t}"]),
        ]
    for source in sources:
        if source.startswith("green_red_d") and source != "green_red_d2":
            arms.append((f"Green-Red (δ={source.split('_d')[1]})", source, ["green_red", "ewd"]))
    arms = [arm for arm in arms if arm[1] in sources]

    base = pass_list(table, "unwatermarked", test)
    human = pass_list(table, "human", test)
    rows = [{"arm": "Unwatermarked", "pass": sum(base), "n": len(test),
             "pass_ci": wilson_interval(sum(base), len(test))},
            {"arm": "Human (canonical)", "pass": sum(human), "n": len(test)}]
    robustness = []
    for label, source, families in arms:
        if not all(t in table[(source, "identity")] for t in test):
            continue
        passed = pass_list(table, source, test)
        row = {"arm": label, "source": source, "pass": sum(passed), "n": len(test),
               "pass_ci": wilson_interval(sum(passed), len(test)),
               "mcnemar_vs_unwatermarked": exact_mcnemar(passed, base), "detectors": {}}
        for family in families:
            m = best_m(source, family)
            detector = f"{family}@{m}"
            cut = calibrated_cut(table, detector, validation)
            row["detectors"][detector] = {
                "vs_unwatermarked": detection(table, source, ["unwatermarked"], detector, test),
                "vs_human": detection(table, source, ["human"], detector, test),
                "vs_both": detection(table, source, ["unwatermarked", "human"], detector, test,
                                     cut=cut),
            }
            for attack in ATTACKS:
                if not table[(source, attack)]:
                    continue
                attacked = [table[(source, attack)].get(t) for t in test]
                ok = [r for r in attacked if r and r.get("status") == "ok"]
                originally = [t for t, p in zip(test, passed) if p]
                kept = [t for t in originally
                        if table[(source, attack)].get(t, {}).get("passed")]
                metrics = detection(table, source, ["unwatermarked", "human"], detector, test,
                                    attack=attack, cut=cut)
                robustness.append({
                    "arm": label, "detector": detector, "attack": attack,
                    "auroc": metrics["auroc"], "auroc_ci95": metrics["auroc_ci95"],
                    "tpr_at_z2.326": metrics["tpr_at_threshold"],
                    "fpr_at_z2.326": metrics["fpr_at_threshold"],
                    "tpr_at_cal": metrics["tpr_at_cal"], "fpr_at_cal": metrics["fpr_at_cal"],
                    "coverage": metrics["coverage_positive"],
                    "transform_failed": len(test) - len(ok),
                    "changed": sum(bool(r.get("changed")) for r in ok),
                    "semantic_preservation": (len(kept), len(originally)),
                })
        rows.append(row)
    summary["main_table"] = rows

    # Design check on VALIDATION only: would the same variant be chosen without test data?
    design = []
    for label, source, families in arms:
        if not all(t in table[(source, "identity")] for t in validation):
            continue
        for family in families:
            detector = f"{family}@{best_m(source, family)}"
            row = {"arm": label, "detector": detector,
                   "pass": sum(pass_list(table, source, validation))}
            for attack in ("identity", "variable_renaming", "composite"):
                if table[(source, attack)]:
                    row[attack] = detection(table, source, ["unwatermarked", "human"], detector,
                                            validation, attack=attack)["auroc"]
            design.append(row)
    summary["validation_design_check"] = design
    summary["robustness"] = robustness

    # --- 3. Null diagnostics (test negatives, identity) --------------------
    nulls = {}
    detectors = sorted({d for r in rows for d in r.get("detectors", {})})
    for detector in detectors:
        for negative in ("unwatermarked", "human"):
            nulls[f"{detector}/{negative}"] = null_diagnostics(
                [z_of(table[(negative, "identity")].get(t), detector) for t in test])
    summary["null_diagnostics"] = nulls

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "tables.md").write_text(render(summary))
    plot(summary, args.out / "pareto.png")
    print(render(summary))


def fmt_ci(ci):
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def render(summary) -> str:
    out = [f"# Main experiment results (HumanEval, {summary['n_test']} test tasks)\n"]
    out.append("## SWEET threshold selection (validation, 32 tasks)\n")
    out.append("| τ | min tokens | AUROC | Pass@1 | coverage |\n|---|---|---|---|---|")
    for row in summary["sweet_sweep_validation"]:
        out.append(f"| {row['tau']:g} | {row['min_tokens']} | {row['auroc']:.3f} | "
                   f"{row['pass']}/{summary['n_validation']} (unwm {row['base_pass']}) | "
                   f"{row['coverage']:.2f} |")
    if summary["sweet_chosen"]:
        out.append(f"\nChosen: τ = {summary['sweet_chosen']['tau']:g}\n")
    out.append("## Main table\n")
    out.append("| Arm | Pass@1 [95% CI] | ΔPass@1 (McNemar p) | Detector | AUROC vs unwm "
               "| AUROC vs human | TPR @ z>2.326 | FPR | TPR @ cal. cut | FPR @ cal. cut | Coverage |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for row in summary["main_table"]:
        p = f"{row['pass'] / row['n']:.3f}"
        if "pass_ci" in row:
            p += " " + fmt_ci(row["pass_ci"])
        if not row.get("detectors"):
            out.append(f"| {row['arm']} | {p} | | | | | | | | | |")
            continue
        mc = row["mcnemar_vs_unwatermarked"]
        delta = f"{mc['difference']:+.3f} (p={mc['p_value']:.3f})"
        for detector, d in row["detectors"].items():
            both = d["vs_both"]
            out.append(
                f"| {row['arm']} | {p} | {delta} | {detector} | "
                f"{d['vs_unwatermarked']['auroc']:.3f} {fmt_ci(d['vs_unwatermarked']['auroc_ci95'])} | "
                f"{d['vs_human']['auroc']:.3f} | {both['tpr_at_threshold']:.3f} | "
                f"{both['fpr_at_threshold']:.3f} | {both['tpr_at_cal']:.3f} (z>{both['cal_threshold']:.2f}) | "
                f"{both['fpr_at_cal']:.3f} | {both['coverage_positive']:.2f} |")
    out.append("\n## Robustness (negatives receive the same attack)\n")
    out.append("| Arm | Detector | Attack | AUROC [95% CI] | TPR @ cal. cut | FPR @ cal. cut | "
               "changed | failed | semantics kept |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for r in summary["robustness"]:
        kept, total = r["semantic_preservation"]
        out.append(f"| {r['arm']} | {r['detector']} | {r['attack']} | {r['auroc']:.3f} "
                   f"{fmt_ci(r['auroc_ci95'])} | {r['tpr_at_cal']:.3f} | "
                   f"{r['fpr_at_cal']:.3f} | {r['changed']} | {r['transform_failed']} | "
                   f"{kept}/{total} |")
    out.append("\n## Validation-only design check (32 tasks)\n")
    out.append("| Arm | Detector | Pass | AUROC clean | renaming | composite |")
    out.append("|---|---|---|---|---|---|")
    for r in summary.get("validation_design_check", []):
        cells = [f"{r[a]:.3f}" if a in r else "" for a in ("identity", "variable_renaming",
                                                         "composite")]
        out.append(f"| {r['arm']} | {r['detector']} | {r['pass']}/32 | " + " | ".join(cells) + " |")
    out.append("\n## Null diagnostics (test negatives, no attack)\n")
    out.append("| Detector / negatives | n scorable | mean z | sd | max | frac z>2 |")
    out.append("|---|---|---|---|---|---|")
    for name, d in summary["null_diagnostics"].items():
        if d.get("n_scorable"):
            out.append(f"| {name} | {d['n_scorable']} | {d['mean']:.2f} | {d['sd']:.2f} | "
                       f"{d['max']:.2f} | {d['fraction_above_2']:.3f} |")
    return "\n".join(out) + "\n"


def plot(summary, path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(6, 4.2))
    base = next(r for r in summary["main_table"] if r["arm"] == "Unwatermarked")
    for row in summary["main_table"]:
        for detector, d in row.get("detectors", {}).items():
            composite = [r for r in summary["robustness"] if r["arm"] == row["arm"]
                         and r["detector"] == detector and r["attack"] == "composite"]
            x = row["pass"] / row["n"]
            ax.scatter(x, d["vs_both"]["auroc"], marker="o")
            ax.annotate(f"{row['arm']}\n{detector}", (x, d["vs_both"]["auroc"]), fontsize=6)
            if composite:
                ax.scatter(x, composite[0]["auroc"], marker="x")
                ax.plot([x, x], [composite[0]["auroc"], d["vs_both"]["auroc"]], lw=0.6)
    ax.axvline(base["pass"] / base["n"], ls="--", lw=0.8, label="unwatermarked Pass@1")
    ax.set_xlabel("Pass@1 (HumanEval test)")
    ax.set_ylabel("AUROC (o clean, x after composite attack)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


if __name__ == "__main__":
    main()
