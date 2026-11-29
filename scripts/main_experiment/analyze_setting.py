"""Core results for one model/benchmark setting (CWM_SETTING), test split only.

Same protocol as analyze.py, restricted to the five core arms so every setting
reports the same numbers:
  * Pass@1 (Wilson CI, exact McNemar vs unwatermarked) and syntax-error rate
    (``ast.parse`` of prompt + completion fails), as the project brief asks;
  * per detector: mean z on watermarked code, AUROC vs unwatermarked + human
    code (abstentions rank lowest) and TPR at a 1%-FPR cutoff calibrated on the
    validation negatives, before and after every attack (negatives attacked too);
  * paired task-level bootstrap of AUROC differences for the key comparisons.

Detectors differ in what they need: the key only (green_red, uni-all-none),
the model but not the task prompt (ewd-np, uni-all-ewd-np: entropies replayed
on the code alone), or the model and the prompt (sweet0.6, ewd, uni-all-ewd). Min-token threshold fixed at 10, as chosen on
validation for every core detector in the original run.

  CWM_SETTING=qwen-mbpp python scripts/main_experiment/analyze_setting.py

AI-assisted contribution; cite as such.
"""

from __future__ import annotations

import ast
import json
import random
import statistics
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import calibrated_cut, detection, index, pass_list, z_of  # noqa: E402
from common import RESULTS_DIR, SETTING, load_rows, read_jsonl, split_tasks  # noqa: E402

from code_watermarking.evaluation.statistics import exact_mcnemar, wilson_interval  # noqa: E402

KEY, MODEL, FULL = "key only", "model, no prompt", "model + prompt"
ARMS = [  # label, source, [(detector, what detection needs)]
    ("Green-Red δ=2", "green_red_d2",
     [("green_red@10", KEY), ("ewd-np@10", MODEL), ("ewd@10", FULL)]),
    ("SWEET δ=2", "sweet_d2_t0.6",
     [("sweet0.6@10", FULL), ("ewd-np@10", MODEL), ("ewd@10", FULL)]),
    ("SWEET δ=3", "sweet_d3_t0.6",
     [("sweet0.6@10", FULL), ("ewd-np@10", MODEL), ("ewd@10", FULL)]),
    ("SWEET + context-free δ=3", "sweet_d3_t0.6_uni",
     [("uni-all-none@10", KEY), ("uni-all-ewd-np@10", MODEL), ("uni-all-ewd@10", FULL)]),
]
PAIRS = [  # (A source, A detector) minus (B source, B detector)
    (("green_red_d2", "ewd@10"), ("green_red_d2", "green_red@10")),
    (("sweet_d2_t0.6", "ewd@10"), ("sweet_d2_t0.6", "sweet0.6@10")),
    (("sweet_d3_t0.6_uni", "uni-all-ewd@10"), ("sweet_d3_t0.6", "ewd@10")),
    (("sweet_d3_t0.6_uni", "uni-all-ewd@10"), ("green_red_d2", "ewd@10")),
    (("sweet_d3_t0.6_uni", "uni-all-none@10"), ("green_red_d2", "green_red@10")),
    (("sweet_d3_t0.6_uni", "uni-all-ewd-np@10"), ("green_red_d2", "green_red@10")),
    (("sweet_d3_t0.6_uni", "uni-all-ewd-np@10"), ("sweet_d3_t0.6", "ewd-np@10")),
]
ATTACKS = ("identity", "ruff", "comment_removal", "variable_renaming", "composite",
           "llm_paraphrase")
FLOOR = -99.0


def syntax_error_rate(table, rows, source, tasks):
    bad = 0
    for task in tasks:
        record = table[(source, "identity")].get(task)
        code = record.get("code") if record else None
        try:
            ast.parse(rows[task]["prompt"] + (code or ""))
        except SyntaxError:
            bad += 1
    return bad / len(tasks)


def paired(table, a, b, attack, tasks, samples=2000):
    def vectors(source, detector):
        pos = np.array([z if (z := z_of(table[(source, attack)].get(t), detector)) is not None
                        else FLOOR for t in tasks])
        neg = np.array([[z if (z := z_of(table[(s, attack)].get(t), detector)) is not None
                         else FLOOR for s in ("unwatermarked", "human")] for t in tasks])
        return pos, neg

    def auroc(pos, neg):
        y = np.r_[np.ones(len(pos)), np.zeros(neg.size)]
        return roc_auc_score(y, np.r_[pos, neg.ravel()])

    pa, na = vectors(*a)
    pb, nb = vectors(*b)
    point = auroc(pa, na) - auroc(pb, nb)
    rng = random.Random(42)
    n = len(tasks)
    diffs = []
    for _ in range(samples):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(auroc(pa[idx], na[idx]) - auroc(pb[idx], nb[idx]))
    diffs = np.sort(diffs)
    p = 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))
    return {"a": list(a), "b": list(b), "attack": attack, "diff": float(point),
            "ci95": [float(diffs[int(0.025 * samples)]), float(diffs[int(0.975 * samples) - 1])],
            "p": float(min(1.0, p))}


def main() -> None:
    records = read_jsonl(RESULTS_DIR / ("all_scores.jsonl" if SETTING == "opencoder-humaneval"
                                         else "scores.jsonl"))
    records += read_jsonl(RESULTS_DIR / "scores_paraphrase.jsonl")
    table = index(records)
    for extra in read_jsonl(RESULTS_DIR / "scores_promptfree.jsonl"):  # merge, don't replace
        record = table[(extra["source"], extra["attack"])].get(extra["task_id"])
        if record and record.get("scores") and extra.get("scores"):
            record["scores"].update(extra["scores"])
    rows = load_rows()
    validation, test = split_tasks(list(rows))
    attacks = [a for a in ATTACKS if table[("unwatermarked", a)]]

    base = pass_list(table, "unwatermarked", test)
    out = {"setting": SETTING, "n_test": len(test), "n_validation": len(validation),
           "attacks": attacks, "arms": []}
    for label, source in [("Unwatermarked", "unwatermarked"), ("Human", "human")]:
        passed = pass_list(table, source, test)
        out["arms"].append({"arm": label, "source": source, "pass": sum(passed), "n": len(test),
                            "pass_ci": wilson_interval(sum(passed), len(test)),
                            "syntax_error": syntax_error_rate(table, rows, source, test)})
    for label, source, detectors in ARMS:
        if not all(t in table[(source, "identity")] for t in test):
            print("skipping incomplete arm", source)
            continue
        passed = pass_list(table, source, test)
        arm = {"arm": label, "source": source, "pass": sum(passed), "n": len(test),
               "pass_ci": wilson_interval(sum(passed), len(test)),
               "mcnemar": exact_mcnemar(passed, base),
               "syntax_error": syntax_error_rate(table, rows, source, test), "detectors": []}
        for detector, needs in detectors:
            cut = calibrated_cut(table, detector, validation)
            zs = [z for t in test if (z := z_of(table[(source, "identity")].get(t), detector))
                  is not None]
            if not zs:
                continue  # detector not scored in this setting
            entry = {"detector": detector, "needs": needs, "cut": cut,
                     "mean_z": statistics.fmean(zs) if zs else None,
                     "median_z": statistics.median(zs) if zs else None, "attacks": {}}
            for attack in attacks:
                if not table[(source, attack)]:
                    continue
                m = detection(table, source, ["unwatermarked", "human"], detector, test,
                              attack=attack, cut=cut)
                originally = [t for t, p in zip(test, passed) if p]
                kept = sum(bool(table[(source, attack)].get(t, {}).get("passed"))
                           for t in originally)
                entry["attacks"][attack] = {
                    "auroc": m["auroc"], "auroc_ci95": m["auroc_ci95"],
                    "tpr_at_cal": m["tpr_at_cal"], "fpr_at_cal": m["fpr_at_cal"],
                    "coverage": m["coverage_positive"],
                    "semantics_kept": [kept, len(originally)],
                    "failed": sum(1 for t in test
                                  if (table[(source, attack)].get(t) or {}).get("status") != "ok"),
                }
            arm["detectors"].append(entry)
        out["arms"].append(arm)

    present = {a["source"] for a in out["arms"]}
    out["paired"] = [paired(table, a, b, attack, test) for a, b in PAIRS
                     if a[0] in present and b[0] in present
                     and any(z_of(r, a[1]) is not None for r in table[(a[0], "identity")].values())
                     and any(z_of(r, b[1]) is not None for r in table[(b[0], "identity")].values())
                     for attack in attacks if table[(a[0], attack)] and table[(b[0], attack)]]
    path = RESULTS_DIR / "setting_summary.json"
    path.write_text(json.dumps(out, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
