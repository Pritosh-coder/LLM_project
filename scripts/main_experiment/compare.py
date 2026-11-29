"""Paired task-level bootstrap of AUROC differences and empirical TPR@1%FPR (test split).

AI-assisted contribution; cite as such.
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS_DIR, load_humaneval_rows, read_jsonl, split_tasks  # noqa: E402

ARMS = {
    "GR d2 / original": ("green_red_d2", "green_red@10"),
    "GR d2 / EWD": ("green_red_d2", "ewd@10"),
    "SWEET d2 / original": ("sweet_d2_t0.6", "sweet0.6@10"),
    "SWEET d2 / EWD": ("sweet_d2_t0.6", "ewd@10"),
    "SWEET d3 / original": ("sweet_d3_t0.6", "sweet0.6@10"),
    "SWEET d3 / EWD": ("sweet_d3_t0.6", "ewd@10"),
    "SWEET+uni d2 / EWD": ("sweet_d2_t0.6_uni", "uni-all-ewd@10"),
    "SWEET+uni d3 / EWD": ("sweet_d3_t0.6_uni", "uni-all-ewd@10"),
}
PAIRS = [
    ("GR d2 / EWD", "GR d2 / original"),
    ("SWEET d2 / EWD", "SWEET d2 / original"),
    ("SWEET+uni d3 / EWD", "SWEET d3 / EWD"),
    ("SWEET+uni d3 / EWD", "GR d2 / EWD"),
    ("SWEET+uni d2 / EWD", "SWEET d2 / EWD"),
]
ATTACKS = ("identity", "ruff", "comment_removal", "variable_renaming", "composite")
FLOOR = -99.0


def main():
    records = read_jsonl(Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS_DIR / "all_scores.jsonl")
    table = defaultdict(dict)
    for r in records:
        z = None if r.get("status") != "ok" or not r.get("scores") else r["scores"]
        table[(r["source"], r["attack"])][r["task_id"]] = z
    _, test = split_tasks(list(load_humaneval_rows()))

    def vectors(arm, attack):
        source, det = ARMS[arm]
        get = lambda s, t: (table[(s, attack)].get(t) or {}).get(det)  # noqa: E731
        pos = np.array([get(source, t) if get(source, t) is not None else FLOOR for t in test])
        neg = np.array([[get(s, t) if get(s, t) is not None else FLOOR for s in
                         ("unwatermarked", "human")] for t in test])
        return pos, neg

    def auroc(pos, neg):
        y = np.r_[np.ones(len(pos)), np.zeros(neg.size)]
        return roc_auc_score(y, np.r_[pos, neg.ravel()])

    def tpr_at(pos, neg, fpr=0.01):
        y = np.r_[np.ones(len(pos)), np.zeros(neg.size)]
        f, t, _ = roc_curve(y, np.r_[pos, neg.ravel()])
        return float(t[f <= fpr].max())

    out = {"tpr_at_1pct_fpr": {}, "paired": []}
    for arm in ARMS:
        out["tpr_at_1pct_fpr"][arm] = {a: tpr_at(*vectors(arm, a)) for a in ATTACKS}
    rng = random.Random(42)
    n = len(test)
    for a_arm, b_arm in PAIRS:
        for attack in ATTACKS:
            pa, na = vectors(a_arm, attack)
            pb, nb = vectors(b_arm, attack)
            point = auroc(pa, na) - auroc(pb, nb)
            diffs = []
            for _ in range(2000):
                idx = [rng.randrange(n) for _ in range(n)]
                diffs.append(auroc(pa[idx], na[idx]) - auroc(pb[idx], nb[idx]))
            diffs.sort()
            p = 2 * min(np.mean(np.array(diffs) <= 0), np.mean(np.array(diffs) >= 0))
            out["paired"].append({"a": a_arm, "b": b_arm, "attack": attack, "diff": point,
                                  "ci95": (diffs[50], diffs[1949]), "p": float(min(1.0, p))})
    (RESULTS_DIR / "comparisons.json").write_text(json.dumps(out, indent=2))
    print("TPR @ 1% FPR (empirical, test; negatives = unwatermarked + human)")
    print("| Arm / detector | " + " | ".join(ATTACKS) + " |")
    for arm, row in out["tpr_at_1pct_fpr"].items():
        print(f"| {arm} | " + " | ".join(f"{row[a]:.3f}" for a in ATTACKS) + " |")
    print("\nPaired bootstrap ΔAUROC (A − B), 2000 task resamples")
    for r in out["paired"]:
        print(f"| {r['a']} vs {r['b']} | {r['attack']} | {r['diff']:+.3f} "
              f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] | p={r['p']:.3f} |")


if __name__ == "__main__":
    main()
