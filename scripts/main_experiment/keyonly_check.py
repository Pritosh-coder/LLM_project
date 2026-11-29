"""Key-only Green-Red check for any setting: Pass@1, syntax errors and AUROC from text.

Needs no model and no prompt (only the key and the tokenizer), so it is fast and
matches the brief's "independent detection" requirement. Uses whichever arms of
the setting have finished generating.

  CWM_SETTING=qwen-humaneval python scripts/main_experiment/keyonly_check.py

AI-assisted contribution; cite as such.
"""

from __future__ import annotations

import ast
import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CONTEXT_WIDTH, GAMMA, KEY, MODEL_ID, MODEL_NAME, RESULTS_DIR, REVISION, load_rows, read_jsonl,
    split_tasks,
)

from code_watermarking.detection.detector import detect  # noqa: E402
from code_watermarking.evaluation.statistics import exact_mcnemar, wilson_interval  # noqa: E402
from code_watermarking.evaluation.watermark_metrics import evaluate_detection  # noqa: E402
from code_watermarking.utils.macos_sandbox import humaneval_program, run_python_check  # noqa: E402

Z_1PCT = 2.326


def main() -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, trust_remote_code=True)
    vocab_size = {"opencoder": 96640, "qwen": 151936}[MODEL_NAME]  # logit width
    rows = load_rows()
    validation, test = split_tasks(list(rows))
    config = {"context_width": CONTEXT_WIDTH, "green_fraction": GAMMA}

    def z(ids):
        return detect("", config, tokenize=lambda _: ids, key=KEY, vocab_size=vocab_size,
                      min_scored_tokens=10)["z_score"]

    samples = {}
    for path in sorted((RESULTS_DIR / "generations").glob("*.jsonl")):
        records = {r["task_id"]: r for r in read_jsonl(path)}
        if all(t in records for t in rows):
            samples[path.stem] = {t: (r["code"], r["token_ids"]) for t, r in records.items()}
    samples["human"] = {t: (row["canonical_solution"],
                            tokenizer(row["canonical_solution"], add_special_tokens=False)
                            ["input_ids"]) for t, row in rows.items()}

    def grade(item):
        task, code = item
        row = rows[task]
        return run_python_check(humaneval_program(row["prompt"], code, row["test"],
                                                  row["entry_point"]))["passed"]

    passed, scores, syntax = {}, {}, {}
    with ThreadPoolExecutor(8) as pool:
        for source, items in samples.items():
            passed[source] = dict(zip(items, pool.map(grade, [(t, c) for t, (c, _) in
                                                              items.items()])))
            scores[source] = {t: z(ids) for t, (_, ids) in items.items()}
            bad = 0
            for t in test:
                try:
                    ast.parse(rows[t]["prompt"] + items[t][0])
                except SyntaxError:
                    bad += 1
            syntax[source] = bad / len(test)

    negatives = [scores[s][t] for s in ("unwatermarked", "human") for t in validation
                 if scores[s][t] is not None]
    cut = statistics.fmean(negatives) + Z_1PCT * statistics.pstdev(negatives)
    base = [passed["unwatermarked"][t] for t in test]
    out = {"setting": RESULTS_DIR.name, "n_test": len(test), "detector": "green_red@10 (key only)",
           "calibrated_cut": cut, "arms": {}}
    for source in samples:
        flags = [passed[source][t] for t in test]
        entry = {"pass": sum(flags), "pass_ci": wilson_interval(sum(flags), len(test)),
                 "syntax_error": syntax[source]}
        if source not in ("unwatermarked", "human"):
            entry["mcnemar"] = exact_mcnemar(flags, base)
            labels = [1] * len(test) + [0] * (2 * len(test))
            values = ([scores[source][t] for t in test] + [scores["unwatermarked"][t] for t in test]
                      + [scores["human"][t] for t in test])
            metrics = evaluate_detection(labels, values, threshold=cut)
            zs = [scores[source][t] for t in test if scores[source][t] is not None]
            entry.update(auroc=metrics["auroc"], tpr_at_cal=metrics["tpr_at_threshold"],
                         fpr_at_cal=metrics["fpr_at_threshold"], mean_z=statistics.fmean(zs))
        out["arms"][source] = entry
    (RESULTS_DIR / "keyonly_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
