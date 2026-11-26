"""Select a larger batch-two policy update from training traces only."""

import argparse
import json
from pathlib import Path

from grpo_mbpp_rollouts import sha
from update_grpo_mbpp_batch2 import update


LEARNING_RATES = (1e-5, 1e-4, 3e-4, 1e-3, 3e-3)
BEHAVIOR_KL_LIMIT = 0.02
RATIO_OUTSIDE_CLIP_LIMIT = 0.25


def sweep(rollouts, grades, prior, output):
    prior_bytes = prior.read_bytes()
    checkpoint = json.loads(prior_bytes)
    candidates = []
    selected = None
    for lr in LEARNING_RATES:
        policy, report = update(rollouts, grades, checkpoint, learning_rate=lr)
        history = report["history"]
        peak_kl = max(row["mean_decision_kl_from_behavior"] for row in history)
        outside_clip = max(row["clip_fraction"] for row in history)
        accepted = (peak_kl <= BEHAVIOR_KL_LIMIT and outside_clip <= RATIO_OUTSIDE_CLIP_LIMIT
                    and history[-1]["loss"] < history[0]["loss"])
        row = dict(learning_rate=lr, accepted=accepted, peak_mean_behavior_kl=peak_kl,
                   peak_ratio_outside_clip=outside_clip, final_loss=history[-1]["loss"],
                   mean_abs_bias_change=report["mean_abs_bias_change_from_behavior"],
                   p95_abs_bias_change=report["p95_abs_bias_change_from_behavior"])
        candidates.append(row)
        if accepted:
            selected = policy, report
    if selected is None:
        raise ValueError("No update satisfied the training-trace limits")
    policy, report = selected
    output.mkdir()
    sweep_report = dict(
        batch_run_id=policy["run_id"], prior_file_sha256=sha(prior_bytes),
        grades_sha256=report["grades_sha256"], rollouts_zip_sha256=sha(rollouts.read_bytes()),
        mean_behavior_kl_limit=BEHAVIOR_KL_LIMIT, ratio_outside_clip_limit=RATIO_OUTSIDE_CLIP_LIMIT,
        rule="Largest learning rate satisfying both limits at every step and improving training loss",
        selected_learning_rate=policy["update_config"]["learning_rate"], candidates=candidates,
    )
    for filename, value in (("policy.json", policy), ("sweep.json", sweep_report)):
        path = output / filename
        path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError(f"Reload mismatch for {filename}")
    print(json.dumps(sweep_report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rollouts", "grades", "prior", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    sweep(args.rollouts, args.grades, args.prior, args.output)
