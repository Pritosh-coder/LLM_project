"""Run two clipped policy steps on the second scored MBPP rollout batch."""

import argparse
import json
import math
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from grpo_mbpp_rollouts import ENTRIES, read_record, sha

GROUP_SIZE = 8


def score(detection):
    z = detection["z_score"] if detection else None
    if z is None:
        return 0.0
    if not math.isfinite(z):
        raise ValueError("Nonfinite Z-score")
    return (1 + math.tanh((z - 2) / 2)) / 2


def update(archive, grades, prior, *, learning_rate=1e-5):
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Expected a positive, finite learning rate")
    raw = grades.read_bytes()
    verdicts = {}
    for line in raw.splitlines():
        v = json.loads(line)
        key = v["task_id"], v["rollout"], v["variant"]
        if key in verdicts:
            raise ValueError(f"Duplicate verdict {key}")
        verdicts[key] = v
    records, features, latents, logps, means = [], [], [], [], []
    counts = Counter()
    with zipfile.ZipFile(archive) as z:
        manifest = z.read("manifest.json")
        run_id = sha(manifest)
        spec = json.loads(manifest)
        if (spec["tasks"], spec["group_size"], spec["split"]) != (list(ENTRIES), GROUP_SIZE, "train"):
            raise ValueError("Unexpected rollout cohort")
        width = spec["hidden_size"]
        if (spec["policy_sha256"] != sha(json.dumps(prior, sort_keys=True).encode())
                or spec["prior_run_id"] != prior["run_id"] or len(prior["weight"]) != width):
            raise ValueError("Behavior checkpoint mismatch")
        for task in ENTRIES:
            for k in range(GROUP_SIZE):
                with z.open(f"{task}_{k}.npz") as f:
                    r, h = read_record(f)
                actions = r["decisions"]
                if ((r["run_id"], r["task_id"], r["rollout"], r["seed"])
                    != (run_id, task, k, 500000 + 100 * task + k)
                    or h.dtype != np.float16 or h.shape != (len(actions), width)
                    or not np.isfinite(h).all() or sha(h.tobytes()) != r["hidden_sha256"]):
                    raise ValueError("Rollout trace mismatch")
                positions = [a["position"] for a in actions]
                if positions != sorted(set(positions)) or any(
                    p < 0 or p >= len(r["token_ids"]) for p in positions
                ):
                    raise ValueError("Invalid action positions")
                statuses = {}
                for variant in ("original", "ruff"):
                    v = verdicts.pop((task, k, variant))
                    source = r[variant]
                    digest = sha(source.encode()) if source is not None else None
                    if (v["run_id"], v["source_sha256"]) != (run_id, digest):
                        raise ValueError(f"Verdict source mismatch for {task}/{k}/{variant}")
                    status = v["status"]
                    expected = {"pass", "fail"} if source is not None else {"boundary_unresolved", "format_error"}
                    if status not in expected:
                        raise ValueError(f"Unresolved grader verdict for {task}/{k}/{variant}: {status}")
                    statuses[variant] = status
                    counts[variant, status] += 1
                correct = statuses["original"] == "pass"
                robust = correct and statuses["ruff"] == "pass"
                detect = score(r["original_detection"]) if correct else 0.0
                post = score(r["ruff_detection"]) if robust else 0.0
                records.append(dict(task_id=task, rollout=k, original=statuses["original"],
                                    ruff=statuses["ruff"], detectability=detect,
                                    robustness=post, reward=0.25 * (detect + post), actions=len(h),
                                    original_z=r["original_detection"]["z_score"] if r["original_detection"] else None,
                                    ruff_z=r["ruff_detection"]["z_score"] if r["ruff_detection"] else None))
                features.append(h)
                latents.extend(a["latent"] for a in r["decisions"])
                means.extend(a["mean"] for a in actions)
                logps.extend(a["old_logp"] for a in r["decisions"])
    if verdicts:
        raise ValueError("Extra verdicts in input")
    rewards = np.array([r["reward"] for r in records]).reshape(-1, GROUP_SIZE)
    advantages = (rewards - rewards.mean(axis=1, keepdims=True)) / np.maximum(
        rewards.std(axis=1, keepdims=True), 1e-8
    )
    length = np.array([len(h) for h in features])
    adv = np.repeat(advantages.ravel(), length)
    if not np.any(adv):
        raise ValueError("No policy actions with a nonzero advantage")
    x = np.column_stack((np.concatenate(features).astype(np.float64), np.ones(len(adv))))
    u = np.array(latents)
    old = np.array(logps)
    weight = np.repeat(1 / np.maximum(length, 1), length) / len(length)
    lr, beta, clip = learning_rate, 0.01, 0.2
    params = np.array([*prior["weight"], prior["bias"]], dtype=np.float64)
    initial_params = params.copy()
    start_mean = x @ params

    def objective(params):
        mean = x @ params
        lp = -0.5 * ((u - mean) ** 2 + math.log(2 * math.pi))
        ratio = np.exp(lp - old)
        kl = 0.5 * mean ** 2
        surrogate = np.minimum(ratio * adv, np.clip(ratio, 1 - clip, 1 + clip) * adv)
        active = np.where(adv >= 0, ratio <= 1 + clip, ratio >= 1 - clip)
        gradient = x.T @ (weight * (beta * mean - active * ratio * adv * (u - mean)))
        return dict(loss=float(weight @ (beta * kl - surrogate)),
                    kl=float(weight @ kl),
                    mean_decision_kl_from_behavior=float(np.mean(0.5 * (mean - start_mean) ** 2)),
                    clip_fraction=float(np.mean(np.abs(ratio - 1) > clip))), gradient

    if (not np.allclose(start_mean, means, rtol=0, atol=1e-6)
            or not np.allclose(old, -0.5 * ((u - start_mean)**2 + math.log(2 * math.pi)),
                               rtol=0, atol=2e-5)):
        raise ValueError("Stored behavior log densities do not match checkpoint")
    state, grad = objective(params)
    direction = np.random.default_rng(42).normal(size=params.size)
    direction /= np.linalg.norm(direction)
    eps = 1e-6
    fd = (objective(params + eps * direction)[0]["loss"]
          - objective(params - eps * direction)[0]["loss"]) / (2 * eps)
    if not np.isclose(fd, grad @ direction, rtol=1e-4, atol=1e-7):
        raise ValueError("Policy gradient does not match finite difference")
    history = [state]
    m = np.zeros_like(params)
    v = np.zeros_like(params)
    for step in (1, 2):
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad ** 2
        params -= lr * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
        state, grad = objective(params)
        history.append(state)
    params = params.astype(np.float32)
    if not np.isfinite(params).all() or np.array_equal(params, initial_params.astype(np.float32)):
        raise ValueError("Policy update failed")
    updated_mean = x @ params.astype(np.float64)
    bias_delta = (spec["delta_max"] / 2) * (
        np.tanh((u - start_mean + updated_mean) / 2) - np.tanh(u / 2)
    )
    config = dict(steps=2, optimizer="Adam", optimizer_state="reset", kl_reference="initial_zero_policy", learning_rate=lr, kl_coefficient=beta,
                  clip_range=clip, target_z=2.0, score_scale=1.0, reward_weights=[0.25, 0.25])
    report = dict(run_id=run_id, grades_sha256=sha(raw), actions=len(adv),
                  counts={f"{a}_{b}": count for (a, b), count in counts.items()},
                  mean_reward=float(rewards.mean()), nonzero_rewards=int(np.count_nonzero(rewards)),
                  groups_with_reward_variation=int(np.count_nonzero(rewards.std(axis=1))),
                  mean_abs_bias_change_from_behavior=float(np.abs(bias_delta).mean()),
                  p95_abs_bias_change_from_behavior=float(np.percentile(np.abs(bias_delta), 95)),
                  history=history, outcomes=records)
    return dict(run_id=run_id, rollout_config=spec, update_config=config,
                weight=params[:-1].tolist(), bias=float(params[-1])), report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollouts", type=Path)
    parser.add_argument("grades", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    policy, report = update(args.rollouts, args.grades, json.loads(args.prior.read_text(encoding="utf-8")))
    args.output.mkdir()
    for name, value in (("policy.json", policy), ("report.json", report)):
        path = args.output / name
        path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError(f"Artifact reload mismatch: {name}")
    print(json.dumps({k: v for k, v in report.items() if k != "outcomes"}, indent=2))


if __name__ == "__main__":
    main()
