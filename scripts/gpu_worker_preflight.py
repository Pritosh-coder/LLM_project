"""Short real-GPU worker check on one MBPP train task; never uses held-out test data."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/final_8h.yaml")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--feasibility-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/gpu_worker_preflight"))
    parser.add_argument("--gpus", choices=("dual", "single"), default="dual")
    args = parser.parse_args()

    import torch
    import yaml
    from code_watermarking.overnight.core import prepare
    from code_watermarking.phase3.policy import SweetStrengthPolicy, update
    from code_watermarking.final_run import export, preflight, training
    from code_watermarking.final_run.io import atomic_json
    from code_watermarking.final_run.workers import InferencePool, assemble_groups

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg["max_new_tokens"] = min(cfg["max_new_tokens"], 96)
    args.output.mkdir(parents=True, exist_ok=True)
    checked, grader, source, _ = preflight.run(cfg, args.archive, args.feasibility_dir,
                                                args.output)
    old_cfg = copy.deepcopy(source["config"]["config"])
    old_cfg["grpo"]["max_tokens"] = cfg["max_new_tokens"]
    old_cfg["grpo"]["entropy_threshold"] = cfg["entropy_threshold"]
    splits = prepare(old_cfg, args.output, include_test=False)
    row = next(row for row in splits["train"] if row.get("entry") and
               row.get("host_tests") and grader.canonical_ok(row))
    cfg["model_revision"] = source["model"]["revision"]
    cfg["tokenizer_sha256"] = source["model"]["tokenizer_sha256"]
    policy = SweetStrengthPolicy(cfg["policy_hidden_size"], device="cpu")
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg["pilot"]["lr"])
    spec = {"output": str(args.output), "old_cfg": old_cfg, "cfg": cfg,
            "original_fingerprint": source["config"]["fingerprint"],
            "model_provenance": source["model"]}
    gpu_ids = (0, 1) if args.gpus == "dual" else (0,)
    if torch.cuda.device_count() < len(gpu_ids):
        raise RuntimeError(f"{args.gpus} preflight requires {len(gpu_ids)} visible GPU(s)")
    pool = InferencePool(spec, gpu_ids=gpu_ids,
                         startup_timeout=cfg["dual_gpu"]["startup_timeout_seconds"],
                         job_timeout=cfg["dual_gpu"]["job_timeout_seconds"])
    try:
        if pool.worker_count != len(gpu_ids):
            raise RuntimeError(f"Only {pool.worker_count} GPU worker(s) started")
        seed = cfg["pilot"]["seed_offset"] + row["task_id"] * 100
        jobs = [{"kind": "train", "job_id": f"smoke:train:{row['task_id']}:{i}",
                 "row": row, "seed": seed + i, "round_index": 0,
                 "rollout_index": i, "reward_cfg": cfg["reward"]} for i in range(8)]
        initial_hash = training.policy_hash(policy)
        first = pool.run_jobs(jobs, policy=policy, policy_sha256=initial_hash)
        group = assemble_groups(first, jobs, 8)[(0, row["task_id"])]
        if pool.worker_count != len(gpu_ids):
            raise RuntimeError("Worker fell back during the dual-GPU group check")
        # Synthetic reward variation checks the real trajectory/feature optimizer path.
        optimizer_group = [({**record, "reward": float(i % 2)}, features)
                           for i, (record, features) in enumerate(group)]
        metrics = update(policy, optimizer, [optimizer_group],
                         {**cfg["pilot"], "updates": 1})
        updated_hash = training.policy_hash(policy)
        if metrics["steps"] != 1 or updated_hash == initial_hash:
            raise RuntimeError("Real trajectory features did not produce a policy update")
        followup = {**jobs[0], "job_id": "smoke:updated-policy", "seed": seed + 1000}
        followed = pool.run_jobs([followup], policy=policy, policy_sha256=updated_hash)
        if followed[followup["job_id"]][0]["behavior_policy_sha256"] != updated_hash:
            raise RuntimeError("Updated policy was not synchronized")
        shared_seed = seed + 2000
        baseline = [{"kind": "benchmark", "job_id": f"smoke:{arm}:{row['task_id']}",
                     "task_slot": i, "row": row, "seed": shared_seed, "arm": arm}
                    for i, arm in enumerate(("sweet_fixed:2", "sweet_fixed:3"))]
        baseline_records = pool.run_jobs(baseline)
        for item in baseline:
            record = baseline_records[item["job_id"]][0]
            if (record["method"], record["seed"], record["task_id"]) != (
                    item["arm"], shared_seed, row["task_id"]):
                raise RuntimeError("Benchmark arm identity mismatch")
        adaptive = {"kind": "benchmark", "job_id": f"smoke:sweet_initial:{row['task_id']}",
                    "task_slot": 0, "row": row, "seed": shared_seed, "arm": "sweet_initial"}
        adaptive_record = pool.run_jobs([adaptive], policy=policy,
                                        policy_sha256=updated_hash)[adaptive["job_id"]][0]
        if adaptive_record.get("worker_policy_sha256") != updated_hash:
            raise RuntimeError("Adaptive benchmark used the wrong policy")
        pool.run_jobs([baseline[0]])  # Same scientific job, distinct dispatch.
        if len(gpu_ids) == 2:
            pool.single_fallback("Intentional GPU smoke fallback")
            pool.run_jobs([baseline[1]])
            if pool.worker_count != 1:
                raise RuntimeError("Single-GPU fallback did not start")
        training.save_policy(args.output / "checkpoints/smoke/state.pt", policy, optimizer,
                             "gpu_preflight", cursor=1, optimizer_updates=metrics["steps"])
        atomic_json(args.output / "gpu_preflight.json",
                    {"status": "passed", "task_id": row["task_id"],
                     "gpu_mode": args.gpus, "optimizer_steps": metrics["steps"],
                     "policy_sha256": updated_hash, "worker_performance": pool.report(),
                     "wasi_fuel": checked["wasi_fuel"]})
    finally:
        pool.close()
        export.export_all(args.output)
    print(json.dumps(json.loads((args.output / "gpu_preflight.json").read_text()), indent=2))


if __name__ == "__main__":
    main()
