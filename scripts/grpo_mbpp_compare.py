"""Generate one of the three recorded matched MBPP test comparisons on a Kaggle GPU."""

import argparse
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

from grpo_mbpp_rollouts import (
    DATA_REV,
    ENTROPY_THRESHOLD,
    MODEL,
    REVISION,
    TOKEN_CAP,
    UPSTREAM,
    WEIGHTS,
    detect_text,
    load_head,
    ruff_format,
    sample,
    sha,
    solution_prefix,
)
from mbpp_reward_adapter_smoke import check_for_task


def protocol(mode, config_path):
    config = json.loads(config_path.read_text(encoding="utf-8"))[mode]
    tasks = config["tasks"]
    if len(tasks) != 40 or len(set(tasks)) != 40:
        raise ValueError("Invalid recorded MBPP cohort")
    return config


def run(mode, config_path, output, current=None, larger=None):
    import torch
    import transformers
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = protocol(mode, config_path)
    checkpoints = {}
    for arm, path in (("current", current), ("larger_update", larger)):
        if arm in cfg["arms"]:
            if path is None:
                raise ValueError(f"Provide the {arm} policy JSON")
            checkpoints[arm] = json.loads(path.read_text(encoding="utf-8"))
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU")
    ruff = subprocess.check_output([sys.executable, "-m", "ruff", "--version"], text=True).strip()
    if ruff != "ruff 0.11.13":
        raise RuntimeError("Install Ruff 0.11.13 for this comparison")
    dataset = load_dataset("google-research-datasets/mbpp", "full", split="test", revision=DATA_REV)
    if len(dataset) != 500:
        raise ValueError("Unexpected MBPP split size")
    by_id = {task["task_id"]: task for task in dataset}
    cohort = [by_id[task] for task in cfg["tasks"]]
    checks = {row["task_id"]: check_for_task(row) for row in cohort}
    references = [{k: row[k] for k in ("task_id", "text", "test_list", "test_setup_code")}
                  for row in cohort]
    prompts = {
        task["task_id"]: f"# {task['text']}\n# Required function name: {checks[task['task_id']][0]}\n"
        "# Write the Python implementation below.\n"
        for task in cohort
    }
    device_id = max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.mem_get_info(i)[0])
    device = torch.device("cuda", device_id)
    head = load_head(device)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, trust_remote_code=False, use_safetensors=True, dtype=torch.float16
    ).to(device).eval()
    width = model.config.hidden_size
    manifest = dict(
        arms=cfg["arms"], task_ids=cfg["tasks"], seed_offset=cfg["seed_offset"],
        fixed_bias=cfg["fixed_bias"], dataset_revision=DATA_REV, split="test",
        model=MODEL, model_revision=REVISION, checkpoint_sha256=WEIGHTS, upstream_commit=UPSTREAM,
        policy_hashes={arm: sha(json.dumps(p, sort_keys=True).encode()) for arm, p in checkpoints.items()},
        prompt_sha256=sha(json.dumps(prompts, sort_keys=True).encode()), entropy_threshold=ENTROPY_THRESHOLD,
        temperature=0.8, token_cap=TOKEN_CAP, ruff=ruff, torch=str(torch.__version__),
        transformers=transformers.__version__, gpu=torch.cuda.get_device_name(device),
    )
    raw = json.dumps(manifest, sort_keys=True, allow_nan=False).encode()
    run_id = sha(raw)
    state = output / run_id[:16]
    state.mkdir(parents=True, exist_ok=True)
    rows = []
    with torch.inference_mode():
        policies = {arm: torch.nn.Linear(width, 1, device=device, dtype=torch.float32).eval()
                    for arm in cfg["arms"]}
        for arm, policy in policies.items():
            p = checkpoints.get(arm)
            if p is None:
                policy.weight.zero_()
                policy.bias.zero_()
            else:
                if len(p["weight"]) != width:
                    raise ValueError("Checkpoint hidden width mismatch")
                policy.weight.copy_(torch.tensor([p["weight"]], device=device, dtype=torch.float32))
                policy.bias.fill_(p["bias"])
        for task in cfg["tasks"]:
            seed = cfg["seed_offset"] + task
            entry = checks[task][0]
            for arm, policy in policies.items():
                path = state / f"{task}_{arm}.json"
                if path.is_file():
                    row = json.loads(path.read_text(encoding="utf-8"))
                    if (row["run_id"], row["task_id"], row["arm"], row["seed"]) != (run_id, task, arm, seed):
                        raise ValueError("Cached result identity mismatch")
                else:
                    _, tokens, actions, _ = sample(
                        prompts[task], model, tok, head, policy, device, seed,
                        fixed_delta=cfg["fixed_bias"].get(arm),
                    )
                    text = tok.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    original = solution_prefix(text, entry)
                    try:
                        formatted = ruff_format(original) if original else None
                    except subprocess.CalledProcessError:
                        formatted = None
                    before = detect_text(original, tok, head, device) if original else None
                    after = before if formatted == original else (
                        detect_text(formatted, tok, head, device) if formatted else None
                    )
                    row = dict(run_id=run_id, task_id=task, arm=arm, seed=seed, prompt=prompts[task],
                               token_ids=tokens, actions=len(actions), original=original, ruff=formatted,
                               original_detection=before, ruff_detection=after)
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(row, allow_nan=False), encoding="utf-8")
                    tmp.replace(path)
                rows.append(row)
            print(f"MBPP/{task}: {len(rows)} completions saved", flush=True)
    archive = state / f"grpo_mbpp_{mode}_results.zip"
    temporary = archive.with_suffix(".tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("manifest.json", raw)
        bundle.writestr("references.json", json.dumps(references, allow_nan=False))
        bundle.writestr("cases.jsonl", "\n".join(json.dumps(row, allow_nan=False) for row in rows) + "\n")
    os.replace(temporary, archive)
    print(archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("policy", "fixed", "lr"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/grpo_mbpp_compare"))
    parser.add_argument("--current", type=Path)
    parser.add_argument("--larger-update", type=Path)
    args = parser.parse_args()
    run(args.mode, args.config, args.output, args.current, args.larger_update)
