"""Generate either on-policy training batch of the MBPP watermark-strength pilot."""

import argparse
import ast
import hashlib
import io
import json
import logging
import math
import os
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict

import numpy as np


ENTRIES = {613: "maximum_value", 616: "tuple_modulo", 617: "min_Jumps",
           645: "find_k_product", 648: "exchange_elements", 653: "grouping_dictionary",
           658: "max_occurrences", 672: "max_of_three", 712: "remove_duplicate",
           715: "str_to_tuple"}
MODEL = "infly/OpenCoder-1.5B-Instruct"
REVISION = "6d857a7e2ea67aa49af9deb80bad1eb460246b9d"
DATA_REV = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
UPSTREAM = "b36003c1bfd4250127561a1f6f94e7240827a7c0"
WEIGHTS = "398b5c791cac79db554dab4094db720760fc8fdc2e03570c7921042a00959ca9"
PROMPT_HASH = "fc52272a3749fb142614ddaa70de2dcb5855073350ad1003f3c4e494fd947d6f"
GROUP_SIZE = 4
TOKEN_CAP = 256
ENTROPY_THRESHOLD = 0.05
DELTA_MAX = 3.0
ROOTS = (Path("/kaggle/input"), Path("/kaggle/working"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def find(name):
    for root in ROOTS:
        if root.is_dir():
            yield from sorted(root.rglob(name))


def make_prompts(rows):
    prompts = {int(t["task_id"]): f"# {t['text']}\n# Required function name: "
               f"{ENTRIES[int(t['task_id'])]}\n# Write the Python implementation below.\n"
               for t in rows if int(t["task_id"]) in ENTRIES}
    if sha(json.dumps(prompts, sort_keys=True).encode()) != PROMPT_HASH:
        raise ValueError("MBPP train prompt hash mismatch")
    return prompts


def load_prompts():
    for path in find("mbpp_reward_generation_20.zip"):
        with zipfile.ZipFile(path) as z:
            manifest = json.loads(z.read("manifest.json"))
        if manifest.get("revision") == DATA_REV and manifest.get("split") == "train":
            return make_prompts(manifest["tasks"])
    from datasets import load_dataset
    rows = load_dataset("google-research-datasets/mbpp", "full", split="train", revision=DATA_REV)
    return make_prompts(rows)


def load_head(device):
    import torch
    from torch import nn

    weights = None
    for path in find("sft60_training_report.json"):
        candidate = path.with_name("pytorch_model.bin")
        if candidate.is_file() and candidate.stat().st_size == 471958065:
            raw = candidate.read_bytes()
            if sha(raw) == WEIGHTS:
                weights = raw
                break
    if weights is None:
        for path in find("codetracer_sft60_checkpoint.zip"):
            with zipfile.ZipFile(path) as bundle:
                raw = bundle.read("pytorch_model.bin")
            if sha(raw) == WEIGHTS:
                weights = raw
                break
    if weights is None:
        raise FileNotFoundError("Attach the original codetracer_sft60_checkpoint dataset (ZIP or extracted).")
    url = f"https://raw.githubusercontent.com/TimeLovercc/CodeTracer/{UPSTREAM}/src/watermark/models.py"
    with urllib.request.urlopen(url, timeout=30) as response:
        src = response.read()
    if hashlib.sha1(f"blob {len(src)}\0".encode() + src).hexdigest() != "94808b424a751bed8cc638531becede3ba49e485":
        raise ValueError("Upstream CodeModel source mismatch")
    node = next(n for n in ast.parse(src).body if getattr(n, "name", "") == "CodeModel")
    ns = dict(torch=torch, nn=nn, Any=Any, Dict=Dict, logger=logging.getLogger("sft60"))
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<pinned CodeTracer CodeModel>", "exec"), ns)
    head = ns["CodeModel"]({"vocab_size": 96640})
    head.load_state_dict(torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True))
    return head.to(device).eval()


def solution_prefix(text, entry):
    """Keep optional imports and the first target definition. Leave unresolved rows in the batch."""
    lines = text.splitlines(keepends=True)
    boundaries = [i for i, line in enumerate(lines) if i and line.strip()
                  and not line[:1].isspace() and not line.startswith("#")]
    for end in [*boundaries, len(lines)]:
        if not end:
            continue
        try:
            tree = ast.parse("".join(lines[:end]))
        except (ValueError, SyntaxError):
            continue
        if tree.body:
            node = tree.body[-1]
            if (isinstance(node, ast.FunctionDef) and node.name == entry
                    and all(isinstance(n, (ast.Import, ast.ImportFrom)) for n in tree.body[:-1])):
                return "".join(lines[:node.end_lineno])
    return None


def ruff_format(source):
    cmd = [sys.executable, "-m", "ruff", "format", "--isolated", "--quiet",
           "--stdin-filename", "candidate.py", "-"]
    p = subprocess.run(cmd, input=source, text=True, encoding="utf-8", capture_output=True,
                       check=True, timeout=15)
    ast.parse(p.stdout)
    return p.stdout


def detect_text(text, tok, head, device):
    import torch
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
        return {"status": "roundtrip_mismatch", "z_score": None}
    grams = list(dict.fromkeys(zip(ids, ids[1:], ids[2:])))
    green = scored = 0
    for offset in range(0, len(grams), 16):
        batch = torch.tensor(grams[offset:offset + 16], device=device)
        pred = head(batch[:, :2])
        active = pred["switch"].reshape(-1).sigmoid() > 0.5
        logits = pred["logits"][active]
        if logits.shape[0]:
            order = torch.sort(logits, descending=True, dim=-1).indices[:, :logits.shape[-1] // 2]
            green += int((order == batch[active, 2:3]).any(dim=1).sum().item())
            scored += logits.shape[0]
    return {"status": "ok" if scored >= 20 else "too_short", "green_count": green,
            "scored_tokens": scored, "z_score": (2 * green - scored) / math.sqrt(scored) if scored >= 20 else None}


def sample(prompt, lm, tok, head, policy, device, seed, *, fixed_delta=None):
    import torch
    ctx = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    prompt_ids = ctx[0].tolist()
    window = ctx[:, -2:]
    cache = None
    eos = lm.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    token_rng = torch.Generator(device=device).manual_seed(seed)
    policy_rng = torch.Generator(device=device).manual_seed(seed + 1_000_000)
    ids, decisions, hidden = [], [], []
    for pos in range(TOKEN_CAP):
        out = lm(input_ids=ctx, past_key_values=cache, use_cache=True, output_hidden_states=True)
        cache = out.past_key_values
        logits = out.logits[:, -1, :].float()
        probabilities = logits.softmax(-1)
        entropy = torch.special.entr(probabilities).sum().item()
        if not math.isfinite(entropy):
            raise ValueError("Nonfinite base-model entropy")
        if entropy > ENTROPY_THRESHOLD:
            pred = head(window)
            if pred["switch"].sigmoid().item() > 0.5:
                # The stored float16 state is the exact input to the trainable float32 linear head.
                h = out.hidden_states[-1][0, -1].to(torch.float16)
                mean = policy(h.float()).reshape(())
                u = mean + torch.randn((), generator=policy_rng, device=device)
                old = -0.5 * ((u - mean).square() + math.log(2 * math.pi))
                delta = DELTA_MAX * u.sigmoid()
                green_logits = pred["logits"][0]
                if green_logits.numel() != logits.shape[-1]:
                    raise ValueError("Tokenizer, CodeTracer and LM vocabularies must match")
                green = torch.sort(green_logits, descending=True).indices[:green_logits.numel() // 2]
                logits[0, green] += delta if fixed_delta is None else fixed_delta
                decisions.append(dict(position=pos, entropy=entropy, latent=u.item(),
                                      mean=mean.item(), old_logp=old.item(), delta=delta.item()))
                hidden.append(h.cpu().numpy())
        ctx = torch.multinomial((logits / 0.8).softmax(-1), 1, generator=token_rng)
        token_id = ctx.item()
        ids.append(token_id)
        if token_id in eos:
            break
        window = torch.cat((window[:, -1:], ctx), dim=1)
    features = np.stack(hidden) if hidden else np.empty((0, policy.in_features), dtype=np.float16)
    return prompt_ids, ids, decisions, features


def verify(row, hidden, run_id, task, k, width, *, seed_offset=0):
    if (row["run_id"], row["task_id"], row["rollout"], row["seed"]) != (
            run_id, task, k, seed_offset + task * 100 + k):
        raise ValueError("Rollout identity mismatch")
    actions = row["decisions"]
    if hidden.dtype != np.float16 or hidden.shape != (len(actions), width) or not np.isfinite(hidden).all():
        raise ValueError("Policy state mismatch")
    if sha(hidden.tobytes()) != row["hidden_sha256"] or not 1 <= len(row["token_ids"]) <= TOKEN_CAP:
        raise ValueError("Corrupt rollout")
    positions = [a["position"] for a in actions]
    if sorted(set(positions)) != positions or any(p < 0 or p >= len(row["token_ids"]) for p in positions):
        raise ValueError("Invalid policy decision indices")
    for a in actions:
        u = a["latent"]
        mean = a["mean"]
        expected = -0.5 * ((u - mean) ** 2 + math.log(2 * math.pi))
        if (not math.isfinite(mean) or (seed_offset == 0 and mean != 0)
                or not math.isclose(a["old_logp"], expected, abs_tol=2e-5)
                or not math.isclose(a["delta"], DELTA_MAX / (1 + math.exp(-u)), abs_tol=1e-6)
                or not a["entropy"] > ENTROPY_THRESHOLD):
            raise ValueError("Invalid behavior-policy trace")


def save_record(path, row, h):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, hidden=h, record=json.dumps(row, allow_nan=False))
    tmp.replace(path)


def read_record(file):
    with np.load(file, allow_pickle=False) as data:
        return json.loads(data["record"].item()), data["hidden"]


def run(prior=None):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle Settings mein GPU enable karo.")
    ruff = subprocess.check_output([sys.executable, "-m", "ruff", "--version"], text=True).strip()
    if ruff != "ruff 0.11.13":
        raise RuntimeError("Kaggle cell mein %pip install -q ruff==0.11.13 run karo.")
    device = torch.device("cuda", max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.mem_get_info(i)[0]))
    prompts = load_prompts()
    head = load_head(device)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True)
    lm = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, trust_remote_code=False,
                                              use_safetensors=True, dtype=torch.float16).to(device).eval()
    width = lm.config.hidden_size
    policy = torch.nn.Linear(width, 1, device=device, dtype=torch.float32).eval()
    group_size, seed_offset = (GROUP_SIZE, 0) if prior is None else (8, 500000)
    with torch.no_grad():
        if prior is None:
            policy.weight.zero_()
            policy.bias.zero_()
        else:
            if len(prior["weight"]) != width:
                raise ValueError("Behavior checkpoint hidden width mismatch")
            policy.weight.copy_(torch.tensor([prior["weight"]], device=device, dtype=torch.float32))
            policy.bias.fill_(prior["bias"])
    spec = dict(version=1, model=MODEL, revision=REVISION, checkpoint=WEIGHTS, upstream=UPSTREAM,
                dataset_revision=DATA_REV, split="train", prompt_sha256=PROMPT_HASH, tasks=list(ENTRIES),
                group_size=GROUP_SIZE, behavior="zero linear mean, unit normal latent, sigmoid * delta_max",
                hidden_size=width, delta_max=DELTA_MAX, temperature=0.8, token_cap=TOKEN_CAP,
                entropy_threshold_nats=ENTROPY_THRESHOLD, switch_threshold=0.5, min_scored=20,
                seed_rule="100 * task_id + rollout; independent action seed offset 1000000",
                ruff=ruff, torch=str(torch.__version__), transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(device))
    if prior is not None:
        spec.update(group_size=group_size, prior_run_id=prior["run_id"],
                    policy_sha256=sha(json.dumps(prior, sort_keys=True).encode()),
                    behavior="updated linear mean, unit normal latent, sigmoid * delta_max",
                    seed_rule="500000 + 100 * task_id + rollout; independent action seed offset 1000000")
    manifest = json.dumps(spec, sort_keys=True, indent=2).encode()
    run_id = sha(manifest)
    stem = "grpo_mbpp10" if prior is None else "grpo_mbpp_batch2"
    out = Path("/kaggle/working") / f"{stem}_{run_id[:16]}"
    out.mkdir(exist_ok=True)
    files, cases, decisions = [], [], 0
    with torch.inference_mode():
        for task, entry in ENTRIES.items():
            for k in range(group_size):
                path = out / f"{task}_{k}.npz"
                if path.exists():
                    row, h = read_record(path)
                else:
                    seed = seed_offset + task * 100 + k
                    pids, ids, acts, h = sample(prompts[task], lm, tok, head, policy, device, seed)
                    text = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    original = solution_prefix(text, entry)
                    format_error = None
                    try:
                        formatted = ruff_format(original) if original else None
                    except subprocess.CalledProcessError as exc:
                        formatted = None
                        format_error = exc.stderr[:1000]
                    before = detect_text(original, tok, head, device) if original else None
                    after = before
                    if formatted != original:
                        after = detect_text(formatted, tok, head, device) if formatted else None
                    row = dict(run_id=run_id, task_id=task, rollout=k, seed=seed, prompt_token_ids=pids,
                               token_ids=ids, completion=text, original=original, ruff=formatted,
                               original_detection=before, ruff_detection=after, format_error=format_error, decisions=acts,
                               hidden_sha256=sha(h.tobytes()))
                    verify(row, h, run_id, task, k, width, seed_offset=seed_offset)
                    save_record(path, row, h)
                verify(row, h, run_id, task, k, width, seed_offset=seed_offset)
                files.append(path)
                cases.append({key: row[key] for key in ("task_id", "rollout", "original", "ruff")})
                decisions += len(row["decisions"])
            print(f"MBPP/{task}  {len(files)}/{len(ENTRIES) * group_size} rollouts saved", flush=True)
    if decisions == 0:
        raise RuntimeError("No eligible watermark decisions in this batch")
    archive = out / f"{stem}_rollouts.zip"
    tmp = archive.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        z.writestr("manifest.json", manifest)
        z.writestr("cases.jsonl", "".join(json.dumps(r, allow_nan=False) + "\n" for r in cases))
        for p in files:
            z.write(p, p.name)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None or len(z.namelist()) != len(ENTRIES) * group_size + 2:
            raise ValueError("Incomplete export")
    os.replace(tmp, archive)
    print(f"GRPO_MBPP_ROLLOUTS_READY {len(files)}/{len(ENTRIES) * group_size} | actions={decisions}\n{archive}")
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, help="First update checkpoint for batch two")
    args = parser.parse_args()
    run(json.loads(args.policy.read_text(encoding="utf-8")) if args.policy else None)
