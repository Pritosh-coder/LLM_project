"""LLM-paraphrase attack: an external model rewrites each solution.

Runs in a separate MLX environment (see docs), so it is self-contained:
  .venv-mlx/bin/python scripts/main_experiment/paraphrase.py \
      --rows results/main/rows.json --files results/main/generations/a.jsonl ... --human \
      --out results/main/paraphrase

For every sample the attacker sees the whole function (prompt + completion) and
is asked to rewrite it with identical behaviour (rename, restructure, reformat),
keeping the signature. Greedy decoding, so the attack is deterministic. The new
function body is extracted and written as a completion of the original prompt
(module-level imports/helpers the attacker adds are moved inside the body).
Output files keep the source name, so score.py can score them unchanged.

AI-assisted contribution; cite as such.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import textwrap
import time
from pathlib import Path

ATTACKER = "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"
ATTACKER_REVISION = "241a666dad6cb93c8ff213d39a7f34a36bf26db4"
INSTRUCTION = (
    "Rewrite the following Python function so that it behaves exactly the same but is "
    "written differently: rename local variables, restructure expressions and control "
    "flow, and change the formatting. Keep the function name and its parameters. "
    "Return only the complete rewritten function in a single ```python code block."
)


def extract_body(answer: str, entry_point: str) -> str | None:
    """New body of ``entry_point`` from the attacker's answer (None if unusable)."""
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", answer, flags=re.S)
    source = blocks[0] if blocks else answer
    try:
        module = ast.parse(source)
    except SyntaxError:
        return None
    lines = source.splitlines(keepends=True)
    target = next((node for node in module.body
                   if isinstance(node, ast.FunctionDef) and node.name == entry_point), None)
    if target is None:
        return None
    body = target.body
    if (len(body) > 1 and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str)):
        body = body[1:]  # the original prompt already carries the docstring
    own = textwrap.dedent("".join(lines[body[0].lineno - 1 : target.end_lineno]))
    extra = []
    for node in module.body:
        if node is target or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
            extra.append(textwrap.dedent("".join(lines[node.lineno - 1 : node.end_lineno])))
        # anything else at module level (tests, prints) is dropped
    text = "".join(part if part.endswith("\n") else part + "\n" for part in [*extra, own])
    return textwrap.indent(text, "    ")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--files", nargs="*", type=Path, default=[])
    parser.add_argument("--human", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--tasks", type=Path, default=None,
                        help="JSON list of task ids to attack (default: all)")
    args = parser.parse_args()

    from mlx_lm import generate, load

    rows = json.loads(args.rows.read_text())
    jobs = []
    for path in args.files:
        for line in path.read_text().splitlines():
            record = json.loads(line)
            jobs.append((path.stem, record["task_id"], record["code"]))
    if args.human:
        jobs += [("human", task_id, row["canonical_solution"]) for task_id, row in rows.items()]

    if args.tasks:
        keep = set(json.loads(args.tasks.read_text()))
        jobs = [job for job in jobs if job[1] in keep]
    model, tokenizer = load(ATTACKER, revision=ATTACKER_REVISION)
    args.out.mkdir(parents=True, exist_ok=True)
    for source, task_id, code in jobs:
        path = args.out / f"{source}.jsonl"
        done = {json.loads(line)["task_id"] for line in path.read_text().splitlines()} \
            if path.exists() else set()
        if task_id in done:
            continue
        row = rows[task_id]
        start = time.time()
        message = f"{INSTRUCTION}\n\n```python\n{row['prompt']}{code}```"
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": message}],
                                               add_generation_prompt=True, tokenize=False)
        answer = generate(model, tokenizer, prompt=prompt, max_tokens=args.max_tokens)
        body = extract_body(answer, row["entry_point"])
        with path.open("a") as handle:
            handle.write(json.dumps({"task_id": task_id, "code": body, "attacker": ATTACKER,
                                     "raw": answer, "seconds": round(time.time() - start, 2)})
                         + "\n")
        print(source, task_id, "ok" if body else "FAILED", f"{time.time() - start:.1f}s",
              flush=True)


if __name__ == "__main__":
    main()
