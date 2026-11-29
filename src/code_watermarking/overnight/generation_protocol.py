"""Explicit legacy and OpenCoder chat generation boundaries."""
from __future__ import annotations

import ast
import re


def prompt_for(row: dict, tokenizer, protocol: str) -> str:
    from .core import prompt
    if protocol == "legacy":
        return prompt(row)
    if protocol != "chat":
        raise ValueError(f"Unknown protocol: {protocol}")
    if not getattr(tokenizer, "chat_template", None):
        raise RuntimeError("Pinned OpenCoder tokenizer has no chat template")
    if '<|im_start|>' not in tokenizer.chat_template or '<|im_end|>' not in tokenizer.chat_template:
        raise RuntimeError('Unexpected OpenCoder chat template markers')
    if getattr(tokenizer, 'eos_token', None) != '<|im_end|>':
        raise RuntimeError('Unexpected OpenCoder end-of-turn token')
    messages = [
        {"role": "system", "content": "Return only a Python fenced code block containing the requested function. No explanation or tests."},
        {"role": "user", "content": f"Implement this Python task: {row['text']}\nRequired function name: {row['entry']}\nReturn the complete implementation in one ```python fenced block."},
    ]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if not isinstance(rendered, str) or not rendered.strip():
        raise RuntimeError("OpenCoder chat template returned an empty prompt")
    if not rendered.endswith('<|im_start|>assistant\n'):
        raise RuntimeError('OpenCoder chat prompt lacks assistant generation prefix')
    return rendered


def _function_prefix(source: str, entry: str) -> str | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    funcs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == entry]
    if len(funcs) != 1 or not funcs[0].body:
        return None
    index = tree.body.index(funcs[0])
    if any(not isinstance(node, (ast.Import, ast.ImportFrom)) for node in tree.body[:index]):
        return None
    return ''.join(source.splitlines(keepends=True)[:funcs[0].end_lineno]).rstrip() + '\n'


def fenced_solution(text: str, entry: str) -> str | None:
    """Accept a closed, syntactically valid first Python block with the entry point."""
    for match in re.finditer(r"```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n?```", text, re.I | re.S):
        source = match.group(1).strip() + "\n"
        prefix = _function_prefix(source, entry)
        if prefix is not None:
            return prefix
    return None


def complete_fence(text: str, entry: str) -> bool:
    return fenced_solution(text, entry) is not None


def extract_solution(text: str, entry: str, protocol: str) -> str | None:
    if protocol == "chat":
        return fenced_solution(text, entry)
    from .generate import extract
    return extract(text, entry)
