"""Stop HumanEval completions before trailing module-level text."""

from collections.abc import Callable
from io import StringIO
import tokenize


def humaneval_tail_offset(completion: str) -> int | None:
    """Locate the first module-level line after a generated indented body."""
    lines = StringIO(completion).readlines()
    has_body = False
    depth = 0
    layout = {
        tokenize.INDENT, tokenize.DEDENT, tokenize.NL, tokenize.NEWLINE, tokenize.ENDMARKER
    }
    try:
        for token in tokenize.generate_tokens(StringIO(completion).readline):
            if token.type in layout:
                continue
            row, column = token.start
            if depth == 0 and column == 0 and has_body:
                return sum(map(len, lines[:row - 1]))
            if column > 0 and token.type != tokenize.COMMENT:
                has_body = True
            if token.type == tokenize.OP:
                if token.string in {"(", "[", "{"}:
                    depth += 1
                elif token.string in {")", "]", "}"}:
                    depth = max(0, depth - 1)
    except (tokenize.TokenError, IndentationError):
        # The current generation prefix may end inside a string or expression.
        pass
    return None


def trim_humaneval_tail(tokens: list[int], decode: Callable[[list[int]], str]) -> list[int]:
    """Keep the longest whole-token prefix ending at or before the boundary."""
    decoded = decode(tokens)
    boundary = humaneval_tail_offset(decoded)
    if boundary is None:
        return tokens

    body = decoded[:boundary]
    for length in range(len(tokens) - 1, -1, -1):
        prefix = tokens[:length]
        if body.startswith(decode(prefix)):
            return prefix
    return []


class HumanEvalStoppingCriteria:
    """Stop single-completion generation after seeing the first tail token."""

    def __init__(self, prompt_width: int, decode: Callable[[list[int]], str]) -> None:
        self.prompt_width = prompt_width
        self.decode = decode

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        completion = input_ids[0, self.prompt_width:].tolist()
        return humaneval_tail_offset(self.decode(completion)) is not None
