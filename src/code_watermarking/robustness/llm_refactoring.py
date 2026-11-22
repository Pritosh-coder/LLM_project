"""Use a pinned refactoring model and retain prompt and settings provenance.

TODO (robustness owner), do this last because it needs a GPU:
1. Read ``refactoring_model_id`` / ``refactoring_model_revision`` from
   ``configs/robustness.yaml`` (the brief suggests Llama-3.1-8B-Instruct; it is
   gated on Hugging Face, so request access early). Raise ``ValueError`` if
   unset.
2. Use one fixed prompt, e.g. "Refactor this function without changing its
   behaviour. Return only code." Use greedy decoding (``do_sample=False``) so
   runs are reproducible.
3. Extract the first fenced code block from the reply; if there is none or it
   does not parse, raise ``TransformationError``.
4. Save the prompt, model revision and decoding settings with the results.
5. Cache outputs on disk keyed by (task_id, seed, method): the 8B model is
   slow, and you will rerun detection many times.
"""

from code_watermarking.robustness.base import TransformationError  # noqa: F401


def refactor(code: str, config: dict) -> str:
    """Return an LLM-refactored version of ``code``."""
    raise NotImplementedError("llm_refactoring is planned")
