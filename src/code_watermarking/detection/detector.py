"""Retokenize code and score Green-Red membership from a shared key and tokenizer.

TODO (detection owner). Detection must work from the code text alone: no model
weights and no original prompt. It depends on the generation side, so agree on
these with the generation owner first and write them in configs/watermark.yaml:

* the tokenizer (same model_id + revision as generation);
* ``green_tokens(context, vocab_size, key=..., fraction=...)`` in
  ``watermark/green_red.py``, the single shared function both sides call;
* ``context_width`` (how many previous tokens seed the green list);
* whether SWEET-style entropy gating is used (then detection needs the
  entropy threshold and must skip low-entropy positions the same way).

Steps:
1. ``ids = tokenizer(code, add_special_tokens=False).input_ids``
2. For each position t >= context_width: is ``ids[t]`` in
   ``green_tokens(tuple(ids[t-w:t]), ...)``?
3. Count each (context, token) pair once. Repeated n-grams inflate z-scores.
4. ``z = z_score(green_count, scored_tokens, green_fraction)``; return a
   ``schema.DetectionResult``. Return ``z_score=None`` if fewer than ~20 tokens
   are scored.
5. Sanity check before anything else: unwatermarked code should give z near 0,
   and Green-Red output should give z well above 4.
"""


def detect(code: str, config: dict) -> dict:
    """Score ``code`` and return green count, scored token count and z-score."""
    raise NotImplementedError("detector is planned")
