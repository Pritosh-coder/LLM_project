# Methodology

Use the same prompts and generation settings for unwatermarked controls and candidate methods. A Green-Red implementation will derive a green vocabulary subset from a shared key and token context and increase corresponding logits. SWEET-style gating uses model entropy and requires matched entropy information at detection. Evaluate independent detection separately using code, the tokenizer, the key, and public watermark parameters. Characterize short samples and repeated contexts before interpreting Z-scores as evidence.

Train a policy on grouped rollouts with functional correctness, detectability, and refactoring robustness reward signals. Log component rewards and inspect failure cases and reward trade-offs.

Generated code execution stays disabled until an isolated backend is implemented and reviewed. The backend must deny network access, expose no host secrets or writable host mounts, and enforce CPU, wall-clock, memory, process and output limits. Treat syntax validity and execution correctness as separate outcomes.
