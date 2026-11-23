"""Measure entropy gate activation from saved held-out unwatermarked completions."""

import argparse
import json
from math import isfinite
from pathlib import Path


def activation(traces: list[list[float]], threshold: float) -> dict:
    """Count positions above the same strict threshold used during generation."""
    counts = [sum(value > threshold for value in trace) for trace in traces]
    positions = sum(map(len, traces))
    return {
        "threshold_nats": threshold,
        "eligible_positions": sum(counts),
        "eligible_fraction": sum(counts) / positions,
        "completions_with_eligible_tokens": sum(count > 0 for count in counts),
        "mean_completion_eligible_fraction": sum(
            count / len(trace) for count, trace in zip(counts, traces, strict=True)
        ) / len(traces),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", type=Path)
    parser.add_argument("--threshold", nargs="+", type=float, required=True)
    args = parser.parse_args()
    if any(not isfinite(value) or value < 0 for value in args.threshold):
        parser.error("thresholds must be finite and nonnegative")

    traces = []
    empty = 0
    for path in args.records:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["method"] != "unwatermarked":
                    parser.error(f"{path}: expected unwatermarked completions")
                values = row["entropies"]
                if len(row["token_ids"]) != len(values):
                    parser.error(f"{path}: token IDs and entropy trace are misaligned")
                trace = [value for value in values if value is not None]
                if any(not isfinite(value) or value < 0 for value in trace):
                    parser.error(f"{path}: entropy values must be finite and nonnegative")
                if trace:
                    traces.append(trace)
                else:
                    empty += 1
    if not traces:
        parser.error("no measured entropy positions in the supplied records")
    print(json.dumps({
        "completions_with_trace": len(traces),
        "completions_without_trace": empty,
        "measured_positions": sum(map(len, traces)),
        "sweep": [activation(traces, threshold) for threshold in sorted(set(args.threshold))],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
