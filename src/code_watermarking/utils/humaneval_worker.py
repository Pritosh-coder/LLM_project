"""Bounded, data-only messages for the isolated HumanEval worker."""

import json
import os
import sys

MAX_MESSAGE_BYTES = 256 * 1024
MAX_DEPTH = 32
CONTAINERS = {"list": list, "tuple": tuple, "set": set, "frozenset": frozenset}


def _encode(value, depth=0):
    if depth >= MAX_DEPTH:
        raise ValueError("Value nesting limit exceeded")
    kind = type(value)
    if value is None or kind in (bool, int, str):
        return value
    if kind is float:
        return ["float", value.hex()]
    if kind is dict:
        return ["dict", [
            [_encode(key, depth + 1), _encode(item, depth + 1)]
            for key, item in value.items()
        ]]
    if kind in CONTAINERS.values():
        return [kind.__name__, [_encode(item, depth + 1) for item in value]]
    raise TypeError("Unsupported protocol value type")


def _decode(value, depth=0):
    if depth >= MAX_DEPTH:
        raise ValueError("Value nesting limit exceeded")
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is not list or len(value) != 2 or type(value[0]) is not str:
        raise ValueError("Invalid value tag")
    tag, payload = value
    if tag == "float" and type(payload) is str:
        return float.fromhex(payload)
    if type(payload) is not list:
        raise ValueError("Invalid container payload")
    if tag == "dict":
        result = {}
        for pair in payload:
            if type(pair) is not list or len(pair) != 2:
                raise ValueError("Invalid mapping entry")
            key = _decode(pair[0], depth + 1)
            if key in result:
                raise ValueError("Duplicate mapping key")
            result[key] = _decode(pair[1], depth + 1)
        return result
    if tag in CONTAINERS:
        return CONTAINERS[tag](_decode(item, depth + 1) for item in payload)
    raise ValueError("Unknown value tag")


def encode_message(value):
    """Encode a single bounded newline-terminated frame."""
    frame = json.dumps(_encode(value), ensure_ascii=True, separators=(",", ":")).encode()
    if len(frame) >= MAX_MESSAGE_BYTES:
        raise ValueError("Message size limit exceeded")
    return frame + b"\n"


def decode_message(frame):
    """Decode one frame without instantiating application-defined objects."""
    if not frame.endswith(b"\n") or len(frame) > MAX_MESSAGE_BYTES:
        raise ValueError("Invalid frame length")
    return _decode(json.loads(frame.decode("ascii")))


def main():
    """Run inside the container. The worker can only return data to the grader."""
    import resource

    if os.geteuid() == 0:
        raise RuntimeError("Refusing root execution")
    limits = (
        (resource.RLIMIT_AS, 256 * 1024**2),
        (resource.RLIMIT_NPROC, 0),
        (resource.RLIMIT_CPU, 4),
        (resource.RLIMIT_FSIZE, 0),
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_NOFILE, 32),
    )
    for kind, cap in limits:
        resource.setrlimit(kind, (cap, cap))

    requests = sys.stdin.buffer
    # Candidate prints are discarded. Only protocol frames reach the grader.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0) as replies:
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
        request_id, (source, entry_point) = decode_message(
            requests.readline(MAX_MESSAGE_BYTES + 1)
        )
        namespace = {"__name__": "__candidate__"}
        exec(compile(source, "<candidate>", "exec"), namespace)
        candidate = namespace[entry_point]
        replies.write(encode_message((request_id, "ready")))
        while frame := requests.readline(MAX_MESSAGE_BYTES + 1):
            request_id, (args, kwargs) = decode_message(frame)
            replies.write(encode_message((request_id, candidate(*args, **kwargs))))


if __name__ == "__main__":
    main()
