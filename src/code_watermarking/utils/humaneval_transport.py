"""Trusted-side transport for one isolated HumanEval candidate."""

from contextlib import contextmanager
import os
from pathlib import Path
import secrets
import selectors
import signal
import subprocess
import time

from .code_execution import apptainer_python_command
from .humaneval_worker import MAX_MESSAGE_BYTES, decode_message, encode_message

EXCHANGE_TIMEOUT = 12
WORKER_TIMEOUT = 55


class CandidateTransportError(RuntimeError):
    """The isolated worker failed to return a valid response."""


class _Channel:
    def __init__(self, process):
        self.reader = process.stdout.fileno()
        self.writer = process.stdin.fileno()
        os.set_blocking(self.reader, False)
        os.set_blocking(self.writer, False)
        self.deadline = time.monotonic() + WORKER_TIMEOUT

    def exchange(self, value):
        request_id = secrets.token_hex(16)
        frame = memoryview(encode_message((request_id, value)))
        response = bytearray()
        deadline = min(self.deadline, time.monotonic() + EXCHANGE_TIMEOUT)
        with selectors.DefaultSelector() as events:
            events.register(self.reader, selectors.EVENT_READ)
            events.register(self.writer, selectors.EVENT_WRITE)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise CandidateTransportError("Worker response timed out")
                for key, _ in events.select(remaining):
                    try:
                        if key.fd == self.writer:
                            frame = frame[os.write(self.writer, frame):]
                            if not frame:
                                events.unregister(self.writer)
                            continue
                        chunk = os.read(self.reader, MAX_MESSAGE_BYTES + 1 - len(response))
                    except BlockingIOError:
                        continue
                    except OSError as exc:
                        raise CandidateTransportError("Worker communication failed") from exc
                    if not chunk:
                        raise CandidateTransportError("Worker exited before replying")
                    response.extend(chunk)
                    if len(response) > MAX_MESSAGE_BYTES:
                        raise CandidateTransportError("Worker reply exceeded the size limit")
                    if b"\n" in response:
                        if frame or response.count(b"\n") != 1:
                            raise CandidateTransportError("Worker sent an unexpected reply")
                        try:
                            reply = decode_message(response)
                        except (ValueError, TypeError, OverflowError, RecursionError) as exc:
                            raise CandidateTransportError("Malformed worker reply") from exc
                        if type(reply) is not tuple or len(reply) != 2 or reply[0] != request_id:
                            raise CandidateTransportError("Worker reply did not match the request")
                        return reply[1]


def _stop_worker(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=5)


@contextmanager
def isolated_candidate(source, entry_point, *, image_path):
    """Yield a callable proxy without sharing tests or verdicts with the worker."""
    if not isinstance(source, str) or not isinstance(entry_point, str):
        raise TypeError("Candidate source and entry point must be strings")
    if not entry_point.isidentifier():
        raise ValueError("Invalid entry point")

    worker = Path(__file__).with_name("humaneval_worker.py").read_text(encoding="utf-8")
    command = apptainer_python_command(image_path, "-c", worker)
    # Inherit the module's executable and library paths. Omit container
    # overrides from the calling environment.
    env = {name: os.environ[name] for name in ("PATH", "LD_LIBRARY_PATH", "HOME", "LANG")
           if name in os.environ}
    with subprocess.Popen(
        command, cwd="/", env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, start_new_session=True,
    ) as process:
        try:
            channel = _Channel(process)
            if channel.exchange((source, entry_point)) != "ready":
                raise CandidateTransportError("Invalid worker startup reply")

            def call_candidate(*args, **kwargs):
                return channel.exchange((args, kwargs))

            yield call_candidate
        finally:
            _stop_worker(process)
