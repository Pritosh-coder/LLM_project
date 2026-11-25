"""Tests for the trusted HumanEval verdict boundary."""

from contextlib import contextmanager
import unittest
from unittest.mock import Mock, patch

from code_watermarking.evaluation import humaneval_grader as grader
from code_watermarking.utils import humaneval_transport as transport
from code_watermarking.utils.humaneval_worker import decode_message, encode_message


class ProtocolTests(unittest.TestCase):
    def test_round_trip_preserves_types(self):
        value = ({(1, 2): [True, 2.5, {3, 4}, frozenset({5})]}, None)
        self.assertEqual(decode_message(encode_message(value)), value)
        self.assertIsInstance(decode_message(encode_message((1,))), tuple)

    def test_reject_invalid_values_and_frames(self):
        for frame in (b"[]\n", b'["object",[]]\n', b"true", b"NaN\n"):
            with self.subTest(frame=frame), self.assertRaises(ValueError):
                decode_message(frame)
        with self.assertRaises(ValueError):
            encode_message("x" * (256 * 1024))

    def test_worker_transport_checks_reply(self):
        writer = Mock(fd=2)
        reader = Mock(fd=1)
        worker = Mock()
        worker.stdout.fileno.return_value = 1
        worker.stdin.fileno.return_value = 2
        for reply, expected in (
            (encode_message(("request", 3)), 3),
            (encode_message(("different", 3)), None),
            (b"not json\n", None),
            (b"", None),
        ):
            with (
                self.subTest(reply=reply),
                patch.object(transport.os, "set_blocking", create=True),
                patch.object(transport.os, "write", side_effect=lambda fd, frame: len(frame)),
                patch.object(transport.os, "read", return_value=reply),
                patch.object(transport.secrets, "token_hex", return_value="request"),
                patch.object(transport.selectors, "DefaultSelector") as selector,
            ):
                events = selector.return_value.__enter__.return_value
                events.select.return_value = [(writer, 0), (reader, 0)]
                channel = transport._Channel(worker)
                if expected is None:
                    with self.assertRaises(transport.CandidateTransportError):
                        channel.exchange("call")
                else:
                    self.assertEqual(channel.exchange("call"), expected)


class VerdictTests(unittest.TestCase):
    def test_worker_error_cannot_be_caught_into_a_pass(self):
        def check(candidate):
            try:
                candidate(0)
            except TimeoutError:
                pass

        candidate = Mock(side_effect=TimeoutError)
        self.assertFalse(grader.grade_humaneval(check, candidate))

    def test_trusted_assertions_apply_to_proxy_reply(self):
        @contextmanager
        def candidate(source, entry_point, *, image_path):
            self.assertEqual((source, entry_point), ("candidate source", "f"))
            yield Mock(return_value=5)

        with patch.object(grader, "isolated_candidate", candidate):
            for expected in (5, 6):
                self.assertEqual(
                    grader.evaluate_humaneval(
                        "candidate source", f"def check(f):\n    assert f(2, 3) == {expected}",
                        "f", image_path="/vetted.sif",
                    ),
                    expected == 5,
                )

    def test_official_prompt_helpers_and_named_calls_use_the_expected_namespaces(self):
        @contextmanager
        def worker(source, entry_point, *, image_path):
            yield call

        prompt = "def double(x): return x * 2\ndef target(x): pass"
        tests = (
            "def check(candidate):\n"
            "    assert candidate(3) == double(3)\n"
            "    assert target(4) == 8"
        )
        with patch.object(grader, "isolated_candidate", worker):
            for reply, expected in ((8, True), (-1, False)):
                with self.subTest(reply=reply):
                    call = Mock(side_effect=[6, reply])
                    passed = grader.evaluate_humaneval(
                        "isolated candidate source", tests, "target",
                        image_path="/vetted.sif", trusted_prompt=prompt,
                    )
                    self.assertEqual(passed, expected)
                    self.assertEqual([args.args for args in call.call_args_list], [(3,), (4,)])
