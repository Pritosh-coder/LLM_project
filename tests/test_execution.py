"""Protocol regression tests; candidate programs execute only on HPC."""
import unittest
from unittest.mock import patch, Mock

from code_watermarking.utils import code_execution as execution


class ExecutionTests(unittest.TestCase):
    def test_disabled_by_default(self):
        with self.assertRaises(NotImplementedError):
            execution.execute_code("x = 1", "assert x == 1", language="python")

    def test_explicit_backend_still_rejects_untrusted_source(self):
        with patch.object(execution.subprocess, "run") as run:
            with self.assertRaises(PermissionError):
                execution.execute_code(
                    "x = 1", "assert x == 1", language="python",
                    execution_backend="apptainer", image_path="/vetted.sif",
                )
            run.assert_not_called()

    def test_reject_empty_tests(self):
        with self.assertRaises(ValueError):
            execution.execute_code(
                "", "", language="python", execution_backend="apptainer",
                trusted_source=True,
            )

    def test_launcher_forwards_python_arguments_once(self):
        with patch.object(execution.sys, "platform", "linux"), \
             patch.dict(execution.os.environ, {"PBS_JOBID": "test"}), \
             patch.object(execution.shutil, "which", side_effect=lambda name: "/bin/" + name):
            for arguments in [("-c", "pass"), ("-c", "pass", "argument")]:
                with self.subTest(arguments=arguments):
                    command = execution.apptainer_python_command(execution.sys.executable, *arguments)
                    python_argv = command[command.index("/usr/local/bin/python3") + 1:]
                    self.assertEqual(python_argv, ["-IB", *arguments])

    def test_validated_result_protocol(self):
        image = Mock()
        image.is_file.return_value = True
        with patch.object(execution.sys, "platform", "linux"), \
             patch.dict(execution.os.environ, {"PBS_JOBID": "test"}), \
             patch.object(execution.Path, "resolve", return_value=image), \
             patch.object(execution.shutil, "which", side_effect=lambda name: "/bin/" + name), \
             patch.object(execution.subprocess, "run") as run:
            for stdout, returncode, expected in [
                (b"CASE_RESULT pass\n", 0, "pass"),
                (b"CASE_RESULT fail\n", 0, "fail"),
                (b"CASE_RESULT timeout\n", 0, "timeout"),
                (b"CASE_RESULT pass\nextra\n", 0, "error"),
                (b"CASE_RESULT pass\n", 1, "error"),
            ]:
                run.return_value = Mock(stdout=stdout, stderr=b"", returncode=returncode)
                result = execution.execute_code(
                    "x = 1", "assert x == 1", language="python",
                    execution_backend="apptainer", image_path="/vetted.sif",
                    trusted_source=True,
                )
                self.assertEqual(result["status"], expected)
                self.assertEqual(result["passed"], expected == "pass")
            command = run.call_args.args[0]
            self.assertIn("--containall", command)
            self.assertIn("none", command)
            self.assertEqual(run.call_args.kwargs["cwd"], "/")
