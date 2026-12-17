"""The launcher forwards workflow arguments without interpreting them."""

import contextlib
import io
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from patent_novelty import cli


class CliTests(unittest.TestCase):
    def test_every_command_forwards_arguments(self):
        arguments = [[], ["--help"], ["train", "--output", "a folder", "--limit", "-1"],
                     ["--", "--literal"]]
        for command, (module, _) in cli.COMMANDS.items():
            for tail in arguments:
                with self.subTest(command=command, tail=tail), patch.object(sys, "argv", ["run.py"]):
                    with patch.object(cli.runpy, "run_module") as run:
                        cli.main([command, *tail])
                    run.assert_called_once_with("patent_novelty." + module, run_name="__main__")
                    self.assertEqual(sys.argv, ["patent_novelty." + module, *tail])

    def test_default_arguments_and_workflow_exit_code(self):
        with patch.object(sys, "argv", ["run.py", "check", "--strict"]):
            with patch.object(cli.runpy, "run_module", side_effect=SystemExit(3)):
                with self.assertRaises(SystemExit) as error:
                    cli.main()
                self.assertEqual(error.exception.code, 3)

    def test_help_needs_only_standard_library(self):
        for args in ([], ["--help"]):
            result = subprocess.run([sys.executable, "-S", str(ROOT / "run.py"), *args],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("[COMMAND]", result.stdout)
            for command in cli.COMMANDS:
                self.assertEqual(result.stdout.count(f"  {command:22} "), 1)

    def test_invalid_command_does_not_launch_workflow(self):
        with contextlib.redirect_stderr(io.StringIO()), patch.object(cli.runpy, "run_module") as run:
            with self.assertRaises(SystemExit) as error:
                cli.main(["not-a-command"])
            self.assertEqual(error.exception.code, 2)
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
