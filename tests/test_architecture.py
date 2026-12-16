"""Fast guards for package boundaries and results-only notebooks."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

class ArchitectureTests(unittest.TestCase):
    def test_internal_import_targets_exist(self):
        for path in (ROOT / "src/patent_novelty").rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("patent_novelty"):
                    with self.subTest(path=path, module=node.module):
                        self.assertIsNotNone(importlib.util.find_spec(node.module))

    def test_notebooks_only_present_results(self):
        for path in (ROOT / "notebooks").glob("*.ipynb"):
            for cell in json.loads(path.read_text())["cells"]:
                if cell["cell_type"] != "code":
                    continue
                self.assertFalse(cell.get("outputs"))
                tree = ast.parse("".join(cell["source"]))
                self.assertFalse(any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for n in ast.walk(tree)))
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom):
                        self.assertFalse((node.module or "").startswith(("torch", "sklearn", "transformers", "patent_novelty.models")))

    def test_cli_targets_exist(self):
        from patent_novelty.cli import COMMANDS
        for module, _ in COMMANDS.values():
            self.assertIsNotNone(importlib.util.find_spec("patent_novelty." + module))

if __name__ == "__main__":
    unittest.main()
