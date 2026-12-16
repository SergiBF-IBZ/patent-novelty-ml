"""Run a repository command without requiring an editable package installation."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from patent_novelty.cli import main

if __name__ == "__main__":
    main()
