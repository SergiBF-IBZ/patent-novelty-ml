"""Repository paths shared by all modules; set PATENT_PROJECT_ROOT for a data checkout."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("PATENT_PROJECT_ROOT", Path(__file__).resolve().parents[2])).expanduser().resolve()
