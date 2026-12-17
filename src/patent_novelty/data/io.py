"""Shared file writing for feature tables."""

from pathlib import Path
from tempfile import TemporaryDirectory


def write_parquet(df, output):
    """Replace the output only after the complete table has been written."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        df.to_parquet(staged, index=False)
        staged.replace(output)
