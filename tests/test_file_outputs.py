"""Feature-table writes preserve data and leave existing outputs intact on failure."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from patent_novelty.data.io import write_parquet


class FileOutputTests(unittest.TestCase):
    def test_parquet_bytes_and_dtypes(self):
        frame = pd.DataFrame({"application_number": pd.Series(["00000001", "00000002"], dtype="string"),
                              "n_claims": pd.Series([3, None], dtype="Int64")}, index=[0, 1])
        with TemporaryDirectory() as directory:
            output = Path(directory) / "features" / "claims.parquet"
            write_parquet(frame, output)
            self.assertEqual(output.read_bytes(), frame.to_parquet(index=False))
            pd.testing.assert_frame_equal(pd.read_parquet(output), frame)
            self.assertEqual(list(output.parent.iterdir()), [output])

    def test_failed_write_preserves_existing_file(self):
        def fail(path, **kwargs):
            path.write_bytes(b"partial output")
            raise OSError("disk full")

        with TemporaryDirectory() as directory:
            output = Path(directory) / "features.parquet"
            output.write_bytes(b"previous output")
            with self.assertRaisesRegex(OSError, "disk full"):
                write_parquet(Mock(to_parquet=Mock(side_effect=fail)), output)
            self.assertEqual(output.read_bytes(), b"previous output")
            self.assertEqual(list(output.parent.iterdir()), [output])


if __name__ == "__main__":
    unittest.main()
