import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from authenticate import parse_histogram_filename


class AuthenticateFilenameTests(unittest.TestCase):
    def test_parses_regular_and_clip_histogram_names(self):
        self.assertEqual(
            parse_histogram_filename(Path("s01_p05.npy")),
            (1, 5),
        )
        self.assertEqual(
            parse_histogram_filename(Path("s01_p05_c001.npy")),
            (1, 5),
        )
        self.assertEqual(
            parse_histogram_filename(Path("s02_f01.npy")),
            (2, 1),
        )
        self.assertEqual(
            parse_histogram_filename(Path("s02_f01_c004.npy")),
            (2, 1),
        )

    def test_rejects_malformed_clip_histogram_names(self):
        for filename in ("s01_p05_c.npy", "s01_p05_extra.npy"):
            with self.subTest(filename=filename):
                with self.assertRaises(ValueError):
                    parse_histogram_filename(Path(filename))


if __name__ == "__main__":
    unittest.main()
