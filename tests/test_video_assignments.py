import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from video_assignments import load_video_assignments


class VideoAssignmentTests(unittest.TestCase):
    def test_loads_relative_video_and_destination_paths(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            assign_csv = Path(temporary_directory) / "assign.csv"
            assign_csv.write_text(
                "video,dir\nclips\\clip_001.mp4,validation\\probe\n",
                encoding="utf-8",
            )

            assignments = load_video_assignments(assign_csv)

        self.assertEqual(len(assignments), 1)
        self.assertEqual(assignments[0].video, Path("clips") / "clip_001.mp4")
        self.assertEqual(
            assignments[0].directory,
            Path("validation") / "probe",
        )

    def test_rejects_unsafe_paths(self):
        invalid_values = (
            ("../outside.mp4", "training"),
            ("s01_p02.mp4", "../outside"),
            ("C:/outside.mp4", "training"),
            ("s01_p02.txt", "training"),
        )
        for video, directory in invalid_values:
            with self.subTest(video=video, directory=directory):
                with tempfile.TemporaryDirectory() as temporary_directory:
                    assign_csv = Path(temporary_directory) / "assign.csv"
                    assign_csv.write_text(
                        f"video,dir\n{video},{directory}\n",
                        encoding="utf-8",
                    )

                    with self.assertRaises(ValueError):
                        load_video_assignments(assign_csv)

    def test_rejects_duplicate_video_assignments(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            assign_csv = Path(temporary_directory) / "assign.csv"
            assign_csv.write_text(
                "video,dir\n"
                "s01_p02.mp4,training\n"
                "S01_P02.MP4,test/probe\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "重複"):
                load_video_assignments(assign_csv)


if __name__ == "__main__":
    unittest.main()
