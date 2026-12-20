import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from assign_data import copy_assigned_data


class AssignDataTests(unittest.TestCase):
    def test_copies_assigned_videos_and_preserves_relative_subdirectories(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "collected"
            source_path = source_dir / "clips" / "clip_001.mp4"
            source_path.parent.mkdir(parents=True)
            source_path.write_bytes(b"video")
            assign_csv = root / "assign.csv"
            assign_csv.write_text(
                "video,dir\nclips/clip_001.mp4,validation/enrollment\n",
                encoding="utf-8",
            )

            output_paths = copy_assigned_data(
                assign_csv,
                source_dir,
                root / "exp" / "data",
            )

            expected_path = (
                root
                / "exp"
                / "data"
                / "validation"
                / "enrollment"
                / "clips"
                / "clip_001.mp4"
            )
            self.assertEqual(output_paths, [expected_path])
            self.assertEqual(expected_path.read_bytes(), b"video")

    def test_validates_all_sources_before_copying_any_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "collected"
            source_dir.mkdir()
            (source_dir / "s01_p02.mp4").write_bytes(b"video")
            assign_csv = root / "assign.csv"
            assign_csv.write_text(
                "video,dir\n"
                "s01_p02.mp4,training\n"
                "s01_f01.mp4,validation/probe\n",
                encoding="utf-8",
            )
            output_dir = root / "exp" / "data"

            with self.assertRaises(FileNotFoundError):
                copy_assigned_data(assign_csv, source_dir, output_dir)

            self.assertFalse(output_dir.exists())

    def test_skips_existing_files_unless_force_is_enabled(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "collected"
            source_dir.mkdir()
            (source_dir / "s01_p02.mp4").write_bytes(b"new")
            (source_dir / "s01_p03.mp4").write_bytes(b"another")
            assign_csv = root / "assign.csv"
            assign_csv.write_text(
                "video,dir\n"
                "s01_p02.mp4,training\n"
                "s01_p03.mp4,training\n",
                encoding="utf-8",
            )
            destination_dir = root / "exp" / "data" / "training"
            destination_dir.mkdir(parents=True)
            destination = destination_dir / "s01_p02.mp4"
            destination.write_bytes(b"old")
            new_destination = destination_dir / "s01_p03.mp4"

            output_paths = copy_assigned_data(
                assign_csv,
                source_dir,
                root / "exp" / "data",
            )

            self.assertEqual(output_paths, [new_destination])
            self.assertEqual(destination.read_bytes(), b"old")
            self.assertEqual(new_destination.read_bytes(), b"another")

            copy_assigned_data(
                assign_csv,
                source_dir,
                root / "exp" / "data",
                force=True,
            )

            self.assertEqual(destination.read_bytes(), b"new")

    def test_rejects_destination_paths_outside_experiment_data(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            assign_csv = root / "assign.csv"
            assign_csv.write_text(
                "video,dir\ns01_p02.mp4,../outside\n",
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                copy_assigned_data(
                    assign_csv,
                    root / "collected",
                    root / "exp" / "data",
                )


if __name__ == "__main__":
    unittest.main()
