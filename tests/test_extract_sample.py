import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import experiment_utils
from experiment_utils import ExperimentConfig

sys.modules.setdefault("cv2", MagicMock())
sys.modules.setdefault("mediapipe", MagicMock())
import extract_sample


class ExtractSampleTests(unittest.TestCase):
    def test_config_data_path_is_still_resolved_from_experiment_directory(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            project_root = Path(temporary_directory)
            experiment_dir = project_root / "experiments" / "exp01"
            experiment_dir.mkdir(parents=True)
            (experiment_dir / "config.json").write_text(
                json.dumps(
                    {
                        "method": "bow",
                        "L": 4,
                        "D": 400,
                        "seed": 42,
                        "data": "recordings",
                    }
                ),
                encoding="utf-8",
            )

            with patch.object(experiment_utils, "PROJECT_ROOT", project_root):
                config = experiment_utils.load_experiment_config(1)

        self.assertEqual(
            config.data_dir,
            project_root / "experiments" / "exp01" / "recordings",
        )

    def test_main_uses_assigned_landmarks_and_configured_window_length(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            experiment_dir = root / "experiment"
            config = ExperimentConfig(
                method="bow",
                window_length=4,
                codeword_count=400,
                random_state=42,
                data_dir=root / "unused",
            )

            with (
                patch.object(sys, "argv", ["extract_sample.py", "1"]),
                patch.object(
                    extract_sample,
                    "load_experiment_config",
                    return_value=config,
                ),
                patch.object(
                    extract_sample,
                    "experiment_directory",
                    return_value=experiment_dir,
                ),
                patch.object(extract_sample, "extract_samples") as extract,
            ):
                extract_sample.main()

        self.assertEqual(
            extract.call_args.kwargs["assign_csv_path"],
            experiment_dir / "assign.csv",
        )
        self.assertEqual(
            extract.call_args.kwargs["landmarks_dir"],
            experiment_dir / "landmarks",
        )
        self.assertEqual(
            extract.call_args.kwargs["output_dir"],
            experiment_dir / "samples",
        )
        self.assertEqual(extract.call_args.kwargs["window_length"], 4)

    def test_samples_are_created_from_assigned_landmarks_with_relative_paths(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            assign_csv = root / "assign.csv"
            assign_csv.write_text(
                "video,dir\nclips/clip_001.mp4,validation/probe\n",
                encoding="utf-8",
            )
            landmark_path = (
                root
                / "landmarks"
                / "validation"
                / "probe"
                / "clips"
                / "clip_001.npy"
            )
            landmark_path.parent.mkdir(parents=True)
            np.save(landmark_path, np.arange(8 * 84, dtype=float).reshape(8, 84))

            output_paths = extract_sample.extract_samples(
                assign_csv_path=assign_csv,
                landmarks_dir=root / "landmarks",
                output_dir=root / "samples",
                window_length=4,
            )

            sample_path = (
                root / "samples" / "validation" / "probe" / "clips" / "clip_001.npy"
            )
            indices_path = (
                root
                / "sample_indices"
                / "validation"
                / "probe"
                / "clips"
                / "clip_001.npy"
            )
            self.assertEqual(output_paths, [sample_path])
            self.assertEqual(np.load(sample_path).shape, (3, 4 * 84))
            np.testing.assert_array_equal(
                np.load(indices_path),
                np.array([0, 2, 4]),
            )

    def test_missing_assigned_landmark_is_reported_before_writing_samples(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            assign_csv = root / "assign.csv"
            assign_csv.write_text(
                "video,dir\ns01_f01.mp4,training\n",
                encoding="utf-8",
            )
            output_dir = root / "samples"

            with self.assertRaises(FileNotFoundError):
                extract_sample.extract_samples(
                    assign_csv,
                    root / "landmarks",
                    output_dir,
                    window_length=4,
                )

            self.assertFalse(output_dir.exists())

    def test_non_numeric_landmarks_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            assign_csv = root / "assign.csv"
            assign_csv.write_text(
                "video,dir\ns01_p02.mp4,training\n",
                encoding="utf-8",
            )
            landmark_path = root / "landmarks" / "training" / "s01_p02.npy"
            landmark_path.parent.mkdir(parents=True)
            np.save(landmark_path, np.full((4, 84), "bad"))

            with self.assertRaisesRegex(ValueError, "数値配列"):
                extract_sample.extract_samples(
                    assign_csv,
                    root / "landmarks",
                    root / "samples",
                    window_length=4,
                )


if __name__ == "__main__":
    unittest.main()
