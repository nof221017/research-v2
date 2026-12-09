import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import experiment_utils
from experiment_utils import ExperimentConfig

sys.modules.setdefault("cv2", MagicMock())
sys.modules.setdefault("mediapipe", MagicMock())
import extract_sample


class ExtractSampleTests(unittest.TestCase):
    def test_config_data_path_is_resolved_from_experiment_directory(self):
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

    def test_main_uses_data_directory_from_experiment_config(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "recordings"
            data_dir.mkdir()
            config = ExperimentConfig(
                method="bow",
                window_length=4,
                codeword_count=400,
                random_state=42,
                data_dir=data_dir,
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
                    return_value=root / "experiment",
                ),
                patch.object(extract_sample, "extract_samples") as extract,
            ):
                extract_sample.main()

        self.assertEqual(extract.call_args.kwargs["data_dir"], data_dir)

    def test_data_dir_option_overrides_experiment_config(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            configured_data_dir = root / "configured"
            override_data_dir = root / "override"
            configured_data_dir.mkdir()
            override_data_dir.mkdir()
            config = ExperimentConfig(
                method="bow",
                window_length=4,
                codeword_count=400,
                random_state=42,
                data_dir=configured_data_dir,
            )

            with (
                patch.object(
                    sys,
                    "argv",
                    ["extract_sample.py", "1", "--data-dir", str(override_data_dir)],
                ),
                patch.object(
                    extract_sample,
                    "load_experiment_config",
                    return_value=config,
                ),
                patch.object(
                    extract_sample,
                    "experiment_directory",
                    return_value=root / "experiment",
                ),
                patch.object(extract_sample, "extract_samples") as extract,
            ):
                extract_sample.main()

        self.assertEqual(extract.call_args.kwargs["data_dir"], override_data_dir)


if __name__ == "__main__":
    unittest.main()
