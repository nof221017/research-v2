import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

sys.modules.setdefault("cv2", MagicMock())
sys.modules.setdefault("mediapipe", MagicMock())
import extract_landmarks


class ExtractLandmarkTests(unittest.TestCase):
    def test_extracts_only_requested_frame_range(self):
        cv2 = MagicMock()
        capture = cv2.VideoCapture.return_value
        capture.isOpened.return_value = True
        capture.read.side_effect = [(True, object()) for _ in range(3)]
        cv2.CAP_PROP_POS_FRAMES = 1
        mp = MagicMock()
        hands = mp.solutions.hands.Hands.return_value.__enter__.return_value

        with (
            patch.object(extract_landmarks, "cv2", cv2),
            patch.object(extract_landmarks, "mp", mp),
        ):
            features = extract_landmarks.extract_frame_features(
                Path("video.mp4"),
                start_frame=300,
                end_frame=303,
            )

        capture.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, 300)
        self.assertEqual(features.shape, (3, 84))
        capture.release.assert_called_once_with()
        self.assertEqual(hands.process.call_count, 3)

    def test_extracts_only_assigned_collected_videos_to_mirrored_paths(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "collected"
            source_path = source_dir / "clips" / "clip_001.mp4"
            source_path.parent.mkdir(parents=True)
            source_path.write_bytes(b"video")
            assign_csv = root / "assign.csv"
            assign_csv.write_text(
                "video,dir\nclips/clip_001.mp4,test/probe\n",
                encoding="utf-8",
            )
            output_dir = root / "exp" / "landmarks"
            features = np.zeros((5, 84), dtype=float)

            with patch.object(
                extract_landmarks,
                "extract_frame_features",
                return_value=features,
            ) as extract:
                output_paths = extract_landmarks.extract_landmarks(
                    assign_csv,
                    source_dir,
                    output_dir,
                )

            expected_path = (
                output_dir / "test" / "probe" / "clips" / "clip_001.npy"
            )
            self.assertEqual(extract.call_args.args[0], source_path)
            self.assertEqual(output_paths, [expected_path])
            np.testing.assert_array_equal(np.load(expected_path), features)

    def test_validates_all_assigned_videos_before_extracting_any(self):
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

            with patch.object(
                extract_landmarks,
                "extract_frame_features",
            ) as extract:
                with self.assertRaises(FileNotFoundError):
                    extract_landmarks.extract_landmarks(
                        assign_csv,
                        source_dir,
                        root / "exp" / "landmarks",
                    )

            extract.assert_not_called()


if __name__ == "__main__":
    unittest.main()
