import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import extract_clips


class ExtractClipsTests(unittest.TestCase):
    def test_loads_repository_clip_manifest_and_builds_clip_paths(self):
        clips_csv = PROJECT_ROOT / "experiments" / "exp03" / "clips.csv"
        clips = extract_clips.load_clips(clips_csv)

        self.assertEqual(len(clips), 42)
        self.assertEqual(clips[0].video, Path("s01_p05.mp4"))
        self.assertEqual(clips[0].start_sec, 0)
        self.assertEqual(clips[0].end_sec, 10)
        self.assertEqual(clips[0].output_dir, Path("test") / "probe")
        self.assertEqual(clips[0].clip_id, "c001")
        self.assertEqual(clips[-1].clip_id, "c042")

        with patch.object(
            extract_clips,
            "_video_metadata",
            return_value=(30.0, 1200),
        ):
            work_items = extract_clips.build_work_items(
                clips,
                PROJECT_ROOT / "data" / "collected",
                PROJECT_ROOT / "experiments" / "exp03",
            )

        self.assertEqual(
            (work_items[0].start_frame, work_items[0].end_frame),
            (0, 300),
        )
        self.assertEqual(
            (work_items[1].start_frame, work_items[1].end_frame),
            (300, 600),
        )
        self.assertEqual(
            work_items[0].landmarks_path.name,
            "s01_p05_c001.npy",
        )
        self.assertEqual(
            work_items[0].samples_path,
            PROJECT_ROOT
            / "experiments"
            / "exp03"
            / "samples"
            / "test"
            / "probe"
            / "s01_p05_c001.npy",
        )

    def test_extracts_landmarks_samples_and_local_frame_indices(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "collected"
            source_dir.mkdir()
            (source_dir / "s01_p05.mp4").write_bytes(b"video")
            clips_csv = root / "clips.csv"
            clips_csv.write_text(
                "video,start_sec,end_sec,output_dir,clip_id\n"
                "s01_p05.mp4,10,20,test/probe,c001\n",
                encoding="utf-8",
            )
            experiment_dir = root / "exp03"
            frame_features = np.arange(300 * 84, dtype=float).reshape(300, 84)

            with (
                patch.object(
                    extract_clips,
                    "_video_metadata",
                    return_value=(30.0, 1200),
                ),
                patch.object(
                    extract_clips,
                    "extract_frame_features",
                    return_value=frame_features,
                ) as extract,
            ):
                landmark_paths, sample_paths = extract_clips.extract_clips(
                    clips_csv,
                    source_dir,
                    experiment_dir,
                    window_length=4,
                )

            expected_landmark = (
                experiment_dir
                / "landmarks"
                / "test"
                / "probe"
                / "s01_p05_c001.npy"
            )
            expected_sample = (
                experiment_dir
                / "samples"
                / "test"
                / "probe"
                / "s01_p05_c001.npy"
            )
            expected_indices = (
                experiment_dir
                / "sample_indices"
                / "test"
                / "probe"
                / "s01_p05_c001.npy"
            )
            self.assertEqual(landmark_paths, [expected_landmark])
            self.assertEqual(sample_paths, [expected_sample])
            self.assertEqual(
                extract.call_args.args,
                (source_dir / "s01_p05.mp4", 300, 600),
            )
            np.testing.assert_array_equal(
                np.load(expected_landmark),
                frame_features,
            )
            self.assertEqual(np.load(expected_sample).shape[1], 336)
            np.testing.assert_array_equal(
                np.load(expected_indices)[:4],
                np.array([0, 2, 4, 6]),
            )

    def test_rejects_out_of_range_intervals_before_extraction(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_dir = root / "collected"
            source_dir.mkdir()
            (source_dir / "s01_p05.mp4").write_bytes(b"video")
            clips_csv = root / "clips.csv"
            clips_csv.write_text(
                "video,start_sec,end_sec,output_dir,clip_id\n"
                "s01_p05.mp4,0,20,test/probe,c001\n",
                encoding="utf-8",
            )

            with (
                patch.object(
                    extract_clips,
                    "_video_metadata",
                    return_value=(30.0, 300),
                ),
                patch.object(extract_clips, "extract_frame_features") as extract,
            ):
                with self.assertRaisesRegex(ValueError, "動画の長さ"):
                    extract_clips.extract_clips(
                        clips_csv,
                        source_dir,
                        root / "exp",
                        window_length=4,
                    )

            extract.assert_not_called()

    def test_rejects_duplicate_clip_ids_and_invalid_intervals(self):
        invalid_rows = (
            [
                ("s01_p05.mp4", "0", "10", "test/probe", "c001"),
                ("s01_p05.mp4", "10", "20", "test/probe", "C001"),
            ],
            [("s01_p05.mp4", "10", "10", "test/probe", "c001")],
            [("s01_p05.mp4", "nan", "20", "test/probe", "c001")],
            [("../s01_p05.mp4", "0", "10", "test/probe", "c001")],
        )
        for rows in invalid_rows:
            with self.subTest(rows=rows):
                with tempfile.TemporaryDirectory() as temporary_directory:
                    clips_csv = Path(temporary_directory) / "clips.csv"
                    with clips_csv.open(
                        "w",
                        encoding="utf-8",
                        newline="",
                    ) as csv_file:
                        writer = csv.writer(csv_file)
                        writer.writerow(
                            [
                                "video",
                                "start_sec",
                                "end_sec",
                                "output_dir",
                                "clip_id",
                            ]
                        )
                        writer.writerows(rows)

                    with self.assertRaises(ValueError):
                        extract_clips.load_clips(clips_csv)


if __name__ == "__main__":
    unittest.main()
