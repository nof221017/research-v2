"""Extract per-frame hand landmark features from assigned videos."""

import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from experiment_utils import FRAME_FEATURE_COUNT, PROJECT_ROOT, experiment_directory
from video_assignments import VideoAssignment, load_video_assignments


LANDMARK_COUNT = 21


def extract_frame_features(
    video_path: Path,
    start_frame: int = 0,
    end_frame: int | None = None,
) -> np.ndarray:
    """Extract 84-dimensional left/right hand x-y features per frame."""
    if start_frame < 0 or (
        end_frame is not None and end_frame <= start_frame
    ):
        raise ValueError("フレーム範囲が不正です")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"動画を開けませんでした: {video_path}")

    if start_frame:
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame):
            capture.release()
            raise RuntimeError(
                f"開始フレームへ移動できませんでした: "
                f"{video_path}, frame={start_frame}"
            )

    frame_features = []
    mp_hands = mp.solutions.hands

    try:
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as hands:
            frame_limit = (
                end_frame - start_frame if end_frame is not None else None
            )
            frame_count = 0
            while frame_limit is None or frame_count < frame_limit:
                success, frame = capture.read()
                if not success:
                    if end_frame is not None:
                        capture.release()
                        raise RuntimeError(
                            f"指定範囲のフレームを読み込めませんでした: "
                            f"{video_path}, frame="
                            f"{start_frame + frame_count}"
                        )
                    break

                frame_feature = np.full((2, LANDMARK_COUNT, 2), np.nan)
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(frame_rgb)

                if results.multi_hand_landmarks and results.multi_handedness:
                    for hand_landmarks, handedness in zip(
                        results.multi_hand_landmarks,
                        results.multi_handedness,
                    ):
                        hand_label = handedness.classification[0].label
                        hand_index = 0 if hand_label == "Left" else 1
                        for landmark_index, landmark in enumerate(
                            hand_landmarks.landmark
                        ):
                            frame_feature[
                                hand_index, landmark_index
                            ] = (landmark.x, landmark.y)

                frame_features.append(frame_feature.reshape(-1))
                frame_count += 1
    finally:
        capture.release()

    return np.asarray(frame_features, dtype=float).reshape(
        -1, FRAME_FEATURE_COUNT
    )


def landmark_output_path(
    assignment: VideoAssignment,
    output_dir: Path,
) -> Path:
    """Map an assignment to its per-frame landmark array."""
    return (
        output_dir / assignment.directory / assignment.video
    ).with_suffix(".npy")


def extract_landmarks(
    assign_csv_path: Path,
    source_dir: Path,
    output_dir: Path,
    force: bool = False,
) -> list[Path]:
    """Extract features for assigned videos under the collected directory."""
    assignments = load_video_assignments(assign_csv_path)
    work_items: list[tuple[Path, Path]] = []
    seen_outputs: set[Path] = set()

    for assignment in assignments:
        video_path = source_dir / assignment.video
        if not video_path.is_file():
            raise FileNotFoundError(f"割り当て元の動画が見つかりません: {video_path}")
        output_path = landmark_output_path(assignment, output_dir)
        if output_path in seen_outputs:
            raise ValueError(f"ランドマーク出力先が重複しています: {output_path}")
        seen_outputs.add(output_path)
        work_items.append((video_path, output_path))

    output_paths = []
    for video_index, (video_path, output_path) in enumerate(work_items, start=1):
        if output_path.is_file() and not force:
            print(f"スキップ（既存）: {output_path}")
            continue

        print(
            f"Processing ({video_index}/{len(work_items)}): {video_path}",
            flush=True,
        )
        frame_features = extract_frame_features(video_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, frame_features)
        output_paths.append(output_path)
        print(f"{video_path}: {len(frame_features)}フレーム -> {output_path}")

    return output_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="assign.csvに基づいて収集済み動画からランドマークを抽出します。"
    )
    parser.add_argument(
        "experiment",
        type=int,
        help="実験番号（例: 2 -> experiments/exp02）",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="既存のランドマークを上書きして再抽出する",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        experiment_dir = experiment_directory(args.experiment)
        output_paths = extract_landmarks(
            assign_csv_path=experiment_dir / "assign.csv",
            source_dir=PROJECT_ROOT / "data" / "collected",
            output_dir=experiment_dir / "landmarks",
            force=args.force,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        raise SystemExit(f"エラー: {error}") from error

    print(f"{len(output_paths)}件のランドマークを保存しました")


if __name__ == "__main__":
    main()
