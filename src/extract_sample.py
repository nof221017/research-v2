"""Extract temporal samples from per-frame landmark arrays."""

import argparse
from pathlib import Path

import numpy as np

from experiment_utils import (
    FRAME_FEATURE_COUNT,
    experiment_directory,
    load_experiment_config,
)
from video_assignments import VideoAssignment, load_video_assignments


def create_temporal_descriptors(
    frame_features: np.ndarray,
    window_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return temporal descriptors and their starting frame indices."""
    if window_length < 2 or window_length % 2:
        raise ValueError("Lは2以上の偶数で指定してください")
    if frame_features.ndim != 2 or frame_features.shape[1] != FRAME_FEATURE_COUNT:
        raise ValueError(
            f"フレーム特徴量は{FRAME_FEATURE_COUNT}次元の2次元配列が必要です"
        )
    if not np.issubdtype(frame_features.dtype, np.number):
        raise ValueError("フレーム特徴量は数値配列である必要があります")

    if len(frame_features) < window_length:
        return (
            np.empty((0, FRAME_FEATURE_COUNT * window_length), dtype=float),
            np.empty(0, dtype=np.int64),
        )

    stride = window_length // 2
    frame_indices = np.arange(
        0,
        len(frame_features) - window_length + 1,
        stride,
        dtype=np.int64,
    )
    descriptors = [
        frame_features[start : start + window_length].reshape(-1)
        for start in frame_indices
    ]
    descriptors_array = np.asarray(descriptors, dtype=float)
    valid = np.isfinite(descriptors_array).all(axis=1)
    return descriptors_array[valid], frame_indices[valid]


def sample_output_path(
    assignment: VideoAssignment,
    output_dir: Path,
) -> Path:
    """Map an assignment to its temporal sample array."""
    return (output_dir / assignment.directory / assignment.video).with_suffix(
        ".npy"
    )


def extract_samples(
    assign_csv_path: Path,
    landmarks_dir: Path,
    output_dir: Path,
    window_length: int,
    force: bool = False,
    indices_output_dir: Path | None = None,
) -> list[Path]:
    """Create temporal descriptors from assigned landmark arrays."""
    assignments = load_video_assignments(assign_csv_path)
    if indices_output_dir is None:
        indices_output_dir = output_dir.parent / "sample_indices"

    work_items: list[tuple[Path, Path, Path]] = []
    for assignment in assignments:
        relative_array_path = assignment.video.with_suffix(".npy")
        landmarks_path = landmarks_dir / assignment.directory / relative_array_path
        output_path = sample_output_path(assignment, output_dir)
        indices_path = indices_output_dir / assignment.directory / relative_array_path
        if not landmarks_path.is_file():
            raise FileNotFoundError(
                f"ランドマークファイルが見つかりません: {landmarks_path}"
            )
        work_items.append((landmarks_path, output_path, indices_path))

    output_paths = []
    for video_index, (landmarks_path, output_path, indices_path) in enumerate(
        work_items,
        start=1,
    ):
        if output_path.is_file() and indices_path.is_file() and not force:
            print(f"スキップ（既存）: {output_path}")
            continue

        print(
            f"Processing ({video_index}/{len(work_items)}): {landmarks_path}",
            flush=True,
        )
        try:
            frame_features = np.load(landmarks_path, allow_pickle=False)
        except (OSError, ValueError) as error:
            raise ValueError(
                f"ランドマークファイルを読み込めません: {landmarks_path}"
            ) from error

        descriptors, frame_indices = create_temporal_descriptors(
            frame_features,
            window_length,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        indices_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, descriptors)
        np.save(indices_path, frame_indices)
        output_paths.append(output_path)
        print(
            f"{landmarks_path}: {len(frame_features)}フレーム, "
            f"{len(descriptors)}サンプル -> {output_path}, "
            f"フレーム番号 -> {indices_path}"
        )

    return output_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ランドマーク配列から時間窓サンプルを作成します。"
    )
    parser.add_argument(
        "experiment",
        type=int,
        help="実験番号（例: 1 -> experiments/exp01）",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="既存のサンプルとフレーム番号を上書きする",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        config = load_experiment_config(args.experiment)
        experiment_dir = experiment_directory(args.experiment)
        output_paths = extract_samples(
            assign_csv_path=experiment_dir / "assign.csv",
            landmarks_dir=experiment_dir / "landmarks",
            output_dir=experiment_dir / "samples",
            window_length=config.window_length,
            force=args.force,
        )
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"エラー: {error}") from error

    print(f"{len(output_paths)}件の入力サンプルを保存しました")


if __name__ == "__main__":
    main()
