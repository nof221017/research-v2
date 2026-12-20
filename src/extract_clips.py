"""Extract landmarks and temporal samples for intervals in clips.csv."""

import argparse
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

import cv2
import numpy as np

from experiment_utils import (
    PROJECT_ROOT,
    experiment_directory,
    load_experiment_config,
)
from extract_landmarks import extract_frame_features
from extract_sample import create_temporal_descriptors
from video_assignments import VIDEO_SUFFIXES


CLIP_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
REQUIRED_COLUMNS = {"video", "start_sec", "end_sec", "output_dir", "clip_id"}


@dataclass(frozen=True)
class Clip:
    video: Path
    start_sec: float
    end_sec: float
    output_dir: Path
    clip_id: str


@dataclass(frozen=True)
class ClipWorkItem:
    clip: Clip
    source_path: Path
    start_frame: int
    end_frame: int
    landmarks_path: Path
    samples_path: Path
    indices_path: Path


def _relative_path(value: str, column: str, row_number: int) -> Path:
    windows_path = PureWindowsPath(value.replace("/", "\\"))
    if (
        not value
        or windows_path.is_absolute()
        or windows_path.drive
        or not windows_path.parts
        or ".." in windows_path.parts
    ):
        raise ValueError(
            f"{row_number}行目の{column}は安全な相対パスで指定してください"
        )
    return Path(*windows_path.parts)


def load_clips(clips_csv_path: Path) -> list[Clip]:
    """Load and validate clip intervals from a CSV file."""
    if not clips_csv_path.is_file():
        raise FileNotFoundError(f"clips.csvが見つかりません: {clips_csv_path}")

    clips: list[Clip] = []
    seen_clip_ids: set[str] = set()
    try:
        with clips_csv_path.open(encoding="utf-8-sig", newline="") as clips_file:
            reader = csv.DictReader(clips_file, skipinitialspace=True)
            columns = [
                column.strip()
                for column in (reader.fieldnames or [])
                if column is not None
            ]
            if len(columns) != len(set(columns)):
                raise ValueError(f"{clips_csv_path} に重複した列名があります")
            if not REQUIRED_COLUMNS.issubset(columns):
                raise ValueError(
                    f"{clips_csv_path} には"
                    "video,start_sec,end_sec,output_dir,clip_idの列が必要です"
                )

            for row_number, row in enumerate(reader, start=2):
                if None in row:
                    raise ValueError(
                        f"{clips_csv_path} の{row_number}行目に余分な列があります"
                    )
                values = {
                    key.strip(): value.strip() if value is not None else ""
                    for key, value in row.items()
                    if key is not None
                }
                if not any(values.values()):
                    continue

                video = _relative_path(values.get("video", ""), "video", row_number)
                if video.suffix.lower() not in VIDEO_SUFFIXES:
                    raise ValueError(
                        f"{row_number}行目のvideoは対応する動画形式を"
                        f"指定してください: {video}"
                    )
                output_dir = _relative_path(
                    values.get("output_dir", ""),
                    "output_dir",
                    row_number,
                )
                try:
                    start_sec = float(values.get("start_sec", ""))
                    end_sec = float(values.get("end_sec", ""))
                except ValueError as error:
                    raise ValueError(
                        f"{row_number}行目のstart_secとend_secは"
                        "秒数を数値で指定してください"
                    ) from error
                if (
                    not math.isfinite(start_sec)
                    or not math.isfinite(end_sec)
                    or start_sec < 0
                    or end_sec <= start_sec
                ):
                    raise ValueError(
                        f"{row_number}行目の時間範囲が不正です: "
                        f"{start_sec}, {end_sec}"
                    )

                clip_id = values.get("clip_id", "")
                if not CLIP_ID_PATTERN.fullmatch(clip_id):
                    raise ValueError(
                        f"{row_number}行目のclip_idは英数字、ハイフン、"
                        "アンダースコアで指定してください"
                    )
                normalized_clip_id = clip_id.casefold()
                if normalized_clip_id in seen_clip_ids:
                    raise ValueError(
                        f"{clips_csv_path} にclip_id={clip_id}の重複があります"
                    )
                seen_clip_ids.add(normalized_clip_id)
                clips.append(
                    Clip(video, start_sec, end_sec, output_dir, clip_id)
                )
    except csv.Error as error:
        raise ValueError(
            f"clips.csvを読み込めません: {clips_csv_path}"
        ) from error

    if not clips:
        raise ValueError(f"clips.csvに区間がありません: {clips_csv_path}")
    return clips


def _video_metadata(video_path: Path) -> tuple[float, int]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"動画を開けませんでした: {video_path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()

    if not math.isfinite(fps) or fps <= 0 or frame_count <= 0:
        raise ValueError(
            f"動画のFPSまたはフレーム数が不正です: "
            f"{video_path}, fps={fps}, frames={frame_count}"
        )
    return fps, frame_count


def build_work_items(
    clips: list[Clip],
    source_dir: Path,
    experiment_dir: Path,
) -> list[ClipWorkItem]:
    """Validate sources and resolve frame ranges and output paths."""
    metadata: dict[Path, tuple[float, int]] = {}
    work_items = []
    seen_outputs: set[Path] = set()

    for clip in clips:
        source_path = source_dir / clip.video
        if not source_path.is_file():
            raise FileNotFoundError(f"元動画が見つかりません: {source_path}")
        if source_path not in metadata:
            metadata[source_path] = _video_metadata(source_path)
        fps, frame_count = metadata[source_path]
        duration_sec = frame_count / fps
        if clip.end_sec > duration_sec + 1e-9:
            raise ValueError(
                f"指定区間が動画の長さを超えています: {source_path}, "
                f"end={clip.end_sec}, duration={duration_sec:.6f}"
            )

        start_frame = math.ceil(clip.start_sec * fps - 1e-9)
        end_frame = math.ceil(clip.end_sec * fps - 1e-9)
        if start_frame >= end_frame or end_frame > frame_count:
            raise ValueError(
                f"時間範囲に対応するフレームがありません: {source_path}, "
                f"frames=[{start_frame}, {end_frame})"
            )

        output_stem = f"{clip.video.stem}_{clip.clip_id}"
        relative_output = clip.output_dir / f"{output_stem}.npy"
        landmarks_path = experiment_dir / "landmarks" / relative_output
        samples_path = experiment_dir / "samples" / relative_output
        indices_path = experiment_dir / "sample_indices" / relative_output
        for output_path in (landmarks_path, samples_path, indices_path):
            output_key = tuple(
                part.casefold() for part in output_path.parts
            )
            if output_key in seen_outputs:
                raise ValueError(f"出力先が重複しています: {output_path}")
            seen_outputs.add(output_key)

        work_items.append(
            ClipWorkItem(
                clip,
                source_path,
                start_frame,
                end_frame,
                landmarks_path,
                samples_path,
                indices_path,
            )
        )
    return work_items


def extract_clips(
    clips_csv_path: Path,
    source_dir: Path,
    experiment_dir: Path,
    window_length: int,
    force: bool = False,
) -> tuple[list[Path], list[Path]]:
    """Extract landmarks, temporal samples, and frame indices per clip."""
    clips = load_clips(clips_csv_path)
    work_items = build_work_items(clips, source_dir, experiment_dir)
    landmark_outputs = []
    sample_outputs = []

    for clip_number, item in enumerate(work_items, start=1):
        landmarks_exist = item.landmarks_path.is_file()
        samples_exist = (
            item.samples_path.is_file() and item.indices_path.is_file()
        )
        if landmarks_exist and samples_exist and not force:
            print(f"スキップ（既存）: {item.samples_path}")
            continue

        print(
            f"Processing ({clip_number}/{len(work_items)}): "
            f"{item.source_path} [{item.clip.start_sec}, "
            f"{item.clip.end_sec})",
            flush=True,
        )
        regenerate_samples = force or not landmarks_exist or not samples_exist
        if force or not landmarks_exist:
            frame_features = extract_frame_features(
                item.source_path,
                item.start_frame,
                item.end_frame,
            )
            item.landmarks_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(item.landmarks_path, frame_features)
            landmark_outputs.append(item.landmarks_path)
        else:
            try:
                frame_features = np.load(
                    item.landmarks_path,
                    allow_pickle=False,
                )
            except (OSError, ValueError) as error:
                raise ValueError(
                    f"ランドマークファイルを読み込めません: "
                    f"{item.landmarks_path}"
                ) from error

        if regenerate_samples:
            descriptors, frame_indices = create_temporal_descriptors(
                frame_features,
                window_length,
            )
            item.samples_path.parent.mkdir(parents=True, exist_ok=True)
            item.indices_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(item.samples_path, descriptors)
            np.save(item.indices_path, frame_indices)
            sample_outputs.append(item.samples_path)
            print(
                f"{len(frame_features)}フレーム, {len(descriptors)}サンプル "
                f"-> {item.samples_path}"
            )

    return landmark_outputs, sample_outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="clips.csvに基づいてランドマークと時間窓サンプルを抽出します。"
    )
    parser.add_argument(
        "experiment",
        type=int,
        help="実験番号（例: 3 -> experiments/exp03）",
    )
    parser.add_argument(
        "--clips-csv",
        type=Path,
        help="入力CSV（既定値: experiments/expEE/clips.csv）",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="既存のランドマークとサンプルを上書きする",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        experiment_dir = experiment_directory(args.experiment)
        clips_csv_path = args.clips_csv or experiment_dir / "clips.csv"
        if not clips_csv_path.is_absolute():
            clips_csv_path = PROJECT_ROOT / clips_csv_path
        config = load_experiment_config(args.experiment)
        landmark_outputs, sample_outputs = extract_clips(
            clips_csv_path=clips_csv_path,
            source_dir=PROJECT_ROOT / "data" / "collected",
            experiment_dir=experiment_dir,
            window_length=config.window_length,
            force=args.force,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        raise SystemExit(f"エラー: {error}") from error

    print(
        f"{len(landmark_outputs)}件のランドマークと"
        f"{len(sample_outputs)}件のサンプルを保存しました"
    )


if __name__ == "__main__":
    main()
