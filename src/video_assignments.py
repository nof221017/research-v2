"""Load and validate experiment video assignments."""

import csv
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath


VIDEO_SUFFIXES = {".avi", ".mkv", ".mov", ".mp4", ".wmv"}


@dataclass(frozen=True)
class VideoAssignment:
    video: Path
    directory: Path


def _relative_path(
    value: str,
    field: str,
    assign_csv_path: Path,
    row_number: int,
) -> Path:
    path = PureWindowsPath(value.replace("/", "\\"))
    if (
        not value
        or path.is_absolute()
        or path.drive
        or not path.parts
        or ".." in path.parts
    ):
        raise ValueError(
            f"{assign_csv_path} の{row_number}行目の{field}は"
            "安全な相対パスで指定してください"
        )
    return Path(*path.parts)


def load_video_assignments(assign_csv_path: Path) -> list[VideoAssignment]:
    """Load video-relative paths and safe experiment destinations from CSV."""
    if not assign_csv_path.is_file():
        raise FileNotFoundError(
            f"割り当てファイルが見つかりません: {assign_csv_path}"
        )

    assignments: list[VideoAssignment] = []
    seen_videos: set[tuple[str, ...]] = set()
    required_columns = {"video", "dir"}
    try:
        with assign_csv_path.open(encoding="utf-8-sig", newline="") as assign_file:
            reader = csv.DictReader(assign_file, skipinitialspace=True)
            fieldnames = [
                column.strip()
                for column in (reader.fieldnames or [])
                if column is not None
            ]
            if len(fieldnames) != len(set(fieldnames)):
                raise ValueError(
                    f"{assign_csv_path} に重複した列名があります"
                )
            if not required_columns.issubset(fieldnames):
                raise ValueError(
                    f"{assign_csv_path} にはvideo,dirの列が必要です"
                )

            for row_number, row in enumerate(reader, start=2):
                if None in row:
                    raise ValueError(
                        f"{assign_csv_path} の{row_number}行目に余分な列があります"
                    )
                normalized_row = {
                    key.strip(): value.strip() if value is not None else ""
                    for key, value in row.items()
                    if key is not None
                }
                if not any(normalized_row.values()):
                    continue

                video = _relative_path(
                    normalized_row.get("video", ""),
                    "video",
                    assign_csv_path,
                    row_number,
                )
                if video.suffix.lower() not in VIDEO_SUFFIXES:
                    raise ValueError(
                        f"{assign_csv_path} の{row_number}行目のvideoは"
                        f"対応する動画形式を指定してください: {video}"
                    )
                directory = _relative_path(
                    normalized_row.get("dir", ""),
                    "dir",
                    assign_csv_path,
                    row_number,
                )

                source_key = tuple(part.casefold() for part in video.parts)
                if source_key in seen_videos:
                    raise ValueError(
                        f"{assign_csv_path} にvideo={video}の重複割り当てがあります"
                    )
                seen_videos.add(source_key)
                assignments.append(VideoAssignment(video, directory))
    except csv.Error as error:
        raise ValueError(
            f"割り当てファイルをCSVとして読み込めません: {assign_csv_path}"
        ) from error

    if not assignments:
        raise ValueError(f"割り当てデータがありません: {assign_csv_path}")
    return assignments
