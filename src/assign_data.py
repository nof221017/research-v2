"""Copy assigned collected videos into an experiment's data directories."""

import argparse
import shutil
from pathlib import Path

from experiment_utils import PROJECT_ROOT, experiment_directory
from video_assignments import load_video_assignments


def copy_assigned_data(
    assign_csv_path: Path,
    source_dir: Path,
    output_dir: Path,
    force: bool = False,
) -> list[Path]:
    """Copy assigned videos after validating all sources and destinations."""
    assignments = load_video_assignments(assign_csv_path)
    copies: list[tuple[Path, Path]] = []
    seen_destinations: set[Path] = set()

    for assignment in assignments:
        source_path = source_dir / assignment.video
        destination_path = (
            output_dir / assignment.directory / assignment.video
        )
        if not source_path.is_file():
            raise FileNotFoundError(f"割り当て元の動画が見つかりません: {source_path}")
        if destination_path in seen_destinations:
            raise ValueError(f"コピー先が重複しています: {destination_path}")
        seen_destinations.add(destination_path)
        if force or not destination_path.exists():
            copies.append((source_path, destination_path))

    for source_path, destination_path in copies:
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination_path)

    return [destination_path for _, destination_path in copies]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="assign.csvに基づいてcollected内の動画を実験用dataへコピーします。"
    )
    parser.add_argument(
        "experiment",
        type=int,
        help="実験番号（例: 2 -> experiments/exp02）",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="コピー先に同名ファイルがある場合に上書きする",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        experiment_dir = experiment_directory(args.experiment)
        assign_csv_path = experiment_dir / "assign.csv"
        source_dir = PROJECT_ROOT / "data" / "collected"
        output_dir = experiment_dir / "data"
        output_paths = copy_assigned_data(
            assign_csv_path=assign_csv_path,
            source_dir=source_dir,
            output_dir=output_dir,
            force=args.force,
        )
    except (OSError, ValueError) as error:
        raise SystemExit(f"エラー: {error}") from error

    print(f"{len(output_paths)}件の動画をコピーしました: {output_dir}")


if __name__ == "__main__":
    main()
