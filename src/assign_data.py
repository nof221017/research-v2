"""Copy collected videos into an experiment's assigned data directories."""

import argparse
import csv
import shutil
from pathlib import Path, PureWindowsPath

from experiment_utils import PROJECT_ROOT, experiment_directory


def load_assignments(assign_csv_path: Path) -> list[tuple[int, int, Path]]:
    """Load subject, prompt, and safe relative destination paths from CSV."""
    if not assign_csv_path.is_file():
        raise FileNotFoundError(
            f"割り当てファイルが見つかりません: {assign_csv_path}"
        )

    assignments: list[tuple[int, int, Path]] = []
    seen_sources: set[tuple[int, int]] = set()
    required_columns = {"subject", "prompt", "dir"}
    try:
        with assign_csv_path.open(
            encoding="utf-8-sig",
            newline="",
        ) as assign_file:
            reader = csv.DictReader(assign_file, skipinitialspace=True)
            columns = {
                column.strip()
                for column in (reader.fieldnames or [])
                if column is not None
            }
            if not required_columns.issubset(columns):
                raise ValueError(
                    f"{assign_csv_path} には "
                    "subject,prompt,dir の列が必要です"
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
                try:
                    subject = int(normalized_row["subject"])
                    prompt = int(normalized_row["prompt"])
                except (KeyError, ValueError) as error:
                    raise ValueError(
                        f"{assign_csv_path} の{row_number}行目の"
                        "subjectとpromptは整数で指定してください"
                    ) from error
                if subject < 1 or prompt < 1:
                    raise ValueError(
                        f"{assign_csv_path} の{row_number}行目の"
                        "subjectとpromptは1以上で指定してください"
                    )

                directory_value = normalized_row.get("dir", "").replace("/", "\\")
                relative_directory = PureWindowsPath(directory_value)
                if (
                    not directory_value
                    or relative_directory.is_absolute()
                    or relative_directory.drive
                    or ".." in relative_directory.parts
                ):
                    raise ValueError(
                        f"{assign_csv_path} の{row_number}行目の"
                        "dirはdata内の相対ディレクトリで指定してください"
                    )

                source_key = (subject, prompt)
                if source_key in seen_sources:
                    raise ValueError(
                        f"{assign_csv_path} にsubject={subject}, prompt={prompt} "
                        "の重複割り当てがあります"
                    )
                seen_sources.add(source_key)
                assignments.append(
                    (subject, prompt, Path(*relative_directory.parts))
                )
    except csv.Error as error:
        raise ValueError(
            f"割り当てファイルをCSVとして読み込めません: {assign_csv_path}"
        ) from error

    if not assignments:
        raise ValueError(f"割り当てデータがありません: {assign_csv_path}")
    return assignments


def copy_assigned_data(
    assign_csv_path: Path,
    source_dir: Path,
    output_dir: Path,
    force: bool = False,
) -> list[Path]:
    """Copy all assigned videos after validating sources and destinations."""
    assignments = load_assignments(assign_csv_path)
    copies: list[tuple[Path, Path]] = []
    seen_destinations: set[Path] = set()

    for subject, prompt, relative_directory in assignments:
        filename = f"s{subject:02d}_p{prompt:02d}.mp4"
        source_path = source_dir / filename
        destination_path = output_dir / relative_directory / filename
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
