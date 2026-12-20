"""Calculate authentication metrics from saved comparison results."""

import argparse
import csv
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

from sklearn.metrics import roc_auc_score, roc_curve

from experiment_utils import experiment_directory


REQUIRED_COLUMNS = (
    "true_subject",
    "candidate_subject",
    "similarity",
    "threshold",
)
METRIC_FIELDS = (
    "experiment",
    "scope",
    "candidate_subject",
    "comparison_count",
    "genuine_count",
    "impostor_count",
    "tpr",
    "fpr",
    "fnr",
    "auc",
    "eer",
    "status",
)


@dataclass(frozen=True)
class Comparison:
    true_subject: int
    candidate_subject: int
    similarity: float
    threshold: float


@dataclass(frozen=True)
class EvaluationMetrics:
    experiment: int
    scope: str
    candidate_subject: int | None
    comparison_count: int
    genuine_count: int
    impostor_count: int
    tpr: float | None
    fpr: float | None
    fnr: float | None
    auc: float | None
    eer: float | None
    status: str


def parse_positive_integer(value: str, column: str, line_number: int) -> int:
    """Parse a positive integer from one CSV field."""
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"CSVの{line_number}行目: {column}は整数で指定してください"
        ) from error
    if parsed < 1:
        raise ValueError(
            f"CSVの{line_number}行目: {column}は1以上で指定してください"
        )
    return parsed


def parse_finite_float(value: str, column: str, line_number: int) -> float:
    """Parse a finite float from one CSV field."""
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"CSVの{line_number}行目: {column}は数値で指定してください"
        ) from error
    if not math.isfinite(parsed):
        raise ValueError(
            f"CSVの{line_number}行目: {column}は有限値で指定してください"
        )
    return parsed


def load_comparisons(input_path: Path) -> list[Comparison]:
    """Load and validate comparison scores from an authentication CSV."""
    if not input_path.is_file():
        raise FileNotFoundError(f"認証結果CSVが見つかりません: {input_path}")

    comparisons = []
    with input_path.open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError(f"認証結果CSVにヘッダーがありません: {input_path}")

        missing_columns = set(REQUIRED_COLUMNS) - set(reader.fieldnames)
        if missing_columns:
            raise ValueError(
                f"認証結果CSVに必要な列がありません: "
                f"{', '.join(sorted(missing_columns))}"
            )

        for line_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(
                    f"CSVの{line_number}行目に列数の不一致があります"
                )
            comparisons.append(
                Comparison(
                    true_subject=parse_positive_integer(
                        row["true_subject"],
                        "true_subject",
                        line_number,
                    ),
                    candidate_subject=parse_positive_integer(
                        row["candidate_subject"],
                        "candidate_subject",
                        line_number,
                    ),
                    similarity=parse_finite_float(
                        row["similarity"],
                        "similarity",
                        line_number,
                    ),
                    threshold=parse_finite_float(
                        row["threshold"],
                        "threshold",
                        line_number,
                    ),
                )
            )

    if not comparisons:
        raise ValueError(f"認証結果CSVに比較結果がありません: {input_path}")
    return comparisons


def calculate_eer(labels: list[int], scores: list[float]) -> float:
    """Calculate EER by linearly interpolating the ROC crossing."""
    false_positive_rates, true_positive_rates, _ = roc_curve(
        labels,
        scores,
        drop_intermediate=False,
    )
    false_negative_rates = 1 - true_positive_rates
    differences = false_positive_rates - false_negative_rates
    upper_index = next(
        index
        for index, difference in enumerate(differences)
        if difference >= 0
    )
    if differences[upper_index] == 0:
        return float(
            (
                false_positive_rates[upper_index]
                + false_negative_rates[upper_index]
            )
            / 2
        )

    lower_index = upper_index - 1
    fraction = -differences[lower_index] / (
        differences[upper_index] - differences[lower_index]
    )
    false_positive_rate = false_positive_rates[lower_index] + fraction * (
        false_positive_rates[upper_index]
        - false_positive_rates[lower_index]
    )
    false_negative_rate = false_negative_rates[lower_index] + fraction * (
        false_negative_rates[upper_index]
        - false_negative_rates[lower_index]
    )
    return float((false_positive_rate + false_negative_rate) / 2)


def calculate_group_metrics(
    experiment: int,
    scope: str,
    candidate_subject: int | None,
    comparisons: list[Comparison],
) -> EvaluationMetrics:
    """Calculate threshold and score-based metrics for a comparison group."""
    labels = [
        int(comparison.true_subject == comparison.candidate_subject)
        for comparison in comparisons
    ]
    scores = [comparison.similarity for comparison in comparisons]
    genuine_count = sum(labels)
    impostor_count = len(labels) - genuine_count

    true_positives = sum(
        label == 1 and comparison.similarity >= comparison.threshold
        for label, comparison in zip(labels, comparisons)
    )
    false_positives = sum(
        label == 0 and comparison.similarity >= comparison.threshold
        for label, comparison in zip(labels, comparisons)
    )
    tpr = (
        true_positives / genuine_count
        if genuine_count
        else None
    )
    fpr = (
        false_positives / impostor_count
        if impostor_count
        else None
    )

    auc = None
    eer = None
    status = "ok"
    if genuine_count and impostor_count:
        auc = float(roc_auc_score(labels, scores))
        eer = calculate_eer(labels, scores)
    else:
        status = "ROC metrics unavailable: both classes are required"

    return EvaluationMetrics(
        experiment=experiment,
        scope=scope,
        candidate_subject=candidate_subject,
        comparison_count=len(comparisons),
        genuine_count=genuine_count,
        impostor_count=impostor_count,
        tpr=tpr,
        fpr=fpr,
        fnr=1 - tpr if tpr is not None else None,
        auc=auc,
        eer=eer,
        status=status,
    )


def calculate_metrics(
    experiment: int,
    comparisons: list[Comparison],
) -> list[EvaluationMetrics]:
    """Calculate per-subject, macro, and pooled micro metrics."""
    if not comparisons:
        raise ValueError("評価する比較結果がありません")

    comparisons_by_subject: dict[int, list[Comparison]] = defaultdict(list)
    for comparison in comparisons:
        comparisons_by_subject[comparison.candidate_subject].append(comparison)

    subject_metrics = [
        calculate_group_metrics(
            experiment,
            "subject",
            subject,
            comparisons_by_subject[subject],
        )
        for subject in sorted(comparisons_by_subject)
    ]

    def average_metric(name: str) -> float | None:
        values = [
            value
            for metrics in subject_metrics
            if (value := getattr(metrics, name)) is not None
        ]
        return mean(values) if values else None

    macro = EvaluationMetrics(
        experiment=experiment,
        scope="macro",
        candidate_subject=None,
        comparison_count=sum(item.comparison_count for item in subject_metrics),
        genuine_count=sum(item.genuine_count for item in subject_metrics),
        impostor_count=sum(item.impostor_count for item in subject_metrics),
        tpr=average_metric("tpr"),
        fpr=average_metric("fpr"),
        fnr=average_metric("fnr"),
        auc=average_metric("auc"),
        eer=average_metric("eer"),
        status=(
            f"averaged over {sum(item.auc is not None for item in subject_metrics)}"
            f"/{len(subject_metrics)} candidate subjects with both classes"
        ),
    )
    micro = calculate_group_metrics(
        experiment,
        "micro",
        None,
        comparisons,
    )
    return [*subject_metrics, macro, micro]


def save_metrics(
    output_path: Path,
    metrics: list[EvaluationMetrics],
) -> Path:
    """Write calculated metrics to a CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        for result in metrics:
            row = asdict(result)
            for field in ("tpr", "fpr", "fnr", "auc", "eer"):
                if row[field] is not None:
                    row[field] = f"{row[field]:.12g}"
            writer.writerow(row)
    return output_path


def evaluate_experiment(
    experiment: int,
    input_path: Path | None = None,
    output_path: Path | None = None,
) -> Path:
    """Evaluate one experiment's saved authentication results."""
    experiment_dir = experiment_directory(experiment)
    if input_path is None:
        input_path = experiment_dir / "results" / "authentication.csv"
    if output_path is None:
        output_path = experiment_dir / "results" / "metrics.csv"

    comparisons = load_comparisons(input_path)
    metrics = calculate_metrics(experiment, comparisons)
    return save_metrics(output_path, metrics)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="認証結果CSVからTPR/FPR、EER、AUCを計算します。"
    )
    parser.add_argument(
        "experiment",
        type=int,
        help="実験番号（例: 1 -> experiments/exp01）",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="認証結果CSV（既定値: experiments/expEE/results/authentication.csv）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="評価結果CSV（既定値: experiments/expEE/results/metrics.csv）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        output_path = evaluate_experiment(
            experiment=args.experiment,
            input_path=args.input,
            output_path=args.output,
        )
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"エラー: {error}") from error
    print(f"評価結果を保存しました: {output_path}")


if __name__ == "__main__":
    main()
