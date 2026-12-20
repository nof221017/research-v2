import csv
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evaluate import Comparison, calculate_metrics, evaluate_experiment


class EvaluateTests(unittest.TestCase):
    def test_calculates_per_subject_and_aggregate_metrics(self):
        comparisons = [
            Comparison(1, 1, 0.9, 0.8),
            Comparison(1, 1, 0.8, 0.8),
            Comparison(2, 1, 0.8, 0.8),
            Comparison(2, 1, 0.1, 0.8),
            Comparison(2, 2, 0.6, 0.65),
            Comparison(1, 2, 0.6, 0.65),
        ]

        metrics = calculate_metrics(1, comparisons)

        self.assertEqual(
            [item.scope for item in metrics],
            ["subject", "subject", "macro", "micro"],
        )
        self.assertEqual(metrics[0].candidate_subject, 1)
        self.assertEqual(metrics[0].tpr, 1.0)
        self.assertEqual(metrics[0].fpr, 0.5)
        self.assertEqual(metrics[0].auc, 0.875)
        self.assertEqual(metrics[0].eer, 0.25)
        self.assertEqual(metrics[2].tpr, 0.5)
        self.assertEqual(metrics[2].fpr, 0.25)
        self.assertEqual(metrics[2].auc, 0.6875)
        self.assertEqual(metrics[2].eer, 0.375)

    def test_reports_roc_metrics_unavailable_without_both_classes(self):
        metrics = calculate_metrics(
            1,
            [
                Comparison(1, 1, 0.9, 0.5),
                Comparison(1, 1, 0.8, 0.5),
            ],
        )

        subject_metrics = metrics[0]
        self.assertEqual(subject_metrics.tpr, 1.0)
        self.assertIsNone(subject_metrics.fpr)
        self.assertIsNone(subject_metrics.auc)
        self.assertIsNone(subject_metrics.eer)
        self.assertIn("both classes", subject_metrics.status)

    def test_reads_authentication_csv_and_saves_metrics(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            input_path = directory / "authentication.csv"
            output_path = directory / "metrics.csv"
            with input_path.open(
                "w",
                encoding="utf-8",
                newline="",
            ) as csv_file:
                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=(
                        "true_subject",
                        "candidate_subject",
                        "similarity",
                        "threshold",
                    ),
                )
                writer.writeheader()
                writer.writerows(
                    [
                        {
                            "true_subject": 1,
                            "candidate_subject": 1,
                            "similarity": 0.9,
                            "threshold": 0.5,
                        },
                        {
                            "true_subject": 2,
                            "candidate_subject": 1,
                            "similarity": 0.1,
                            "threshold": 0.5,
                        },
                    ]
                )

            metrics_path, plot_path = evaluate_experiment(
                1,
                input_path=input_path,
                output_path=output_path,
            )

            self.assertEqual(metrics_path, output_path)
            self.assertEqual(plot_path, directory / "roc_curve.png")
            self.assertTrue(plot_path.is_file())
            self.assertGreater(plot_path.stat().st_size, 0)
            with output_path.open(encoding="utf-8", newline="") as csv_file:
                rows = list(csv.DictReader(csv_file))
            self.assertEqual(
                [row["scope"] for row in rows],
                ["subject", "macro", "micro"],
            )
            self.assertEqual(rows[0]["auc"], "1")


if __name__ == "__main__":
    unittest.main()
