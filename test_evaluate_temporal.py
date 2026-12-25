"""Tests for the embedding-level retrieval evaluator."""

import csv
import tempfile
import unittest
from pathlib import Path

import torch
from evaluate_temporal import evaluate_retrieval, save_predictions_csv


class TestRetrievalEvaluator(unittest.TestCase):
    def test_perfect_retrieval_with_200_candidates(self):
        embeddings = torch.eye(200)
        result = evaluate_retrieval(embeddings, embeddings, torch.arange(200))
        self.assertAlmostEqual(result["top1"], 1.0)
        self.assertAlmostEqual(result["top5"], 1.0)
        self.assertEqual(len(result["predictions"]), 200)

    def test_labels_are_explicit_not_assumed_diagonal(self):
        image_features = torch.eye(8)
        eeg_features = image_features[[3, 5, 1]]
        result = evaluate_retrieval(eeg_features, image_features, [3, 5, 1])
        self.assertAlmostEqual(result["top1"], 1.0)

    def test_top5_can_succeed_when_top1_fails(self):
        eeg = torch.tensor([[1.0, 0.0]])
        images = torch.tensor([
            [1.0, 0.0], [0.5, 0.866], [0.0, 1.0],
            [-1.0, 0.0], [0.0, -1.0], [-0.5, -0.866],
        ])
        result = evaluate_retrieval(eeg, images, [1])
        self.assertEqual(result["top1"], 0.0)
        self.assertEqual(result["top5"], 1.0)
        self.assertEqual(result["predictions"][0]["correct_rank"], 2)

    def test_dimension_and_label_checks(self):
        with self.assertRaises(ValueError):
            evaluate_retrieval(torch.rand(3, 5), torch.rand(3, 4), [0, 1, 2])
        with self.assertRaises(ValueError):
            evaluate_retrieval(torch.rand(3, 5), torch.rand(3, 5), [0, 1, 9])

    def test_save_csv(self):
        result = evaluate_retrieval(torch.eye(6), torch.eye(6), range(6))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.csv"
            save_predictions_csv(result["predictions"], path)
            with path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 6)
            self.assertEqual(rows[0]["top1_correct"], "1")


if __name__ == "__main__":
    unittest.main()
