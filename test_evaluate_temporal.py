"""Tests for the embedding-level retrieval evaluator."""

import csv
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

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

    def test_top5_indices_are_saved(self):
        images = torch.eye(8)
        eeg = images[[3]]
        result = evaluate_retrieval(eeg, images, [3])
        prediction = result["predictions"][0]

        top5 = [int(x) for x in prediction["top5_image_indices"].split(",")]
        self.assertEqual(len(top5), 5)
        self.assertEqual(top5[0], 3)
        self.assertEqual(len(set(top5)), 5)
        self.assertEqual(prediction["predicted_image_index"], top5[0])

    def test_same_top1_top5_as_ubp_ranking(self):
        # use fixed random inputs with no tied similarities
        generator = torch.Generator().manual_seed(0)
        eeg = torch.randn(200, 64, generator=generator)
        images = torch.randn(200, 64, generator=generator)
        targets = torch.randperm(200, generator=generator)

        result = evaluate_retrieval(eeg, images, targets)

        # independently calculate the cosine similarity and top-5 ranking
        similarities = F.normalize(eeg, dim=1) @ F.normalize(images, dim=1).T
        top5 = similarities.topk(5, dim=1).indices
        expected_top1 = (top5[:, 0] == targets).float().mean().item()
        expected_top5 = (top5 == targets[:, None]).any(dim=1).float().mean().item()

        self.assertAlmostEqual(result["top1"], expected_top1)
        self.assertAlmostEqual(result["top5"], expected_top5)
        for i in range(200):
            saved = [int(x) for x in result["predictions"][i]["top5_image_indices"].split(",")]
            self.assertEqual(saved, top5[i].tolist())

    def test_save_csv(self):
        result = evaluate_retrieval(torch.eye(6), torch.eye(6), range(6))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "predictions.csv"
            save_predictions_csv(result["predictions"], path)
            with path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 6)
            self.assertEqual(rows[0]["top1_correct"], "1")
            self.assertIn("top5_image_indices", rows[0])
            self.assertEqual(len(rows[0]["top5_image_indices"].split(",")), 5)


if __name__ == "__main__":
    unittest.main()
