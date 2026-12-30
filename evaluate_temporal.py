"""Evaluate EEG-to-image retrieval from precomputed embeddings.

Each EEG row is a query. Each image row is one candidate.
`true_indices[i]` is the index of the correct image for EEG query i.

This file evaluates embeddings only: it does not load or train UBP.
"""

import csv
import torch
import torch.nn.functional as F


def evaluate_retrieval(eeg_embeddings, image_embeddings, true_indices):
    """Return Top-1/Top-5 scores and predictions for every EEG sample."""
    if eeg_embeddings.ndim != 2 or image_embeddings.ndim != 2:
        raise ValueError("Embeddings must have shape (N, D) and (C, D)")
    if eeg_embeddings.shape[1] != image_embeddings.shape[1]:
        raise ValueError("EEG and image embedding dimensions must match")
    if eeg_embeddings.shape[0] == 0 or image_embeddings.shape[0] == 0:
        raise ValueError("Embeddings cannot be empty")

    n = eeg_embeddings.shape[0]
    n_candidates = image_embeddings.shape[0]
    targets = torch.as_tensor(true_indices, dtype=torch.long, device=eeg_embeddings.device)
    if targets.shape != (n,):
        raise ValueError("true_indices must contain one index per EEG sample")
    if bool(((targets < 0) | (targets >= n_candidates)).any()):
        raise ValueError("true_indices must refer to the image candidate rows")

    # same cosine-similarity ranking as UBP; all candidates are compared together.
    eeg = F.normalize(eeg_embeddings.float(), dim=1)
    images = F.normalize(image_embeddings.to(eeg.device).float(), dim=1)
    similarities = eeg @ images.T

    # ranks are 1-based: rank 1 means the correct image is retrieved first.
    ordered = similarities.argsort(dim=1, descending=True)
    ranks = (ordered == targets[:, None]).int().argmax(dim=1) + 1
    hit1 = ranks == 1
    hit5 = ranks <= 5

    predictions = []
    for i in range(n):
        predictions.append({
            "sample_index": i,
            "true_image_index": int(targets[i].item()),
            "predicted_image_index": int(ordered[i, 0].item()),
            "top5_image_indices": ",".join(map(str, ordered[i, :5].tolist())),
            "correct_rank": int(ranks[i].item()),
            "top1_correct": int(hit1[i].item()),
            "top5_correct": int(hit5[i].item()),
        })

    return {"top1": float(hit1.float().mean().item()),
        "top5": float(hit5.float().mean().item()),
        "predictions": predictions,}


def save_predictions_csv(predictions, path):
    """Save one row per query; include subject/model/seed in the filename later."""
    if not predictions:
        raise ValueError("No predictions to save")
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
