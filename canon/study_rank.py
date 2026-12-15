"""Shared local and Kaggle ranking. Only numerical features cross the boundary."""


def select(group, limit, device=None):
    # Vocabulary numbers are assigned per chapter. A matrix gives each sentence
    # one vote per content term, regardless of repetition or source length.
    import numpy as np

    terms, boosts, cautions, pages = group
    rows = len(terms)
    cols = 1 + max((i for row in terms for i in row), default=0)
    matrix = np.zeros((rows, cols), dtype=np.float32)
    for i, row in enumerate(terms):
        matrix[i, row] = 1
    if device:
        import torch
        x = torch.nn.functional.normalize(torch.as_tensor(matrix, device=device), dim=1)
        sim = (x @ x.T).cpu().numpy()
    else:
        x = matrix / np.maximum(1, np.linalg.norm(matrix, axis=1, keepdims=True))
        sim = x @ x.T

    # Prefer representative sentences. Retain a qualifying statement when possible.
    relevance = sim.mean(axis=1) + np.asarray(boosts)
    chosen = []
    penalty = np.zeros(rows)
    for step in range(min(rows, limit)):
        used_pages = {pages[i] for i in chosen}
        adjusted = relevance - np.array([0.15 if p in used_pages else 0 for p in pages])
        scores = adjusted - 0.24 * penalty
        scores[penalty >= 0.82] = -np.inf
        scores[chosen] = -np.inf
        if step == 1 and not cautions[chosen[0]] and any(cautions):
            # Overlapping terms alone must not erase a negation.
            scores = np.where(cautions, adjusted, -np.inf)
        if not np.isfinite(scores).any():
            break
        best = int(scores.argmax())
        chosen.append(best)
        penalty = np.maximum(penalty, sim[best])
    return sorted(chosen)


def experiment(pairs, device):
    """Independent pairwise ranking smoke test. Never install the trial weights."""
    import torch
    # Every third item is reserved before fitting, including numerical questions.
    features = torch.tensor(pairs, dtype=torch.float32, device=device)
    held = torch.arange(len(pairs), device=device) % 3 == 2
    train, test = features[~held], features[held]
    weights = torch.zeros(features.shape[1], device=device, requires_grad=True)
    optimizer = torch.optim.SGD([weights], lr=0.25, weight_decay=0.01)
    for _ in range(120):
        optimizer.zero_grad()
        torch.nn.functional.softplus(-(train @ weights)).mean().backward()
        optimizer.step()
    return int(((test @ weights) > 0).sum().item()), len(test)


def run_job(payload):
    import json
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Ranking device:", torch.cuda.get_device_name(0) if device == "cuda" else "CPU")
    result = {"job": payload["job"], "fingerprint": payload["fingerprint"], "device": device}
    if payload["mode"] == "experiment":
        result["evaluation"] = experiment(payload["pairs"], device)
    else:
        result["picks"] = [select(group, payload["limit"], device) for group in payload["groups"]]
    with open("/kaggle/working/canon-result.json", "w", encoding="utf8") as output:
        json.dump(result, output)
