"""Does label-free retrieval depend on cell orientation? Prints precision@12 for rotated queries.

Queries are rotated by 0/90/180 degrees and searched against the unrotated dataset
(each cell's own row excluded). Phases with over 100 cells use a seeded sample of 100.

Usage:
    python rotation_check.py
"""
import numpy as np
import torch
import torchvision

import extract_features as ef
import visual_analysis as va

K = 12


def main():
    meta = va.load_metadata()
    labels = meta["phase"].to_numpy()
    dev = ef.device()
    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
    model.fc = torch.nn.Identity()
    model = model.eval().to(dev)
    extractors = {
        "hog_labelfree": ef.hog_labelfree,
        "cnn_labelfree": lambda im: np.concatenate(
            [ef.cnn_embed(im[c], model, dev) for c in ("brightfield", "darkfield")], axis=1),
    }
    rng = np.random.default_rng(0)
    queries = {}
    for p in va.PHASES:
        ids = np.flatnonzero(labels == p)
        queries[p] = ids if len(ids) <= 100 else np.sort(rng.choice(ids, 100, replace=False))
    for name, extract in extractors.items():
        raw = np.load(va.FEATURES_DIR / f"{name}.npy").astype(np.float32)
        mean, std = raw.mean(axis=0), np.maximum(raw.std(axis=0), 1e-6)
        X = va.normalise(raw)
        for p, ids in queries.items():
            imgs = ef.load_images(meta.iloc[ids])
            scores = []
            for turns in (0, 1, 2):
                rotated = {c: np.rot90(v, turns, axes=(1, 2)).copy() for c, v in imgs.items()}
                F = (extract(rotated).astype(np.float32) - mean) / std
                F /= np.linalg.norm(F, axis=1, keepdims=True)
                sims = F @ X.T
                sims[np.arange(len(ids)), ids] = -np.inf  # exclude the cell itself
                nn = np.argpartition(-sims, K, axis=1)[:, :K]
                scores.append((labels[nn] == p).mean())
            print(f"{name:14} {p:10} n={len(ids):3}  0/90/180 deg: " + " / ".join(f"{s:.3f}" for s in scores))


if __name__ == "__main__":
    main()
