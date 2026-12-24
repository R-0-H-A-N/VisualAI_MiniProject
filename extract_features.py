"""Extract per-cell feature sets into features/<name>.npy (row i = item_id i).

Feature sets:
    intensity_hist      32-bin density histograms of brightfield, DNA, darkfield (96-d)
    nuclear_morphology  DNA-channel mask (Otsu, largest region): area, integrated /
                        mean / max intensity, eccentricity, solidity, major / minor
                        axis length, number of regions (9-d)
    hog_labelfree       HOG of brightfield + darkfield (1800-d)
    cnn_all             ImageNet ResNet18 (fc removed) of brightfield, DNA, darkfield (1536-d)
    cnn_labelfree       the same, brightfield + darkfield only (1024-d)

G1/S/G2 labels were derived from DNA content, so sets using the DNA channel may
have an advantage; the *_labelfree sets avoid that channel for comparison.

Existing files are skipped unless --force. --limit N processes only the first
N cells for quick testing; it writes nothing (just checks and prints shapes)
unless --out-dir is given, so a test run can never clobber the full features.

Usage:
    python extract_features.py              # all sets, full dataset
    python extract_features.py --only cnn_labelfree --force
    python extract_features.py --limit 200  # dry-run check
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from skimage.feature import hog
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops

from prepare_dataset import CHANNELS
import visual_analysis as va

FEATURE_SETS = ["intensity_hist", "nuclear_morphology", "hog_labelfree", "cnn_all", "cnn_labelfree"]
BINS = 32


def load_images(meta):
    """Dict channel -> (N, 66, 66) uint8 stack, in item_id order."""
    return {name: np.stack([np.asarray(Image.open(va.ROOT / p)) for p in meta[f"{name}_path"]])
            for name in CHANNELS}


def intensity_hist(imgs):
    """32-bin intensity histogram per channel, concatenated."""
    edges = np.linspace(0, 256, BINS + 1)
    return np.concatenate([np.stack([np.histogram(im, edges, density=True)[0] for im in imgs[c]])
                           for c in CHANNELS], axis=1).astype(np.float32)


def nuclear_features(im):
    """Shape and intensity of the largest Otsu-thresholded region of one DNA image."""
    if im.max() == im.min():  # blank image: Otsu is undefined
        return np.zeros(9, np.float32)
    regions = regionprops(label(im > threshold_otsu(im)), intensity_image=im)
    r = max(regions, key=lambda r: r.area)
    pix = r.image_intensity[r.image].astype(np.float64)
    return np.array([r.area, pix.sum(), pix.mean(), pix.max(), r.eccentricity, r.solidity,
                     r.axis_major_length, r.axis_minor_length, len(regions)], np.float32)


def nuclear_morphology(imgs):
    return np.nan_to_num(np.stack([nuclear_features(im) for im in imgs["dna"]]))


def hog_labelfree(imgs):
    """HOG (texture / edge orientation) of brightfield and darkfield, concatenated."""
    def h(im):
        return hog(im, orientations=9, pixels_per_cell=(11, 11), cells_per_block=(2, 2))
    return np.stack([np.concatenate([h(b), h(d)]) for b, d in zip(imgs["brightfield"], imgs["darkfield"])]
                    ).astype(np.float32)


def device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def cnn_embed(stack, model, dev, batch=256):
    """512-d ResNet18 embedding of each grayscale image (replicated to RGB, 224 px)."""
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = []
    with torch.inference_mode():
        for i in range(0, len(stack), batch):
            x = torch.from_numpy(stack[i:i + batch]).to(dev).float().div(255).unsqueeze(1)
            x = torch.nn.functional.interpolate(x, size=224, mode="bilinear")
            x = (x.expand(-1, 3, -1, -1) - mean) / std
            out.append(model(x).float().cpu().numpy())
            print(f"    {min(i + batch, len(stack))}/{len(stack)}", end="\r", flush=True)
    print()
    return np.concatenate(out).astype(np.float16)


def make_cnn(imgs):
    """Return a function computing each requested CNN set, embedding each channel only once."""
    dev = device()
    print(f"  ResNet18 on {dev}")
    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
    model.fc = torch.nn.Identity()
    model = model.eval().to(dev)
    cache = {}

    def emb(c):
        if c not in cache:
            print(f"  embedding {c}")
            cache[c] = cnn_embed(imgs[c], model, dev)
        return cache[c]
    return {"cnn_all": lambda: np.concatenate([emb(c) for c in CHANNELS], axis=1),
            "cnn_labelfree": lambda: np.concatenate([emb("brightfield"), emb("darkfield")], axis=1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=FEATURE_SETS, default=FEATURE_SETS)
    ap.add_argument("--limit", type=int, help="only the first N cells (writes nothing unless --out-dir)")
    ap.add_argument("--out-dir", type=Path, help=f"default {va.FEATURES_DIR} (full runs only)")
    ap.add_argument("--force", action="store_true", help="recompute sets whose .npy exists")
    args = ap.parse_args()

    out_dir = args.out_dir or (None if args.limit else va.FEATURES_DIR)
    todo = [n for n in args.only if args.force or out_dir is None or not (out_dir / f"{n}.npy").exists()]
    for n in set(args.only) - set(todo):
        print(f"skip {n}: exists (use --force)")
    if not todo:
        return

    meta = va.load_metadata()
    assert (meta["item_id"] == np.arange(len(meta))).all(), "item_id must equal row index"
    if args.limit:
        meta = meta.iloc[:args.limit]
    t = time.time()
    imgs = load_images(meta)
    print(f"loaded {len(meta)} cells x {len(CHANNELS)} channels in {time.time() - t:.0f}s")

    funcs = {"intensity_hist": lambda: intensity_hist(imgs),
             "nuclear_morphology": lambda: nuclear_morphology(imgs),
             "hog_labelfree": lambda: hog_labelfree(imgs)}
    if {"cnn_all", "cnn_labelfree"} & set(todo):
        funcs |= make_cnn(imgs)
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    for n in todo:
        t = time.time()
        print(f"{n} ...")
        X = funcs[n]()
        assert X.shape[0] == len(meta) and np.isfinite(X).all(), f"{n}: bad output {X.shape}"
        print(f"{n}: {X.shape} {X.dtype} in {time.time() - t:.0f}s")
        if out_dir:
            tmp = out_dir / f"{n}.npy.part"  # not matched by the *.npy glob
            with open(tmp, "wb") as f:
                np.save(f, X)
            tmp.replace(out_dir / f"{n}.npy")  # atomic: no half-written caches


if __name__ == "__main__":
    main()
