import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # project root
import numpy as np, pandas as pd, torch, torchvision
from PIL import Image
import visual_analysis as va, grid_generator as gg, extract_features as ef
out = va.ROOT / "outputs/draft"; out.mkdir(parents=True, exist_ok=True)
meta = va.load_metadata(); lab = meta.phase.to_numpy(); P = va.PHASES; K = 12
thumbs = [va.ROOT / t for t in meta.thumb_path]
def strip(name, rows, cols, query_pos=None):
    gg.compose_grid([thumbs[i] for i in rows], lab[rows], cols, query_pos=query_pos).save(out / name)

dev = ef.device(); m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
m.fc = torch.nn.Identity(); m = m.eval().to(dev)
def cnn(im): return np.concatenate([ef.cnn_embed(im[c], m, dev) for c in ("brightfield", "darkfield")], 1)
rng = np.random.default_rng(0)
groups = {p: (np.flatnonzero(lab == p) if (lab == p).sum() < 100 else np.sort(rng.choice(np.flatnonzero(lab == p), 100, replace=False))) for p in P}
X = {}
for name, fn in [("hog_labelfree", ef.hog_labelfree), ("cnn_labelfree", cnn)]:
    raw = np.load(va.FEATURES_DIR / f"{name}.npy").astype(np.float32)
    mu, sd = raw.mean(0), np.maximum(raw.std(0), 1e-6); X[name] = va.normalise(raw); del raw
    for p, ids in groups.items():
        sub = meta.iloc[ids]; im = {c: v for c, v in ef.load_images(sub).items()}
        r = []
        for turn in (0, 1, 2):
            f = (fn({c: np.rot90(v, turn, axes=(1, 2)).copy() for c, v in im.items()}).astype(np.float32) - mu) / sd
            f /= np.linalg.norm(f, axis=1, keepdims=True)
            s = f @ X[name].T; s[np.arange(len(ids)), ids] = -np.inf
            nn = np.argpartition(-s, K, axis=1)[:, :K]
            r.append(round(float((lab[nn] == p).mean()), 3))
        print(f"ROT {name:14} {p:10} n={len(ids):3} precision@12 at 0/90/180 deg: {r}")

tel = lab == "Telophase"
def telo(x): return np.array([tel[va.top_k(x, i, K)[0]].sum() for i in cand])
cand = np.flatnonzero(~tel)
H = X["hog_labelfree"]; cnt = np.empty(len(H), int)
for s in range(0, len(H), 2048):
    sim = H[s:s+2048] @ H.T; r = np.arange(len(sim)); sim[r, r+s] = -np.inf
    cnt[s:s+2048] = tel[np.argpartition(-sim, K, axis=1)[:, :K]].sum(1)
for t in (1, 6, 10, 12):
    print(f"non-Telophase cells with >={t} Telophase HOG neighbours:", pd.Series(lab[(cnt >= t) & ~tel]).value_counts().to_dict())
odd = np.array([i for i in np.argsort(-cnt, kind="stable") if not tel[i]][:30])
print("top doublet-like:", [(int(i), lab[i], int(cnt[i])) for i in odd]); strip("doublets.png", odd, 15)
strip("s_like_g1.png", np.array([4022, 8076, 22517, 1181, 3225, 11171, 11515, 11703, 13248, 22839, 1468, 11725]), 12)
import hashlib
bf = ef.load_images(meta[lab == "G1"]); h = pd.Series([hashlib.md5(x.tobytes()).hexdigest() for x in bf["brightfield"]])
print("duplicate pair:\n", meta[lab == "G1"][h.duplicated(keep=False).to_numpy()][["item_id", "cell_id", "phase"]])
for q in (19664, 26504, 2415, 29531):
    rows = []
    for f in ("cnn_labelfree", "cnn_all", "hog_labelfree", "nuclear_morphology", "intensity_hist"):
        if f not in X: X[f] = va.load_features(f)
        nn = va.top_k(X[f], q, K)[0]; rows += [q, *nn]
        print("Q", q, lab[q], f, [(int(i), lab[i]) for i in nn])
    strip(f"query_{q}.png", np.array(rows), 13)
