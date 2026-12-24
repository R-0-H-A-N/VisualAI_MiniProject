import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # project root
import numpy as np, pandas as pd
from PIL import Image
import visual_analysis as va, grid_generator as gg
out = va.ROOT / "outputs/draft"; out.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 220, "display.max_columns", 30)
meta = va.load_metadata(); lab = meta.phase.to_numpy(); P = va.PHASES
code = np.array([P.index(p) for p in lab]); K = 12; N = len(meta)
assert (meta.item_id == np.arange(N)).all()

print("### image stats per phase (border = outermost 3 px ring)")
ring = np.ones((66, 66), bool); ring[3:-3, 3:-3] = False
rec = {}; raw = {}
for c in ["brightfield", "dna", "darkfield"]:
    im = np.stack([np.asarray(Image.open(va.ROOT / p)) for p in meta[f"{c}_path"]])
    assert im.shape == (N, 66, 66), im.shape
    b = im[:, ring].astype(np.float32)
    rec[c+"_mean"] = im.mean((1, 2)); rec[c+"_border"] = b.mean(1); rec[c+"_bstd"] = b.std(1)
    rec[c+"_sat"] = (im == 255).mean((1, 2))
    raw[c] = im
st = pd.DataFrame(rec); print(st.groupby(lab).median().loc[P].round(3).T)
print("DNA sum quartiles"); print(pd.Series(raw["dna"].sum((1, 2)).astype(float)).groupby(lab).describe().loc[P].round(0))
rare = np.flatnonzero(np.isin(lab, ["Anaphase", "Telophase"]))
print(pd.concat([meta.loc[rare, ["item_id", "cell_id", "phase"]], st.loc[rare].round(2)], axis=1).to_string())
print("### exact duplicate images")
for c in raw:
    h = pd.Series([x.tobytes() for x in raw[c]]); d = h.duplicated(keep=False).to_numpy()
    print(c, int(d.sum()), pd.Series(lab[d]).value_counts().to_dict())

nn_all, agree = {}, {}
for f in va.available_features():
    X = va.load_features(f); nn = np.empty((N, K), int)
    for s in range(0, N, 2048):
        sim = X[s:s+2048] @ X.T; r = np.arange(len(sim)); sim[r, r+s] = -np.inf
        nn[s:s+2048] = np.argpartition(-sim, K, axis=1)[:, :K]
    nn_all[f] = nn; agree[f] = (code[nn] == code[:, None]).mean(1)
    print(f"\n### {f}: where the {K} neighbours fall (row = query phase)")
    print(pd.DataFrame([[(code[nn[code == i]] == j).mean() for j in range(7)] for i in range(7)], P, P).round(3))
    res = {}
    for o in ["raster", "random", "similarity_pca"]:
        v = []
        for seed in range(5):
            it = va.sample_items(lab, 400, seed=seed)
            g = code[va.order_items(it, o, X=X, n_cols=20, seed=seed)].reshape(20, 20)
            v.append(np.r_[(g[:, 1:] == g[:, :-1]).ravel(), (g[1:] == g[:-1]).ravel()].mean())
        res[o] = f"{np.mean(v):.3f} (min {min(v):.3f} max {max(v):.3f})"
    print("adjacent tiles with same phase, 5 seeds:", res)
    for o in ["raster", "random", "similarity_pca"]:
        if o == "similarity_pca" or f == "cnn_labelfree":
            gg.build_grid(meta, X, o)[0].save(out / f"{f}_{o}.png")
    if f == "cnn_labelfree":
        gg.build_grid(meta, X, "similarity_pca", stratified=False)[0].save(out / f"{f}_pca_uniform.png")
print("\nstratified seed0", pd.Series(lab[va.sample_items(lab, 400)]).value_counts().to_dict())
print("uniform seed0", pd.Series(lab[va.sample_items(lab, 400, stratified=False)]).value_counts().to_dict())
a, b = nn_all["cnn_all"], nn_all["cnn_labelfree"]
ov = np.array([len(np.intersect1d(x, y)) for x, y in zip(a, b)])
print("shared neighbours cnn_all/cnn_labelfree of 12:", ov.mean(), pd.Series(ov).groupby(lab).mean().round(2).to_dict())
print("### cells whose neighbours unanimously carry one other phase in every feature set")
votes = np.stack([np.stack([(code[nn] == j).sum(1) for j in range(7)], 1) for nn in nn_all.values()])
for thr in (12, 11, 10):
    m = (votes >= thr).all(0); m[np.arange(N), code] = False
    i, j = np.nonzero(m)
    print(thr, len(i), pd.Series([f"{P[code[x]]}->{P[y]}" for x, y in zip(i, j)]).value_counts().to_dict())
    print("   ", [(int(x), P[code[x]], P[y]) for x, y in zip(i, j)][:12])
print("### best rare-phase queries")
for p in ["Prophase", "Metaphase", "Anaphase", "Telophase"]:
    idx = np.flatnonzero(lab == p); m = np.mean([agree[f][idx] for f in agree], 0); q = idx[np.argsort(-m)[:3]]
    for x in q: print(p, int(x), {f: round(float(agree[f][x]), 2) for f in agree})
# contact sheet: up to 15 cells per phase, seeded, rows = phases
rows = np.concatenate([np.random.default_rng(0).choice(np.flatnonzero(lab == p), 15, replace=False) for p in P])
gg.compose_grid([va.ROOT / t for t in meta.thumb_path.to_numpy()[rows]], lab[rows], 15).save(out / "phases.png")
sheet = [Image.fromarray(np.vstack([np.hstack(list(raw[c][np.flatnonzero(lab == p)[:15]])) for p in P])) for c in raw]
for c, s in zip(raw, sheet): s.save(out / f"raw_{c}.png")
print("### DNA brightness, median per phase: raw sum, and minus each image's median border value")
d = raw["dna"].astype(np.float32); bg = np.median(d[:, ring], axis=1)
tot = pd.DataFrame({"raw": d.sum((1, 2)), "minus_bg": (d - bg[:, None, None]).sum((1, 2))}).groupby(lab).median()
print(tot.loc[P].round(0)); print("G2/G1 ratio", (tot.loc["G2"] / tot.loc["G1"]).round(3).to_dict())
share = pd.Series(lab[va.sample_items(lab, 400)]).value_counts().to_numpy()
print("expected same-phase adjacency by chance:", round(float((share * (share - 1)).sum() / (400 * 399)), 3))
print("### who retrieves cell 9623 in a top-12 list")
for f, nn in nn_all.items():
    w = np.flatnonzero((nn == 9623).any(1)); print(f, [(int(i), lab[i]) for i in w if lab[i] in P[3:]], "of", len(w))
    print("   its own neighbours:", pd.Series(lab[nn[9623]]).value_counts().to_dict())
