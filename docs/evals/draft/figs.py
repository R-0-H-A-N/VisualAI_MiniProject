import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # project root
import numpy as np, shutil
from PIL import Image
import visual_analysis as va, grid_generator as gg
src = va.ROOT / "outputs/draft"; dst = va.ROOT / "docs/images/draft"
def pair(a, b, name):
    A, B = Image.open(src / a), Image.open(src / b)
    c = Image.new("RGB", (A.width + B.width + 40, max(A.height, B.height)), "white")
    c.paste(A, (0, 0)); c.paste(B, (A.width + 40, 0)); c.save(dst / name)
pair("cnn_labelfree_random.png", "cnn_labelfree_similarity_pca.png", "arrangement_random_vs_pca.png")
pair("cnn_all_similarity_pca.png", "nuclear_morphology_similarity_pca.png", "features_cnn_all_vs_nuclear.png")
for a, b in [("phases.png", "phases.png"), ("query_26504.png", "query_anaphase_26504.png"), ("query_19664.png", "query_metaphase_19664.png"), ("cnn_labelfree_pca_uniform.png", "uniform_sampling.png")]:
    shutil.copy(src / a, dst / b)
meta = va.load_metadata(); lab = meta.phase.to_numpy()
ids = [9623, 18966, 26504, 2415, 13071, 16927, 13681, 4022, 8076, 22517]
gg.compose_grid([va.ROOT / meta.thumb_path[i] for i in ids], lab[ids], 10, tile=132).save(dst / "anomalies.png")
print([(i, lab[i]) for i in ids])
for f in va.available_features():
    X = va.load_features(f); Z = X[va.sample_items(lab, 400)]; s = np.linalg.svd(Z - Z.mean(0), compute_uv=False)**2
    print(f, "PC1+PC2 variance share", round(float(s[:2].sum() / s.sum()), 3))
