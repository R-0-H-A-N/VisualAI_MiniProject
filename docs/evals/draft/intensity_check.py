"""Is DNA brightness comparable between cells? Prints the numbers used in REPORT.md 6.3."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # project root
import numpy as np
from PIL import Image
import visual_analysis as va

meta = va.load_metadata()
lab = meta.phase.to_numpy()
peak = np.array([np.asarray(Image.open(va.ROOT / p)).max() for p in meta.dna_path])
print(f"brightest DNA pixel per image: min {peak.min()}, median {np.median(peak):.0f}, max {peak.max()}")
F = np.load(va.FEATURES_DIR / "nuclear_morphology.npy")
for i, name in enumerate(["nucleus area", "summed intensity", "mean intensity"]):
    print(f"G2/G1 median ratio, {name}: {np.median(F[lab == 'G2', i]) / np.median(F[lab == 'G1', i]):.2f}")
