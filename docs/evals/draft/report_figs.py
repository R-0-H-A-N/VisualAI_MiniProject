"""Make REPORT.md Figures 2, 3 and 5 (docs/images/report_*.png)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # project root
from PIL import Image
import grid_generator as gg
import visual_analysis as va

IMAGES = va.ROOT / "docs/images"
meta = va.load_metadata()
lab = meta.phase.to_numpy()

# Figure 2: readable crops of the full app screenshots
Image.open(IMAGES / "gradio_query.png").crop((138, 893, 1210, 1527)).save(IMAGES / "report_gradio.png")
Image.open(IMAGES / "streamlit_query.png").crop((560, 1962, 1916, 2735)).save(IMAGES / "report_streamlit.png")

# Figure 3: the same 400 cells in random and PCA order
X = va.load_features("nuclear_morphology")
a, b = (gg.build_grid(meta, X, order)[0] for order in ("random", "similarity_pca"))
pair = Image.new("RGB", (a.width + b.width + 40, a.height), "white")
pair.paste(a, (0, 0))
pair.paste(b, (a.width + 40, 0))
pair.save(IMAGES / "report_random_vs_nuclear.png")

# Figure 5: the unusual cells discussed in section 5
ids = [9623, 18966, 26504, 2415, 4022, 8076, 22517]
gg.compose_grid([va.ROOT / meta.thumb_path[i] for i in ids], lab[ids], len(ids), tile=132).save(IMAGES / "report_unusual_cells.png")
