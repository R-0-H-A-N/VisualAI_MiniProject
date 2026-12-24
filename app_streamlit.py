"""Streamlit explorer for BBBC048 — a thin UI over visual_analysis.py and grid_generator.py.

Run:  streamlit run app_streamlit.py
"""

import numpy as np
import streamlit as st
from PIL import Image

import grid_generator as gg
import visual_analysis as va

ORDER_LABELS = {
    "raster": "Raster (dataset order)",
    "random": "Random shuffle",
    "similarity_pca": "Similarity map (PCA layout)",
    "similarity_to_query": "Most similar to selected cell",
}
CHANNELS = [("Brightfield", "brightfield_path"), ("DNA", "dna_path"), ("Darkfield", "darkfield_path")]

st.set_page_config(page_title="Visual Intelligence Studio", layout="wide")
st.title("Visual Intelligence Studio — BBBC048 Cell Cycle")


@st.cache_data
def load_meta():
    return va.load_metadata()


@st.cache_resource
def load_X(name, mtime):  # mtime in the key: a .npy rewritten by extract_features.py is reloaded
    return va.load_features(name)


@st.cache_data(show_spinner="Building grid…")
def grid(name, mtime, order, n, n_cols, seed, query, k, stratified):
    return gg.build_grid(load_meta(), load_X(name, mtime), order, n, n_cols, seed, query, k, stratified)


@st.cache_data(show_spinner="Computing precision@k over all cells…")
def precision(name, mtime, k):
    return va.precision_at_k(load_X(name, mtime), load_meta()["phase"].to_numpy(), k=k)


if not va.METADATA_CSV.exists():
    st.error("metadata.csv not found. Run `python prepare_dataset.py` first.")
    st.stop()
features = va.available_features()
if not features:
    st.error("No cached features in features/. Run `python extract_features.py` first.")
    st.stop()

meta = load_meta()
phases = meta["phase"].to_numpy()

# ---- sidebar ---------------------------------------------------------------
sb = st.sidebar
sb.header("View")
feat = sb.selectbox("Feature set", features, key="feature")
order = sb.selectbox("Arrangement", va.ORDERINGS, format_func=ORDER_LABELS.get, key="order")
n = sb.slider("Grid size (cells)", 50, 1500, 400, step=50, key="n")
n_cols = sb.slider("Columns", 5, 40, 20, key="cols")
seed = int(sb.number_input("Seed", 0, 10_000, 0, key="seed"))
stratified = sb.toggle("Stratified sampling (equal share per phase)", True, key="stratified")
k = sb.slider("Neighbours (k)", 1, 50, 12, key="k")

sb.header("Selected cell")
if "item_id" not in st.session_state:
    st.session_state["item_id"] = 0


def pick_random():
    pool = np.flatnonzero(phases == st.session_state["rand_phase"])
    st.session_state["item_id"] = int(np.random.default_rng().choice(pool))


# item_id == row index in metadata.csv
query = int(sb.number_input("item_id", 0, len(meta) - 1, step=1, key="item_id"))
sb.selectbox("Phase", [p for p in va.PHASES if p in set(phases)], key="rand_phase")
sb.button("Random cell from this phase", on_click=pick_random, key="random_cell")

# ---- features --------------------------------------------------------------
path = va.FEATURES_DIR / f"{feat}.npy"
try:
    mtime = path.stat().st_mtime
    X = load_X(feat, mtime)
except Exception as e:  # e.g. a file still being written by extract_features.py
    st.error(f"Could not load features/{feat}.npy ({e}). Re-run `python extract_features.py`.")
    st.stop()
if len(X) != len(meta):
    st.error(f"features/{feat}.npy has {len(X)} rows but metadata.csv has {len(meta)}; "
             "re-run `python extract_features.py`.")
    st.stop()

# ---- grid ------------------------------------------------------------------
image, rows, nbrs = grid(feat, mtime, order, n, n_cols, seed, query, k, stratified)
sims = X[nbrs] @ X[query]

legend = " ".join(
    f"<span style='background:rgb{va.PHASE_COLOURS[p]};color:#000;padding:2px 8px;"
    f"border-radius:4px;margin-right:4px;font-size:0.85em'>{p}</span>"
    for p in va.PHASES)
st.markdown(legend + "&nbsp; Red border = selected cell, white = its nearest neighbours.",
            unsafe_allow_html=True)
st.image(image, caption=f"{len(rows)} cells · {feat} · {ORDER_LABELS[order]}", width="stretch")
st.caption("Choose the query cell in the sidebar (item_id, or a random cell from a phase); "
           "Streamlit images are not clickable. The Gradio app supports clicking tiles.")

# ---- selected cell + neighbours -------------------------------------------
row = meta.iloc[query]
left, right = st.columns([2, 3], gap="large")
with left:
    st.subheader(f"Cell {row.item_id}")
    st.markdown(f"**cell_id** {row.cell_id} &nbsp; **phase** {row.phase}")
    for col, (label, field) in zip(st.columns(3), CHANNELS):
        raw = Image.open(va.ROOT / row[field]).resize((198, 198), Image.NEAREST)
        col.image(raw, caption=label, width="stretch")
with right:
    same = int((phases[nbrs] == row.phase).sum())
    st.subheader(f"Top-{len(nbrs)} neighbours")
    st.metric(f"Neighbours sharing phase {row.phase}", f"{same} / {len(nbrs)}")
    st.image([Image.open(va.ROOT / meta.thumb_path[r]) for r in nbrs],
             caption=[f"#{r} {phases[r]} cos {s:.3f}" for r, s in zip(nbrs, sims)], width=96)

# ---- evaluation ------------------------------------------------------------
with st.expander(f"Retrieval quality: precision@{k} for {feat}"):
    st.caption("Mean fraction of each cell's k nearest neighbours that share its phase, "
               "per phase, versus chance (the phase's share of the dataset).")
    key = (feat, mtime, k)
    if st.button("Compute precision@k", key="eval"):
        st.session_state.setdefault("prec", {})[key] = precision(feat, mtime, k)
    df = st.session_state.get("prec", {}).get(key)
    if df is not None:
        st.dataframe(df.round(4))  # 3 decimals would show Anaphase's chance (0.0005) as 0
        st.bar_chart(df[["precision_at_k", "chance"]], stack=False, sort=False)
