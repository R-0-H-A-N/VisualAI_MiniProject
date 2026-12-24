"""Gradio explorer for BBBC048: a thin UI over visual_analysis.py and grid_generator.py.

Run:  python app_gradio.py
Click a tile in the grid (or type an item_id) to make it the query cell.
"""
import gradio as gr
from PIL import Image

import grid_generator as gg
import visual_analysis as va

TITLE = "Visual Intelligence Studio — BBBC048 Cell Cycle"
ORDER_LABELS = {
    "Raster (dataset order)": "raster",
    "Random (seeded shuffle)": "random",
    "Similarity map (PCA 2-D layout)": "similarity_pca",
    "Similarity to query (most similar first)": "similarity_to_query",
}
CHANNELS = [("brightfield_path", "Brightfield"), ("dna_path", "DNA"), ("darkfield_path", "Darkfield")]
ZOOM = 4  # raw crops are 66x66; enlarge with nearest-neighbour so pixels stay crisp

_features = {}  # feature name -> normalised matrix; switching back is instant
_evals = {}     # (feature, k) -> precision@k table


def _load_meta():
    try:
        return va.load_metadata(), None
    except FileNotFoundError:
        return None, "**metadata.csv not found.** Run `python prepare_dataset.py` first."


META, META_ERROR = _load_meta()
counts = META["phase"].value_counts().to_dict() if META is not None else {}


def features(name):
    if name not in _features:
        X = va.load_features(name)
        if len(X) != len(META):
            raise gr.Error(f"features/{name}.npy has {len(X)} rows but metadata.csv has {len(META)}; "
                           "rerun extract_features.py")
        _features[name] = X
    return _features[name]


def legend_html():
    chips = "".join(
        f'<span style="display:inline-flex;align-items:center;margin:0 14px 4px 0">'
        f'<span style="width:22px;height:8px;background:rgb{c};margin-right:6px;border-radius:2px"></span>'
        f'{p} <span style="opacity:.6;margin-left:4px">({counts.get(p, 0):,})</span></span>'
        for p, c in va.PHASE_COLOURS.items()
    )
    note = ('<span style="opacity:.75">Strip under each tile = phase. '
            '<b style="color:red">Red</b> outline = query, <b>white</b> outline = nearest neighbours.</span>')
    return f"<div>{chips}</div><div>{note}</div>"


def channel_strip(row):
    """The three raw channels of one cell side by side, enlarged."""
    tiles = [Image.open(va.ROOT / META[col][row]).convert("L") for col, _ in CHANNELS]
    size = tiles[0].width * ZOOM
    out = Image.new("L", (size * 3 + 8, size), 0)
    for i, t in enumerate(tiles):
        out.paste(t.resize((size, size), Image.NEAREST), (i * (size + 4), 0))
    return out


def render(feature, order_label, n, n_cols, seed, stratified, k, query):
    """Build the grid and the query panel. Returns values for all output components."""
    if not feature:
        raise gr.Error("No feature files found. Run `python extract_features.py` first.")
    X = features(feature)
    order = ORDER_LABELS[order_label]
    if order == "similarity_to_query" and query is None:
        gr.Info("Pick a query cell first (click a tile or type an item_id); showing raster order meanwhile.")
        order = "raster"
    n, n_cols, k = int(n), int(n_cols), int(k)
    seed = max(0, int(seed or 0))  # the box can be blank or negative
    layout = (n, n_cols, seed)
    image, rows, neighbours = gg.build_grid(META, X, order, n, n_cols, seed, query, k, stratified)
    if query is None:
        return image, rows.tolist(), None, "*No query selected — click a tile in the grid.*", None, [], layout
    sims = X[neighbours] @ X[query]
    r = META.iloc[query]
    details = (f"### Query: item {r.item_id}\n"
               f"**cell_id** {r.cell_id} &nbsp;·&nbsp; **phase** {r.phase} &nbsp;·&nbsp; "
               f"**feature** `{feature}`\n\nChannels: Brightfield | DNA | Darkfield")
    gallery = [(str(va.ROOT / META.thumb_path[j]), f"#{META.item_id[j]} {META.phase[j]} {s:.2f}")
               for j, s in zip(neighbours, sims)]
    return image, rows.tolist(), query, details, channel_strip(query), gallery, layout


# n, n_cols and seed can be edited without a redraw, so selecting a cell uses the `layout` that
# drew the grid on screen: otherwise a click maps to the wrong tile or reshuffles the grid.
def on_click(feature, order_label, n, n_cols, seed, stratified, k, rows, layout, evt: gr.SelectData):
    n, n_cols, seed = layout or (n, n_cols, seed)
    # Gradio reports natural-image pixels, or None for clicks in the letterbox margin.
    pos = evt.index and gg.position_at(int(evt.index[0]), int(evt.index[1]), int(n_cols), len(rows or []))
    if pos is None:
        gr.Warning("No cell there — click on a tile.")
        return gr.skip()  # raising would blank the grid
    query = int(rows[pos])
    return (*render(feature, order_label, n, n_cols, seed, stratified, k, query), query)


def on_item_id(feature, order_label, n, n_cols, seed, stratified, k, layout, item_id):
    n, n_cols, seed = layout or (n, n_cols, seed)
    if item_id is None or not 0 <= int(item_id) < len(META):
        gr.Warning(f"item_id must be between 0 and {len(META) - 1}")
        return gr.skip()  # raising would blank the grid
    # item_id == row index in metadata.csv
    return render(feature, order_label, n, n_cols, seed, stratified, k, int(item_id))


def evaluate(feature, k):
    if not feature:
        raise gr.Error("No feature files found. Run `python extract_features.py` first.")
    key = (feature, int(k))
    if key not in _evals:
        df = va.precision_at_k(features(feature), META["phase"].to_numpy(), k=int(k))
        df["lift_over_chance"] = df["precision_at_k"] / df["chance"]
        # float32 would display as 0.8130000233; 4 decimals keep Anaphase's chance (0.0005) above zero
        _evals[key] = df.astype({"precision_at_k": float}).round(4).reset_index()
    return _evals[key]


with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(f"# {TITLE}\nExplore 32k single Jurkat cells imaged in brightfield, DNA and darkfield. "
                "Arrange a sample of cells by visual similarity, click any cell to retrieve its nearest "
                "neighbours, and measure how well each feature set separates the cell-cycle phases.")
    feats = va.available_features()
    if META_ERROR or not feats:
        gr.Markdown("## Setup needed\n" + (META_ERROR or
                    "**No feature files in `features/`.** Run `python extract_features.py` first."))
    else:
        rows_state, query_state, layout_state = gr.State([]), gr.State(None), gr.State(None)
        with gr.Row():
            with gr.Column(scale=1, min_width=260):
                feature = gr.Dropdown(feats, value=feats[0], label="Feature set")
                order = gr.Dropdown(list(ORDER_LABELS), value="Similarity map (PCA 2-D layout)", label="Arrangement")
                n = gr.Slider(100, 1000, value=400, step=50, label="Cells in grid")
                n_cols = gr.Slider(10, 40, value=20, step=1, label="Columns")
                seed = gr.Number(0, precision=0, label="Seed")
                stratified = gr.Checkbox(True, label="Stratified sampling (equal share per phase)")
                k = gr.Slider(4, 30, value=12, step=1, label="k neighbours")
                draw = gr.Button("Draw grid", variant="primary")
                with gr.Row():
                    item_id = gr.Number(None, precision=0, label="Query item_id", scale=2)
                    go = gr.Button("Find", scale=1)
                clear = gr.Button("Clear query")
            with gr.Column(scale=3):
                gr.HTML(legend_html())
                grid = gr.Image(label="Grid — click a cell to query it", type="pil", format="png",
                                interactive=False, buttons=["download", "fullscreen"])
        with gr.Row():
            with gr.Column(scale=1):
                details = gr.Markdown("*No query selected — click a tile in the grid.*")
                channels = gr.Image(label="Raw channels", type="pil", format="png", interactive=False)
            with gr.Column(scale=2):
                gallery = gr.Gallery(label="Most similar cells (item_id, phase, cosine similarity)",
                                     columns=4, height="auto", object_fit="contain")
        with gr.Accordion("Evaluate: precision@k per phase", open=False):
            gr.Markdown("Fraction of each cell's k nearest neighbours sharing its phase, versus the chance "
                        "level (class prior). Takes a few seconds for 32k cells; cached per feature and k.")
            eval_btn = gr.Button("Evaluate current feature")
            eval_table = gr.Dataframe(interactive=False)

        controls = [feature, order, n, n_cols, seed, stratified, k]
        outputs = [grid, rows_state, query_state, details, channels, gallery, layout_state]
        redraw = dict(fn=render, inputs=controls + [query_state], outputs=outputs)
        draw.click(**redraw)
        reset = dict(fn=lambda *a: (*render(*a, None), None), inputs=controls, outputs=outputs + [item_id])
        demo.load(**reset)  # also empties item_id, which would otherwise start at 0
        for c in (feature, order, stratified):
            c.change(**redraw)
        for c in (n, n_cols, k):
            c.release(**redraw)
        grid.select(on_click, controls + [rows_state, layout_state], outputs + [item_id])
        go.click(on_item_id, controls + [layout_state, item_id], outputs)
        item_id.submit(on_item_id, controls + [layout_state, item_id], outputs)
        clear.click(**reset)
        eval_btn.click(evaluate, [feature, k], eval_table)


if __name__ == "__main__":
    demo.launch()
