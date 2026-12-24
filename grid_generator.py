"""Compose cell thumbnails into a grid image; also the native command-line explorer.

Example:
    python grid_generator.py --feature cnn_labelfree --order similarity_pca --n 400
    python grid_generator.py --feature cnn_labelfree --order similarity_to_query --query 123
    python grid_generator.py --feature cnn_labelfree --eval   # also saves docs/evals/precision_<feature>_k<k>.csv
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import visual_analysis as va

TILE = 64     # thumbnail size in pixels
GAP = 2       # gap between tiles
STRIP = 5     # height of the phase-colour strip under each tile
HIGHLIGHT = (255, 255, 255)
QUERY = (255, 0, 0)


def compose_grid(thumb_paths, phases=None, n_cols=20, highlight=(), query_pos=None, tile=TILE):
    """Return a PIL grid. `highlight` and `query_pos` are positions in `thumb_paths`."""
    n_rows = max(1, -(-len(thumb_paths) // n_cols))
    cell = tile + GAP
    canvas = Image.new("RGB", (n_cols * cell + GAP, n_rows * cell + GAP), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    highlight = set(highlight)
    for pos, path in enumerate(thumb_paths):
        x, y = GAP + (pos % n_cols) * cell, GAP + (pos // n_cols) * cell
        canvas.paste(Image.open(path).convert("RGB").resize((tile, tile)), (x, y))
        if phases is not None:
            draw.rectangle([x, y + tile - STRIP, x + tile - 1, y + tile - 1],
                           fill=va.PHASE_COLOURS.get(phases[pos], (128, 128, 128)))
        if pos == query_pos:
            draw.rectangle([x, y, x + tile - 1, y + tile - 1], outline=QUERY, width=3)
        elif pos in highlight:
            draw.rectangle([x, y, x + tile - 1, y + tile - 1], outline=HIGHLIGHT, width=2)
    return canvas


def position_at(x, y, n_cols, n_items, tile=TILE):
    """Map a pixel coordinate on the grid back to a tile position (None outside the tiles)."""
    cell = tile + GAP
    col, row = (x - GAP) // cell, (y - GAP) // cell
    if x < GAP or y < GAP or col >= n_cols:
        return None
    pos = int(row * n_cols + col)
    return pos if pos < n_items else None


def build_grid(meta, X, order="raster", n=400, n_cols=20, seed=0, query=None,
               k=12, stratified=True):
    """Sample, arrange and draw a grid.

    The grid holds the sampled cells plus, if a query is given, the query and its k
    nearest neighbours over the whole dataset (appended if the sample missed them).
    Returns (image, row indices in grid order, neighbour rows).
    """
    items = va.sample_items(meta["phase"].to_numpy(), n, seed=seed, stratified=stratified)
    neighbours = np.array([], dtype=int)
    must_show = np.array([], dtype=int)
    if query is not None:
        neighbours, _ = va.top_k(X, query, k=k)
        must_show = np.concatenate([[query], neighbours])
    if order == "similarity_to_query":
        rows = va.order_items(np.union1d(items, must_show), order, X=X, query=query)
    else:
        # Arrange the sample alone so selecting a query never reshuffles the grid,
        # then append the query/neighbours that the sample missed.
        rows = va.order_items(items, order, X=X, n_cols=n_cols, seed=seed)
        rows = np.concatenate([rows, must_show[~np.isin(must_show, rows)]])
    where = {r: i for i, r in enumerate(rows)}
    image = compose_grid(
        [va.ROOT / p for p in meta["thumb_path"].to_numpy()[rows]],
        phases=meta["phase"].to_numpy()[rows],
        n_cols=n_cols,
        highlight=[where[r] for r in neighbours],
        query_pos=where.get(query),
    )
    return image, rows, neighbours


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feature", default=va.DEFAULT_FEATURE, help=f"one of {va.available_features()}")
    ap.add_argument("--order", default="raster", choices=va.ORDERINGS)
    ap.add_argument("--n", type=int, default=400, help="cells in the grid")
    ap.add_argument("--cols", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--query", type=int, help="item_id to retrieve neighbours for")
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--no-stratify", action="store_true", help="sample cells uniformly instead of per phase")
    ap.add_argument("--eval", action="store_true", help="print per-phase precision@k and save it to docs/evals/")
    ap.add_argument("--out", type=Path, help="output PNG (default outputs/grid_<feature>_<order>.png)")
    args = ap.parse_args()

    for name, low in (("n", 2), ("cols", 1), ("seed", 0), ("k", 1)):
        if getattr(args, name) < low:
            ap.error(f"--{name} must be at least {low}")

    meta = va.load_metadata()
    if args.k >= len(meta):
        ap.error(f"--k must be below {len(meta)}, the number of cells")
    X = va.load_features(args.feature)
    assert len(X) == len(meta), "features and metadata.csv are out of sync; rerun extract_features.py"
    query = None
    if args.order == "similarity_to_query" and args.query is None:
        ap.error("--order similarity_to_query needs --query <item_id>")
    if args.query is not None:
        if not 0 <= args.query < len(meta):
            ap.error(f"--query must be an item_id between 0 and {len(meta) - 1}")
        query = args.query  # item_id == row index
    image, rows, neighbours = build_grid(meta, X, args.order, args.n, args.cols, args.seed,
                                         query, args.k, not args.no_stratify)
    out = args.out or va.ROOT / "outputs" / f"grid_{args.feature}_{args.order}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)
    print(f"Saved {len(rows)}-cell grid to {out}")
    if query is not None:
        print(f"Query item {args.query} ({meta.phase[query]}); nearest neighbours:")
        for r in neighbours:
            print(f"  item {meta.item_id[r]:>6}  {meta.phase[r]:<10} cos={float(X[r] @ X[query]):.3f}")
    if args.eval:
        table = va.precision_at_k(X, meta["phase"].to_numpy(), k=args.k)
        print(table.round(3).to_string())
        # docs/, not outputs/: outputs/ is git-ignored and these numbers feed REPORT.md
        csv = va.ROOT / "docs" / "evals" / f"precision_{args.feature}_k{args.k}.csv"
        csv.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(csv)
        print(f"Saved precision@{args.k} to {csv}")


if __name__ == "__main__":
    main()
