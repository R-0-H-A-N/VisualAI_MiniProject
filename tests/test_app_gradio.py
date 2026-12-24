"""Smoke checks for the Gradio app handlers on the real dataset (skipped if data/features missing)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gradio as gr

import app_gradio as app
import grid_generator as gg
import visual_analysis as va

pytestmark = pytest.mark.skipif(app.META is None or not va.available_features(),
                                reason="needs metadata.csv and features/*.npy")


def test_click_selects_tile_under_cursor():
    feat = va.available_features()[0]
    controls = [feat, "Similarity map (PCA 2-D layout)", 100, 10, 0, True, 5]
    image, rows, query, *_, layout = app.render(*controls, None)
    assert query is None and len(rows) == 100
    # Centre of tile at grid position 13 (row 1, col 3).
    cell = gg.TILE + gg.GAP
    x, y = gg.GAP + 3 * cell + cell // 2, gg.GAP + 1 * cell + cell // 2
    evt = gr.SelectData(None, {"index": [x, y], "value": None})
    image, rows2, query, details, channels, gallery, _, item_id = app.on_click(*controls, rows, layout, evt)
    assert query == item_id == rows[13]
    assert query in rows2 and len(gallery) == 5
    assert channels.width > 3 * 66 and f"item {query}" in details

    # Cells, Columns and Seed edited but not redrawn: same cell, and the grid stays put.
    edited = [feat, controls[1], 150, 12, 7, True, 5]
    _, rows3, query3, *_ = app.on_click(*edited, rows, layout, evt)
    assert query3 == query and rows3[:len(rows)] == rows


def test_blank_or_negative_seed_still_draws():
    for seed in (None, -1):
        _, rows, *_ = app.render(va.available_features()[0], "Random (seeded shuffle)", 100, 10, seed, True, 5, None)
        assert len(rows) == 100


def test_similarity_to_query_puts_query_first():
    feat = va.available_features()[0]
    controls = [feat, "Similarity to query (most similar first)", 100, 10, 0, False, 5]
    _, rows, query, *_ = app.on_item_id(*controls, None, 42)
    assert rows[0] == 42 == query


def test_bad_item_id_keeps_the_current_grid():
    controls = [va.available_features()[0], "Raster (dataset order)", 100, 10, 0, True, 5]
    for bad in (None, -1, len(app.META)):
        assert app.on_item_id(*controls, None, bad) == gr.skip()
