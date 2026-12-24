"""Synthetic-data checks for the shared core (no dataset needed)."""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import grid_generator as gg
import prepare_dataset
import visual_analysis as va


def blobs(n_per=50, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(3, dim)) * 5
    X = np.concatenate([c + rng.normal(size=(n_per, dim)) for c in centres])
    labels = np.repeat(["G1", "S", "Anaphase"], n_per)
    return va.normalise(X), labels


def test_normalise_unit_rows():
    X, _ = blobs()
    assert np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-5)


def test_top_k_excludes_self_and_sorted():
    X, labels = blobs()
    idx, sims = va.top_k(X, 0, k=5)
    assert 0 not in idx and len(idx) == 5
    assert np.all(np.diff(sims) <= 1e-7)
    assert np.all(labels[idx] == labels[0])  # well-separated blobs


def test_top_k_brute_force_agrees():
    X, _ = blobs(seed=3)
    sims = X @ X[7]
    sims[7] = -np.inf
    idx, _ = va.top_k(X, 7, k=10)
    assert set(idx) == set(np.argsort(-sims)[:10])


def test_orderings_are_permutations():
    X, _ = blobs()
    items = np.arange(10, 90)
    for m in va.ORDERINGS:
        out = va.order_items(items, m, X=X, n_cols=8, query=20)
        assert sorted(out) == list(items), m
    assert va.order_items(items, "similarity_to_query", X=X, query=20)[0] == 20


def test_stratified_sampling_balances_rare_class():
    labels = np.array(["G1"] * 1000 + ["Anaphase"] * 10)
    s = va.sample_items(labels, 100, stratified=True)
    assert len(s) == 100 and len(set(s)) == 100
    assert (labels[s] == "Anaphase").sum() == 10


def test_precision_at_k_separable_and_chance():
    X, labels = blobs()
    p = va.precision_at_k(X, labels, k=5, chunk=7)  # small chunk exercises the loop
    assert np.allclose(p["precision_at_k"], 1.0)
    assert np.allclose(p["chance"].sum(), 1.0)


def test_grid_shape_and_click_mapping(tmp_path):
    paths = []
    for i in range(7):
        p = tmp_path / f"{i}.png"
        Image.new("RGB", (30, 30), (i * 30, 0, 0)).save(p)
        paths.append(p)
    img = gg.compose_grid(paths, phases=["G1"] * 7, n_cols=3, highlight=[1], query_pos=0)
    cell = gg.TILE + gg.GAP
    assert img.size == (3 * cell + gg.GAP, 3 * cell + gg.GAP)
    assert gg.position_at(gg.GAP + 1, gg.GAP + 1, 3, 7) == 0
    assert gg.position_at(gg.GAP + cell + 5, gg.GAP + 2 * cell + 5, 3, 7) is None  # empty slot 7
    assert gg.position_at(gg.GAP + 2 * cell + 5, gg.GAP + cell + 5, 3, 7) == 5
    assert gg.position_at(0, 0, 3, 7) is None


def test_selecting_query_keeps_grid_layout(tmp_path):
    import pandas as pd
    X, labels = blobs(n_per=40)
    thumbs = []
    for i in range(len(X)):
        p = tmp_path / f"{i}.png"
        Image.new("RGB", (8, 8)).save(p)
        thumbs.append(str(p))
    meta = pd.DataFrame({"phase": labels, "thumb_path": thumbs})
    for order in ["raster", "random", "similarity_pca"]:
        _, before, _ = gg.build_grid(meta, X, order, n=30, n_cols=6, seed=1)
        _, after, nb = gg.build_grid(meta, X, order, n=30, n_cols=6, seed=1, query=int(before[7]), k=5)
        assert list(after[:len(before)]) == list(before), order  # clicked grid does not reshuffle
        assert set(nb) <= set(after)
    _, rows, _ = gg.build_grid(meta, X, "similarity_to_query", n=30, n_cols=6, query=3, k=5)
    assert rows[0] == 3


def test_extract_skips_when_images_exist_without_raw_zips(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_dataset, "OUTER_ZIP", tmp_path / "missing_outer.zip")
    monkeypatch.setattr(prepare_dataset, "INNER_ZIP", tmp_path / "missing_inner.zip")
    monkeypatch.setattr(prepare_dataset, "IMAGE_ROOT", tmp_path)
    prepare_dataset.extract()  # must not try to open the missing zips


@pytest.mark.parametrize("option, value", [("--n", "1"), ("--cols", "0"), ("--seed", "-1"), ("--k", "0")])
def test_cli_rejects_out_of_range_numbers(option, value, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["grid_generator.py", option, value])
    with pytest.raises(SystemExit):
        gg.main()
    assert f"{option} must be at least" in capsys.readouterr().err
