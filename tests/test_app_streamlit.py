"""Smoke test for the Streamlit app (needs metadata.csv, thumbnails and at least one features/*.npy)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import visual_analysis as va

pytestmark = pytest.mark.skipif(
    not va.METADATA_CSV.exists() or not va.available_features(), reason="dataset/features not prepared")


def test_app_runs_and_reacts():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app_streamlit.py")).run(timeout=120)
    assert not at.exception

    at.selectbox(key="feature").set_value(va.available_features()[0])
    at.selectbox(key="order").set_value("similarity_to_query")
    anaphase = int(va.load_metadata().query("phase == 'Anaphase'").item_id.iloc[0])
    at.number_input(key="item_id").set_value(anaphase)
    at.run(timeout=120)
    assert not at.exception
    assert any("Anaphase" in m.value for m in at.markdown)

    at.selectbox(key="rand_phase").set_value("Telophase")
    at.button(key="random_cell").click()
    at.run(timeout=120)
    assert not at.exception
    assert va.load_metadata().phase[at.number_input(key="item_id").value] == "Telophase"

    at.button(key="eval").click()
    at.run(timeout=300)
    assert not at.exception
    assert len(at.dataframe) == 1
