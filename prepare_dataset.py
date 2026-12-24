"""Download BBBC048, extract the cell images, write metadata.csv and thumbnails.

BBBC048v1.zip (1.5 GB) bundles several archives; only CellCycle.zip (~180 MB)
holds the images. Layout inside it:
    CellCycle/<Phase>/<cell_id>_Ch3.ome.jpg   brightfield      (66x66, 8-bit)
    CellCycle/<Phase>/<cell_id>_Ch4.ome.jpg   DNA stain (PI)
    CellCycle/<Phase>/<cell_id>_Ch6.ome.jpg   darkfield / scatter
(channel roles identified by inspecting the images; the archive does not name them)

Usage:
    python prepare_dataset.py  # download (resumable) + extract + index
    python prepare_dataset.py --skip-download
"""
import argparse
import shutil
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from PIL import Image

import visual_analysis as va

URL = "https://data.broadinstitute.org/bbbc/BBBC048/BBBC048v1.zip"
RAW = va.DATA_DIR / "raw"
OUTER_ZIP = RAW / "BBBC048v1.zip"
INNER_ZIP = RAW / "CellCycle.zip"
IMAGE_ROOT = va.DATA_DIR / "BBBC048" / "CellCycle"
THUMBS = va.DATA_DIR / "thumbs"
CHANNELS = {"brightfield": "Ch3", "dna": "Ch4", "darkfield": "Ch6"}
SIZE = (66, 66)
EXPECTED_CELLS = 32266


def download(url=URL, dest=OUTER_ZIP, attempts=10):
    """Resumable download; the BBBC server often resets long connections."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(attempts):
        have = dest.stat().st_size if dest.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(dest, "ab" if have else "wb") as f:
                if r.status == 206:  # "bytes start-end/total"
                    total = int(r.headers["Content-Range"].rsplit("/", 1)[1])
                else:  # server ignored Range: start again
                    f.truncate(0)
                    total = int(r.headers.get("Content-Length", -1))
                shutil.copyfileobj(r, f, 1 << 20)
            # A dropped connection can end the read quietly, so check the size ourselves.
            if dest.stat().st_size == total or (total < 0 and zipfile.is_zipfile(dest)):
                return
            print(f"download incomplete ({dest.stat().st_size} of {total} bytes); resuming")
        except urllib.error.HTTPError as e:
            if e.code == 416:  # we asked for bytes past the end of the file
                if zipfile.is_zipfile(dest):
                    return  # already complete
                dest.unlink()  # corrupt: start over
            print(f"download interrupted ({e}); resuming")
        except (OSError, TimeoutError) as e:
            print(f"download interrupted ({e}); resuming")
    raise RuntimeError(f"could not download {url}; fetch it manually into {dest}")


def extract():
    """Extract via temp locations and rename on success, so an interrupted run
    never leaves a half-written state that later runs would mistake for complete."""
    if IMAGE_ROOT.exists():  # already extracted; data/raw may have been deleted to save space
        return
    if not INNER_ZIP.exists():
        tmp = RAW / "tmp_extract"
        shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(OUTER_ZIP) as z:
            z.extract("CellCycle.zip", tmp)
        (tmp / "CellCycle.zip").replace(INNER_ZIP)
        tmp.rmdir()
    tmp = IMAGE_ROOT.parent / "tmp_extract"
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(INNER_ZIP) as z:
        z.extractall(tmp)
    (tmp / "CellCycle").replace(IMAGE_ROOT)
    shutil.rmtree(tmp)


def load_cell(row):
    """Return the three channels of one cell as uint8 arrays keyed by channel name."""
    return {name: np.asarray(Image.open(va.ROOT / row[f"{name}_path"])) for name in CHANNELS}


def thumbnail(ch):
    """Brightfield in grey with the DNA stain overlaid in magenta."""
    bf = ch["brightfield"].astype(np.float32) * 0.8
    dna = ch["dna"].astype(np.float32)
    rgb = np.stack([np.maximum(bf, dna), bf, np.maximum(bf, dna)], axis=-1)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def build_metadata():
    rows = []
    for phase_index, phase in enumerate(va.PHASES):
        folder = IMAGE_ROOT / phase
        for cell_id in sorted({int(p.name.split("_")[0]) for p in folder.glob("*_Ch3.ome.jpg")}):
            row = {"cell_id": cell_id, "phase": phase, "phase_index": phase_index}
            for name, ch in CHANNELS.items():
                path = folder / f"{cell_id}_{ch}.ome.jpg"
                if not path.exists():
                    raise FileNotFoundError(path)
                row[f"{name}_path"] = path.relative_to(va.ROOT).as_posix()
            rows.append(row)
    meta = pd.DataFrame(rows).sort_values("cell_id", ignore_index=True)
    assert meta["cell_id"].is_unique, "a cell id appears in two phase folders"
    if len(meta) != EXPECTED_CELLS:
        raise SystemExit(f"found {len(meta)} cells, expected {EXPECTED_CELLS}: delete {IMAGE_ROOT} and rerun")
    meta.insert(0, "item_id", np.arange(len(meta)))  # stable id = row in every feature file
    meta["thumb_path"] = [f"data/thumbs/{i}.png" for i in meta["item_id"]]
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()
    if not args.skip_download and not INNER_ZIP.exists() and not IMAGE_ROOT.exists():
        download()
    extract()
    meta = build_metadata()
    THUMBS.mkdir(parents=True, exist_ok=True)
    for _, row in meta.iterrows():
        ch = load_cell(row)
        for name, a in ch.items():
            if a.shape != SIZE or a.dtype != np.uint8:
                raise ValueError(f"cell {row.cell_id} {name}: unexpected {a.shape} {a.dtype}")
        thumbnail(ch).save(va.ROOT / row["thumb_path"])
    meta.to_csv(va.METADATA_CSV, index=False)
    print(f"Wrote {va.METADATA_CSV.name}: {len(meta)} cells")
    print(meta["phase"].value_counts().reindex(va.PHASES).to_string())


if __name__ == "__main__":
    main()
