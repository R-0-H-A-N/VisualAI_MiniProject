# Visual Intelligence Studio: Cell-Cycle Explorer (BBBC048)

An interactive grid explorer for **32,266 single Jurkat cells** imaged by
imaging flow cytometry. Each cell is shown as a thumbnail, described by several
feature sets (intensity histograms, nuclear morphology, HOG, ResNet18
embeddings), compared by cosine similarity and arranged in raster, random or
similarity-based grids. You can select a cell to retrieve its nearest
neighbours. The central question is how much of the cell-cycle phase can be
recovered from **label-free** channels (brightfield and darkfield) alone,
compared with features that also use the DNA stain from which the G1/S/G2
labels were derived.

Visual AI Mini Project: Visual Intelligence Studio (Option B: interdisciplinary / microscopy).

|                |                                                              |
| -------------- | ------------------------------------------------------------ |
| Student        | Rohan Kalia                                                  |
| Student ID     | 0206                                                         |
| Course         | Visual AI                                                    |
| Showcase video | [https://youtu.be/K6T4ojnNxn4](https://youtu.be/K6T4ojnNxn4) |
| GitHub         | [https://github.com/R-0-H-A-N/VisualAI_MiniProject](https://github.com/R-0-H-A-N/VisualAI_MiniProject) |
| Report         | [REPORT.md](REPORT.md)                                       |

## Screenshots

![Gradio app with a query cell and its neighbours](docs/images/gradio_query.png)

*Gradio app: cell 26504 selected (red), with its 12 nearest neighbours (white in the grid, listed below it). Features:* `cnn_all`*.*

![Streamlit app with a selected cell and its neighbours](docs/images/streamlit_query.png)

*Streamlit app: cell 9623 selected, with its three raw channels and 12 nearest neighbours. Features:* `cnn_all`*.*

![Grid saved by the command-line tool](docs/images/cli_grid.png)

*Command line: 400 cells saved by* `python grid_generator.py --feature cnn_labelfree --order similarity_pca`*.*

![Random and PCA arrangements of the same cells](docs/images/draft/arrangement_random_vs_pca.png)

*Arrangements: the same 400 cells in random order (left) and in* `cnn_labelfree` *PCA order (right).*

![Gradio evaluation panel](docs/images/gradio_evaluate.png)

*Gradio app, Evaluate panel: precision@12 per phase next to chance, for* `cnn_labelfree`*.*

Cell images are adapted from [BBBC048](https://bbbc.broadinstitute.org/BBBC048) (Andrew Filby, Newcastle University), CC BY-NC-SA 3.0.

## Dataset

| | |
|---|---|
| Name | BBBC048 v1, "Cell Cycle Jurkat cells" (Broad Bioimage Benchmark Collection) |
| Source | https://bbbc.broadinstitute.org/BBBC048 |
| Download | https://data.broadinstitute.org/bbbc/BBBC048/BBBC048v1.zip (1.5 GB) |
| Subset used | Only `CellCycle.zip` (~180 MB) from inside the zip. The other bundled archives (scRNA, predictions, evaluation scripts, video) are not used. |
| Items | 32,266 cells. Each cell has three 66x66 8-bit greyscale JPEGs: `Ch3` brightfield, `Ch4` DNA stain (propidium iodide), `Ch6` darkfield / side scatter. The per-cell `*_merged.jpg` files are ignored. |
| Labels | G1 14,333 · S 8,616 · G2 8,601 · Prophase 606 · Metaphase 68 · Anaphase 15 · Telophase 27 |
| Acquisition | ImageStream imaging flow cytometer. Cells were fixed and stained with PI (DNA) and an MPM2 antibody. |

The archive does not name its channels. The brightfield, DNA and darkfield
roles above were **inferred by inspecting the images**.

The classes are heavily imbalanced: G1/S/G2 make up 97.8% of the cells and
only 15 are in anaphase. Grids therefore use stratified sampling (an equal
share per phase where possible). Retrieval is evaluated per phase against the
chance level.

**Download.** `python prepare_dataset.py` downloads the zip (the download is
resumable), extracts only `CellCycle.zip`, and writes `metadata.csv` and
`data/thumbs/`. [data/README.md](data/README.md) covers manual download and
explains what is stored where.

**Licence and attribution.** Images and ground truth by Andrew Filby
(Newcastle University Flow Cytometry Core Facility), licensed under
[CC BY-NC-SA 3.0 Unported](https://creativecommons.org/licenses/by-nc-sa/3.0/).
The raw data is **not** committed to this repository, because of its size and
to respect the licence. `metadata.csv` (paths and labels only) is committed.

> We used image set BBBC048 Eulenberg et al. 2017, available from the Broad
> Bioimage Benchmark Collection [Ljosa et al., Nature Methods, 2012].

- Eulenberg P., Köhler N., Blasi T. et al. Reconstructing cell cycle and disease progression using deep learning. *Nat Commun* 8, 463 (2017). https://doi.org/10.1038/s41467-017-00623-3
- Ljosa V., Sokolnicki K.L., Carpenter A.E. Annotated high-throughput microscopy image sets for validation. *Nature Methods* 9, 637 (2012). https://doi.org/10.1038/nmeth.2083

The ImageNet-pretrained ResNet18 weights (torchvision) download to the torch
cache the first time you run feature extraction.

## Setup

Requires Python 3.12. The pinned dependencies are in
[requirements.txt](requirements.txt): numpy, pandas, pillow, scikit-image,
torch, torchvision, gradio, streamlit and pytest.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python prepare_dataset.py   # download + extract + metadata.csv + thumbnails
python extract_features.py  # writes features/*.npy (cached; skipped if present)
python -m pytest -q                  # core tests + app smoke tests
```

`python extract_features.py --limit 200` runs a quick dry run that writes
nothing. `--only cnn_labelfree --force` rebuilds a single feature set. The CNN
sets use Apple MPS or CUDA if available, and the CPU otherwise.

## Running

**Native Python (command line).** This writes PNG grids to `outputs/`. With `--eval` it also saves the
per-phase precision@k table as `docs/evals/precision_<feature>_k<k>.csv`
(kept out of `outputs/` so the numbers are versioned with the report).

```bash
python grid_generator.py --feature cnn_labelfree --order similarity_pca --n 400
python grid_generator.py --feature cnn_labelfree --order similarity_to_query --query 123
python grid_generator.py --feature cnn_labelfree --eval  # per-phase precision@k vs chance, saved to docs/evals/
python grid_generator.py --help                          # all options (--order raster|random, --k, --seed, --no-stratify, --out)
```

In the grid, a colour strip under each tile shows its phase. The query has a
red border and its nearest neighbours have white borders. `--query` takes an
`item_id`, which is the row in `metadata.csv`.

**Gradio**

```bash
python app_gradio.py  # http://127.0.0.1:7860
```

**Streamlit**

```bash
streamlit run app_streamlit.py  # http://localhost:8501
```

Both apps read the same `metadata.csv`, `features/*.npy` and
`visual_analysis.py` core. You can choose a feature set and an arrangement,
select a cell to see its raw channels and nearest neighbours, and compute
per-phase precision@k. In Gradio you click a tile; in Streamlit you enter an
`item_id` or pick a random cell from a phase (Streamlit images are not clickable).

## Method

**Visual representation.** Each thumbnail shows brightfield in grey with the
DNA stain overlaid in magenta, so you can see cell shape and nuclear state
together.

**Features** (`extract_features.py` writes `features/<name>.npy`; row *i* is `item_id` *i*):

| Feature set | Channels | Dim | Description |
|---|---|---|---|
| `intensity_hist` | all three | 96 | 32-bin intensity histogram per channel |
| `nuclear_morphology` | DNA | 9 | Otsu mask of the largest region: area, integrated/mean/max intensity, eccentricity, solidity, major/minor axis length, region count |
| `hog_labelfree` | brightfield + darkfield | 1800 | Histogram of oriented gradients |
| `cnn_all` | all three | 1536 | ImageNet ResNet18 (fc removed), 512-d per channel, concatenated |
| `cnn_labelfree` | brightfield + darkfield | 1024 | As above, without the DNA channel |

The G1/S/G2 labels come from DNA content, so any feature set that uses the DNA
channel may have an advantage on them. The `*_labelfree` sets exclude that
channel and test what the cell's appearance alone reveals.

**Similarity** (`visual_analysis.py`). Each feature dimension is z-scored
across the dataset, and each row is then L2-normalised. The dot product of two
rows is therefore their cosine similarity. Top-k retrieval is an exact search
over all 32,266 cells.

**Arrangements**

- `raster`: dataset order (`item_id`).
- `random`: shuffled with a fixed seed.
- `similarity_pca`: a 2-D similarity map. Cells are sorted by the first principal component into rows, then each row is sorted by the second component, so neighbouring tiles are similar both horizontally and vertically.
- `similarity_to_query`: the query cell first, then the other cells in order of decreasing cosine similarity to it.

**Evaluation.** For each phase, precision@k is the mean fraction of a cell's k
nearest neighbours (excluding itself) that share its phase. It is reported next
to the chance level, which is that phase's share of the dataset.

## Report

The project report is in [REPORT.md](REPORT.md). It covers the dataset,
methods, experiments, observations, the four mandatory questions and the
limitations.

## Video

[https://youtu.be/K6T4ojnNxn4](https://youtu.be/K6T4ojnNxn4)

## AI use disclosure

| Tool | How it was used | What was checked or modified |
|---|---|---|
| Claude Code (Anthropic) | Scaffolded the repository code (`prepare_dataset.py`, `extract_features.py`, `visual_analysis.py`, `grid_generator.py`, `app_gradio.py`, `app_streamlit.py`, `rotation_check.py`, tests, and the analysis scripts in `docs/evals/draft/`) and the documentation (this README, `data/README.md`). Ran the analyses, tested both apps in a browser, captured the screenshots, and drafted `REPORT.md`, including its interpretations. | Checks run by Claude Code: the 18 automated tests pass; both apps were exercised in Chrome; the report's figures were compared with the saved results in `docs/evals/`; the rotation test was re-run. These checks led to fixes for cut-off captions, wrong-cell selection in Gradio after an undrawn settings change, and crashes on invalid input, and to corrections in sections 5 and 6 of the report. |

The observations, findings and answers in `REPORT.md` were drafted by Claude Code
from this repository's data; see the disclosure in the report.

## Collaboration disclosure

Collaborators: none. This is an individual project, completed without other
students or outside contributors. AI assistance is described in the section above.

## Project structure

```
.
├── prepare_dataset.py           # 1. download, extract, metadata.csv, thumbnails
├── extract_features.py          # 2. features/*.npy (git-ignored, regenerable)
├── visual_analysis.py           # shared core: normalisation, cosine, top-k, orderings, sampling, precision@k
├── grid_generator.py            # grid rendering + native CLI (writes outputs/, git-ignored)
├── rotation_check.py            # experiment: precision@12 with rotated query images (REPORT.md 4.3)
├── app_gradio.py                # Gradio app
├── app_streamlit.py             # Streamlit app
├── tests/                       # pytest: core logic + app smoke tests
├── data/
│   └── README.md                # how to obtain the data (raw/, BBBC048/, thumbs/ are git-ignored)
├── docs/images/                 # screenshots and figures for this README and the report
├── docs/evals/                  # precision@k CSVs written by grid_generator.py --eval
│   └── draft/                   # scripts and output behind the report's other numbers
├── metadata.csv                 # one row per cell: item_id, cell_id, phase, channel/thumbnail paths
├── requirements.txt
├── README.md
├── REPORT.md
└── CLAUDE.md                    # notes for AI coding assistants working in this repo
```

Run every command from the project root.
