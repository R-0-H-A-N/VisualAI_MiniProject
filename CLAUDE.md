# CLAUDE.md — Visual Intelligence Studio (BBBC048)

Course mini-project: an interactive grid explorer for the BBBC048 cell-cycle microscopy set.
The brief is `docs/Visual_Intelligence_Studio_Mini_Project_Assignment_Final.pdf`; follow its
deliverables (native CLI, Gradio, Streamlit, README, REPORT, video) and rubric.

## Ground rules
- The user does all git operations. Never commit, push, or stage.
- README.md / REPORT.md findings are the student's own work. REPORT.md currently holds a
  Claude-written draft for the student to check and rewrite. Don't add findings or fill in
  `[YOU]` / `TODO (student)` items unless asked, and keep the AI disclosure accurate.
- Never commit dataset files (CC BY-NC-SA 3.0, 1.5 GB). `.gitignore` covers data/raw,
  data/BBBC048, data/thumbs, features/, outputs/.

## Environment
- Use the project venv: `.venv/bin/python` (Python 3.12). Do NOT use the parent
  directory's `../.venv`, which is Python 3.15 and has no torch.
- Pinned deps in `requirements.txt` (torch 2.15, gradio 6.33, streamlit 1.68). These are
  newer than model memory: check signatures with `inspect` before using an API.
- Tests: `.venv/bin/python -m pytest -q` (18 tests, ~20 s). `tests/test_core.py` uses
  synthetic data; the app smoke tests skip unless metadata.csv and features exist.
- Gradio 6.33 quirks: `gr.Image(buttons=[...])`, `format="png"` (default is webp), and
  for an Image `.select` event `evt.index` is `[x, y]` in the image's own pixels.
- Streamlit 1.68 quirks: `width="stretch"` replaces `use_container_width`;
  `st.bar_chart(sort=False)` keeps the phase order; `st.image` cannot be clicked.

## Layout and how to run
- Flat layout, as the brief's §4 suggests: every script sits in the project root and
  imports its siblings directly (`import visual_analysis as va`). Do not move them into
  packages again; that broke the apps.
- Run from the project root: `python prepare_dataset.py`, `python extract_features.py`,
  `python grid_generator.py`, `python app_gradio.py`, `streamlit run app_streamlit.py`.
- `va.ROOT` is the project root (`Path(__file__).parent`), and all data paths hang off it.
- The assignment brief is `docs/Visual_Intelligence_Studio_Mini_Project_Assignment_Final.pdf`
  and is git-ignored (`docs/*.pdf`).

## Pipeline (run in order)
1. `prepare_dataset.py`: resumable download of BBBC048v1.zip, extracts only the nested
   `CellCycle.zip`, writes `metadata.csv` and `data/thumbs/<item_id>.png`.
2. `extract_features.py`: writes `features/<name>.npy` (row i == item_id i). Five sets:
   `intensity_hist` (96-d, all channels), `nuclear_morphology` (9-d, DNA),
   `hog_labelfree` (1800-d), `cnn_all` (1536-d ResNet18, float16), `cnn_labelfree`
   (1024-d). The full run takes ~3 min on MPS. `--limit N` writes nothing unless you
   pass `--out-dir`.
3. `visual_analysis.py`: the shared core (similarity, orderings, sampling, precision@k).
   All UIs must go through it; keep apps thin.
4. `grid_generator.py`: grid composition and the native CLI (grids to outputs/;
   `--eval` also saves `docs/evals/precision_<feature>_k<k>.csv`, full precision).
5. `app_gradio.py` and `app_streamlit.py`.

`rotation_check.py` (~11 s, prints only) is a separate experiment: precision@12 for label-free
features when the query images are rotated by 0/90/180 degrees. REPORT.md §4.3 uses it.

## Verified dataset facts (inspected 2026-12-09)
- The outer zip bundles scRNA.tar.gz, final.tar.gz, predictions.tar.gz,
  CCS_final_evaluation_scripts.tar.gz, 1540408813.tar.gz, CellCycle.mp4 and CellCycle.zip.
  Only CellCycle.zip (180 MB) contains the images.
- Layout: `CellCycle/<Phase>/<cell_id>_Ch{3,4,6}.ome.jpg`, plus `<cell_id>_merged.jpg`,
  which we ignore. Every image is 66x66 8-bit grayscale. Cell ids are unique across
  phase folders.
- Channel roles were inferred by eye; the archive does not label them. Ch3 is brightfield,
  Ch4 is the DNA stain (PI), Ch6 is darkfield / side scatter.
- Cells per phase: G1 14,333; S 8,616; G2 8,601; Prophase 606; Metaphase 68;
  Anaphase 15; Telophase 27. Total 32,266.
- The G1/S/G2 labels come from DNA content, hence the `*_labelfree` (brightfield +
  darkfield) feature sets for comparison. But DNA features do NOT separate them trivially:
  integrated DNA intensity alone (Otsu mask, 12 nearest cells) gives 0.52 same-phase
  neighbours over all phases (chance 0.34), or 0.55 among G1/S/G2 cells only. Measured
  2026-12-24; an earlier ~0.57 could not be reproduced. Don't claim otherwise in the docs.
- Absolute intensity is probably not comparable between cells: almost every image in all three
  channels spans about 0-255 (DNA maximum is 246-255 in every cell), which suggests each
  image was contrast-stretched on export. This is inferred, not documented by the source.
  It is not saturation: the median DNA image has one pixel at 255.

## Design decisions
- `item_id` = row index in metadata.csv, ordered by cell_id. Raster order = item_id order.
- Similarity: z-score each feature dimension, L2-normalise each row, then take the dot
  product (cosine). Never build the full NxN matrix (32k² ≈ 4 GB); query rows or chunk.
- Grids show a sample (default 400; sliders: Gradio 100–1000, Streamlit 50–1500), stratified by default, because rare mitotic
  phases vanish from uniform samples. Retrieval always searches all 32,266 cells.
- Evaluation reports per-phase precision@k next to chance (the class prior), never a
  single accuracy figure.
- The default feature is `va.DEFAULT_FEATURE = "cnn_labelfree"`; `available_features()`
  lists it first, and both apps and the CLI open on it.
- Selecting a query must not reshuffle the grid. `build_grid` arranges the sample alone,
  then appends any query/neighbour cells the sample missed. The exception is
  `similarity_to_query`, which puts the query first. A test covers this.
- In Gradio, Cells/Columns/Seed can be edited without a redraw, so `on_click` and `on_item_id`
  use `layout_state` (the values that drew the visible grid), not the current controls.
- Writes must be crash-safe. Features are saved as `<name>.npy.part` and then renamed
  (the `.part` suffix keeps them out of the `*.npy` glob). Extraction goes to a temp
  folder and is renamed on success. A wrong cell count is a hard error. Downloads
  resume and check their size against Content-Range, because dropped connections end
  reads silently (the BBBC server resets often).
- Gradio selects a cell by click or item_id. Streamlit selects one by item_id or a
  "random cell from phase" button.
- Screenshots for the README go in `docs/images/`, and eval CSVs in `docs/evals/`,
  because `outputs/` is git-ignored. The apps' Evaluate panels display only; they save nothing.

## Status (2026-12-24)
The code is finished; all 18 tests pass (2026-12-24), and both apps were tested in Chrome on 2026-12-18.
`TODO.md` is the live checklist: update it there, not here. Still open: the student's review
and rewrite of REPORT.md, the README placeholders, the video and the push.

- `docs/VIDEO_PLAN.md`: shot list, setup steps and draft script for the showcase video.
- `docs/evals/draft/`: scripts and output behind the report's numbers; figures are in
  `docs/images/draft/` and `docs/images/report_*.png`. REPORT.md uses them, so don't delete them as leftovers.
- The git root is this folder. The parent `visai/` holds an earlier histogram demo and is not a repository.

**Known limits (mention in the report rather than fix)**
- Streamlit's grid can't be clicked; you pick a cell by item_id or with the
  random-from-phase button.
- Precision for Anaphase (15 cells) and Telophase (27) is noisy.
- The first precision@k evaluation of each feature takes ~9 s.
- ResNet18 is ImageNet-pretrained and not fine-tuned; the 66 px crops are upsampled to 224.

**Optional ideas for bonus credit (unbuilt; only if asked)**
- A UMAP or t-SNE 2-D layout as a fourth similarity arrangement.
- A linear probe or fine-tuned CNN on the label-free channels.
- A 1-D integrated-DNA-intensity feature, to test how far DNA content alone recovers
  G1/S/G2. Already measured outside the app: see the dataset facts above.
