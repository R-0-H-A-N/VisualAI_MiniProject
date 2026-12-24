# Visual Data Exploration Report: Cell-Cycle Explorer (BBBC048)

Rohan Kalia · Student ID 0206 · Visual AI · December 2026

Showcase video: [https://youtu.be/K6T4ojnNxn4](https://youtu.be/K6T4ojnNxn4)

GitHub repository: [https://github.com/R-0-H-A-N/VisualAI_MiniProject](https://github.com/R-0-H-A-N/VisualAI_MiniProject)

## 1. Introduction and motivation

A cell's position in the cell cycle is normally read using a DNA stain. This project asks how much of that information is visible without the stain, in a cell's shape and texture alone, and what a visual grid reveals that a single accuracy score would hide.

BBBC048 suits this question well. It pairs stained and unstained images of the same cells, every cell has a phase label to check against, and with over 32,000 cells it is too large to understand by looking through the images one at a time.

## 2. Dataset

BBBC048 v1 (Broad Bioimage Benchmark Collection) contains Jurkat cells photographed one at a time by an imaging flow cytometer. This project uses all 32,266 cells in `CellCycle.zip`. Each has three 66×66 8-bit greyscale images: brightfield, DNA stain (propidium iodide) and darkfield. The archive does not name the channels, so these roles were inferred by inspection.

| Phase | G1 | S | G2 | Prophase | Metaphase | Anaphase | Telophase |
|---|---|---|---|---|---|---|---|
| Cells | 14,333 | 8,616 | 8,601 | 606 | 68 | 15 | 27 |

The classes are very imbalanced: the four mitotic phases are only 2.2% of the cells. G1, S and G2 labels derive from DNA content, so features that use the DNA channel may have an advantage on them.

Preparation checks that every cell has all three channels, assigns a stable `item_id`, and renders a thumbnail with brightfield in grey and DNA in magenta.

![Fifteen cells from each phase](docs/images/draft/phases.png)

*Figure 1. Fifteen cells per phase. Rows from the top: G1, S, G2, Prophase, Metaphase, Anaphase, Telophase. Phase colours in every figure: blue G1, green S, yellow G2, red Prophase, purple Metaphase, teal Anaphase, orange Telophase.*

## 3. Visualisation and methods

| Feature set | Channels | Dimensions | What it describes |
|---|---|---|---|
| `intensity_hist` | all | 96 | Brightness histogram per channel |
| `nuclear_morphology` | DNA | 9 | Size, brightness and shape of the nucleus |
| `hog_labelfree` | brightfield, darkfield | 1,800 | Edge orientations (HOG) |
| `cnn_all` | all | 1,536 | ImageNet-pretrained ResNet18, not fine-tuned |
| `cnn_labelfree` | brightfield, darkfield | 1,024 | The same network without the DNA channel |

**Similarity.** Each feature is z-scored and each cell's vector scaled to unit length, so a dot product gives cosine similarity. Searches are exact and cover all 32,266 cells.

**Arrangements.** Dataset (raster) order, random order, PCA order (first component sets the row, second sorts within it), or similarity to a chosen cell. Grids show 400 cells, sampled as evenly across phases as their sizes allow. Thumbnails always show the DNA stain, even when the features never saw it.

**Evaluation.** Precision@12 is the average share of a cell's 12 nearest neighbours that have its phase. It is compared with chance, the phase's share of the dataset.

**Interfaces.** A command-line tool, a Gradio app and a Streamlit app share one analysis module and cached features (Figure 2).

| Gradio | Streamlit |
|---|---|
| ![Gradio app with cell 26504 selected](docs/images/report_gradio.png) | ![Streamlit app with cell 9623 selected](docs/images/report_streamlit.png) |

*Figure 2. Details of the two apps, both using* `cnn_all`*. Left: cell 26504 selected (red outline) with neighbours in the grid (white). Right: cell 9623 and some of its nearest neighbours. Full screenshots, including the command-line grid, are in the README.*

## 4. Experiments

The numbers below can be traced to `docs/evals/`, `docs/evals/draft/` and `rotation_check.py`.

### 4.1 Feature sets

| Phase | Chance | intensity_hist | nuclear_morphology | hog_labelfree | cnn_all | cnn_labelfree |
|---|---|---|---|---|---|---|
| G1 | 0.444 | 0.730 | 0.699 | 0.773 | **0.813** | 0.758 |
| S | 0.267 | 0.324 | 0.340 | 0.299 | **0.370** | 0.332 |
| G2 | 0.267 | 0.560 | 0.572 | 0.622 | **0.720** | 0.595 |
| Prophase | 0.019 | 0.043 | 0.055 | 0.247 | **0.458** | 0.183 |
| Metaphase | 0.002 | 0.006 | 0.163 | 0.021 | **0.246** | 0.043 |
| Anaphase | 0.0005 | 0.000 | **0.211** | 0.033 | 0.194 | 0.017 |
| Telophase | 0.0008 | 0.046 | 0.522 | **1.000** | 0.926 | 0.713 |

*Table 1. Precision@12; best result per phase in bold. Anaphase (15 cells) and Telophase (27) are small samples. An Anaphase cell has only 14 possible correct neighbours.*

### 4.2 Arrangements

The share of side-by-side and vertically adjacent tiles with the same phase measures how well a grid groups phases (mean of five samples):

| Expected by chance | Raster | Random | PCA: intensity_hist | PCA: cnn_labelfree | PCA: cnn_all | PCA: hog_labelfree | PCA: nuclear_morphology |
|---|---|---|---|---|---|---|---|
| 0.164 | 0.161 | 0.165 | 0.198 | 0.217 | 0.309 | 0.313 | **0.378** |

![Random and PCA arrangements](docs/images/report_random_vs_nuclear.png)

*Figure 3. The same 400 cells in random order (left) and in* `nuclear_morphology` *PCA order (right), where Telophase (orange) and Metaphase (purple) form clearer groups. Strips: blue G1, green S, yellow G2, red Prophase, teal Anaphase.*

Two principal components keep 62% of the variance of `nuclear_morphology`'s 9 features, but only 20% for `cnn_all`. That cannot be the whole explanation, because `hog_labelfree` keeps the least (16%) and still gave the second most organised grid. What matters is whether the components that are kept happen to separate the phases.

### 4.3 Rotation test

HOG's perfect Telophase score looked suspicious. In Figure 1 these cells are pairs stacked almost vertically, and HOG records edge direction. To test whether orientation mattered, the Telophase images were rotated and searched again against the unrotated dataset (`python rotation_check.py`).

| Telophase precision@12 | 0° | 90° | 180° |
|---|---|---|---|
| `hog_labelfree` | 1.000 | **0.000** | 1.000 |
| `cnn_labelfree` | 0.713 | **0.009** | 0.691 |

For comparison, 100 sampled G1 cells changed far less at 90°: 0.759 to 0.688 with HOG, and 0.762 to 0.684 with the CNN.

## 5. Observations and discoveries

**Some phases are visible without the stain; others mostly are not.** Label-free features retrieve G1, G2 and Telophase well above chance. Removing the DNA channel from the CNN cuts Metaphase from 0.246 to 0.043 and Prophase from 0.458 to 0.183. In Figure 1, Metaphase is recognisable mainly by its bar of DNA; its outline is still roughly round.

**S phase behaves like a transition, not a cluster.** Its precision is only 1.1 to 1.4 times chance in every feature set, the weakest of the three large phases. With `cnn_labelfree`, an S cell's neighbours are 39% G1, 33% S and 26% G2. This fits S lying between G1 and G2 in a continuous process.

**Mistakes follow biological order.** With `cnn_all`, 53% of Metaphase neighbours are Prophase, the stage immediately before it, against 25% that are Metaphase.

**The same cell has different "similar" cells under different features.** For Anaphase cell 26504 (Figure 4), `cnn_all` returns six Anaphase cells. This is the best case: the median Anaphase cell gets two. HOG returns six Telophase cells and one Anaphase cell, apparently matching the vertical two-lobed outline. `intensity_hist` returns no mitotic cells.

![Neighbours of an Anaphase cell](docs/images/draft/query_anaphase_26504.png)

*Figure 4. Cell 26504 (first column) and its 12 nearest neighbours. Rows from the top:* `cnn_labelfree`*,* `cnn_all`*,* `hog_labelfree`*,* `nuclear_morphology`*,* `intensity_hist`*.*

**Some labels deserve a second look.** Cell 9623 is labelled G2 but has two separated DNA bands and a pinched outline, much like Anaphase cells 18966 and 26504 (Figure 5). With `cnn_all`, 10 of its 12 nearest neighbours are mitotic: six Telophase, three Anaphase and one Metaphase. HOG gives nine and `nuclear_morphology` six, but `cnn_labelfree` and `intensity_hist` give none, so the evidence is mixed. Cells 4022, 8076 and 22517 are labelled S, yet all 12 neighbours are G1 in all five feature sets. These are candidates for expert review, not proven errors. Cells 835 and 836 are also exact duplicates in all three channels.

![Unusual cells](docs/images/report_unusual_cells.png)

*Figure 5. Left to right: 9623 (labelled G2, yellow); 18966 and 26504 (Anaphase, teal); 2415 (Telophase, orange); 4022, 8076 and 22517 (labelled S, green, with G1-like neighbours).*

## 6. The four questions

### 6.1 What did you discover?

Without a DNA stain, Telophase can be found but only in its usual orientation (section 4.3), and Metaphase mostly cannot. S phase has no clear visual identity of its own here. Similarity search also pointed to cell 9623, whose appearance and neighbours seem to disagree with its label (section 5).

### 6.2 What changed when you visualised the data differently?

Raster and random order showed no phase structure, while every PCA arrangement showed more (section 4.2). The best arrangement did not come from the best retrieval features: `cnn_all` leads Table 1 for five of seven phases, but `nuclear_morphology` gave the most organised grid. A good feature set can look disorganised when flattened into a grid.

Sampling mattered too. One uniform sample of 400 cells contained one Telophase cell and no Metaphase or Anaphase cells; the balanced sample contained 27, 68 and 15.

### 6.3 What surprised you?

The biggest surprise was that HOG's perfect Telophase score fell to zero after a 90° turn. It had matched "two cells stacked vertically", not "a dividing cell", and the score alone gave no hint of this.

The second was DNA brightness. G2 cells should hold about twice the DNA of G1 cells, but their median total brightness is only 1.41 times higher after subtracting the background (1.28 times before). Most of that comes from size: the G2 nucleus is 1.39 times larger in area, but only 1.03 times brighter on average. The brightest DNA pixel is between 246 and 255 in every image, which suggests that each image was rescaled separately when exported. If so, absolute DNA content cannot be compared between cells, which may also help explain why S phase is so hard to separate.

### 6.4 What did you learn?

- **Similarity depends on the features chosen.** It is not a fixed property of two images: the same cell had quite different neighbours under each feature set.
- **A perfect score is a reason to investigate.** Looking at the images suggested the rotation test, and the test changed what the score meant.
- **Per-phase results matter.** An overall average would be dominated by G1, S and G2 and would hide how differently the rare phases behave.
- **How the images were prepared matters.** Rescaling each image can remove the very signal, total DNA, that defines some of the labels.

## 7. Limitations and next steps

- Results for Anaphase and Telophase rest on 15 and 27 cells.
- Label-free retrieval of Telophase depends on orientation. Rotating images during feature extraction, or aligning cells first, is the most useful next step.
- ResNet18 was trained on everyday photographs, and the 66-pixel images were enlarged to 224 pixels. Fine-tuning on cells may help.
- The images appear to have been rescaled one by one, so features based on brightness describe patterns within a cell, not its absolute DNA content.
- Possible label errors were judged by appearance, without a biologist.
- PCA grids discard most of the variation in the larger feature sets. UMAP is an alternative.

## 8. AI and collaboration disclosure

| Tool                    | How it was used                                                                                                                                                                                                                                                                                                       | What was checked or modified                                                                                                                                                                                                                                                               |
| ----------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Claude Code (Anthropic) | Wrote the repository code and documentation; ran the analyses, including the rotation test; tested both apps in a browser and captured their screenshots; selected the example cells; drafted this report, including my interpretations, the motivation, and the answers on what was surprising and what was learned. | Checked by Claude Code: 18 automated tests pass; Table 1 and the other figures were compared with the saved results; the rotation test was re-run; a second review of the draft led to corrections in sections 5 and 6. All results were independently checked and verified as well by me. |

Collaborators: none. This is an individual project; AI assistance is described in the table above.

## References

1. Eulenberg P., Köhler N., Blasi T. et al. Reconstructing cell cycle and disease progression using deep learning. *Nature Communications* 8, 463 (2017). https://doi.org/10.1038/s41467-017-00623-3
2. Ljosa V., Sokolnicki K.L., Carpenter A.E. Annotated high-throughput microscopy image sets for validation. *Nature Methods* 9, 637 (2012). https://doi.org/10.1038/nmeth.2083
3. BBBC048 v1, Broad Bioimage Benchmark Collection. https://bbbc.broadinstitute.org/BBBC048. Images and ground truth by Andrew Filby, Newcastle University. CC BY-NC-SA 3.0; the figures here are adapted from these images.
4. He K., Zhang X., Ren S., Sun J. Deep residual learning for image recognition. *CVPR* (2016).
5. Dalal N., Triggs B. Histograms of oriented gradients for human detection. *CVPR* (2005).

We used image set BBBC048 Eulenberg et al. 2017, available from the Broad Bioimage Benchmark Collection [Ljosa et al., Nature Methods, 2012].
