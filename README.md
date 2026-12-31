# InceptionV3-Based Blood Cell Classification for Cancer Detection

Code for the revised study: an ImageNet-pretrained InceptionV3 is fine-tuned to classify single-cell images of peripheral
blood into five classes (basophil, erythroblast, monocyte, myeloblast, segmented neutrophil). The learning rate, batch
size and number of epochs are chosen with Grid Search Enhanced with Coordinate Ascent (GSECA) on validation data.
Development and internal testing use the Munich AML-Cytomorphology_LMU collection; external testing uses the Barcelona
collection of normal peripheral blood cells. All settings, including the criteria for the wording of the conclusion,
are in `code/config.py`.

## Data (not included)

Place the public collections under `external_data/` next to `code/`:

| Path | Source |
|---|---|
| `external_data/munich_full/` | AML-Cytomorphology_LMU, The Cancer Imaging Archive (Matek et al., 2019), as downloaded, with `AML-Cytomorphology.sums` |
| `external_data/munich_annotations/annotations.dat` | annotation file of the same TCIA collection |
| `external_data/barcelona_pbc/train-00000-of-00001.parquet` | peripheral blood cell collection of Acevedo et al. (2020), Hugging Face copy; its SHA-256 is checked against `config.BARC_SHA256` |

`code/00_prepare_data.py` checks the files, removes duplicates, draws the fixed split (seed in `config.py`) and writes
image caches to `cache/`.

## Running

```bash
pip install -r requirements.txt
./run_all.sh            # everything: data, baselines, training, scoring, evaluation, figures
./run_all.sh core       # data, baselines, a-priori configuration and controls (training only)
./run_all.sh search     # GSECA search and selected configuration (training only)
./run_all.sh score      # scores the test and external images once all planned runs have finished
./run_all.sh report     # scoring, evaluation and figures
SMOKE=1 ./run_all.sh    # every stage on a few batches, to test the code
```

Every training run is resumable: rerun the same command after an interruption. The test set and the external images are
scored only after every planned network has finished training; `06_predict.py` refuses to score earlier.
`colab_remote_run.sh` runs training and scoring on a Google Colab GPU runtime reached over SSH.

The last two steps (`09_build_manuscript.py`, `10_check_manuscript.py`) fill the manuscript text with the results and
check it; they need the manuscript source, which is not part of this repository.

## Files

| File | Purpose |
|---|---|
| `code/config.py` | every setting: paths, classes, seeds, split, search grid, a-priori configuration, controls, conclusion criteria |
| `code/00_prepare_data.py` | data checks, duplicates, split, red-cell scale estimate, image caches |
| `code/01_shortcut_baselines.py`, `02_frozen_baseline.py` | background-colour and frozen-feature baselines |
| `code/03_gseca_search.py` | GSECA search on validation data |
| `code/04_final_models.py`, `05_controls.py` | final configurations and controls (training only) |
| `code/06_predict.py` | scores the test and external images once, after all training |
| `code/07_evaluate.py`, `metrics.py` | metrics, intervals and paired comparisons |
| `code/08_figures.py` | figures with one source-data table per panel |
| `code/publication_figures.py` | publication Figures 1–4 and S1 (editable SVG and 600 dpi PNG, requires Arial) |
| `code/trainer.py` | model, training loop, resumable runs, prediction checks |

## Publication figures

After `python code/08_figures.py` has produced the source tables and SVGs,
run `python code/publication_figures.py`. It reuses the same microscopy crops
and evaluation results to render Figures 1–4 and S1 into `figures/publication/`.
Install Arial before exporting. Use `--out` to choose another output directory.
The SVG keeps labels and plotted marks editable and embeds the microscopy crops.
