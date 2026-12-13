"""Single source of every setting. All choices are fixed before any test or external result is seen."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # project (paper) folder
EXT = ROOT / "external_data"
MUNICH_DIR = EXT / "munich_full"                    # TCIA AML-Cytomorphology_LMU (Matek 2019), as downloaded
MUNICH_SUMS = MUNICH_DIR / "AML-Cytomorphology.sums"
MUNICH_ANNOT = EXT / "munich_annotations" / "annotations.dat"
BARC_PARQUET = EXT / "barcelona_pbc" / "train-00000-of-00001.parquet"   # Acevedo 2020 PBC (Hugging Face copy)
BARC_SHA256 = "a7ced3f9d81f7386378d3dfb9c9d48c8d1f30ee334bb54dea8a2e955c89e6027"
KAGGLE_DIR = ROOT / "original" / "data"            # Kaggle compilation used by the original article
KAGGLE_ZIP = KAGGLE_DIR / "kaggle_blood_cell_images_v2.zip"                # only to check the Barcelona copy
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CACHE = Path(os.environ.get("CACHE_DIR") or ROOT / "cache")   # CACHE_DIR: a local copy, e.g. on Colab (memory-mapped reads)

# SMOKE=1 runs every stage on a few batches into separate folders, to check the code end to end
SMOKE = os.environ.get("SMOKE") == "1"
OUT = ROOT / "results_smoke" if SMOKE else RESULTS          # everything after data preparation
FIG_OUT = ROOT / "figures_smoke" if SMOKE else FIGURES
RUNS = OUT / "runs"
SMOKE_BATCHES = 4

CLASSES = ["basophil", "erythroblast", "monocyte", "myeloblast", "seg_neutrophil"]
CLASS_LABELS = ["Basophil", "Erythroblast", "Monocyte", "Myeloblast", "Segmented neutrophil"]
MUNICH_CODE = {"BAS": "basophil", "EBO": "erythroblast", "MON": "monocyte", "MYO": "myeloblast", "NGS": "seg_neutrophil"}
BLAST = CLASSES.index("myeloblast")
# Barcelona groups that correspond to a Munich class (external test) ...
BARC_SHARED = {"BA": "basophil", "ERB": "erythroblast", "MO": "monocyte", "SNE": "seg_neutrophil"}
# ... and normal leukocytes outside the five classes (exploratory: how often are they called myeloblast?)
BARC_OTHER = {"LY": "lymphocyte", "EO": "eosinophil", "BNE": "band neutrophil",
              "PMY": "promyelocyte", "MY": "myelocyte", "MMY": "metamyelocyte"}

SEED = 20250318                     # sampling, split, search and baseline seed
CAP_PER_CLASS = 3000                # Munich classes larger than this are randomly reduced to it before splitting
SPLIT = {"n_folds": 20, "test_folds": 3, "val_folds": 3}   # 70 / 15 / 15 by stratified group folds
NEAR_DUP = {"hash_max_hamming": 6, "min_pixel_corr": 0.95}

MUNICH_PX_PER_UM = 14.14            # manufacturer value (TCIA collection page)
CROP = 400                          # Munich image side; Barcelona images are rescaled to Munich scale and centre-cropped to it
RBC = {"n_images_per_source": 3000, "min_area": 200, "max_aspect": 1.18, "min_fill": 0.9,   # red-cell scale estimate
       "keep_rel": (0.7, 1.3)}       # per source: keep diameters within this factor of a first median (drops platelets, debris, clumps)
PILOT_DIR = ROOT / "archive" / "pilot_external_feasibility"   # feasibility check run before the plan was fixed (exposure is recorded)
PILOT_SPLIT = ROOT / "archive" / "study_v1" / "results" / "image_metadata_and_split.csv"   # split the pilot's Munich images came from
IMG = 299                           # InceptionV3 input size
MASK_RADIUS = 0.45                  # disc radius as a fraction of the image side (masking controls)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

TRAIN = {
    "optimizer": "Adam",            # constant learning rate, no scheduler
    "aux_loss_weight": 0.4,         # torchvision InceptionV3 auxiliary head
    "class_weights": "per-image weight = inverse class frequency in the training set, mean 1 over training images; batch loss = sum of weighted per-image losses / batch size",
    "augment": "random flips and 90-degree rotations; brightness, contrast and saturation x U(0.8, 1.2); per-channel shift U(-0.05, 0.05); with a mask, the contrast mean is taken over the visible region",
    "eval_batch_size": 64,
    "precision": "bfloat16 autocast for training (weights and losses in float32); evaluation in float32",
    "final_weights": "last epoch of the configured number of epochs (no early stopping)",
}
COLOUR_JITTER = {"brightness": 0.2, "contrast": 0.2, "saturation": 0.2, "channel_shift": 0.05}

# GSECA as described in the paper (Table 1), with three corrections:
# selection by validation loss, integer epochs, test and external data never touched.
# The validation loss is the cross-entropy averaged over validation images. A class-balanced loss was not used because
# its sampling variance would come almost entirely from the 12 basophil and 12 erythroblast validation images.
GSECA = {
    "start": {"lr": 1e-2, "batch_size": 10, "epochs": 20},
    "lr_step": 0.1, "lr_min": 1e-6,
    "batch_step": 10, "batch_max": 60,
    "epoch_factor": 1.2, "epoch_max": 40,
    "patience_cycles": 2,
    "metric": "val_loss_unweighted",   # cross-entropy averaged over validation images
    "move_rule": "move to the best of the three neighbours even if it does not beat the best so far; neighbours beyond a limit are skipped",
}

# configuration fixed a priori (no search), used as the comparison and for all control experiments
DEFAULT = {"lr": 1e-4, "batch_size": 32, "epochs": 20}

FINAL_SEEDS = [1, 2, 3, 4, 5]       # selected and default configurations
CONTROL_SEEDS = [1, 2, 3]
CONTROLS = [
    {"name": "background_only", "view": "background", "colour_aug": True},   # cell masked
    {"name": "cell_only", "view": "cell", "colour_aug": True},               # background masked
    {"name": "no_colour_aug", "view": "full", "colour_aug": False},          # augmentation ablation
]

if SMOKE:
    GSECA = {**GSECA, "start": {"lr": 1e-2, "batch_size": 10, "epochs": 2}, "epoch_factor": 1.5, "epoch_max": 3}
    DEFAULT = {**DEFAULT, "epochs": 2}
    FINAL_SEEDS, CONTROL_SEEDS = [1, 2], [1]

BOOTSTRAP = {"n": 2000, "seed": SEED}
ECE_BINS = 15

# wording of the conclusion, fixed before the results (see 09_build_manuscript.py)
CLAIM = {"blast_sensitivity": 0.90, "blast_specificity": 0.95, "external_blast_calls": 0.05, "external_balanced_accuracy": 0.80}
