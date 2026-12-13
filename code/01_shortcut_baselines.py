"""Does the background colour alone predict the class within Munich? And how well does the masking disc contain the cell
(Munich images and scale-matched Barcelona images)?"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss

import config as C
import trainer as T
from metrics import point_metrics

mark_done = T.once("shortcut_baselines", ["config.py", "metrics.py", "01_shortcut_baselines.py"])

meta = pd.read_csv(C.RESULTS / "munich_images_and_split.csv")
meta["y"] = meta.cls.map({c: i for i, c in enumerate(C.CLASSES)})
part, y = meta.partition.values, meta.y.values
X = meta[["corner_R", "corner_G", "corner_B"]].to_numpy(float)
best = None
for depth in (2, 4, 8, None):                          # chosen by validation log loss averaged over images (as the GSECA criterion)
    rf = RandomForestClassifier(n_estimators=300, max_depth=depth, min_samples_leaf=5, class_weight="balanced",
                                random_state=C.SEED, n_jobs=-1)
    rf.fit(X[part == "train"], y[part == "train"])
    v = log_loss(y[part == "val"], rf.predict_proba(X[part == "val"]), labels=range(len(C.CLASSES)))
    if best is None or v < best[0]:
        best = (v, depth, rf)
p = best[2].predict_proba(X[part == "test"])
m = point_metrics(p, y[part == "test"])
out = {"background_colour": {"max_depth": best[1], "val_log_loss": best[0],
                             **{k: m[k] for k in ("accuracy", "accuracy_ci", "balanced_accuracy", "macro_f1", "correct", "n")},
                             "blast_auc": m["blast"]["auc"]}}
print(f"background colour RF: test acc {m['accuracy']:.3f}, balanced acc {m['balanced_accuracy']:.3f}, blast AUC {m['blast']['auc']:.3f}")
C.OUT.mkdir(exist_ok=True)
json.dump(out, open(C.OUT / "shortcut_baselines.json", "w"), indent=1)

# share of stained (purple) pixels that lie outside the disc; a colour rule, so stained pixels of neighbouring cells count too
yy, xx = np.mgrid[:C.IMG, :C.IMG]
c = (C.IMG - 1) / 2
disc = (yy - c) ** 2 + (xx - c) ** 2 <= (C.MASK_RADIUS * C.IMG) ** 2


def mask_qc(A, groups):
    out = {}
    for cls, idx in groups:
        frac = []
        idx = np.sort(idx)
        for i in range(0, len(idx), 200):
            a = A[idx[i:i + 200]].astype(np.int16)
            st = (a[..., 2] - a[..., 1] > 60) & (a[..., 1] < 130)      # nucleus and stained cytoplasm
            frac.append((st & ~disc).sum((1, 2)) / np.maximum(st.sum((1, 2)), 1))
        frac = np.concatenate(frac)
        out[cls] = {"n": int(len(frac)), "mean_share_outside": float(frac.mean()), "median_share_outside": float(np.median(frac)),
                    "share_images_over_20pct_outside": float((frac > 0.2).mean())}
        print(f"mask QC {cls:15s} stained pixels outside disc {100 * frac.mean():.1f}%  images >20% outside {100 * (frac > 0.2).mean():.1f}%")
    return out


ext = pd.read_csv(C.RESULTS / "barcelona_external_images.csv")
ext = ext[ext.set == "shared"]
qc = {"disc_area_share": float(disc.mean()),
      "by_class": mask_qc(np.load(C.CACHE / "munich_299.npy", mmap_mode="r"), [(k, g.idx.values) for k, g in meta.groupby("cls")]),
      "barcelona_by_class": mask_qc(np.load(C.CACHE / "barcelona_299.npy", mmap_mode="r"), [(k, g.idx.values) for k, g in ext.groupby("cls")])}
json.dump(qc, open(C.OUT / "mask_qc.json", "w"), indent=1)
mark_done()
