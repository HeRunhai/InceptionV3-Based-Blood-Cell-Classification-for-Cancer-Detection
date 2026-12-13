"""Frozen ImageNet InceptionV3 features (full image, cell masked, background masked) with a logistic-regression head;
the full-image head is also applied to the Barcelona images."""
import json

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision.models import Inception_V3_Weights, inception_v3

import config as C
import trainer as T
from metrics import balanced_accuracy, external_metrics

mark_done = T.once("frozen_baseline", ["config.py", "trainer.py", "metrics.py", "02_frozen_baseline.py"])
FEATURE_FP = dict(code=T.code_sha(["config.py", "trainer.py", "02_frozen_baseline.py"]), torch=torch.__version__, device=T.DEVICE.type)
meta = T.metadata()
ext = T.external_metadata()
model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
model.fc = torch.nn.Identity()
model = model.to(T.DEVICE).eval()
y = meta.cls.map({c: i for i, c in enumerate(C.CLASSES)}).to_numpy()
part = meta.partition.to_numpy()
C.OUT.mkdir(exist_ok=True)


def features(name, idx, view, cache):
    f, fp_f = C.OUT / f"frozen_features_{name}.npy", C.OUT / f"frozen_features_{name}.json"
    if f.exists() and fp_f.exists() and json.load(open(fp_f)) == FEATURE_FP:   # reused only if computed with this code, data and setup
        return np.load(f)
    chunks = []
    with torch.no_grad():
        for i in range(0, len(idx), 64):
            with torch.autocast(**T.AMP):
                chunks.append(model(T.normalise(T.load(idx[i:i + 64], cache), view)).float().cpu().numpy())
    X = np.concatenate(chunks)
    np.save(f, X)
    T.json_atomic(FEATURE_FP, str(fp_f))
    return X


def fit(X):
    best = None
    for c in (1e-3, 1e-2, 1e-1, 1, 10):                 # chosen by validation log loss averaged over images (as the GSECA criterion)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000, class_weight="balanced"))
        clf.fit(X[part == "train"], y[part == "train"])
        v = log_loss(y[part == "val"], clf.predict_proba(X[part == "val"]), labels=range(len(C.CLASSES)))
        if best is None or v < best[0]:
            best = (v, c, clf)
    return best


summary = {}
for view in ("full", "background", "cell"):
    X = features(f"munich_{view}", meta.idx.to_numpy(), view, "munich_299")
    v, c, clf = fit(X)
    te = part == "test"
    p = clf.predict_proba(X[te])
    d = C.RUNS / f"frozen_{view}"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(idx=meta.idx.values[te], file=meta.file.values[te], y=y[te], **{f"p{i}": p[:, i] for i in range(len(C.CLASSES))})).to_csv(
        d / "test_predictions.csv", index=False)
    json.dump({"view": view, "C": c, "val_log_loss": v}, open(d / "config.json", "w"), indent=1)
    summary[view] = {"C": c, "val_log_loss": v, "test_accuracy": float((p.argmax(1) == y[te]).mean()),
                     "test_balanced_accuracy": balanced_accuracy(p, y[te])}
    if view == "full":
        Xe = features("barcelona_full", ext.idx.to_numpy(), "full", "barcelona_299")
        pe = clf.predict_proba(Xe)
        pd.DataFrame(dict(idx=ext.idx, image_id=ext.image_id, set=ext.set, cls=ext.cls, subtype=ext.subtype,
                          **{f"p{i}": pe[:, i] for i in range(len(C.CLASSES))})).to_csv(d / "external_predictions.csv", index=False)
        em = external_metrics(pe, ext.cls.values)
        summary[view]["external_accuracy"] = em["accuracy"]
        summary[view]["external_balanced_accuracy"] = em["balanced_accuracy"]
    print(view, summary[view], flush=True)
json.dump(summary, open(C.OUT / "frozen_baseline.json", "w"), indent=1)
mark_done()
