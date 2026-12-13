"""Metrics computed from predicted probabilities, with exact and bootstrap confidence intervals."""
import numpy as np
from scipy.stats import beta
from sklearn.metrics import f1_score, roc_auc_score

import config as C


def clopper_pearson(k, n, a=0.05):
    if n == 0:
        return float("nan"), float("nan")
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def reliability(p, y, bins=C.ECE_BINS, balanced=False):
    """Equal-width confidence bins: (mean confidence, accuracy, weight share, n) of every non-empty bin.
    balanced: images weighted by 1/(class size), so that every class has the same total weight (the prior of the class-weighted training)."""
    conf, pred = p.max(1), p.argmax(1)
    w = np.ones(len(y))
    if balanced:
        cnt = np.bincount(y, minlength=p.shape[1]).astype(float)
        w = 1 / cnt[y]
    w = w / w.sum()
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (conf > lo) & (conf <= hi)
        if s.any():
            ws = w[s] / w[s].sum()
            out.append((float((conf[s] * ws).sum()), float(((pred[s] == y[s]) * ws).sum()), float(w[s].sum()), int(s.sum())))
    return out


def ece(p, y, bins=C.ECE_BINS, balanced=False):
    return float(sum(share * abs(acc - c) for c, acc, share, _ in reliability(p, y, bins, balanced)))


def ovr_auc(p, y, k):
    yk = (y == k).astype(int)
    return float(roc_auc_score(yk, p[:, k])) if 0 < yk.sum() < len(yk) else float("nan")


def balanced_accuracy(p, y):
    return float(np.mean([(p[y == k].argmax(1) == k).mean() for k in np.unique(y)]))


def wilson(k, n, z=1.959964):
    """Wilson score 95% interval of a proportion k/n."""
    ph, d = k / n, 1 + z * z / n
    c, h = (ph + z * z / (2 * n)) / d, z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def balanced_accuracy_interval(p, y):
    """95% interval of the balanced accuracy (mean of per-class recalls) by MOVER from per-class Wilson intervals
    (Zou & Donner 2008). It always contains the observed value, and a class with every image correct still widens
    the lower limit, unlike a bootstrap."""
    pred, r, lo, hi = p.argmax(1), [], [], []
    for k in np.unique(y):
        n, c = int((y == k).sum()), int((pred[y == k] == k).sum())
        a, b = wilson(c, n)
        r.append(c / n); lo.append(a); hi.append(b)
    r, lo, hi, K = map(np.asarray, (r, lo, hi, len(r)))
    m = r.mean()
    return [float(m - np.sqrt(((r - lo) ** 2).sum()) / K), float(m + np.sqrt(((hi - r) ** 2).sum()) / K)]


def macro_f1(p, y):
    return float(f1_score(y, p.argmax(1), average="macro", labels=range(p.shape[1]), zero_division=0))


def blast_auc(p, y):
    return ovr_auc(p, y, C.BLAST)


SHARED_IDX = [C.CLASSES.index(c) for c in C.CLASSES if c in C.BARC_SHARED.values()]


def point_metrics(p, y):
    """Metrics of one set of internal (Munich) predictions over the five classes."""
    n, K = p.shape
    pred = p.argmax(1)
    k = int((pred == y).sum())
    m = {"n": n, "correct": k, "accuracy": k / n, "accuracy_ci": clopper_pearson(k, n),
         "balanced_accuracy": balanced_accuracy(p, y), "macro_f1": macro_f1(p, y),
         "log_loss": float(-np.log(np.clip(p[np.arange(n), y], 1e-12, 1)).mean()),
         "brier": float(((p - np.eye(K)[y]) ** 2).sum(1).mean()), "ece": ece(p, y), "ece_balanced": ece(p, y, balanced=True),
         "balanced_accuracy_shared4": balanced_accuracy(p[np.isin(y, SHARED_IDX)], y[np.isin(y, SHARED_IDX)]),
         "confusion": [[int(((y == i) & (pred == j)).sum()) for j in range(K)] for i in range(K)]}
    per = {}
    for i, c in enumerate(C.CLASSES):
        tp = int(((pred == i) & (y == i)).sum()); fp = int(((pred == i) & (y != i)).sum())
        fn = int(((pred != i) & (y == i)).sum()); tn = n - tp - fp - fn
        prec = tp / (tp + fp) if tp + fp else float("nan"); rec = tp / (tp + fn) if tp + fn else float("nan")
        per[c] = {"support": tp + fn, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec,
                  "recall_ci": clopper_pearson(tp, tp + fn), "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
                  "specificity": tn / (tn + fp), "specificity_ci": clopper_pearson(tn, tn + fp), "auc": ovr_auc(p, y, i)}
    m["per_class"] = per
    m["macro_auc"] = float(np.nanmean([v["auc"] for v in per.values()]))
    b = per["myeloblast"]
    m["blast"] = {"sensitivity": b["recall"], "sensitivity_ci": b["recall_ci"], "tp": b["tp"], "n_blasts": b["support"],
                  "specificity": b["specificity"], "specificity_ci": b["specificity_ci"], "fp": b["fp"], "n_non_blasts": n - b["support"],
                  "auc": b["auc"]}
    return m


def external_metrics(p, cls, p_unmatched=None, cls_unmatched=None):
    """Barcelona images: shared classes scored over the five outputs; other groups only for how often they are called myeloblast."""
    cls = np.asarray(cls)
    pred = p.argmax(1)
    shared = [c for c in C.CLASSES if c in C.BARC_SHARED.values()]
    s = np.isin(cls, shared)
    y = np.array([C.CLASSES.index(c) for c in cls[s]])
    ps, prs = p[s], pred[s]
    k = int((prs == y).sum())
    out = {"n": int(s.sum()), "correct": k, "accuracy": k / s.sum(), "accuracy_ci": clopper_pearson(k, int(s.sum())),
           "balanced_accuracy": balanced_accuracy(ps, y),
           "confusion": {c: [int(((y == C.CLASSES.index(c)) & (prs == j)).sum()) for j in range(len(C.CLASSES))] for c in shared},
           "per_class": {}, "other_groups": {}}
    for c in shared:
        i = C.CLASSES.index(c)
        sel = y == i
        tp = int((prs[sel] == i).sum())
        fb = int((prs[sel] == C.BLAST).sum())
        out["per_class"][c] = {"n": int(sel.sum()), "recall": tp / sel.sum(), "recall_ci": clopper_pearson(tp, int(sel.sum())),
                               "called_blast": fb, "called_blast_rate": fb / sel.sum(), "called_blast_ci": clopper_pearson(fb, int(sel.sum()))}
    fb = int((prs == C.BLAST).sum())
    out["called_blast"] = fb
    out["called_blast_rate"] = fb / s.sum()
    out["called_blast_rate_class_mean"] = float(np.mean([v["called_blast_rate"] for v in out["per_class"].values()]))   # equal weight per class
    out["called_blast_ci"] = clopper_pearson(fb, int(s.sum()))
    out["blast_specificity"] = 1 - fb / s.sum()
    for c in sorted(set(cls[~s])):
        sel = cls == c
        fb = int((pred[sel] == C.BLAST).sum())
        out["other_groups"][c] = {"n": int(sel.sum()), "called_blast": fb, "called_blast_rate": fb / sel.sum(),
                                  "called_blast_ci": clopper_pearson(fb, int(sel.sum())),
                                  "predicted": {C.CLASSES[j]: int((pred[sel] == j).sum()) for j in range(len(C.CLASSES))}}
    if p_unmatched is not None:
        yu = np.array([C.CLASSES.index(c) for c in np.asarray(cls_unmatched)])
        ku = int((p_unmatched.argmax(1) == yu).sum())
        out["unmatched_scale"] = {"accuracy": ku / len(yu), "accuracy_ci": clopper_pearson(ku, len(yu)),
                                  "balanced_accuracy": balanced_accuracy(p_unmatched, yu),
                                  "called_blast_rate": float((p_unmatched.argmax(1) == C.BLAST).mean()),
                                  "recall": {c: float((p_unmatched[yu == C.CLASSES.index(c)].argmax(1) == C.CLASSES.index(c)).mean()) for c in shared}}
    return out


def bootstrap_ci(p, y, fn, n=C.BOOTSTRAP["n"], seed=C.BOOTSTRAP["seed"]):
    """Percentile CI over images resampled within class (image-level; patients are unknown)."""
    rng = np.random.default_rng(seed)
    by = [np.where(y == k)[0] for k in np.unique(y)]
    vals = []
    for _ in range(n):
        s = np.concatenate([rng.choice(b, len(b)) for b in by])
        vals.append(fn(p[s], y[s]))
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]
