"""Collects every scored run into results/summary.json and the result tables. Stops (non-zero exit) unless every planned
final and control run has ended and every finished run has been scored by 06_predict.py."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

import config as C
import trainer as T
from metrics import (balanced_accuracy, balanced_accuracy_interval, blast_auc, bootstrap_ci, external_metrics, macro_f1,
                     point_metrics)

PCOLS = [f"p{i}" for i in range(len(C.CLASSES))]
PLAN = {"default": ("final_default", C.FINAL_SEEDS), "selected": ("final_selected", C.FINAL_SEEDS),
        **{c["name"]: (f"control_{c['name']}", C.CONTROL_SEEDS) for c in C.CONTROLS}}

# ---------- every planned run must have ended, and every finished run must have been scored
status, problems = {}, []
for k, (pre, seeds) in PLAN.items():
    for s in seeds:
        d = C.RUNS / f"{pre}_seed{s}"
        f = d / "trained.json"
        if not f.exists():
            problems.append(f"{d.name} has not ended")
            continue
        rec = json.load(open(f))
        status[(k, s)] = rec
        if rec["status"] == "finished" and not T.predictions_intact(d):
            problems.append(f"{d.name} has not been scored, or its prediction files are incomplete or altered (run 06_predict.py)")
if problems:
    print("evaluation held:\n  " + "\n  ".join(problems))
    sys.exit(1)


def finished_seeds(k):
    return [s for s in PLAN[k][1] if status[(k, s)]["status"] == "finished"]


def probs(f, kind):
    d = pd.read_csv(f)
    T.check_prediction_frame(d, kind, f)
    return d[PCOLS].to_numpy(), d


_RUN = {}


def load_run(k, s):
    """Test, external and unscaled external predictions of one run, with the identifiers they were scored on."""
    if (k, s) not in _RUN:
        d = C.RUNS / f"{PLAN[k][0]}_seed{s}"
        _RUN[(k, s)] = (probs(d / "test_predictions.csv", "test"), probs(d / "external_predictions.csv", "external"),
                        probs(d / "external_predictions_unmatched.csv", "unmatched"))
    return _RUN[(k, s)]


REF = None


def ids_of(run):
    (_, d), (_, de), (_, du) = run
    return (d.idx.to_numpy(), d.file.to_numpy(), d.y.to_numpy(), de.idx.to_numpy(), de.image_id.to_numpy(), de.cls.to_numpy(),
            du.idx.to_numpy(), du.image_id.to_numpy())


def ensemble(k, seeds):
    """Probabilities averaged over the given seeds of model k (None if no seed). Every run must cover the same images."""
    global REF
    if not seeds:
        return None
    runs = [load_run(k, s) for s in seeds]
    for r in runs:
        ids = ids_of(r)
        if REF is None:
            REF = ids
        assert all(np.array_equal(a, b) for a, b in zip(ids, REF)), f"{k}: runs were scored on different images or labels"
    (_, d), (_, de), (_, du) = runs[0]
    return {"p": np.mean([r[0][0] for r in runs], 0), "pe": np.mean([r[1][0] for r in runs], 0), "pu": np.mean([r[2][0] for r in runs], 0),
            "y": d.y.to_numpy(), "d": d, "de": de, "du": du, "seeds": list(seeds)}


meta = T.metadata().set_index("idx")
ext_meta = T.external_metadata().set_index("idx")


def summarise(k, seeds):
    e = ensemble(k, seeds)
    if e is None:
        return None
    y, de = e["y"], e["de"]
    per_seed = []
    for s in seeds:
        (p, d), (pe, _), _ = load_run(k, s)
        m, em = point_metrics(p, y), external_metrics(pe, de.cls.values)
        h = pd.read_csv(C.RUNS / f"{PLAN[k][0]}_seed{s}" / "history.csv").iloc[-1]
        per_seed.append({"seed": s, "accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"], "macro_f1": m["macro_f1"],
                         "blast_auc": m["blast"]["auc"], "ece": m["ece"], "external_accuracy": em["accuracy"],
                         "external_balanced_accuracy": em["balanced_accuracy"], "external_called_blast_rate": em["called_blast_rate"],
                         "final_val_loss": float(h.val_loss_unweighted), "final_val_bal_acc": float(h.val_bal_acc)})
    m = point_metrics(e["p"], y)
    m["balanced_accuracy_ci"] = balanced_accuracy_interval(e["p"], y)
    m["macro_f1_ci"] = bootstrap_ci(e["p"], y, macro_f1)
    m["blast"]["auc_ci"] = bootstrap_ci(e["p"], y, blast_auc)
    # sensitivity: test images that the feasibility check had already used are left out
    fresh = meta.loc[e["d"].idx.values, "pilot_partition"].fillna("").eq("").to_numpy()
    mf = point_metrics(e["p"][fresh], y[fresh])
    m["without_pilot_images"] = {"n": int(fresh.sum()), "n_left_out": int((~fresh).sum()), "balanced_accuracy": mf["balanced_accuracy"],
                                 "blast_sensitivity": mf["blast"]["sensitivity"], "blast_specificity": mf["blast"]["specificity"],
                                 "blast_auc": mf["blast"]["auc"]}
    em = external_metrics(e["pe"], de.cls.values, e["pu"], e["du"].cls.values)
    sh = de.set.values == "shared"
    ye = np.array([C.CLASSES.index(c) for c in de.cls.values[sh]])
    em["balanced_accuracy_ci"] = balanced_accuracy_interval(e["pe"][sh], ye)
    unseen = ~ext_meta.loc[de.idx.values, "pilot_scored"].astype(bool).to_numpy()
    em["not_scored_in_pilot"] = {c: {"n": int((unseen & (de.cls.values == c)).sum()),
                                     "recall": float((e["pe"][unseen & (de.cls.values == c)].argmax(1) == C.CLASSES.index(c)).mean())
                                     if (unseen & (de.cls.values == c)).any() else None,
                                     "called_blast_rate": float((e["pe"][unseen & (de.cls.values == c)].argmax(1) == C.BLAST).mean())
                                     if (unseen & (de.cls.values == c)).any() else None}
                                 for c in em["per_class"]}
    sd = lambda q: float(np.std([s[q] for s in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0
    return {"n_seeds": len(seeds), "seeds": list(seeds), "internal": m, "external": em, "per_seed": per_seed,
            "seed_summary": {q: {"mean": float(np.mean([s[q] for s in per_seed])), "sd": sd(q),
                                 "range": [float(min(s[q] for s in per_seed)), float(max(s[q] for s in per_seed))]}
                             for q in ("accuracy", "balanced_accuracy", "blast_auc", "external_accuracy", "external_balanced_accuracy",
                                       "external_called_blast_rate")}}


S = {"smoke_test": C.SMOKE}
S["data"] = json.load(open(C.RESULTS / "data_summary.json"))
S["shortcut_baselines"] = json.load(open(C.OUT / "shortcut_baselines.json"))
S["mask_qc"] = json.load(open(C.OUT / "mask_qc.json"))
S["planned_seeds"] = {k: list(v[1]) for k, v in PLAN.items()}
S["diverged_runs"] = sorted(f"{PLAN[k][0]}_seed{s}" for (k, s), r in status.items() if r["status"] == "diverged")
S["search_dirs_with_test_or_external_predictions"] = sorted(
    d.name for d in C.RUNS.glob("search_*") if any((d / f).exists() for f in ("test_predictions.csv", "external_predictions.csv", "predicted.json")))

# environments of the training runs (cloud sessions may differ in CPU or GPU; all are reported) and of this report
envs = {}
for (k, s), r in status.items():
    for e in r["environments"]:                          # a run resumed on another machine lists each machine
        envs.setdefault(json.dumps(e, sort_keys=True), []).append(f"{PLAN[k][0]}_seed{s}")
S["training_environments"] = [dict(environment=json.loads(k), runs=sorted(v)) for k, v in sorted(envs.items(), key=lambda kv: -len(kv[1]))]
S["environment"] = S["training_environments"][0]["environment"]          # the environment of most training runs
S["report_environment"] = T.environment()

# every training run and the search must come from the same code, split and caches
S["code_versions"] = {}
for (k, s), r in status.items():
    S["code_versions"].setdefault(r["code_sha"], []).append(f"{PLAN[k][0]}_seed{s}")
S["gseca"] = json.load(open(C.OUT / "gseca_selected.json"))
S["code_versions"].setdefault(S["gseca"]["code_sha"], []).append("gseca_search")
S["gseca"]["log"] = pd.read_csv(C.OUT / "gseca_search_log.csv").to_dict("records")

S["frozen"] = {}
for v in ("full", "background", "cell"):
    f = C.RUNS / f"frozen_{v}" / "test_predictions.csv"
    if f.exists():
        p, d = probs(f, "test")
        m = point_metrics(p, d.y.to_numpy())
        m["balanced_accuracy_ci"] = balanced_accuracy_interval(p, d.y.to_numpy())
        S["frozen"][v] = {k: m[k] for k in m if k not in ("per_class",)}
        fe = C.RUNS / f"frozen_{v}" / "external_predictions.csv"
        if fe.exists():
            pe, de = probs(fe, "external")
            S["frozen"][v]["external"] = external_metrics(pe, de.cls.values)

S["finished_seeds"] = {k: finished_seeds(k) for k in PLAN}
models = {k: summarise(k, finished_seeds(k)) for k in PLAN}
models["default_control_seeds"] = summarise("default", [s for s in finished_seeds("default") if s in C.CONTROL_SEEDS])
S["primary_model"] = "selected"                    # fixed in advance
if not models["selected"]:
    raise SystemExit("every run of the GSECA-selected configuration diverged: the primary model cannot be estimated")

# red-cell scale factor: bootstrap over images (red cells of one image are not independent)
rbc = pd.read_csv(C.RESULTS / "rbc_diameters.csv")
rbc = rbc[rbc.kept]
rng = np.random.default_rng(C.BOOTSTRAP["seed"])


def med_boot(src):
    g = rbc[rbc.source == src]
    by = [v.rbc_diameter_px.to_numpy() for _, v in g.groupby("image")]
    return lambda: np.median(np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))]))


bm, bb = med_boot("Munich"), med_boot("Barcelona")
sf = [bm() / bb() for _ in range(C.BOOTSTRAP["n"])]
S["scale_factor_ci"] = [float(np.percentile(sf, 2.5)), float(np.percentile(sf, 97.5))]


def mcnemar(a, b):
    """a, b: per-image correctness of two models on the same images."""
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    return {"only_first_correct": n10, "only_second_correct": n01, "accuracy_first": float(a.mean()), "accuracy_second": float(b.mean()),
            "exact_p": float(binomtest(n10, n10 + n01).pvalue) if n10 + n01 else 1.0}


def paired_bal_diff(pa, pb, y):
    """Difference in balanced accuracy (a minus b) with a class-stratified paired bootstrap CI."""
    r = np.random.default_rng(C.BOOTSTRAP["seed"])
    by = [np.where(y == k)[0] for k in np.unique(y)]
    vals = []
    for _ in range(C.BOOTSTRAP["n"]):
        s = np.concatenate([r.choice(b, len(b)) for b in by])
        vals.append(balanced_accuracy(pa[s], y[s]) - balanced_accuracy(pb[s], y[s]))
    return {"difference": float(balanced_accuracy(pa, y) - balanced_accuracy(pb, y)),
            "ci": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}


# paired comparisons: both ensembles rebuilt over the seeds that finished on both sides
S["paired"] = {}
for a, b, a_seeds in [("selected", "default", C.FINAL_SEEDS)] + [("default", c["name"], C.CONTROL_SEEDS) for c in C.CONTROLS]:
    common = [s for s in a_seeds if s in finished_seeds(a) and s in finished_seeds(b)]
    name = f"{'default_control_seeds' if a == 'default' else a}_vs_{b}"
    if not common:
        S["paired"][name] = None
        continue
    ga, gb = ensemble(a, common), ensemble(b, common)
    sh = ga["de"].set.values == "shared"
    ye = np.array([C.CLASSES.index(c) for c in ga["de"].cls.values[sh]])
    S["paired"][name] = {
        "seeds": common,
        "internal": mcnemar(ga["p"].argmax(1) == ga["y"], gb["p"].argmax(1) == gb["y"]),
        "external": mcnemar(ga["pe"][sh].argmax(1) == ye, gb["pe"][sh].argmax(1) == ye),
        "internal_balanced_accuracy": paired_bal_diff(ga["p"], gb["p"], ga["y"]),
        "external_balanced_accuracy": paired_bal_diff(ga["pe"][sh], gb["pe"][sh], ye),
        "a_internal_balanced_accuracy": balanced_accuracy(ga["p"], ga["y"]), "b_internal_balanced_accuracy": balanced_accuracy(gb["p"], gb["y"]),
        "a_internal_balanced_accuracy_ci": balanced_accuracy_interval(ga["p"], ga["y"]),
        "b_internal_balanced_accuracy_ci": balanced_accuracy_interval(gb["p"], gb["y"]),
        "a_external_balanced_accuracy": balanced_accuracy(ga["pe"][sh], ye), "b_external_balanced_accuracy": balanced_accuracy(gb["pe"][sh], ye),
        "a_external_called_blast_rate": float((ga["pe"][sh].argmax(1) == C.BLAST).mean()),
        "b_external_called_blast_rate": float((gb["pe"][sh].argmax(1) == C.BLAST).mean()),
        "seed_matched_balanced_accuracy_differences": [
            float(point_metrics(load_run(a, s)[0][0], ga["y"])["balanced_accuracy"] - point_metrics(load_run(b, s)[0][0], ga["y"])["balanced_accuracy"])
            for s in common]}

S["models"] = {k: g for k, g in models.items() if g}
for k in S["models"]:
    e = ensemble("default" if k == "default_control_seeds" else k, S["models"][k]["seeds"])
    pd.DataFrame(dict(idx=e["d"].idx, file=e["d"].file, y=e["y"], **{c: e["p"][:, i] for i, c in enumerate(PCOLS)})).to_csv(
        C.OUT / f"ensemble_test_predictions_{k}.csv", index=False)
    pd.DataFrame(dict(idx=e["de"].idx, image_id=e["de"].image_id, set=e["de"].set, cls=e["de"].cls,
                      **{c: e["pe"][:, i] for i, c in enumerate(PCOLS)})).to_csv(C.OUT / f"ensemble_external_predictions_{k}.csv", index=False)

# training histories of the finished final runs (rows actually trained)
H = []
for k in ("default", "selected"):
    for s in finished_seeds(k):
        h = pd.read_csv(C.RUNS / f"{PLAN[k][0]}_seed{s}" / "history.csv")
        if "padded" in h:
            h = h[~h.padded.fillna(False).astype(bool)]
        H.append(h.assign(model=k, seed=s))
pd.concat(H).to_csv(C.OUT / "training_histories.csv", index=False)

json.dump(S, open(C.OUT / "summary.json", "w"), indent=1, default=float)

# tables
prim = S["models"][S["primary_model"]]
rows = []
for c in C.CLASSES:
    i, e = prim["internal"]["per_class"][c], prim["external"]["per_class"].get(c, {})
    rows.append({"class": c, "internal_n": i["support"], "precision": i["precision"], "recall": i["recall"],
                 "recall_ci_low": i["recall_ci"][0], "recall_ci_high": i["recall_ci"][1], "f1": i["f1"], "specificity": i["specificity"],
                 "auc": i["auc"], "external_n": e.get("n"), "external_recall": e.get("recall"),
                 "external_recall_ci_low": e.get("recall_ci", [None])[0], "external_recall_ci_high": e.get("recall_ci", [None, None])[1],
                 "external_called_blast_rate": e.get("called_blast_rate")})
pd.DataFrame(rows).to_csv(C.OUT / "table_per_class_primary.csv", index=False)
comp = []
for name, g in S["models"].items():
    i, e = g["internal"], g["external"]
    comp.append({"model": name, "seeds": g["n_seeds"], "accuracy": i["accuracy"], "acc_ci_low": i["accuracy_ci"][0], "acc_ci_high": i["accuracy_ci"][1],
                 "balanced_accuracy": i["balanced_accuracy"], "bal_ci_low": i["balanced_accuracy_ci"][0], "bal_ci_high": i["balanced_accuracy_ci"][1],
                 "macro_f1": i["macro_f1"], "blast_sensitivity": i["blast"]["sensitivity"], "blast_specificity": i["blast"]["specificity"],
                 "blast_auc": i["blast"]["auc"], "ece": i["ece"], "ece_balanced": i["ece_balanced"],
                 "ext_accuracy": e["accuracy"], "ext_balanced_accuracy": e["balanced_accuracy"], "ext_called_blast_rate": e["called_blast_rate"],
                 "ext_unmatched_balanced_accuracy": e["unmatched_scale"]["balanced_accuracy"]})
pd.DataFrame(comp).to_csv(C.OUT / "table_model_comparison.csv", index=False)
print(pd.DataFrame(comp).round(4).to_string(index=False))
