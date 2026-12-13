"""Scores every finished final and control run once on the Munich test set and the Barcelona images.

Runs only when the GSECA search has finished and every planned final and control run has ended (finished or diverged)
under the current code and data; otherwise it stops with a non-zero exit status and scores nothing."""
import hashlib
import json
import sys

import config as C
import trainer as T

problems = []
sel_f = C.OUT / "gseca_selected.json"
sel = json.load(open(sel_f)) if sel_f.exists() else {}
if not sel.get("search_complete"):
    problems.append("the GSECA search has not finished (run './run_all.sh search')")

plan = []                                                 # (folder, planned settings)
for k, cfg in (("default", C.DEFAULT), ("selected", sel)):
    if cfg:
        for s in C.FINAL_SEEDS:
            plan.append((C.RUNS / f"final_{k}_seed{s}", dict(lr=cfg["lr"], batch_size=cfg["batch_size"], epochs=cfg["epochs"], seed=s,
                                                              view="full", colour_aug=True)))
for ctl in C.CONTROLS:
    for s in C.CONTROL_SEEDS:
        plan.append((C.RUNS / f"control_{ctl['name']}_seed{s}", dict(lr=C.DEFAULT["lr"], batch_size=C.DEFAULT["batch_size"],
                                                                     epochs=C.DEFAULT["epochs"], seed=s, view=ctl["view"],
                                                                     colour_aug=ctl["colour_aug"])))
now = T.code_sha()
records = {}
for d, want in plan:
    try:
        rec = T.check_finished_record(d, **want)
    except RuntimeError as e:
        problems.append(str(e))
        continue
    if rec is None:
        problems.append(f"{d.name} has not ended")
    else:
        records[d] = (rec, want)

if not problems:                                          # image caches must be the ones the runs were trained against
    summ = json.load(open(C.RESULTS / "data_summary.json"))["cache_sha256"]
    for name, h in summ.items():
        g = hashlib.sha256()
        with open(C.CACHE / f"{name}.npy", "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 24), b""):
                g.update(blk)
        if g.hexdigest() != h:
            problems.append(f"cache/{name}.npy differs from the one recorded in data_summary.json")
if problems:
    print("scoring held:\n  " + "\n  ".join(problems))
    sys.exit(1)

pred_sha = T.code_sha(T.CODE_FILES + ["06_predict.py"])
for d, (rec, want) in records.items():
    if rec["status"] != "finished":
        print(f"{d.name}: diverged, not scored")
        continue
    done = d / "predicted.json"
    if done.exists():
        r = json.load(open(done))
        if r.get("code_sha") == now and r.get("predict_sha") == pred_sha and T.predictions_intact(d):
            print(f"{d.name}: already scored")
            continue
        done.unlink()                                     # incomplete, altered or from other code: score again
    print(f"{d.name}: scoring", flush=True)
    model = T.load_model(d)
    T.predict_test(model, d, view=want["view"])
    T.predict_external(model, d, view=want["view"])
    T.json_atomic(T.prediction_record(d, code_sha=now, predict_sha=pred_sha), str(done))
print("all finished runs scored")
