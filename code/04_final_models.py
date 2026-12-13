"""Trains the a-priori or the GSECA-selected configuration with several seeds. Training only: the test and external
images are scored by 06_predict.py after every planned run has ended."""
import argparse
import json

import config as C
import trainer as T

ap = argparse.ArgumentParser()
ap.add_argument("--config", choices=["default", "selected"], required=True)
a = ap.parse_args()
if a.config == "default":
    cfg = C.DEFAULT
else:
    f = C.OUT / "gseca_selected.json"
    if not f.exists() or not json.load(open(f)).get("search_complete"):
        raise SystemExit("the GSECA search has not finished: run 03_gseca_search.py first")
    cfg = json.load(open(f))
for seed in C.FINAL_SEEDS:
    d = C.RUNS / f"final_{a.config}_seed{seed}"
    settings = dict(lr=cfg["lr"], batch_size=cfg["batch_size"], seed=seed, view="full", colour_aug=True)
    rec = T.check_finished_record(d, epochs=cfg["epochs"], **settings)
    if rec:
        print(f"{d.name}: already {rec['status']}")
        continue
    print(f"{d.name}: lr {cfg['lr']:.0e}, batch {cfg['batch_size']}, epochs {cfg['epochs']}", flush=True)
    T.train_run(d, epochs=cfg["epochs"], save_weights=True, fixed_epochs=True, max_batches=C.SMOKE_BATCHES if C.SMOKE else 0, **settings)
    rec = T.finish_run(d, cfg["epochs"], **settings)
    if rec["status"] == "diverged":
        print(f"{d.name} DIVERGED: left out of the ensemble, not replaced", flush=True)
