"""GSECA coordinate search (paper Table 1 rules) on the validation set only; test and external images are never read.

Each cycle evaluates the three single-coordinate moves from the current point (batch +10, epochs x1.2, lr /10) and moves to
the best one (lowest validation loss), even if it is not better than the best so far, as in the original description;
moves beyond a limit are skipped. The search stops after two consecutive cycles without a new best validation loss.
The validation loss is the cross-entropy averaged over validation images (config.GSECA). A diverged candidate counts as
infinitely bad. The number of epochs is evaluated from the per-epoch history of one run per (lr, batch size): with a
constant learning rate and epoch-indexed random streams, training for 24 epochs passes through the 20-epoch state, so
this equals retraining from scratch (up to GPU non-determinism) at a fraction of the cost.
"""
import json

import numpy as np
import pandas as pd

import config as C
import trainer as T

G = C.GSECA
KEY = G["metric"]
C.RUNS.mkdir(parents=True, exist_ok=True)
(C.OUT / "gseca_selected.json").unlink(missing_ok=True)   # written again only when the search ends normally
log, cache = [], {}


def run_dir(lr, bs):
    return C.RUNS / f"search_lr{lr:.0e}_bs{bs}"


def evaluate(lr, bs, ep, cycle):
    key = (lr, bs, ep)
    if key not in cache:
        print(f"[cycle {cycle}] lr {lr:.0e}  batch {bs}  epochs {ep}", flush=True)
        hist = T.train_run(run_dir(lr, bs), lr, bs, ep, C.SEED, max_batches=C.SMOKE_BATCHES if C.SMOKE else 0)
        r = hist.iloc[ep - 1]
        bad = bool(r.diverged) or not np.isfinite(r[KEY])
        cache[key] = np.inf if bad else float(r[KEY])
        real = hist[~hist["padded"].fillna(False).astype(bool)] if "padded" in hist else hist
        log.append(dict(order=len(log) + 1, cycle=cycle, lr=lr, batch_size=bs, epochs=ep, val_loss=cache[key],
                        val_loss_balanced=float(r.val_loss) if not bad else np.inf, val_acc=float(r.val_acc), val_bal_acc=float(r.val_bal_acc),
                        val_errors=int(r.val_errors), train_loss=float(r.train_loss), train_acc_running=float(r.train_acc_running),
                        diverged=bad, epochs_actually_trained=int(min(len(real), ep))))
        pd.DataFrame(log).to_csv(C.OUT / "gseca_search_log.csv", index=False)
    return cache[key]


def trained_epochs(d):
    h = pd.read_csv(d / "history.csv")
    return len(h) - int(h["padded"].fillna(False).astype(bool).sum()) if "padded" in h else len(h)


def neighbours(lr, bs, ep):
    out = []
    if bs + G["batch_step"] <= G["batch_max"]:
        out.append((lr, bs + G["batch_step"], ep))
    e2 = int(round(ep * G["epoch_factor"]))
    if e2 <= G["epoch_max"]:
        out.append((lr, bs, e2))
    if lr * G["lr_step"] >= G["lr_min"] * (1 - 1e-9):
        out.append((float(f"{lr * G['lr_step']:.0e}"), bs, ep))
    return out


s = G["start"]
centre = (s["lr"], s["batch_size"], s["epochs"])
best_val, best_cfg, misses, cycle = evaluate(*centre, 0), centre, 0, 0
while True:
    cycle += 1
    cand = neighbours(*centre)
    if not cand:
        cycle -= 1
        break
    vals = [(evaluate(*c, cycle), i, c) for i, c in enumerate(cand)]
    v, _, winner = min(vals)                            # ties broken by rule order
    if v < best_val:
        best_val, best_cfg, misses = v, winner, 0
    else:
        misses += 1
    centre = winner
    if misses >= G["patience_cycles"]:
        break

if not np.isfinite(best_val):
    raise SystemExit("GSECA: every candidate diverged; no configuration can be selected (nothing written)")
sel = {"lr": best_cfg[0], "batch_size": best_cfg[1], "epochs": best_cfg[2], "val_loss": best_val, "metric": KEY,
       "n_cycles": cycle, "n_candidates": len(log), "n_training_runs": len({(r["lr"], r["batch_size"]) for r in log}),
       "total_epochs_trained": int(sum(trained_epochs(run_dir(lr, bs)) for lr, bs in {(r["lr"], r["batch_size"]) for r in log})),
       "search_complete": True, "code_sha": T.code_sha()}
json.dump(sel, open(C.OUT / "gseca_selected.json", "w"), indent=1)
print("selected", sel)
