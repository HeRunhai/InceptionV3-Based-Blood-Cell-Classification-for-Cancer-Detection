"""Controls with the a-priori configuration: centre (cell) masked, surround (background) masked, and no colour
augmentation. Training only: scoring is done by 06_predict.py."""
import argparse

import config as C
import trainer as T

ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="*", help="names of controls to run (default: all)")
a = ap.parse_args()
for ctl in C.CONTROLS:
    if a.only and ctl["name"] not in a.only:
        continue
    for seed in C.CONTROL_SEEDS:
        d = C.RUNS / f"control_{ctl['name']}_seed{seed}"
        settings = dict(lr=C.DEFAULT["lr"], batch_size=C.DEFAULT["batch_size"], seed=seed, view=ctl["view"], colour_aug=ctl["colour_aug"])
        rec = T.check_finished_record(d, epochs=C.DEFAULT["epochs"], **settings)
        if rec:
            print(f"{d.name}: already {rec['status']}")
            continue
        print(d.name, flush=True)
        T.train_run(d, epochs=C.DEFAULT["epochs"], save_weights=True, fixed_epochs=True, max_batches=C.SMOKE_BATCHES if C.SMOKE else 0, **settings)
        rec = T.finish_run(d, C.DEFAULT["epochs"], **settings)
        if rec["status"] == "diverged":
            print(f"{d.name} DIVERGED: left out, not replaced", flush=True)
