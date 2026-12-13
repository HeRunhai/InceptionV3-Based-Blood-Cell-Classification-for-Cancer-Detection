"""InceptionV3 fine-tuning on the cached Munich images. Training reads only the training and validation partitions.
The test partition is read only by predict_test() and the Barcelona images only by predict_external(); both are called
only by 06_predict.py, after every planned training run has ended."""
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import Inception_V3_Weights, inception_v3

import config as C

CODE_FILES = ["config.py", "trainer.py", "00_prepare_data.py", "03_gseca_search.py", "04_final_models.py", "05_controls.py"]


def code_sha(files=CODE_FILES):
    """Hash of the code, split, manifests and image-cache checksums that determine a run; recorded in every run folder."""
    import hashlib
    h = hashlib.sha256()
    here = os.path.dirname(os.path.abspath(__file__))
    for f in list(files) + [C.RESULTS / "munich_images_and_split.csv", C.RESULTS / "barcelona_external_images.csv",
                            C.RESULTS / "data_summary.json"]:
        h.update(open(f if os.path.isabs(str(f)) else os.path.join(here, f), "rb").read())
    return h.hexdigest()[:16]


def once(name, files):
    """Baselines that score the test set run once per code and data version: returns a function that marks the step done,
    or exits if it already ran with this fingerprint (so later stages never score the test set again)."""
    import sys
    fp, f = code_sha(files), C.OUT / f"{name}.done.json"
    if f.exists() and json.load(open(f)).get("fingerprint") == fp:
        print(f"{name}: already computed with this code and data; not recomputed")
        sys.exit(0)
    C.OUT.mkdir(exist_ok=True)
    return lambda: json_atomic({"fingerprint": fp}, str(f))


def environment():
    import platform, subprocess
    import torchvision
    sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
    mac = platform.system() == "Darwin"
    mem = sh("sysctl -n hw.memsize") if mac else str(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    cpu = sh("sysctl -n machdep.cpu.brand_string") if mac else sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2")
    return {"python": platform.python_version(), "torch": torch.__version__.split("+")[0], "torchvision": torchvision.__version__.split("+")[0],
            "os": f"macOS {platform.mac_ver()[0]}" if mac else f"{platform.system()} {platform.release()}",
            "chip": cpu or platform.processor(),
            "ram_gb": round(int(mem) / 2**30) if mem.isdigit() else None,
            "device": "Apple GPU via Metal Performance Shaders (MPS)" if DEVICE.type == "mps" else
                      (torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"),
            "precision": "bfloat16 mixed precision" if BF16 else "float32"}

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
BF16 = DEVICE.type == "mps" or (DEVICE.type == "cuda" and torch.cuda.is_bf16_supported())
AMP = dict(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=BF16)   # bf16 mixed precision with fp32 weights; fp32 where bf16 is unsupported
_CACHE = {}


def array(name):
    if name not in _CACHE:
        _CACHE[name] = np.load(C.CACHE / f"{name}.npy", mmap_mode="r")
    return _CACHE[name]


def metadata():
    if "meta" not in _CACHE:
        _CACHE["meta"] = pd.read_csv(C.RESULTS / "munich_images_and_split.csv")
    return _CACHE["meta"]


def external_metadata():
    if "ext" not in _CACHE:
        _CACHE["ext"] = pd.read_csv(C.RESULTS / "barcelona_external_images.csv")
    return _CACHE["ext"]


def subset(partition):
    m = metadata()
    assert partition in ("train", "val", "test")
    s = m[m.partition == partition]
    return s.idx.to_numpy(), s.cls.map({c: i for i, c in enumerate(C.CLASSES)}).to_numpy()


def class_weights():
    _, y = subset("train")
    n = np.bincount(y, minlength=len(C.CLASSES)).astype(float)
    w = len(y) / (len(C.CLASSES) * n)                   # inverse frequency; mean 1 over training images
    return torch.tensor(w, dtype=torch.float32)


def weighted_ce(logits, t, w):
    """Sum of per-image weighted cross-entropies divided by the number of images (fixed weights, not renormalised per batch)."""
    return (w[t] * F.cross_entropy(logits, t, reduction="none")).sum() / len(t)


_MEAN = torch.tensor(C.IMAGENET_MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(C.IMAGENET_STD).view(1, 3, 1, 1)
yy, xx = torch.meshgrid(torch.arange(C.IMG), torch.arange(C.IMG), indexing="ij")
_DISC = (torch.hypot(yy - (C.IMG - 1) / 2, xx - (C.IMG - 1) / 2) / C.IMG <= C.MASK_RADIUS).view(1, 1, C.IMG, C.IMG)


def load(idx, cache="munich_299"):
    a = array(cache)
    o = np.argsort(idx)
    x = np.empty((len(idx), C.IMG, C.IMG, 3), np.uint8)
    x[o] = a[np.asarray(idx)[o]]                        # sorted reads from the memory map
    return torch.from_numpy(x).to(DEVICE).permute(0, 3, 1, 2).float().div_(255)


def visible(view):
    """1 where the network sees the image, 0 where it is masked (the disc is symmetric under the dihedral transforms)."""
    d = _DISC.to(DEVICE).float()
    return {"full": torch.ones_like(d), "background": 1 - d, "cell": d}[view]


def augment(x, gen, colour, view="full"):
    """Random dihedral transform per image; optional colour jitter (values in [0, 1]). The contrast mean is taken over the
    visible region only, so that a masked region cannot influence the visible one."""
    k = torch.randint(0, 4, (len(x),), generator=gen)
    flip = torch.randint(0, 2, (len(x),), generator=gen).bool()
    out = torch.empty_like(x)
    for r in range(4):
        for f in (False, True):
            sel = ((k == r) & (flip == f)).nonzero().flatten().to(x.device)
            if len(sel):
                v = torch.rot90(x[sel], r, dims=(2, 3))
                out[sel] = v.flip(3) if f else v
    if colour:
        j = C.COLOUR_JITTER
        u = lambda a: (1 + (2 * torch.rand(len(x), 1, 1, 1, generator=gen) - 1) * a).to(x.device)
        out = out * u(j["brightness"])
        v = visible(view)
        m = (out * v).sum((1, 2, 3), keepdim=True) / (3 * v.sum())
        out = (out - m) * u(j["contrast"]) + m
        g = out.mean(1, keepdim=True)
        out = (out - g) * u(j["saturation"]) + g
        out = out + ((2 * torch.rand(len(x), 3, 1, 1, generator=gen) - 1) * j["channel_shift"]).to(x.device)
        out = out.clamp(0, 1)
    return out


def normalise(x, view):
    """Masked regions are set to the ImageNet mean (0 after normalisation)."""
    x = (x - _MEAN.to(DEVICE)) / _STD.to(DEVICE)
    if view == "background":
        x = x.masked_fill(_DISC.to(DEVICE), 0.0)
    elif view == "cell":
        x = x.masked_fill(~_DISC.to(DEVICE), 0.0)
    else:
        assert view == "full"
    return x


def build_model(n_classes=len(C.CLASSES)):
    m = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    m.AuxLogits.fc = nn.Linear(m.AuxLogits.fc.in_features, n_classes)
    return m.to(DEVICE)


@torch.no_grad()
def predict(model, idx, view, cache="munich_299"):
    model.eval()
    out = []
    for i in range(0, len(idx), C.TRAIN["eval_batch_size"]):
        logits = model(normalise(load(idx[i:i + C.TRAIN["eval_batch_size"]], cache), view))   # float32
        out.append(F.softmax(logits.float(), 1).cpu())
    return torch.cat(out).numpy()


def mean_ce(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def balanced_ce(p, y):
    """Mean over classes of the per-class mean cross-entropy (the class-weighted training objective)."""
    return float(np.mean([mean_ce(p[y == k], y[y == k]) for k in np.unique(y)]))


def balanced_acc(p, y):
    return float(np.mean([(p[y == k].argmax(1) == k).mean() for k in np.unique(y)]))


def write_history(hist, f):
    pd.DataFrame(hist).to_csv(f + ".tmp", index=False)
    os.replace(f + ".tmp", f)


def finished(out_dir, epochs):
    """True if the run has exactly `epochs` epochs and did not diverge; diverged runs are never scored."""
    h = pd.read_csv(os.path.join(out_dir, "history.csv"))
    if len(h) != epochs:
        raise RuntimeError(f"{out_dir}: history has {len(h)} epochs, expected {epochs}")
    last = h.iloc[-1]
    return not bool(last.diverged) and np.isfinite(last.val_loss)


def train_run(out_dir, lr, batch_size, epochs, seed, view="full", colour_aug=True, save_weights=False, max_batches=0, fixed_epochs=False):
    """Trains (or resumes) one run up to `epochs`; returns the history. Reads only the training and validation partitions.
    fixed_epochs: the run may never be extended or shortened (final and control runs); search runs are extended."""
    os.makedirs(out_dir, exist_ok=True)
    tr_idx, tr_y = subset("train")
    va_idx, va_y = subset("val")
    if max_batches:                                     # smoke test only
        r = np.random.default_rng(0)
        tr_sel = r.choice(len(tr_idx), max_batches * batch_size, replace=False)
        va_sel = np.concatenate([r.choice(np.where(va_y == k)[0], min(20, (va_y == k).sum()), replace=False) for k in range(len(C.CLASSES))])
        tr_idx, tr_y, va_idx, va_y = tr_idx[tr_sel], tr_y[tr_sel], va_idx[va_sel], va_y[va_sel]
    hist_f, state_f = os.path.join(out_dir, "history.csv"), os.path.join(out_dir, "state.pt")
    hist = pd.read_csv(hist_f).to_dict("records") if os.path.exists(hist_f) else []
    for r in hist:                                        # CSV round trip: empty "padded" cells become NaN
        r["padded"] = bool(r.get("padded")) and r.get("padded") == r.get("padded")
    cfg_f = os.path.join(out_dir, "config.json")
    want = dict(lr=lr, batch_size=batch_size, seed=seed, view=view, colour_aug=colour_aug, classes=list(C.CLASSES),
                smoke=bool(max_batches), code_sha=code_sha(), **({"epochs": epochs} if fixed_epochs else {}))
    if hist or os.path.exists(state_f):                 # never continue a run under other settings, code, split or caches
        if not os.path.exists(cfg_f):
            raise RuntimeError(f"{out_dir} has training history but no config.json; delete the folder to retrain")
        have = json.load(open(cfg_f))
        diff = {k: (have.get(k), v) for k, v in want.items() if have.get(k) != v}
        if diff:
            raise RuntimeError(f"{out_dir} was trained with other settings or code {diff}; delete the folder to retrain")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "segments.jsonl"), "a") as fh:   # one line per (re)start: code, first epoch, machine
        fh.write(json.dumps(dict(code_sha=want["code_sha"], from_epoch=len(hist) + 1, environment=environment())) + "\n")
    torch.manual_seed(seed)
    model = build_model()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    w = class_weights().to(DEVICE)
    st = torch.load(state_f, map_location=DEVICE) if os.path.exists(state_f) else None
    if st is not None and st.get("epoch") == len(hist) + 1 and "rec" in st:   # stopped after the checkpoint, before the history
        hist.append(st["rec"])
        write_history(hist, hist_f)
    if hist and hist[-1]["diverged"] and len(hist) < epochs:   # a diverged run stays diverged
        hist += [{**hist[-1], "epoch": e, "seconds": 0, "padded": True} for e in range(len(hist) + 1, epochs + 1)]
        write_history(hist, hist_f)
    if hist:
        if len(hist) >= epochs:
            final_f = os.path.join(out_dir, "model_final.pt")
            if save_weights and not os.path.exists(final_f) and st is not None and not hist[-1]["diverged"]:
                save_atomic(st["model"], final_f)      # stopped before the final weights were written
            return pd.DataFrame(hist[:epochs])
        if st.get("epoch", len(hist)) != len(hist):
            raise RuntimeError(f"{out_dir}: checkpoint is from epoch {st.get('epoch')}, history has {len(hist)} epochs")
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
    json.dump(dict(**want, device=str(DEVICE), torch=torch.__version__, class_weight_values=w.tolist(), **C.TRAIN),
              open(cfg_f, "w"), indent=1)
    pv = None
    for ep in range(len(hist) + 1, epochs + 1):
        t0 = time.time()
        model.train()
        torch.manual_seed(seed * 1000 + ep)              # dropout; epoch-indexed so that resuming gives the same stream
        gen = torch.Generator().manual_seed(seed * 1000 + ep)
        order = np.random.default_rng([seed, ep]).permutation(len(tr_idx))
        n = correct = 0
        sum_wce = 0.0
        diverged = False
        for b in range(0, len(order), batch_size):
            sel = order[b:b + batch_size]
            x = normalise(augment(load(tr_idx[sel]), gen, colour_aug, view), view)
            t = torch.from_numpy(tr_y[sel]).to(DEVICE)
            with torch.autocast(**AMP):
                out = model(x)
            logits, aux = out.logits.float(), out.aux_logits.float()
            main = weighted_ce(logits, t, w)
            loss = main + C.TRAIN["aux_loss_weight"] * weighted_ce(aux, t, w)
            if not torch.isfinite(loss):                # no update from a non-finite loss
                diverged = True
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sum_wce += main.item() * len(sel)
            n += len(sel)
            correct += (logits.argmax(1) == t).sum().item()
        pv = predict(model, va_idx, view)
        ok = np.isfinite(pv).all()
        diverged = diverged or not ok                   # also catches a NaN from the last optimizer step
        ok = ok and not diverged                        # a diverged epoch has no valid validation result
        rec = dict(epoch=ep, seconds=round(time.time() - t0, 1),
                   train_loss=sum_wce / max(n, 1) if not diverged else np.inf,   # class-weighted loss per image, running over the epoch
                   train_acc_running=correct / max(n, 1),
                   val_loss=balanced_ce(pv, va_y) if ok else np.inf,
                   val_loss_unweighted=mean_ce(pv, va_y) if ok else np.inf,
                   val_acc=float((pv.argmax(1) == va_y).mean()) if ok else 0.0,
                   val_bal_acc=balanced_acc(pv, va_y) if ok else 0.0,
                   val_errors=int((pv.argmax(1) != va_y).sum()) if ok else len(va_y), diverged=diverged, padded=False)
        rec = {k: (v.item() if hasattr(v, "item") else v) for k, v in rec.items()}   # plain Python values for torch.load
        hist.append(rec)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep, "rec": rec}, state_f + ".tmp")
        os.replace(state_f + ".tmp", state_f)            # checkpoint first, then the history that points to it
        write_history(hist, hist_f)
        print(f"  ep {ep:2d}  {rec['seconds']:5.0f}s  train {rec['train_loss']:.4f}/{rec['train_acc_running']:.4f}  "
              f"val {rec['val_loss_unweighted']:.4f}/{rec['val_bal_acc']:.4f} ({rec['val_errors']} wrong)", flush=True)
        if diverged:                                    # record the failure and fill the remaining epochs
            for e2 in range(ep + 1, epochs + 1):
                hist.append({**rec, "epoch": e2, "seconds": 0, "padded": True})
            write_history(hist, hist_f)
            break
    if pv is not None and not hist[-1]["diverged"]:
        pd.DataFrame(dict(idx=va_idx, y=va_y, **{f"p{i}": pv[:, i] for i in range(len(C.CLASSES))})).to_csv(
            os.path.join(out_dir, f"val_predictions_epoch{len(hist)}.csv"), index=False)
    if save_weights and not hist[-1]["diverged"]:
        save_atomic(model.state_dict(), os.path.join(out_dir, "model_final.pt"))
    return pd.DataFrame(hist[:epochs])


def save_atomic(obj, f):
    """Writes to a temporary file and renames it, so an interruption (e.g. a cloud disconnect) never leaves a truncated file."""
    torch.save(obj, f + ".tmp")
    os.replace(f + ".tmp", f)


def json_atomic(obj, f):
    with open(f + ".tmp", "w") as h:
        json.dump(obj, h, indent=1)
    os.replace(f + ".tmp", f)


def finish_run(out_dir, epochs, **settings):
    """Records the end state of a final or control run (finished or diverged); 06_predict.py scores only finished runs."""
    ok = finished(out_dir, epochs) and os.path.exists(os.path.join(out_dir, "model_final.pt"))
    segs = [json.loads(l) for l in open(os.path.join(out_dir, "segments.jsonl"))] if os.path.exists(os.path.join(out_dir, "segments.jsonl")) else []
    if any(g["code_sha"] != code_sha() for g in segs):
        raise RuntimeError(f"{out_dir} was trained in part under other code; delete the folder to retrain")
    envs = [g["environment"] for g in segs if g["from_epoch"] <= epochs] or [environment()]
    rec = dict(status="finished" if ok else "diverged", epochs=epochs, code_sha=code_sha(),
               environments=[json.loads(e) for e in dict.fromkeys(json.dumps(e, sort_keys=True) for e in envs)], **settings)
    json_atomic(rec, os.path.join(out_dir, "trained.json"))
    if ok and os.path.exists(os.path.join(out_dir, "state.pt")):
        os.remove(os.path.join(out_dir, "state.pt"))     # resume state no longer needed; model_final.pt is kept
    return rec


def check_finished_record(out_dir, **settings):
    """An existing end-state record must match the planned settings and the current code; otherwise stop."""
    f = os.path.join(out_dir, "trained.json")
    if not os.path.exists(f):
        return None
    rec = json.load(open(f))
    diff = {k: (rec.get(k), v) for k, v in settings.items() if rec.get(k) != v}
    if rec.get("code_sha") != code_sha():
        diff["code_sha"] = (rec.get("code_sha"), code_sha())
    if diff:
        raise RuntimeError(f"{out_dir} ended under other settings or code {diff}; delete the folder to retrain")
    return rec


def load_model(out_dir):
    """Final weights of a finished run."""
    m = build_model()
    m.load_state_dict(torch.load(os.path.join(out_dir, "model_final.pt"), map_location=DEVICE))
    return m


PRED_FILES = ("test_predictions.csv", "external_predictions.csv", "external_predictions_unmatched.csv")


def file_sha(f):
    import hashlib
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def prediction_record(out_dir, **extra):
    """predicted.json: checksum and row count of every prediction file, written after the files are complete."""
    files = {f: {"sha256": file_sha(os.path.join(out_dir, f)), "rows": int(len(pd.read_csv(os.path.join(out_dir, f))))}
             for f in PRED_FILES if os.path.exists(os.path.join(out_dir, f))}
    return dict(**extra, files=files)


def predictions_intact(out_dir, want_files=PRED_FILES):
    """True if predicted.json lists every expected prediction file and each one still has its recorded checksum."""
    f = os.path.join(out_dir, "predicted.json")
    if not os.path.exists(f):
        return False
    rec = json.load(open(f)).get("files", {})
    return all(n in rec and os.path.exists(os.path.join(out_dir, n)) and file_sha(os.path.join(out_dir, n)) == rec[n]["sha256"]
               for n in want_files)


def check_prediction_frame(d, kind, src):
    """A prediction file must cover exactly the frozen manifest's images, in order, with their labels, and hold probabilities."""
    if kind == "test":
        m = metadata()
        m = m[m.partition == "test"]
        ok = (len(d) == len(m) and np.array_equal(d.idx.to_numpy(), m.idx.to_numpy()) and np.array_equal(d.file.to_numpy(), m.file.to_numpy())
              and np.array_equal(d.y.to_numpy(), m.cls.map({c: i for i, c in enumerate(C.CLASSES)}).to_numpy()))
    else:
        e = external_metadata()
        e = e if kind == "external" else e[e.set == "shared"]
        ok = (len(d) == len(e) and np.array_equal(d.idx.to_numpy(), e.idx.to_numpy()) and np.array_equal(d.image_id.to_numpy(), e.image_id.to_numpy())
              and np.array_equal(d.cls.to_numpy(), e.cls.to_numpy()) and (kind != "external" or np.array_equal(d.set.to_numpy(), e.set.to_numpy())))
    p = d[[f"p{i}" for i in range(len(C.CLASSES))]].to_numpy()
    ok = ok and np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all() and np.allclose(p.sum(1), 1, atol=1e-4)
    if not ok:
        raise RuntimeError(f"{src}: images, labels or probabilities do not match the frozen manifest")


def _probs_frame(p):
    return {f"p{i}": p[:, i] for i in range(p.shape[1])}


def predict_test(model, out_dir, view="full"):
    """The only place the Munich test partition is read; called by 06_predict.py once per finished run."""
    te_idx, te_y = subset("test")
    p = predict(model, te_idx, view)
    m = metadata().set_index("idx")
    pd.DataFrame(dict(idx=te_idx, file=m.loc[te_idx, "file"].values, y=te_y, **_probs_frame(p))).to_csv(
        os.path.join(out_dir, "test_predictions.csv"), index=False)
    return p, te_y


def predict_external(model, out_dir, view="full"):
    """The only place the Barcelona images are read: scale-matched images of every group, and the shared groups without scale matching."""
    e = external_metadata()
    p = predict(model, e.idx.to_numpy(), view, cache="barcelona_299")
    pd.DataFrame(dict(idx=e.idx, image_id=e.image_id, set=e.set, cls=e.cls, subtype=e.subtype, **_probs_frame(p))).to_csv(
        os.path.join(out_dir, "external_predictions.csv"), index=False)
    s = e[e.set == "shared"]
    q = predict(model, s.idx_unmatched.to_numpy(), view, cache="barcelona_299_unmatched")
    pd.DataFrame(dict(idx=s.idx, image_id=s.image_id, cls=s.cls, **_probs_frame(q))).to_csv(
        os.path.join(out_dir, "external_predictions_unmatched.csv"), index=False)
