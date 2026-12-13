"""Checks both downloads, selects the five Munich classes, removes duplicates, makes the one fixed split,
estimates the Barcelona-to-Munich pixel scale from red cells, and writes the image caches."""
import hashlib
import io
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from scipy import ndimage as ndi
from sklearn.model_selection import StratifiedGroupKFold

import config as C

C.RESULTS.mkdir(exist_ok=True)
C.CACHE.mkdir(exist_ok=True)
rng = np.random.default_rng(C.SEED)

# ---------- Munich: checksums and annotations ----------
sums = pd.read_csv(C.MUNICH_SUMS, sep=r"\s+", header=None, names=["md5", "path"])
ann = pd.read_csv(C.MUNICH_ANNOT, sep=r"\s+", header=None, names=["path", "label", "reannot1", "reannot2"])
assert len(sums) == len(ann) == 18365, (len(sums), len(ann))
ann = ann.merge(sums, on="path", how="left", validate="1:1")
ok = []
for p, m in zip(ann.path, ann.md5):
    f = C.MUNICH_DIR / p
    ok.append(f.exists() and hashlib.md5(f.read_bytes()).hexdigest() == m)
ann["checksum_ok"] = ok
munich = ann[ann.label.isin(C.MUNICH_CODE)].copy()
munich["cls"] = munich.label.map(C.MUNICH_CODE)
damaged = munich[~munich.checksum_ok].path.tolist()
munich = munich[munich.checksum_ok].reset_index(drop=True)


def load_rgb(path):
    im = Image.open(path)
    im.load()
    return np.asarray(im.convert("RGB"))


# exact duplicates (identical decoded pixels) among all candidate images, before sampling
pix = []
for p in munich.path:
    pix.append(hashlib.sha256(load_rgb(C.MUNICH_DIR / p).tobytes()).hexdigest())
munich["pixel_sha256"] = pix
first = munich.groupby("pixel_sha256").path.transform("first")
exact = munich[first != munich.path][["path", "cls"]].assign(duplicate_of=first[first != munich.path].values)
munich = munich[first == munich.path].reset_index(drop=True)

# classes above the cap are reduced by a seeded random sample
parts = []
for c in C.CLASSES:
    g = munich[munich.cls == c]
    parts.append(g if len(g) <= C.CAP_PER_CLASS else g.iloc[np.sort(rng.choice(len(g), C.CAP_PER_CLASS, replace=False))])
available = munich.groupby("cls").size().to_dict()
munich = pd.concat(parts).reset_index(drop=True)
munich["idx"] = np.arange(len(munich))


# ---------- near duplicates (any rotation or flip) within the sample ----------
def dhash(gray9x8):
    return np.packbits((gray9x8[:, 1:] > gray9x8[:, :-1]).ravel())


def dihedral(a):
    out = []
    for k in range(4):
        r = np.rot90(a, k)
        out += [r, r[:, ::-1]]
    return out


cache = np.lib.format.open_memmap(C.CACHE / "munich_299.npy", mode="w+", dtype=np.uint8, shape=(len(munich), C.IMG, C.IMG, 3))
hashes8, small, corners = [], [], []
yy, xx = np.mgrid[:C.CROP, :C.CROP]
outside = np.hypot(yy - (C.CROP - 1) / 2, xx - (C.CROP - 1) / 2) / C.CROP > C.MASK_RADIUS
for i, p in enumerate(munich.path):
    rgb = load_rgb(C.MUNICH_DIR / p)
    assert rgb.shape == (C.CROP, C.CROP, 3), (p, rgb.shape)
    corners.append(rgb[outside].mean(0))
    gray = np.asarray(Image.fromarray(rgb).convert("L").resize((64, 64), Image.BILINEAR), dtype=np.float32)
    small.append(gray.ravel())
    hashes8.append([dhash(np.asarray(Image.fromarray(v).resize((9, 8), Image.BILINEAR), dtype=np.float32)) for v in dihedral(gray)])
    cache[i] = np.asarray(Image.fromarray(rgb).resize((C.IMG, C.IMG), Image.BILINEAR))
cache.flush()
munich[["corner_R", "corner_G", "corner_B"]] = np.array(corners)

H = np.array([[np.unpackbits(h) for h in hs] for hs in hashes8], dtype=np.uint8)   # n x 8 x 64
S = np.array(small)
S = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-6)
parent = list(range(len(munich)))


def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


near_pairs = []
H0 = H[:, 0, :]
for i in range(len(munich)):
    d = (H0[None, i + 1:, :] != H[i][:, None, :]).sum(-1).min(0)    # min Hamming over orientations of i
    for j in np.where(d <= C.NEAR_DUP["hash_max_hamming"])[0] + i + 1:
        r = max(float((v.ravel() * S[j]).mean()) for v in dihedral(S[i].reshape(64, 64)))
        if r >= C.NEAR_DUP["min_pixel_corr"]:
            near_pairs.append((munich.path[i], munich.path[j], munich.cls[i], munich.cls[j], round(r, 4)))
            parent[find(i)] = find(j)
munich["group"] = [find(i) for i in range(len(munich))]

# ---------- one fixed split; near-duplicate groups stay in one partition ----------
fold = np.full(len(munich), -1)
sgkf = StratifiedGroupKFold(n_splits=C.SPLIT["n_folds"], shuffle=True, random_state=C.SEED)
for k, (_, te) in enumerate(sgkf.split(munich, munich.cls, munich.group)):
    fold[te] = k
munich["partition"] = np.where(fold < C.SPLIT["test_folds"], "test",
                               np.where(fold < C.SPLIT["test_folds"] + C.SPLIT["val_folds"], "val", "train"))
munich["file"] = munich.path.str.split("/").str[-1]

# ---------- Barcelona: checksum, groups, exact duplicates ----------
digest = hashlib.sha256(C.BARC_PARQUET.read_bytes()).hexdigest()
assert digest == C.BARC_SHA256, f"Barcelona file checksum differs: {digest}"
tab = pq.read_table(C.BARC_PARQUET).to_pylist()
groups = {**C.BARC_SHARED, **C.BARC_OTHER}
barc = [dict(image_id=r["image_id"], subtype=r["cell_subtype"], raw=r["image"]["bytes"]) for r in tab if r["cell_subtype"] in groups]
barc = pd.DataFrame(barc)
barc["sha"] = [hashlib.sha256(np.asarray(Image.open(io.BytesIO(b)).convert("RGB")).tobytes()).hexdigest() for b in barc.raw]   # decoded pixels
# identical images filed under different cell types: label unknown, all copies removed
n_types = barc.groupby("sha").subtype.transform("nunique")
barc_conflict = barc[n_types > 1][["image_id", "subtype", "sha"]].sort_values(["sha", "image_id"])
barc = barc[n_types == 1].reset_index(drop=True)
b_first = barc.groupby("sha").image_id.transform("first")
barc_exact = barc[b_first != barc.image_id][["image_id", "subtype"]].assign(duplicate_of=b_first[b_first != barc.image_id].values)
barc = barc[b_first == barc.image_id].reset_index(drop=True)
barc["cls"] = barc.subtype.map(groups)
barc["set"] = np.where(barc.subtype.isin(C.BARC_SHARED), "shared", "other")
barc["idx"] = np.arange(len(barc))

# Kaggle copy of the Barcelona images (used by the original paper) is byte-identical to this release
kaggle_check = None
if C.KAGGLE_ZIP.exists():
    import zipfile
    zf = zipfile.ZipFile(C.KAGGLE_ZIP)
    all_sha = dict(zip([r["image_id"] for r in tab], [hashlib.sha256(r["image"]["bytes"]).hexdigest() for r in tab]))
    names = [n for n in zf.namelist() if n.endswith(".jpg") and n.split("/")[-1].split("_")[0] in ("BA", "ERB", "MO")]
    same = sum(all_sha.get(n.split("/")[-1][:-4]) == hashlib.sha256(zf.read(n)).hexdigest() for n in names)
    kaggle_check = {"kaggle_barcelona_files": len(names), "byte_identical_in_release": int(same)}
del tab


# ---------- pixel scale: red-cell diameters (no labels used) ----------
def otsu(x):
    h, e = np.histogram(x, 256)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return c[np.argmax(w0 * w1 * (m0 - m1) ** 2)]


def rbc_diameters(a):
    """(diameter, row, col) in pixels of isolated, round, unstained objects (red-cell candidates) fully inside the image."""
    a = a.astype(float)
    g = a[..., 1]
    stained = (a[..., 2] - a[..., 1] > 60) & (g < 130)
    m = ndi.binary_fill_holes(g < otsu(g)) & ~ndi.binary_dilation(stained, iterations=3)
    m = ndi.binary_opening(m, iterations=2)
    lab, _ = ndi.label(m)
    H_, W_ = m.shape
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        r0, r1, c0, c1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        if r0 == 0 or c0 == 0 or r1 == H_ or c1 == W_:
            continue
        h, w = r1 - r0, c1 - c0
        area = (lab[sl] == i).sum()
        if area > C.RBC["min_area"] and 1 / C.RBC["max_aspect"] < h / w < C.RBC["max_aspect"] and area / (np.pi / 4 * h * w) > C.RBC["min_fill"]:
            cy, cx = ndi.center_of_mass(lab[sl] == i)
            out.append((np.sqrt(4 * area / np.pi), r0 + cy, c0 + cx))
    return out


n_rbc = C.RBC["n_images_per_source"]
tr = munich[munich.partition == "train"]
def crop_around(a, d, r, c):
    """Square of two diameters around a detected object, padded with white, resized to 48 x 48 (visual check only)."""
    h = int(np.ceil(d))
    pad = np.pad(a, ((h, h), (h, h), (0, 0)), mode="constant", constant_values=255)
    y0, x0 = int(round(r)), int(round(c))
    return np.asarray(Image.fromarray(pad[y0:y0 + 2 * h, x0:x0 + 2 * h]).resize((48, 48), Image.BILINEAR))


rows_rbc, crops_rbc = [], []
for p in tr.path.iloc[rng.choice(len(tr), min(n_rbc, len(tr)), replace=False)]:
    a = load_rgb(C.MUNICH_DIR / p)
    for d, r, c in rbc_diameters(a):
        rows_rbc.append(dict(source="Munich", image=p.split("/")[-1], rbc_diameter_px=d, row=r, col=c))
        crops_rbc.append(crop_around(a, d, r, c))
for i in rng.choice(len(barc), min(n_rbc, len(barc)), replace=False):
    a = np.asarray(Image.open(io.BytesIO(barc.raw.iloc[i])).convert("RGB"))
    for d, r, c in rbc_diameters(a):
        rows_rbc.append(dict(source="Barcelona", image=barc.image_id.iloc[i], rbc_diameter_px=d, row=r, col=c))
        crops_rbc.append(crop_around(a, d, r, c))
rbc = pd.DataFrame(rows_rbc)
lo_, hi_ = C.RBC["keep_rel"]                            # same relative rule for both sources
first_med = rbc.groupby("source").rbc_diameter_px.transform("median")
rbc["kept"] = rbc.rbc_diameter_px.between(lo_ * first_med, hi_ * first_med)
k = rbc[rbc.kept]
d_m, d_b = k[k.source == "Munich"].rbc_diameter_px.to_numpy(), k[k.source == "Barcelona"].rbc_diameter_px.to_numpy()
scale = float(np.median(d_m) / np.median(d_b))          # Barcelona pixels are enlarged by this factor
scale_info = {"munich_rbc_median_px": float(np.median(d_m)), "munich_rbc_iqr_px": np.percentile(d_m, [25, 75]).tolist(), "munich_n_rbc": len(d_m),
              "munich_n_rbc_images": int(k[k.source == "Munich"].image.nunique()),
              "barcelona_rbc_median_px": float(np.median(d_b)), "barcelona_rbc_iqr_px": np.percentile(d_b, [25, 75]).tolist(), "barcelona_n_rbc": len(d_b),
              "barcelona_n_rbc_images": int(k[k.source == "Barcelona"].image.nunique()),
              "n_candidates_dropped": {s_: int(((rbc.source == s_) & ~rbc.kept).sum()) for s_ in ("Munich", "Barcelona")},
              "keep_rel": list(C.RBC["keep_rel"]),
              "scale_factor": scale, "munich_px_per_um": C.MUNICH_PX_PER_UM, "barcelona_px_per_um_estimate": C.MUNICH_PX_PER_UM / scale,
              "munich_rbc_um": float(np.median(d_m) / C.MUNICH_PX_PER_UM)}
rbc.to_csv(C.RESULTS / "rbc_diameters.csv", index=False)
# visual check: random kept and dropped candidates of each source
qc = {}
for src in ("Munich", "Barcelona"):
    for kept, n_show in ((True, 48), (False, 16)):
        g = rbc[(rbc.source == src) & (rbc.kept == kept)]
        sel = g.sample(min(len(g), n_show), random_state=C.SEED).index
        qc[f"{src}_{'kept' if kept else 'dropped'}"] = np.stack([crops_rbc[i] for i in sel]) if len(sel) else np.zeros((0, 48, 48, 3), np.uint8)
np.savez_compressed(C.CACHE / "rbc_qc_crops.npz", **qc)
del crops_rbc


def barcelona_view(raw, matched):
    """Matched: centre square of CROP/scale Barcelona pixels (= CROP Munich pixels) resized to IMG; otherwise a plain resize."""
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    if not matched:
        return np.asarray(im.resize((C.IMG, C.IMG), Image.BILINEAR))
    a = np.asarray(im)
    side = int(round(C.CROP / scale))
    pad = max(0, side - min(a.shape[:2]))
    if pad:
        a = np.pad(a, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    h, w = a.shape[:2]
    t, l = (h - side) // 2, (w - side) // 2
    return np.asarray(Image.fromarray(a[t:t + side, l:l + side]).resize((C.IMG, C.IMG), Image.BILINEAR))


ext = np.lib.format.open_memmap(C.CACHE / "barcelona_299.npy", mode="w+", dtype=np.uint8, shape=(len(barc), C.IMG, C.IMG, 3))
shared = barc[barc.set == "shared"]
ext_plain = np.lib.format.open_memmap(C.CACHE / "barcelona_299_unmatched.npy", mode="w+", dtype=np.uint8, shape=(len(shared), C.IMG, C.IMG, 3))
sizes = []
for i, b in enumerate(barc.raw):
    ext[i] = barcelona_view(b, True)
    sizes.append(Image.open(io.BytesIO(b)).size)
for j, b in enumerate(shared.raw):
    ext_plain[j] = barcelona_view(b, False)
ext.flush(); ext_plain.flush()
barc["width"], barc["height"] = zip(*sizes)
barc["idx_unmatched"] = -1
barc.loc[barc.set == "shared", "idx_unmatched"] = np.arange(len(shared))

# ---------- images already seen by the feasibility check (run before the plan was fixed; recorded, not removed) ----------
pilot = {"munich": None, "barcelona": None}
pilot_split = C.PILOT_SPLIT
if pilot_split.exists() and (C.KAGGLE_DIR / "myeloblast").exists():
    v1 = pd.read_csv(pilot_split)
    v1 = v1[v1.cls.isin(["myeloblast", "seg_neutrophil"]) & (v1.partition != "removed_exact_copy")]
    seen = dict(zip(v1.file.str.rsplit(".", n=1).str[0], v1.partition))     # Kaggle file stems = Munich stems
    munich["pilot_partition"] = munich.file.str.rsplit(".", n=1).str[0].map(seen).fillna("")
    pilot["munich"] = {p: {q: int(((munich.partition == p) & (munich.pilot_partition == q)).sum()) for q in ("train", "val", "test")}
                       for p in ("train", "val", "test")}
else:
    munich["pilot_partition"] = ""
bdir = C.EXT / "barcelona_pbc" / "images"
if bdir.exists():                                         # the check drew 300 images per folder with this generator
    import glob, os
    r0 = np.random.default_rng(0)
    drawn = {os.path.basename(f)[:-4] for c in ["monocyte", "lymphocyte", "basophil", "eosinophil", "erythroblast", "ig"]
             for f in r0.choice(sorted(glob.glob(str(bdir / c / "*.jpg"))), 300, replace=False)}
    drawn |= {os.path.basename(f)[:-4] for f in glob.glob(str(bdir / "neutrophil" / "SNE_*.jpg"))}
    barc["pilot_scored"] = barc.image_id.isin(drawn)
    pilot["barcelona"] = {f"{k[0]}:{k[1]}": int(v) for k, v in barc[barc.pilot_scored].groupby(["set", "subtype"]).size().items()}
else:
    barc["pilot_scored"] = False


def sha_file(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


# ---------- outputs ----------
munich.drop(columns=["md5", "checksum_ok"]).to_csv(C.RESULTS / "munich_images_and_split.csv", index=False)
barc.drop(columns=["raw", "sha"]).to_csv(C.RESULTS / "barcelona_external_images.csv", index=False)
exact.to_csv(C.RESULTS / "munich_exact_duplicates_removed.csv", index=False)
barc_exact.to_csv(C.RESULTS / "barcelona_exact_duplicates_removed.csv", index=False)
barc_conflict.to_csv(C.RESULTS / "barcelona_label_conflicts_removed.csv", index=False)
pd.DataFrame(near_pairs, columns=["file_a", "file_b", "class_a", "class_b", "pixel_corr"]).to_csv(C.RESULTS / "munich_near_duplicate_pairs.csv", index=False)

# agreement of the published re-annotations with the gold-standard label (images of the five classes, reference only)
ra = ann[ann.label.isin(C.MUNICH_CODE) & (ann.reannot1 != "nan") & ann.reannot1.notna()]
counts = pd.crosstab(munich.cls, munich.partition)
summary = {
    "munich": {"n_annotations": len(ann), "n_checksum_failed_all_classes": int((~ann.checksum_ok).sum()),
               "damaged_files_in_five_classes": damaged,
               "available_after_dedup": {c: int(available.get(c, 0)) for c in C.CLASSES},
               "n_exact_copies_removed": len(exact), "cap_per_class": C.CAP_PER_CLASS,
               "n_near_duplicate_pairs": len(near_pairs), "n_used": len(munich),
               "split_counts": {c: {p: int(counts.loc[c, p]) for p in ("train", "val", "test")} for c in C.CLASSES},
               "reannotation": {"n_images": len(ra), "agree_first": int((ra.reannot1 == ra.label).sum()),
                                "agree_second": int((ra.reannot2 == ra.label).sum())}},
    "barcelona": {"file_sha256": digest, "n_used": len(barc), "n_exact_copies_removed": len(barc_exact),
                  "n_label_conflict_images_removed": len(barc_conflict),
                  "exact_copies_removed_by_set": {s_: int(barc_exact.subtype.isin(C.BARC_SHARED if s_ == "shared" else C.BARC_OTHER).sum())
                                                  for s_ in ("shared", "other")},
                  "counts": {f"{k[0]}:{k[1]}": int(v) for k, v in barc.groupby(["set", "cls"]).size().items()},
                  "sizes": pd.Series([f"{w}x{h}" for w, h in sizes]).value_counts().to_dict(), "kaggle_copy_check": kaggle_check},
    "scale": scale_info,
    "pilot_exposure": pilot,
    "cache_sha256": {n: sha_file(C.CACHE / f"{n}.npy") for n in ("munich_299", "barcelona_299", "barcelona_299_unmatched")},
}
json.dump(summary, open(C.RESULTS / "data_summary.json", "w"), indent=1, default=int)
print(json.dumps(summary, indent=1, default=int))
