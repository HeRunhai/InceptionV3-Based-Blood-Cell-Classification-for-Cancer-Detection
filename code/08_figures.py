"""Nature-style figures (183 mm wide, Arial, 5.5-7 pt, vector except micrographs) with one source-data table per panel."""
import json

import matplotlib
import matplotlib.patheffects as pe_
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve

import config as C
import trainer as T
from metrics import reliability

MM = 1 / 25.4
W = 183                                                # Nature double column (mm)
plt.rcParams.update({
    "font.family": "Arial", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6,
    "ytick.labelsize": 6, "legend.fontsize": 6, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "svg.fonttype": "none",
    "pdf.fonttype": 42, "savefig.dpi": 600, "axes.unicode_minus": True,
    # exponents via mathtext drawn in Arial (Arial has no superscript minus, 4 or 5)
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "mathtext.cal": "Arial", "mathtext.sf": "Arial",
    "mathtext.default": "regular",
})
# palette registry (Okabe-Ito): one colour per object across all figures
CLASS_COL = dict(zip(C.CLASSES, ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]))
SOURCE_COL = {"Munich": "#000000", "Barcelona": "#56B4E9"}
# models are told apart by grey level and position, never by a class colour
MODEL_COL = {"frozen": "#C8C8C8", "default": "#6E6E6E", "default_control_seeds": "#6E6E6E", "selected": "#000000",
             "no_colour_aug": "#9A9A9A", "cell_only": "#9A9A9A", "background_only": "#9A9A9A"}
NAME_OF = {"default": "a-priori", "selected": "GSECA-selected"}
CELL_LABEL = {**dict(zip(C.CLASSES, [l.lower() for l in C.CLASS_LABELS])), **{v: v for v in C.BARC_OTHER.values()},
              "seg_neutrophil": "segmented\nneutrophil", "band neutrophil": "band\nneutrophil"}
# learning rate is ordered, so it gets a sequential palette that cannot be mistaken for a class colour
LR_COL = dict(zip([1e-2, 1e-3, 1e-4, 1e-5, 1e-6], [matplotlib.colormaps["cividis"](v) for v in (0.0, 0.25, 0.5, 0.75, 0.95)]))


def seed_text(seeds):
    return (f"seed {seeds[0]}" if len(seeds) == 1 else f"seeds {seeds[0]}–{seeds[-1]}" if list(seeds) == list(range(seeds[0], seeds[-1] + 1))
            else "seeds " + ", ".join(map(str, seeds)))


def lr_label(lr):
    return rf"10$^{{{int(round(np.log10(lr)))}}}$"
GREY = "#999999"
SHORT = dict(zip(C.CLASSES, ["Baso", "Ery", "Mono", "Myelo", "Neut"]))
OTHER_LABEL = {"lymphocyte": "Lymphocyte", "eosinophil": "Eosinophil", "band neutrophil": "Band neutrophil",
               "promyelocyte": "Promyelocyte", "myelocyte": "Myelocyte", "metamyelocyte": "Metamyelocyte"}

S = json.load(open(C.OUT / "summary.json"))
meta = T.metadata()
ext = T.external_metadata()
C.FIG_OUT.mkdir(exist_ok=True)
SRC = {}
SHARED = [c for c in C.CLASSES if c in C.BARC_SHARED.values()]
PX_PER_UM_299 = C.MUNICH_PX_PER_UM * C.IMG / C.CROP        # both sources after scale matching


def axes(fig, H, x, top, w, h):
    return fig.add_axes([x / W, 1 - (top + h) / H, w / W, h / H])


def letter(fig, H, x, top, s):
    fig.text(x / W, 1 - top / H, s, fontsize=8, fontweight="bold", va="top")


def save(fig, name):
    for e in ("pdf", "svg", "png"):
        fig.savefig(C.FIG_OUT / f"{name}.{e}")
    plt.close(fig)
    for panel, df in SRC.items():
        df.to_csv(C.FIG_OUT / f"{name}_{panel}_source_data.csv", index=False)
    SRC.clear()


def err(v, ci, k=100):
    """Error-bar lengths; a percentile bootstrap interval can exclude the point estimate, so lengths are clipped at 0."""
    return np.clip(np.array([[v - ci[0]], [ci[1] - v]]) * k, 0, None)


def ci_cols(ci, k=100):
    return (ci[0] * k, ci[1] * k) if ci is not None else (np.nan, np.nan)


def model(k):
    return S["models"].get(k)


def colour_ticks(ticks, classes):
    """Tick labels stay black for contrast; the class colour is carried by a small square next to the label."""
    for t in ticks:
        t.set_color("black")


def heat(ax, vals, shade, vmax, white_above):
    """Vector heat map (one rectangle per cell) with the values written in the cells."""
    n, m = shade.shape
    ax.pcolormesh(np.arange(m + 1) - 0.5, np.arange(n + 1) - 0.5, shade, cmap="Greys", vmin=0, vmax=vmax,
                  edgecolors="white", linewidth=0.4, rasterized=False)
    ax.set_xlim(-0.5, m - 0.5); ax.set_ylim(n - 0.5, -0.5)
    for (i, j), v in np.ndenumerate(vals):
        ax.text(j, i, f"{v:,}" if v else "0", ha="center", va="center", fontsize=5.5,
                color="white" if shade[i, j] > white_above else ("#AAAAAA" if not v else "black"))


def confusion(ax, cm, rows, cols, title):
    cm = np.asarray(cm)
    rown = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    heat(ax, cm, rown, 1, 0.62)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([SHORT[c] for c in cols], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([SHORT[c] for c in rows])
    colour_ticks(ax.get_xticklabels(), cols); colour_ticks(ax.get_yticklabels(), rows)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.spines[:].set_visible(True); ax.tick_params(length=0)
    ax.set_title(title, fontsize=6, pad=3)


# ---------------------------------------------------------------- Figure 1: data and study design
H1 = 104
fig = plt.figure(figsize=(W * MM, H1 * MM))
mun_img, bar_img = T.array("munich_299"), T.array("barcelona_299")
a_rows = []
for j, c in enumerate(C.CLASSES):
    r = meta[(meta.cls == c) & (meta.partition == "train")].sample(1, random_state=C.SEED).iloc[0]
    ax = axes(fig, H1, 14 + j * 18.5, 7, 17.5, 17.5)
    ax.imshow(mun_img[r.idx], interpolation="none")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(C.CLASS_LABELS[j].replace("Segmented neutrophil", "Segmented\nneutrophil"), fontsize=6, color=CLASS_COL[c], pad=2, va="bottom")
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color(SOURCE_COL["Munich"]); sp.set_linewidth(1.0)
    a_rows.append(dict(source="Munich", cls=c, file=r.file))
    ax = axes(fig, H1, 14 + j * 18.5, 26, 17.5, 17.5)
    ax.set_xticks([]); ax.set_yticks([])
    g = ext[(ext.cls == c)]
    if len(g):
        e = g.sample(1, random_state=C.SEED).iloc[0]
        ax.imshow(bar_img[e.idx], interpolation="none")
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(SOURCE_COL["Barcelona"]); sp.set_linewidth(1.0)
        a_rows.append(dict(source="Barcelona", cls=c, file=e.image_id))
    else:
        ax.set_facecolor("#F4F4F4"); ax.spines[:].set_visible(False)
        ax.text(0.5, 0.5, "not in the\nBarcelona\ncollection", ha="center", va="center", fontsize=5.5, color="#666666", transform=ax.transAxes)
    if j == 0:                                          # 10 um scale bars: black with a white edge, visible on any background
        for top in (7, 26):
            bx = axes(fig, H1, 14, top, 17.5, 17.5)
            bx.set_xlim(0, C.IMG); bx.set_ylim(C.IMG, 0); bx.axis("off")
            bx.plot([14, 14 + 10 * PX_PER_UM_299], [C.IMG - 18] * 2, color="black", lw=1.6, solid_capstyle="butt",
                    path_effects=[pe_.Stroke(linewidth=2.6, foreground="white"), pe_.Normal()])
        fig.text(14 / W, 1 - 44.5 / H1, "Scale bar 10 µm", fontsize=5.5, va="top")
for top, lab in [(15.75, "Munich\n(internal)"), (34.75, "Barcelona\n(external)")]:
    fig.text(12 / W, 1 - top / H1, lab, fontsize=6, ha="right", va="center")
letter(fig, H1, 2, 2, "a")
SRC["a"] = pd.DataFrame(a_rows)

# b: image counts
ax = axes(fig, H1, 128, 9, 40, 33)
sc = S["data"]["munich"]["split_counts"]
ec = S["data"]["barcelona"]["counts"]
tab = pd.DataFrame({"Train": [sc[c]["train"] for c in C.CLASSES], "Validation": [sc[c]["val"] for c in C.CLASSES],
                    "Test": [sc[c]["test"] for c in C.CLASSES], "External": [ec.get(f"shared:{c}", 0) for c in C.CLASSES]}, index=C.CLASSES)
heat(ax, tab.values, np.log10(tab.values + 1), 4.6, np.log10(900))
ax.set_xticks(range(4)); ax.set_xticklabels(tab.columns, rotation=30, ha="left", rotation_mode="anchor")
ax.xaxis.tick_top()
ax.set_yticks(range(5)); ax.set_yticklabels([SHORT[c] for c in C.CLASSES])
colour_ticks(ax.get_yticklabels(), C.CLASSES)
ax.spines[:].set_visible(False); ax.tick_params(length=0)
ax.axvline(2.5, color="white", lw=2)
ax.text(1, 4.9, "Munich", ha="center", va="top", fontsize=6)
ax.text(3, 4.9, "Barcelona", ha="center", va="top", fontsize=6)
letter(fig, H1, 116, 2, "b")
SRC["b"] = tab.reset_index().rename(columns={"index": "class"})

# c: red-cell diameters before and after scale matching
rbc = pd.read_csv(C.RESULTS / "rbc_diameters.csv")
rbc = rbc[rbc.kept]
sc_ = S["data"]["scale"]
ax = axes(fig, H1, 14, 62, 44, 30)
bins = np.linspace(3, 9, 49)
m_um = rbc[rbc.source == "Munich"].rbc_diameter_px / C.MUNICH_PX_PER_UM
b_raw = rbc[rbc.source == "Barcelona"].rbc_diameter_px / C.MUNICH_PX_PER_UM
b_adj = b_raw * sc_["scale_factor"]
for v, lab, col, ls in [(m_um, f"Munich (n = {len(m_um)})", SOURCE_COL["Munich"], "-"),
                        (b_raw, "Barcelona, before matching", SOURCE_COL["Barcelona"], ":"),
                        (b_adj, f"Barcelona, after (n = {len(b_adj):,})", "#0072B2", "-")]:
    h, _ = np.histogram(v, bins, density=True)
    ax.step(bins[:-1], h, where="post", color=col, ls=ls, lw=0.9, label=lab)
ax.set_xlabel("Red-cell diameter (µm, Munich scale)")
ax.set_ylabel("Density")
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=5.5, borderaxespad=0, handlelength=1.6)
ax.text(0.98, 0.95, f"scale factor {sc_['scale_factor']:.3f}", transform=ax.transAxes, ha="right", va="top", fontsize=5.5)
letter(fig, H1, 2, 52, "c")
SRC["c"] = rbc.assign(diameter_um_before_matching=rbc.rbc_diameter_px / C.MUNICH_PX_PER_UM,
                      diameter_um_after_matching=np.where(rbc.source == "Munich", rbc.rbc_diameter_px, rbc.rbc_diameter_px * sc_["scale_factor"]) / C.MUNICH_PX_PER_UM)

# d: background colour of both sources (pixels outside the masking disc, 299 x 299 inputs)
yy_, xx_ = np.mgrid[:C.IMG, :C.IMG]
outside = np.hypot(yy_ - (C.IMG - 1) / 2, xx_ - (C.IMG - 1) / 2) / C.IMG > C.MASK_RADIUS


def corner_colour(arr, idx):
    out = []
    idx = np.sort(np.asarray(idx))
    for i in range(0, len(idx), 400):
        out.append(arr[idx[i:i + 400]][:, outside].mean(1))
    return np.concatenate(out), idx


rng = np.random.default_rng(C.SEED)
mi = meta.idx.values
mc, mi_s = corner_colour(mun_img, mi)
sh = ext[ext.set == "shared"]
bi = rng.choice(sh.idx.values, min(3000, len(sh)), replace=False)
bc, bi_s = corner_colour(bar_img, bi)
d = pd.concat([pd.DataFrame(dict(source="Munich", cls=meta.set_index("idx").loc[mi_s, "cls"].values, R=mc[:, 0], G=mc[:, 1], B=mc[:, 2])),
               pd.DataFrame(dict(source="Barcelona", cls=ext.set_index("idx").loc[bi_s, "cls"].values, R=bc[:, 0], G=bc[:, 1], B=bc[:, 2]))])
d["b_minus_r"] = d.B - d.R
d["brightness"] = d[["R", "G", "B"]].mean(1)
ax = axes(fig, H1, 78, 62, 33, 30)
dd = d.sample(frac=1, random_state=C.SEED)
ax.scatter(dd.b_minus_r, dd.brightness, s=1.0, lw=0, c=dd.cls.map(CLASS_COL), marker="o", alpha=0.6, rasterized=False)
for src_name, g in d.groupby("source"):
    ax.text(g.b_minus_r.quantile(0.01), g.brightness.max() + 3, src_name, ha="left", va="bottom", fontsize=6)   # above each cloud, inside the axes
ax.set_ylim(top=d.brightness.max() + 18)
ax.set_xlabel("Background B − R")
ax.set_ylabel("Background brightness")
ax.legend([Line2D([], [], ls="", marker="o", color=CLASS_COL[c], ms=2.5) for c in C.CLASSES], [SHORT[c] for c in C.CLASSES],
          loc="lower left", bbox_to_anchor=(0, 1.0), ncol=5, fontsize=5.5, handletextpad=0.05, columnspacing=0.5, borderaxespad=0)
letter(fig, H1, 64, 52, "d")
SRC["d"] = d

# e: within Munich, how much does the background alone predict? (balanced accuracy, test set)
ax = axes(fig, H1, 147, 62, 34, 30)
rows = []
b = S["shortcut_baselines"]["background_colour"]
rows.append(("Background colour\n(random forest)", b["balanced_accuracy"], None, "#FFFFFF"))
if "background" in S["frozen"]:
    f_ = S["frozen"]["background"]
    rows.append(("Frozen CNN,\ncentre masked", f_["balanced_accuracy"], f_.get("balanced_accuracy_ci"), MODEL_COL["frozen"]))
for k, lab, col in [("background_only", "Fine-tuned, centre\nmasked", MODEL_COL["background_only"]),
                    ("default_control_seeds", "Fine-tuned, full\nimage", MODEL_COL["default"])]:
    if model(k):
        g = model(k)
        rows.append((f"{lab} ({seed_text(g['seeds'])})", g["internal"]["balanced_accuracy"], g["internal"]["balanced_accuracy_ci"], col))
for i, (lab, v, ci, col) in enumerate(rows):
    y = len(rows) - 1 - i
    ax.errorbar(v * 100, y, xerr=err(v, ci) if ci else None, fmt="o", ms=3, mfc=col, mec="black", mew=0.6, ecolor="black", elinewidth=0.8, capsize=0)
ax.axvline(20, color=GREY, ls="--", lw=0.5)
ax.text(21, len(rows) - 0.55, "chance", fontsize=5.5, color=GREY, va="bottom")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], linespacing=1.1)
ax.set_xlim(0, 100); ax.set_ylim(-0.6, len(rows) - 0.3)
ax.set_xlabel("Munich test balanced\naccuracy (%)")
letter(fig, H1, 116, 52, "e")
SRC["e"] = pd.DataFrame([(r[0], 100 * r[1], *ci_cols(r[2])) for r in rows], columns=["input", "balanced_accuracy_pct", "ci_low_pct", "ci_high_pct"])
save(fig, "Figure1_data_and_design")

# ---------------------------------------------------------------- Figure 2: GSECA search and training curves
H2 = 62
fig = plt.figure(figsize=(W * MM, H2 * MM))
ax = axes(fig, H2, 17, 16, 46, 34)
PLAIN = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
if "gseca" in S:
    lg = pd.DataFrame(S["gseca"]["log"])
    v = lg.val_loss.replace(np.inf, np.nan)
    top = np.nanmax(v) * 2 if np.isfinite(np.nanmax(v)) else 10
    for _, r in lg.iterrows():
        col = LR_COL.get(float(f"{r.lr:.0e}"), GREY)
        ax.scatter(r.order, r.val_loss if np.isfinite(r.val_loss) else top, s=8 + r.batch_size / 2, color=col,
                   marker="x" if r.diverged else "o", lw=0.6, zorder=3)
    ax.plot(lg.order, v.cummin(), color=GREY, lw=0.6, drawstyle="steps-post", zorder=1)
    for cyc, g in lg.groupby("cycle"):
        if cyc % 2:
            ax.axvspan(g.order.min() - 0.5, g.order.max() + 0.5, color="#F0F0F0", lw=0, zorder=0)
    ax.set_xlim(0.3, lg.order.max() + 0.7)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    sel = S["gseca"]
    hit = lg[(lg.lr == sel["lr"]) & (lg.batch_size == sel["batch_size"]) & (lg.epochs == sel["epochs"])].iloc[0]
    ax.scatter(hit.order, hit.val_loss, s=40, facecolor="none", edgecolor="black", lw=0.8, zorder=4)
    ax.annotate(f"selected: LR {lr_label(sel['lr'])},\nbatch {sel['batch_size']}, {sel['epochs']} epochs", (hit.order, hit.val_loss),
                xytext=(0.40, 0.70), textcoords="axes fraction", fontsize=5.5, arrowprops=dict(arrowstyle="-", lw=0.5))
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))     # 0.1, 0.2, 0.5, 1, 2, 5 ... labelled
    ax.yaxis.set_major_formatter(PLAIN); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    lrs = [lr for lr in LR_COL if lr in set(lg.lr.round(10))]
    bss = sorted({int(b) for b in lg.batch_size})
    bss = [bss[0], bss[len(bss) // 2], bss[-1]] if len(bss) > 5 else bss       # all batch sizes when few
    ax.legend([Line2D([], [], ls="", marker="o", color=LR_COL[lr], ms=3) for lr in lrs] +
              [Line2D([], [], ls="", marker="o", color=GREY, ms=np.sqrt(8 + b / 2)) for b in bss],
              [f"LR {lr_label(lr)}" for lr in lrs] + [f"batch {b}" for b in bss], loc="lower left",
              bbox_to_anchor=(0, 1.0), ncol=3, fontsize=5.5, handletextpad=0.1, columnspacing=0.6, borderaxespad=0)
    SRC["a"] = lg
ax.set_xlabel("Candidate (search order)")
ax.set_ylabel("Validation loss (CE per image)")
letter(fig, H2, 2, 2, "a")

H = pd.read_csv(C.OUT / "training_histories.csv")
curves = []
for x, cols, lab, panel in [(80, [("train_loss", "-", "Training (class-weighted, running)"), ("val_loss_unweighted", "--", "Validation (per image)")], "Cross-entropy", "b"),
                            (140, [("val_bal_acc", "--", "Validation")], "Validation balanced accuracy (%)", "c")]:
    ax = axes(fig, H2, x, 16, 40, 34)
    for mk in ("default", "selected"):
        hp = H[H.model == mk]
        if not len(hp):
            continue
        for col, ls, l in cols:
            g = hp.groupby("epoch")[col]
            k = 100 if panel == "c" else 1
            ax.plot(g.mean().index, g.mean() * k, ls=ls, color=MODEL_COL[mk], lw=0.9, label=f"{'GSECA-selected' if mk == 'selected' else 'A-priori'}, {l[0].lower() + l[1:]}")
            ax.fill_between(g.mean().index, g.min() * k, g.max() * k, color=MODEL_COL[mk], alpha=0.15, lw=0)
            curves.append(pd.DataFrame(dict(panel=panel, model=mk, quantity=col, epoch=g.mean().index, mean=g.mean().values * k,
                                            min=g.min().values * k, max=g.max().values * k, n_seeds=g.count().values)))
    ax.set_xlabel("Epoch"); ax.set_ylabel(lab)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    if panel == "b":
        ax.set_yscale("log")
        lo_, hi_ = ax.get_ylim()
        if hi_ / lo_ < 10:                              # less than a decade: label a few minor ticks
            ax.yaxis.set_major_formatter(PLAIN)
            ax.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(subs=(1, 1.5, 2, 3, 5, 7)))
            ax.yaxis.set_minor_formatter(PLAIN)
            ax.tick_params(axis="y", which="minor", labelsize=5.5)
        else:
            ax.yaxis.set_major_formatter(PLAIN); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, fontsize=5.5, borderaxespad=0, handlelength=2.2)
    letter(fig, H2, x - 12, 2, panel)
SRC["bc"] = pd.concat(curves)
save(fig, "Figure2_search_and_training")

# ---------------------------------------------------------------- Figure 3: internal test (Munich)
pm = model(S["primary_model"])
pi = pm["internal"]
H3 = 60
fig = plt.figure(figsize=(W * MM, H3 * MM))
ax = axes(fig, H3, 13, 12, 34, 34)
confusion(ax, pi["confusion"], C.CLASSES, C.CLASSES, f"{pi['correct']:,}/{pi['n']:,} correct")
letter(fig, H3, 2, 2, "a")
SRC["a"] = pd.DataFrame(pi["confusion"], index=C.CLASSES, columns=C.CLASSES).reset_index().rename(columns={"index": "true"})

ax = axes(fig, H3, 66, 12, 30, 34)
rows = []
for i, c in enumerate(C.CLASSES):
    r = pi["per_class"][c]
    y = 4 - i
    ax.errorbar(r["recall"] * 100, y + 0.13, xerr=err(r["recall"], r["recall_ci"]), fmt="o", ms=3, color=CLASS_COL[c], elinewidth=0.8, capsize=0)
    ax.errorbar(r["specificity"] * 100, y - 0.13, xerr=err(r["specificity"], r["specificity_ci"]), fmt="s", ms=2.6, mfc="white",
                color=CLASS_COL[c], mew=0.7, elinewidth=0.8, capsize=0)
    ax.text(1.05, y, f"{r['support']}", transform=ax.get_yaxis_transform(), fontsize=5.5, va="center")
    rows.append(dict(cls=c, n=r["support"], recall_pct=100 * r["recall"], recall_ci_low_pct=100 * r["recall_ci"][0],
                     recall_ci_high_pct=100 * r["recall_ci"][1], specificity_pct=100 * r["specificity"],
                     specificity_ci_low_pct=100 * r["specificity_ci"][0], specificity_ci_high_pct=100 * r["specificity_ci"][1]))
ax.text(1.05, 4.75, "n", transform=ax.get_yaxis_transform(), fontsize=5.5, va="bottom", style="italic")
ax.set_yticks(range(5)); ax.set_yticklabels([SHORT[c] for c in C.CLASSES][::-1])
colour_ticks(ax.get_yticklabels(), C.CLASSES[::-1])
lo = min(min(r["recall_ci"][0], r["specificity_ci"][0]) for r in pi["per_class"].values())
x0 = max(0, np.floor(lo * 10) * 10)
ax.set_xlim(x0 - (100 - x0) * 0.03, 100 + (100 - x0) * 0.03); ax.set_ylim(-0.6, 4.6)
ax.set_xlabel("Per-class rate (%), 95% CI")
ax.legend([Line2D([], [], ls="", marker="o", color="black", ms=3), Line2D([], [], ls="", marker="s", mfc="white", color="black", ms=2.6)],
          ["Recall", "Specificity"], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=5.5, borderaxespad=0, handletextpad=0.1)
letter(fig, H3, 52, 2, "b")
SRC["b"] = pd.DataFrame(rows)

# c: myeloblast versus all other classes
ens = pd.read_csv(C.OUT / f"ensemble_test_predictions_{S['primary_model']}.csv")
P = ens[[f"p{i}" for i in range(len(C.CLASSES))]].to_numpy(); yv = ens.y.to_numpy()
yb, pb = (yv == C.BLAST).astype(int), P[:, C.BLAST]
grid = np.linspace(0, 1, 201)
rng = np.random.default_rng(C.SEED)
boot = []
for _ in range(500):
    s = np.concatenate([rng.choice(np.where(yb == k)[0], (yb == k).sum()) for k in (0, 1)])
    f, t, _ = roc_curve(yb[s], pb[s])
    boot.append(np.interp(grid, f, t))
f, t, _ = roc_curve(yb, pb)
ax = axes(fig, H3, 112, 12, 30, 34)
ax.fill_between(grid, np.percentile(boot, 2.5, 0), np.percentile(boot, 97.5, 0), color=CLASS_COL["myeloblast"], alpha=0.25, lw=0)
bl = pi["blast"]
auc_ci = bl.get("auc_ci", [np.nan, np.nan])
ax.plot(f, t, color=CLASS_COL["myeloblast"], lw=1, label=f"ROC, AUC {bl['auc']:.3f} (95% CI {auc_ci[0]:.3f}–{auc_ci[1]:.3f})")
ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=0.5)
ax.scatter(1 - bl["specificity"], bl["sensitivity"], s=14, color="black", zorder=4, label="Predicted class (argmax)")
ax.set_xlabel("1 − specificity"); ax.set_ylabel("Sensitivity, myeloblast vs others")
ax.set_xlim(-0.01, 1); ax.set_ylim(0, 1.01)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=5.5, borderaxespad=0, handletextpad=0.1)
# inset: the top-left corner, placed below the diagonal, ticks on its right
ins = ax.inset_axes([0.52, 0.17, 0.38, 0.30])          # raised so its tick labels clear the main x axis
ins.fill_between(grid, np.percentile(boot, 2.5, 0), np.percentile(boot, 97.5, 0), color=CLASS_COL["myeloblast"], alpha=0.25, lw=0)
ins.plot(f, t, color=CLASS_COL["myeloblast"], lw=0.8)
ins.scatter(1 - bl["specificity"], bl["sensitivity"], s=8, color="black", zorder=4)
ins.set_xlim(0, np.ceil(max(0.1, 1 - bl["specificity"] + 0.02) * 20) / 20)
ins.set_ylim(np.floor(min(0.9, bl["sensitivity"] - 0.03) * 20) / 20, 1.0)                  # limits on a 0.05 grid
ins.yaxis.tick_right()
ins.tick_params(labelsize=5.5, length=1.5); ins.spines[:].set_visible(True); ins.spines[:].set_linewidth(0.5)
x1, y0 = ins.get_xlim()[1], ins.get_ylim()[0]
ins.set_xticks([0, x1]); ins.set_yticks([y0, 1.0])
ins.xaxis.set_major_formatter(PLAIN); ins.yaxis.set_major_formatter(PLAIN)
letter(fig, H3, 100, 2, "c")
SRC["c"] = pd.DataFrame(dict(fpr=grid, tpr_lo=np.percentile(boot, 2.5, 0), tpr_hi=np.percentile(boot, 97.5, 0),
                             tpr=np.interp(grid, f, t)))

# d: reliability
ax = axes(fig, H3, 158, 12, 23, 34)
rel = np.array(reliability(P, yv))                     # the 15 equal-width bins of the ECE
lo3 = min(0.4, np.floor(rel[:, :2].min() * 10) / 10)
size = lambda n: 2 + 30 * np.sqrt(n / len(yv))
ax.plot([lo3, 1], [lo3, 1], color=GREY, lw=0.5, ls="--")
ax.scatter(rel[:, 0], rel[:, 1], s=size(rel[:, 3]), color="black", zorder=3)
ax.set_xlim(lo3 - 0.02, 1.03); ax.set_ylim(lo3 - 0.02, 1.03)
ax.set_xlabel("Mean confidence"); ax.set_ylabel("Observed accuracy")
ax.text(0, 1.04, f"ECE {pi['ece']:.3f}\nclass-balanced {pi['ece_balanced']:.3f}", fontsize=5.5, ha="left", va="bottom",
        transform=ax.transAxes)
ax.legend([Line2D([], [], ls="", marker="o", color="black", ms=np.sqrt(size(n_))) for n_ in (10, 100, 1000)],
          ["10", "100", "1,000"], title="images per bin", title_fontsize=5.5, loc="best", fontsize=5.5,   # placed where it hides fewest bins
          handletextpad=0.3, labelspacing=0.5, borderaxespad=0.2)
letter(fig, H3, 146, 2, "d")
SRC["d"] = pd.DataFrame(rel, columns=["mean_confidence", "accuracy", "weight_share", "n"])
save(fig, "Figure3_internal_test")

# ---------------------------------------------------------------- Figure 4: external test (Barcelona)
pe = pm["external"]
H4 = 114
fig = plt.figure(figsize=(W * MM, H4 * MM))
ax = axes(fig, H4, 13, 12, 34, 28)
confusion(ax, [pe["confusion"][c] for c in SHARED], SHARED, C.CLASSES, f"{pe['correct']:,}/{pe['n']:,} correct")
letter(fig, H4, 2, 2, "a")
SRC["a"] = pd.DataFrame([pe["confusion"][c] for c in SHARED], index=SHARED, columns=C.CLASSES).reset_index().rename(columns={"index": "true"})

# b: recall internal vs external
ax = axes(fig, H4, 66, 12, 40, 28)
rows = []
for i, c in enumerate(C.CLASSES):
    y = 4 - i
    r = pi["per_class"][c]
    ax.errorbar(r["recall"] * 100, y + 0.14, xerr=err(r["recall"], r["recall_ci"]), fmt="o", ms=3, color=CLASS_COL[c], elinewidth=0.8, capsize=0)
    rows.append(dict(cls=c, set="internal", recall_pct=100 * r["recall"], ci_low_pct=100 * r["recall_ci"][0], ci_high_pct=100 * r["recall_ci"][1], n=r["support"]))
    if c in pe["per_class"]:
        q = pe["per_class"][c]
        ax.errorbar(q["recall"] * 100, y - 0.14, xerr=err(q["recall"], q["recall_ci"]), fmt="D", ms=2.8, mfc="white", mew=0.8,
                    color=CLASS_COL[c], elinewidth=0.8, capsize=0)
        rows.append(dict(cls=c, set="external", recall_pct=100 * q["recall"], ci_low_pct=100 * q["recall_ci"][0], ci_high_pct=100 * q["recall_ci"][1], n=q["n"]))
    else:
        ax.text(2, y - 0.38, "no external images", fontsize=5.5, va="center", color="#666666")
ax.set_yticks(range(5)); ax.set_yticklabels([SHORT[c] for c in C.CLASSES][::-1])
colour_ticks(ax.get_yticklabels(), C.CLASSES[::-1])
ax.set_xlim(0, 101); ax.set_ylim(-0.6, 4.6)
ax.set_xlabel("Recall (%), 95% CI")
ax.legend([Line2D([], [], ls="", marker="o", color="black", ms=3), Line2D([], [], ls="", marker="D", mfc="white", color="black", ms=2.8)],
          ["Munich test", "Barcelona external"], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=5.5, borderaxespad=0, handletextpad=0.1)
letter(fig, H4, 54, 2, "b")
SRC["b"] = pd.DataFrame(rows)

# c: how often normal Barcelona leukocytes are called myeloblast
ax = axes(fig, H4, 132, 12, 42, 28)
rows = []
for c in SHARED:
    q = pe["per_class"][c]
    rows.append((SHORT[c] + " (shared)", q["called_blast_rate"], q["called_blast_ci"], q["n"], CLASS_COL[c]))
for c, q in sorted(pe["other_groups"].items(), key=lambda kv: kv[1]["called_blast_rate"]):
    rows.append((OTHER_LABEL.get(c, c), q["called_blast_rate"], q["called_blast_ci"], q["n"], "#777777"))
for i, (lab, v, ci, n, col) in enumerate(rows):
    y = len(rows) - 1 - i
    ax.errorbar(v * 100, y, xerr=err(v, ci), fmt="o", ms=2.8, color=col, elinewidth=0.8, capsize=0)
    ax.text(1.03, y, f"{n:,}", transform=ax.get_yaxis_transform(), fontsize=5.5, va="center")
ax.text(1.03, len(rows) - 0.4, "n", transform=ax.get_yaxis_transform(), fontsize=5.5, va="bottom", style="italic")
ref = 1 - pi["blast"]["specificity"]
ax.axvline(ref * 100, color=CLASS_COL["myeloblast"], ls="--", lw=0.6)
ax.text(ref * 100, len(rows) - 0.3, " Munich test,\n non-blasts", fontsize=5.5, color="black", va="bottom")
ax.axhline(len(rows) - len(SHARED) - 0.5, color="#DDDDDD", lw=0.5)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=5.5)
ax.set_xlim(left=0); ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_xlabel("Called myeloblast (%), 95% CI")
letter(fig, H4, 112, 2, "c")
SRC["c"] = pd.DataFrame([(r[0], 100 * r[1], *ci_cols(r[2]), r[3]) for r in rows], columns=["group", "called_blast_pct", "ci_low_pct", "ci_high_pct", "n"])

# d: models and controls, internal vs external balanced accuracy
ax = axes(fig, H4, 50, 60, 72, 40)
rows = []
if "full" in S["frozen"]:
    f_ = S["frozen"]["full"]
    rows.append(("Frozen CNN + logistic head", f_["balanced_accuracy"], f_.get("balanced_accuracy_ci"), f_["external"]["balanced_accuracy"], None, MODEL_COL["frozen"], "o"))
for k, lab in [("selected", "Fine-tuned, GSECA-selected"), ("default", "Fine-tuned, a-priori"),
               ("default_control_seeds", "Fine-tuned, a-priori"), ("no_colour_aug", "A-priori, no colour augm."),
               ("cell_only", "A-priori, surround masked"), ("background_only", "A-priori, centre masked")]:
    g = model(k)
    if g:
        rows.append((f"{lab} ({seed_text(g['seeds'])})", g["internal"]["balanced_accuracy"], g["internal"]["balanced_accuracy_ci"], g["external"]["balanced_accuracy"],
                     g["external"]["balanced_accuracy_ci"], MODEL_COL[k], "o"))
        if k == S["primary_model"]:
            u = g["external"]["unmatched_scale"]
            rows.append((f"Fine-tuned, {NAME_OF[k]}, no scale matching", np.nan, None, u["balanced_accuracy"], None, MODEL_COL[k], "o"))
for i, (lab, vi, cii, ve, cie, col, mk) in enumerate(rows):
    y = len(rows) - 1 - i
    if np.isfinite(vi):
        ax.errorbar(vi * 100, y + 0.14, xerr=err(vi, cii) if cii else None, fmt="o", ms=3, color=col, mec="black" if col == MODEL_COL["frozen"] else col,
                    mew=0.5, elinewidth=0.8, capsize=0)
    ax.errorbar(ve * 100, y - 0.14, xerr=err(ve, cie) if cie else None, fmt="D", ms=2.8, mfc="white", color=col, mec="black" if col == MODEL_COL["frozen"] else col,
                mew=0.8, elinewidth=0.8, capsize=0)
ax.axvline(20, color=GREY, ls="--", lw=0.5)
ax.text(21, len(rows) - 0.45, "chance (5 outputs)", fontsize=5.5, color="#777777", va="center")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
ax.set_xlim(0, 100); ax.set_ylim(-0.6, len(rows) - 0.2)
ax.set_xlabel("Balanced accuracy (%), 95% CI")
ax.legend([Line2D([], [], ls="", marker="o", color="black", ms=3), Line2D([], [], ls="", marker="D", mfc="white", color="black", ms=2.8)],
          ["Munich test (5 classes)", "Barcelona external (4 classes)"], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=5.5,
          borderaxespad=0, handletextpad=0.1)
letter(fig, H4, 2, 52, "d")
SRC["d"] = pd.DataFrame([(r[0], 100 * r[1], *ci_cols(r[2]), 100 * r[3], *ci_cols(r[4])) for r in rows],
                        columns=["model", "internal_bal_acc_pct", "internal_ci_low_pct", "internal_ci_high_pct", "external_bal_acc_pct",
                                 "external_ci_low_pct", "external_ci_high_pct"])

# e: Barcelona examples called myeloblast by the primary model (scale-matched inputs)
ensx = pd.read_csv(C.OUT / f"ensemble_external_predictions_{S['primary_model']}.csv")
Px = ensx[[f"p{i}" for i in range(len(C.CLASSES))]].to_numpy()
called = ensx[Px.argmax(1) == C.BLAST].assign(p_blast=Px[Px.argmax(1) == C.BLAST, C.BLAST]).sort_values("p_blast", ascending=False)
e_rows = []
for k in range(6):
    ax = axes(fig, H4, 136 + (k % 3) * 15.3, 63 + (k // 3) * 23, 14.3, 14.3)
    ax.set_xticks([]); ax.set_yticks([])
    if k < len(called):
        r = called.iloc[k]
        idx = ext.set_index("image_id").loc[r.image_id, "idx"]
        ax.imshow(bar_img[idx], interpolation="none")
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(SOURCE_COL["Barcelona"]); sp.set_linewidth(0.8)
        ax.set_title(f"{CELL_LABEL.get(r.cls, r.cls)}\np = {r.p_blast:.2f}", fontsize=5.5, pad=1.5, linespacing=1.2)
        e_rows.append(dict(image_id=r.image_id, cls=r.cls, p_blast=r.p_blast))
        if k == 0:                                      # same physical scale as Figure 1a
            ax.plot([12, 12 + 10 * PX_PER_UM_299], [C.IMG - 18] * 2, color="black", lw=1.4, solid_capstyle="butt",
                    path_effects=[pe_.Stroke(linewidth=2.4, foreground="white"), pe_.Normal()])
            ax.set_xlim(-0.5, C.IMG - 0.5); ax.set_ylim(C.IMG - 0.5, -0.5)
    else:
        ax.axis("off")
fig.text(136 / W, 1 - 56 / H4, "Barcelona cells called myeloblast, highest\nmyeloblast probability first (bar 10 µm)", fontsize=5.5, va="bottom")
letter(fig, H4, 128, 51, "e")
SRC["e"] = pd.DataFrame(e_rows)
save(fig, "Figure4_external_validation")

# ---------------------------------------------------------------- Supplementary Figure S1: red-cell candidates of the scale estimate
qc = np.load(C.CACHE / "rbc_qc_crops.npz", allow_pickle=True)


def square(a):
    """Pads a crop cut short by the image border to a square with white, keeping the object centred as cropped."""
    h, w = a.shape[:2]
    n = max(h, w)
    out = np.full((n, n, 3), 255, dtype=a.dtype)
    out[(n - h) // 2:(n - h) // 2 + h, (n - w) // 2:(n - w) // 2 + w] = a
    return out
HS, side, gap, per_row = 44, 5.6, 0.3, 14                 # 14 crops of 5.6 mm per row fit each half of 183 mm
fig = plt.figure(figsize=(W * MM, HS * MM))
s_rows = []
for b_, src in enumerate(("Munich", "Barcelona")):
    x0 = 4 + b_ * 91
    fig.text(x0 / W, 1 - 2 / HS, f"{src} ({'training' if src == 'Munich' else 'external'} images)", fontsize=7, va="top", fontweight="bold")
    for kind, top0, n_rows, lab in (("kept", 7, 3, "retained"), ("dropped", 28.5, 1, "discarded")):
        arr = qc[f"{src}_{kind}"]
        fig.text(x0 / W, 1 - (top0 - 0.6) / HS, f"{lab} (random examples)", fontsize=6, va="bottom")
        for i in range(n_rows * per_row):
            ax = axes(fig, HS, x0 + (i % per_row) * (side + gap), top0 + (i // per_row) * (side + gap), side, side)
            ax.set_xticks([]); ax.set_yticks([])
            if i < len(arr):
                ax.imshow(square(arr[i]), interpolation="none")
                for sp in ax.spines.values():
                    sp.set_linewidth(0.4); sp.set_color("black" if kind == "kept" else "#D55E00")
            else:
                ax.axis("off")
        s_rows.append(dict(source=src, kind=kind, n_shown=int(min(len(arr), n_rows * per_row))))
fig.text(4 / W, 1 - 36.5 / HS, "Each crop spans twice the equivalent diameter of the detected object, so every object appears at the same size. "
         "White areas lie outside the original image. Discarded objects differ by more than 30% from the first median of their collection.", fontsize=6, va="top", wrap=True)
SRC["a"] = pd.DataFrame(s_rows)
save(fig, "FigureS1_red_cell_check")
print("figures written to", C.FIG_OUT)
