"""Render the five blood-cell figures from saved evaluations and original figure crops."""

from argparse import ArgumentParser
from pathlib import Path
from base64 import b64decode
from io import BytesIO
import json
from xml.etree import ElementTree as ET

import matplotlib.patheffects as effects
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image
from sklearn.metrics import roc_curve
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BLOOD = ROOT
BLOOD_STEM = BLOOD / "figures/Figure4_external_validation"

FONT_DIR = Path("/System/Library/Fonts/Supplemental")
for name in ("Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"):
    if (FONT_DIR / name).is_file():
        font_manager.fontManager.addfont(FONT_DIR / name)
font_manager.findfont("Arial", fallback_to_default=False)
mpl.use("Agg")
mpl.rcParams.update({
    "axes.grid": False, "font.family": "Arial", "font.size": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.linewidth": .65,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": .65, "ytick.major.width": .65, "xtick.major.size": 2,
    "svg.fonttype": "none", "svg.hashsalt": "nature-figure-previews", "pdf.fonttype": 42,
    "image.interpolation": "none",
})

WIDTH = 183
INCH = 25.4
INK = "#162634"
MUTED = "#4C6170"
BLUE = "#0072B2"
ORANGE = "#B54820"
TEAL = "#007A68"
LINE = "#E0E7EB"
PANEL = "#F2F7FA"

CLASSES = ["basophil","erythroblast","monocyte","myeloblast","seg_neutrophil"]
SHORT = ["Baso","Ery","Mono","Blast","Neut"]
COLORS = dict(zip(CLASSES,[BLUE,"#BD7413",TEAL,"#A94C83","#7366A9"],strict=True))
SUM = json.loads((BLOOD/"results/summary.json").read_text())
INTERNAL = SUM["models"][SUM["primary_model"]]["internal"]
GRAY = "#8B99A6"
STEMS = {1:"Figure1_data_and_design",2:"Figure2_search_and_training",
         3:"Figure3_internal_test","S1":"FigureS1_red_cell_check"}
WASH = LinearSegmentedColormap.from_list("blue",["#F1F6F9","#8ABDD4","#124563"])

def blood_source(figure,panel):
    return pd.read_csv(BLOOD/"figures"/f"{STEMS[figure]}_{panel}_source_data.csv")


GSECA_ROWS = ("Frozen CNN + logistic head", "GSECA-selected, seeds 1–5",
              "GSECA-selected, no scale matching", "Fixed, seeds 1–5",
              "Fixed, seeds 1–3", "Fixed, no color augmentation",
              "Fixed, surround masked", "Fixed, center masked")


def blood_panel_source(panel):
    return pd.read_csv(BLOOD_STEM.with_name(f"{BLOOD_STEM.name}_{panel}_source_data.csv"))


def tile_data(figure):
    """Extract the original microscopy crops in SVG draw order."""
    stem = BLOOD_STEM if figure == 4 else BLOOD / "figures" / STEMS[figure]
    root = ET.parse(stem.with_suffix(".svg"))
    tiles = []
    for element in root.findall(".//{*}image"):
        data = element.attrib["{http://www.w3.org/1999/xlink}href"]
        with Image.open(BytesIO(b64decode(data.split(",", 1)[1]))) as image:
            tiles.append(image.copy())
    return tiles


CLASS_ABBREVIATIONS = {"basophil": "Baso", "erythroblast": "Ery", "monocyte": "Mono",
         "myeloblast": "Blast", "seg_neutrophil": "Neut"}
def canvas(height):
    return plt.figure(figsize=(WIDTH / INCH, height / INCH), facecolor="white")


def label(fig, height, x, top, text, size=6, color=INK, bold=False, align="left"):
    return fig.text(x / WIDTH, 1 - top / height, text, ha=align, va="top",
                    fontsize=size, color=color, fontweight="bold" if bold else "normal")


def axes(fig, height, x, top, width, panel_height):
    return fig.add_axes((x / WIDTH, 1 - (top + panel_height) / height,
                         width / WIDTH, panel_height / height))


def header(fig, height, x, top, letter, title, detail=None):
    label(fig, height, x, top, letter, size=8, bold=True)
    label(fig, height, x + 5.5, top + .1, title, size=7, bold=True)
    if detail:
        label(fig, height, x + 5.5, top + 3.6, detail, color=MUTED)


def style_forest(ax, limits, ticks, rows, zero=None):
    ax.set(xlim=limits, xticks=ticks, ylim=(rows - .50, -.50), yticks=[])
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=LINE, linewidth=.55)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="x", colors=MUTED, pad=2)
    if zero is not None:
        ax.axvline(zero, color=MUTED, linewidth=.7, linestyle=(0, (3, 2)))


def whisker(ax, y, value, low, high, color, marker="o", filled=True, size=3.4):
    if np.isfinite(value):
        if pd.notna(low) and pd.notna(high):
            ax.hlines(y, low, high, color=color, linewidth=.95, zorder=3)
            if not filled and high > low:
                ax.vlines([low, high], y - .12, y + .12, color=color,
                          linewidth=.65, zorder=5)
        ax.plot(value, y, marker, color=color, mfc=color if filled else "white",
                mew=.8, ms=size, zorder=4, clip_on=False)


def row_label(ax, xpos, y, text, **kwargs):
    opts = {"fontsize": 6, "color": INK, "va": "center", "clip_on": False}
    ax.text(xpos, y, text, transform=ax.get_yaxis_transform(), **(opts | kwargs))


def number(value, places):
    return f"{value:.{places}f}".replace("-", "−")


def blood_comparison(fig, h):
    d = blood_panel_source("d")
    assert len(d) == 8
    for expected, source in zip(("Frozen CNN","GSECA-selected","no scale matching","seeds 1–5",
                                 "seeds 1–3","no colour","surround masked","centre masked"), d.model, strict=True):
        assert expected in source, source
    header(fig, h, 5, 4, "a", "Balanced accuracy across sites",
           "Munich test (5 classes) and Barcelona external test (4 shared classes)")
    ys = np.array([.58, 1.60, 2.45, 3.30, 4.72, 5.57, 6.42, 7.27])
    ax = axes(fig, h, 60, 18, 83, 37)
    style_forest(ax, (0, 103), [0,20,40,60,80,100], 8)
    ax.set_ylim(7.86, -.5)
    ax.axhspan(1.17, 3.74, color=PANEL, zorder=-1)
    ax.axhline(4.10, color=LINE, lw=.65)
    ax.axvline(20, color=MUTED, lw=.6, ls=(0,(3,2)))
    row_label(ax, .21, -.19, "Munich 5-class chance (20%)", color=MUTED)
    row_label(ax, -.65, -.19, "Setup", fontweight="bold")
    row_label(ax, -.65, 4.09, "Fixed-setting controls, seeds 1–3", fontweight="bold")
    row_label(ax, 1.078, -.19, "Munich", color=BLUE, fontweight="bold")
    row_label(ax, 1.29, -.19, "Barcelona", color=ORANGE, fontweight="bold")
    for j, (setup, row, y) in enumerate(zip(GSECA_ROWS, d.itertuples(), ys, strict=True)):
        row_label(ax, -.65, y, setup, fontweight="bold" if j in (1,3) else "normal")
        for site, color, marker, filled, offset, xpos in [
            ("internal", BLUE, "o", True, -.14, 1.08),
            ("external", ORANGE, "D", False, .14, 1.29)]:
            v = getattr(row, f"{site}_bal_acc_pct")
            lo, hi = (getattr(row, f"{site}_ci_{end}_pct") for end in ("low","high"))
            whisker(ax, y + offset, v, lo, hi, color, marker, filled)
            row_label(ax, xpos, y, number(v,1) if np.isfinite(v) else "—", color=color)
    ax.set_xlabel("Balanced accuracy (%)", labelpad=2)
    label(fig, h, 5, 63, "Bars show the reported 95% CIs. Points without bars have no reported interval.", color=MUTED)


def blood_diagnostics(fig, h):
    cm = blood_panel_source("a").set_index("true")
    rec, fp = (blood_panel_source(k) for k in ("b","c"))
    header(fig, h, 5, 70, "b", "External confusion matrix",
           f"{np.trace(cm.drop(columns='myeloblast').to_numpy()):,}/{cm.to_numpy().sum():,} Barcelona images correct")
    ax = axes(fig, h, 17, 82, 33, 25.5)
    colors = LinearSegmentedColormap.from_list("blue", ["#F5F8FA","#98C6DC","#155377"])
    from matplotlib.patches import Rectangle
    # Intensity uses proportions within rows. Labels preserve published counts.
    for i, values in enumerate(cm.to_numpy()):
        for j, count in enumerate(values):
            fraction = count / values.sum()
            ax.add_patch(Rectangle((j-.5,i-.5),1,1,facecolor=colors(fraction),
                                   edgecolor="white",linewidth=.65))
            ax.text(j,i,f"{count:,}",color="white" if fraction > .59 else INK,
                    fontsize=5.8,ha="center",va="center")
    ax.set(xlim=(-.5,4.5),ylim=(3.5,-.5),xticks=range(5),yticks=range(4),
           xticklabels=[CLASS_ABBREVIATIONS[c] for c in cm.columns],yticklabels=[CLASS_ABBREVIATIONS[c] for c in cm.index])
    ax.tick_params(length=0,pad=1.8)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Predicted class", labelpad=2)
    ax.set_ylabel("True class", labelpad=1.5)
    label(fig, h, 6, 117, "Shading is normalized by true class.", color=MUTED, size=5.8)

    header(fig, h, 54, 70, "c", "Recall by class",
           "Filled circle: Munich · Open diamond: Barcelona")
    ax = axes(fig, h, 65, 82, 43, 26)
    style_forest(ax, (0,105), [0,25,50,75,100], 5)
    for i, (cls, group) in enumerate(rec.groupby("cls", sort=False)):
        row_label(ax, -.045, i, CLASS_ABBREVIATIONS[cls], ha="right")
        for row in group.itertuples():
            internal = row.set == "internal"
            whisker(ax, i + (-.14 if internal else .14),
                    row.recall_pct, row.ci_low_pct,row.ci_high_pct,
                    BLUE if internal else ORANGE, "o" if internal else "D",
                    internal, size=2.8)
        if len(group) == 1:
            row_label(ax, .04, i+.14, "No Barcelona myeloblasts", color=MUTED, fontsize=5.6)
    ax.set_xlabel("Recall (%), 95% CI", labelpad=2)

    header(fig, h, 113, 70, "d", "Barcelona cells called myeloblast",
           "Dashed line: Munich test, non-myeloblasts")
    ax = axes(fig, h, 143, 81, 24.5, 33)
    style_forest(ax, (0, 52), [0, 25, 50], 10)
    ax.axhline(3.50, color=LINE, lw=.65)
    ref = pd.read_csv(BLOOD / "figures/Figure3_internal_test_b_source_data.csv")
    # Original Figure 4c uses 1 − specificity of the selected Munich ensemble.
    ref = 100 - ref.loc[ref.cls == "myeloblast", "specificity_pct"].item()
    ax.axvline(ref, color=MUTED, lw=.65, ls=(0,(3,2)))
    row_label(ax, 1.08, -.98, "n", fontstyle="italic")
    names = {"Baso (shared)":"Basophil", "Ery (shared)":"Erythroblast",
             "Mono (shared)":"Monocyte", "Neut (shared)":"Seg. neutrophil"}
    for i, row in enumerate(fp.itertuples()):
        color = ORANGE if i < 4 else MUTED
        whisker(ax, i, row.called_blast_pct, row.ci_low_pct,row.ci_high_pct,
                color, size=2.8)
        row_label(ax, -.055, i, names.get(row.group,row.group), ha="right", fontsize=5.75)
        row_label(ax, 1.08, i, f"{row.n:,}", fontsize=5.75)
    ax.set_xlabel("Called myeloblast (%), 95% CI", labelpad=2, fontsize=6)


def blood_examples(fig, h):
    header(fig, h, 5, 125, "e", "External cells called myeloblast with the highest scores",
           "True class and predicted myeloblast probability")
    examples = blood_panel_source("e")
    tiles = tile_data(4)
    assert len(examples) == len(tiles)
    for i, (row, tile) in enumerate(zip(examples.itertuples(), tiles, strict=True)):
        x = 5 + i * 29.5
        ax = axes(fig, h, x, 136, 19.5, 19.5)
        ax.imshow(tile)
        ax.set(xticks=[],yticks=[])
        ax.spines[:].set(color="#8CA5B2",linewidth=.55,visible=True)
        if i == 0:
            scale_len = 10 * 14.14 * 299 / 400
            ax.plot([12,12+scale_len], [281,281], color="black", linewidth=1.3,
                    solid_capstyle="butt", path_effects=[effects.Stroke(linewidth=2.2,foreground="white"),effects.Normal()])
            ax.text(12 + scale_len / 2, 265, "10 µm", ha="center", va="bottom",
                    fontsize=5.2, color="white",
                    path_effects=[effects.withStroke(linewidth=1.4,foreground="black")])
        label(fig, h, x, 157.2, row.cls.capitalize(), size=6)
        label(fig, h, x, 160.7, f"p = {row.p_blast:.3f}", size=6, color=MUTED)


def draw_blood():
    h = 166
    fig = canvas(h)
    blood_comparison(fig, h)
    blood_diagnostics(fig, h)
    blood_examples(fig, h)
    return fig


def check_bounds(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in fig.findobj(mpl.text.Text):
        if text.get_visible() and text.get_text():
            b = text.get_window_extent(renderer)
            assert b.x0 >= 0 and b.y0 >= 0 and b.x1 <= fig.bbox.width and b.y1 <= fig.bbox.height, (text.get_text(), b)


def clean(ax):
    ax.tick_params(pad=2,colors=MUTED)
    for k in ("left","bottom"):
        ax.spines[k].set_color(MUTED)
    ax.set_axisbelow(True)


def legend(fig,height,x,top,handles,ncol,**kwargs):
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(x/183,1-top/height),
               frameon=False,borderpad=0,borderaxespad=0,ncol=ncol,handlelength=1.5,
               handletextpad=.45,columnspacing=1.00,fontsize=6,**kwargs)


def patch_tile(fig,h,x,y,side,tile,color,scale=False):
    ax=axes(fig,h,x,y,side,side)
    ax.imshow(tile,interpolation="none")
    ax.set(xticks=[],yticks=[])
    ax.spines[:].set(visible=True,color=color,linewidth=.65)
    if scale:
        length=10*14.14*299/400
        ax.plot([14,14+length],[281,281],color="black",linewidth=1.15,solid_capstyle="butt",
                path_effects=[effects.Stroke(linewidth=2.1,foreground="white"),effects.Normal()])


def matrix(ax,data,shade,xlabels,yticklabels):
    height,width=data.shape
    for (i,j),v in np.ndenumerate(data):
        color=shade[i,j]
        ax.add_patch(Rectangle((j-.5,i-.5),1,1,facecolor=WASH(color),edgecolor="white",linewidth=.65))
        ax.text(j,i,f"{int(v):,}",fontsize=6.4,color="white" if color>.62 else INK,
                ha="center",va="center")
    ax.set(xlim=(-.5,width-.5),ylim=(height-.5,-.5),xticks=range(width),xticklabels=xlabels,
           yticks=range(height),yticklabels=yticklabels)
    ax.tick_params(length=0,pad=2.5)
    ax.spines[:].set_visible(False)


def no_grid_forest(ax,xlim,xticks,rows):
    clean(ax)
    ax.set(xlim=xlim,xticks=xticks,ylim=(rows-.50,-.50),yticks=[])
    ax.spines["left"].set_visible(False)


def signed(v,k=1):
    return f"{v:+.{k}f}".replace("-","−")


def blood1():
    h=158
    fig=canvas(h)
    header(fig,h,5,4,"a","Cell images from the two collections",
           "Barcelona crops are shown after scale matching.")
    header(fig,h,111,4,"b","Images by class and split",
           "Internal splits are from Munich. External counts are from Barcelona.")
    imgs=tile_data(1)
    s=blood_source(1,"a")
    assert len(s)==len(imgs)==9
    coords={"Munich":24,"Barcelona":41}
    labels=["Basophil","Erythroblast","Monocyte","Myeloblast","Seg. neutrophil"]
    for j,k in enumerate(labels):
        label(fig,h,25+j*16.1,18.3,k,size=5.8,align="center")
    for row,tile in zip(s.itertuples(),imgs,strict=True):
        x=17.2+16.1*CLASSES.index(row.cls)
        y=coords[row.source]
        patch_tile(fig,h,x,y,15.6,tile,BLUE if row.source=="Munich" else ORANGE,scale=row.cls=="basophil")
    ax=axes(fig,h,17.2+3*16.1,41,15.6,15.6)
    ax.set_facecolor("#F2F5F7")
    ax.spines[:].set_visible(False)
    ax.set(xticks=[],yticks=[])
    ax.text(.5,.5,"No myeloblast\nimages",ha="center",va="center",fontsize=5.6,color=MUTED,transform=ax.transAxes)
    label(fig,h,15,30,"Munich",size=5.8,align="right",color=BLUE)
    label(fig,h,15,47,"Barcelona",size=5.8,align="right",color=ORANGE)
    label(fig,h,17,58.4,"Scale bars, 10 µm",color=MUTED)
    counts=blood_source(1,"b").set_index("class").loc[CLASSES]
    ax=axes(fig,h,126,24,51,29.3)
    v=counts.to_numpy()
    matrix(ax,v,np.log10(v+1)/4.3,["Train","Val.","Test","External"],SHORT)
    ax.xaxis.tick_top()
    label(fig,h,144,55.8,"Munich",size=6,color=BLUE,align="center")
    label(fig,h,171,55.8,"Barcelona",size=6,color=ORANGE,align="center")
    ax.axvline(2.5,color="#FFFFFF",linewidth=1.1)

    header(fig,h,5,65,"c","Red-cell diameter for scale matching",
           f"Munich scale. Barcelona rescaling factor = {SUM['data']['scale']['scale_factor']:.3f}.")
    ax=axes(fig,h,18,80,61,24)
    clean(ax)
    r=blood_source(1,"c")
    sel=r.source.eq("Munich")
    bins=np.linspace(3,9,49)
    spec=[(r.loc[sel,"diameter_um_before_matching"],BLUE,"-",f"Munich (n = {sel.sum():,})"),
          (r.loc[~sel,"diameter_um_before_matching"],ORANGE,(0,(1,1.3)),"Barcelona, before"),
          (r.loc[~sel,"diameter_um_after_matching"],ORANGE,"-",f"Barcelona, after (n = {(~sel).sum():,})")]
    for series,col,ls,desc in spec:
        density,_=np.histogram(series,bins,density=True)
        ax.stairs(density,bins,color=col,linestyle=ls,lw=.84)
    ax.set(xlim=(3,9),xticks=[3,4,5,6,7,8,9])
    ax.set_xlabel("Red-cell diameter (µm)",labelpad=2)
    ax.set_ylabel("Density",labelpad=2)
    legend(fig,h,17,74.9,[Line2D([0],[0],color=c,ls=s,label=d) for _,c,s,d in spec[:2]],2)
    ax.text(.98,.96,spec[2][3],color=ORANGE,va="top",ha="right",fontsize=5.7,transform=ax.transAxes)

    header(fig,h,87,65,"d","Background color by image source","Facets share the same color and brightness axes.")
    bg=blood_source(1,"d")
    # Keep the two original source samples and their class colors.
    xmin,xmax=bg.b_minus_r.min()-2,bg.b_minus_r.max()+2
    ymin,ymax=bg.brightness.min()-4,bg.brightness.max()+4
    for j,(site,col) in enumerate([("Munich",BLUE),("Barcelona",ORANGE)]):
        ax=axes(fig,h,101+41*j,81,35,23)
        clean(ax)
        p=bg[bg.source==site]
        ax.scatter(p.b_minus_r,p.brightness,s=.85,alpha=.60,c=p.cls.map(COLORS),linewidths=0)
        ax.set(xlim=(xmin,xmax),ylim=(ymin,ymax))
        ax.set_xticks([-45,-20,5,25])
        if j==0:
            ax.set_ylabel("Brightness",labelpad=1.5)
        else:
            ax.tick_params(labelleft=False)
        label(fig,h,102+41*j,77.3,site,color=col)
    label(fig,h,138,109.8,"Background blue minus red channel",size=6,align="center")
    legend(fig,h,99,113.5,[Line2D([0],[0],ls="",marker="o",ms=2.8,
          color=COLORS[c],label=short) for c,short in zip(CLASSES,SHORT,strict=True)],5)

    header(fig,h,5,120,"e","How much can the background predict?",
           "All evaluations in this panel use the Munich test set.")
    d=blood_source(1,"e")
    names=["Background color (random forest)","Frozen CNN, center masked",
           "Fine-tuned, center masked (seeds 1–3)","Fine-tuned, full image (seeds 1–3)"]
    ax=axes(fig,h,60,130,86,20)
    no_grid_forest(ax,(0,103),[0,25,50,75,100],4)
    ax.axvline(20,color=MUTED,lw=.65,ls=(0,(3,2)))
    row_label(ax,20/103+.025,-.36,"5-class chance (20%)",fontsize=5.6,color=MUTED)
    row_label(ax,1.04,-.41,"Balanced accuracy (95% CI)",fontweight="bold",fontsize=6)
    for i,(name,row) in enumerate(zip(names,d.itertuples(),strict=True)):
        lo,hi=row.ci_low_pct,row.ci_high_pct
        v=row.balanced_accuracy_pct
        col=BLUE if i==3 else MUTED
        whisker(ax,i,v,lo,hi,col,"o",filled=i!=0)
        row_label(ax,-.027,i,name,ha="right",fontsize=6)
        value=f"{v:.1f} ({lo:.1f}–{hi:.1f})" if np.isfinite(lo) else f"{v:.1f}"
        row_label(ax,1.04,i,value,color=col,fontsize=6)
    ax.set_xlabel("Balanced accuracy (%)",labelpad=2)
    return fig


def blood2():
    h=97
    fig=canvas(h)
    a=blood_source(2,"a")
    bc=blood_source(2,"bc")
    select=SUM["gseca"]
    hit=a[(a.lr==select["lr"])&(a.batch_size==select["batch_size"])&(a.epochs==select["epochs"])].iloc[0]
    assert np.isclose(hit.val_loss,select["val_loss"])
    header(fig,h,5,4,"a","Validation loss during the GSECA search",
           f"Selected: learning rate {select['lr']:.5f}, batch size {select['batch_size']}, {select['epochs']} epochs.")
    ax=axes(fig,h,19,13.4,153,24.6)
    clean(ax)
    for cycle,g in a.groupby("cycle",sort=True):
        if cycle%2:
            ax.axvspan(g.order.min()-.5,g.order.max()+.5,color="#EFF4F7",lw=0)
    ax.plot(a.order,a.val_loss.cummin(),drawstyle="steps-post",color=MUTED,lw=.65)
    lr_values=sorted(a.lr.unique(),reverse=True)
    colors=dict(zip(lr_values,["#3E386B","#256AA5","#007D66","#806016","#A2432A"],strict=True))
    for row in a.itertuples():
        ax.scatter(row.order,row.val_loss,s=7+row.batch_size*.40,color=colors[row.lr],
                   lw=.65,marker="x" if row.diverged else "o",zorder=3)
    ax.scatter(hit.order,hit.val_loss,s=48,facecolor="none",edgecolor=INK,lw=.75,zorder=4)
    ax.annotate("Selected",xy=(hit.order,hit.val_loss*1.20),xytext=(hit.order,.195),
                ha="center",va="bottom",fontsize=6,color=INK,
                arrowprops={"arrowstyle":"-","color":INK,"lw":.55,"shrinkA":0,"shrinkB":1})
    ax.set(xlim=(.5,26.5),xticks=[1,5,10,15,20,25],yscale="log",ylim=(.082,7.5))
    ax.set_yticks([.1,.2,.5,1,2,5],["0.1","0.2","0.5","1","2","5"])
    ax.minorticks_off()
    ax.set_ylabel("Validation cross-entropy (log)",labelpad=2)
    ax.set_xlabel("Candidate (search order)",labelpad=2)
    legend(fig,h,18,46.4,[Line2D([0],[0],ls="",marker="o",ms=3,color=colors[lr],
                                  label=np.format_float_positional(lr,trim="-")) for lr in lr_values],5)
    label(fig,h,4,46.45,"Learning rate",size=5.6,color=MUTED)
    label(fig,h,95,46.45,"Batch size",size=5.6,color=MUTED)
    legend(fig,h,107,46.4,[Line2D([0],[0],ls="",marker="o",ms=np.sqrt(7+b*.40),
                                  color=GRAY,label=str(b)) for b in sorted(a.batch_size.unique())],4)

    palette={"default":"#637583","selected":BLUE}
    header(fig,h,5,54.5,"b","Training and validation loss",
           "Training loss is class-weighted.")
    header(fig,h,95,54.5,"c","Validation balanced accuracy",
           "Mean and range across the completed runs.")
    for panel,x,ytext in [("b",19,"Cross-entropy (log)"),("c",110,"Balanced accuracy (%)")]:
        ax=axes(fig,h,x,65,67,19.5)
        clean(ax)
        for (model,quantity),g in bc[bc.panel==panel].groupby(["model","quantity"],sort=False):
            g=g.sort_values("epoch")
            ax.fill_between(g.epoch,g["min"],g["max"],color=palette[model],alpha=.16,lw=0)
            ax.plot(g.epoch,g["mean"],color=palette[model],
                    ls="-" if quantity=="train_loss" else (0,(3,1.8)),lw=1)
        if panel=="b":
            ax.set_yscale("log")
            ax.set_yticks([.05,.1,.2,.5,1],["0.05","0.1","0.2","0.5","1"])
            ax.minorticks_off()
        ax.set(xlim=(.6,36),xticks=[1,10,20,30,35])
        ax.set_xlabel("Epoch",labelpad=2)
        ax.set_ylabel(ytext,labelpad=2)
    legend(fig,h,19,92.8,[Line2D([0],[0],color=palette["default"],label="Fixed"),
                         Line2D([0],[0],color=BLUE,label="GSECA-selected"),
                         Line2D([0],[0],color=MUTED,label="Training"),
                         Line2D([0],[0],color=MUTED,ls="--",label="Validation")],4)
    label(fig,h,112,93.0,"Shaded areas show seed ranges.",color=MUTED,size=6)
    return fig


def blood3():
    h=125
    fig=canvas(h)
    cm=blood_source(3,"a").set_index("true").loc[CLASSES,CLASSES].to_numpy()
    header(fig,h,5,4,"a","Internal confusion matrix",
           f"{np.trace(cm):,}/{cm.sum():,} Munich test images correct.")
    ax=axes(fig,h,17,18,47,37)
    matrix(ax,cm,cm/cm.sum(axis=1,keepdims=True),SHORT,SHORT)
    ax.set_xlabel("Predicted class",labelpad=2)
    ax.set_ylabel("True class",labelpad=2)

    header(fig,h,77,4,"b","Recall and specificity by class",
           "Filled circle: recall. Open square: specificity. Bars show 95% CIs.")
    ax=axes(fig,h,101,18,64,37)
    no_grid_forest(ax,(29,103),[30,50,70,90,100],5)
    for i,row in enumerate(blood_source(3,"b").set_index("cls").loc[CLASSES].reset_index().itertuples()):
        row_label(ax,-.033,i,SHORT[i],ha="right")
        row_label(ax,1.06,i,f"{row.n:,}")
        for q,col,marker,offset in [("recall",BLUE,"o",-.14),("specificity",TEAL,"s",.14)]:
            v,lo,hi=(getattr(row,k) for k in (q+"_pct",q+"_ci_low_pct",q+"_ci_high_pct"))
            whisker(ax,i+offset,v,lo,hi,col,marker,filled=q=="recall")
    row_label(ax,1.06,-.41,"n",fontstyle="italic")
    ax.set_xlabel("Per-class rate (%)",labelpad=2)
    label(fig,h,17,63,"Matrix shading is normalized by true class.",size=5.75,color=MUTED)

    blast=INTERNAL["blast"]
    header(fig,h,5,70,"c","Myeloblast detection in the internal test set",
           f"AUC {blast['auc']:.3f} (95% CI {blast['auc_ci'][0]:.3f}–{blast['auc_ci'][1]:.3f}).")
    ax=axes(fig,h,19,84,65,31)
    clean(ax)
    band=blood_source(3,"c")
    saved=pd.read_csv(BLOOD/"results"/f"ensemble_test_predictions_{SUM['primary_model']}.csv",usecols=["y","p3"])
    fpr,tpr,_=roc_curve(saved.y.eq(3).astype(int),saved.p3)
    np.testing.assert_allclose(np.interp(band.fpr,fpr,tpr),band.tpr,rtol=0,atol=1e-12)
    outcome=(1-blast["specificity"],blast["sensitivity"])
    inset=ax.inset_axes([.53,.18,.38,.35],facecolor="white",zorder=6)
    clean(inset)
    for p in (ax,inset):
        p.fill_between(band.fpr,band.tpr_lo,band.tpr_hi,color=BLUE,alpha=.18,lw=0)
        p.plot(fpr,tpr,color=BLUE,lw=.9)
        p.plot(*outcome,marker="o",color=INK,ms=3,zorder=4)
    inset.set(xlim=(0,.10),ylim=(.9,1),xticks=[0,.10],yticks=[.9,1])
    inset.tick_params(labelsize=5.3,pad=1)
    inset.yaxis.tick_right()
    inset.spines[:].set(visible=True,linewidth=.5)
    ax.plot([0,1],[0,1],color=MUTED,lw=.55,ls=(0,(3,2)))
    ax.set(xlim=(-.014,1.01),ylim=(0,1.04),xticks=[0,.25,.5,.75,1],yticks=[0,.25,.5,.75,1])
    ax.set_xlabel("1 − specificity",labelpad=2)
    ax.set_ylabel("Sensitivity",labelpad=2)
    label(fig,h,10.5,78.5,"Dot: five-class argmax. Shading: 95% bootstrap band.",
          size=5.7,color=MUTED)

    header(fig,h,96,70,"d","Calibration of predicted confidence",
           f"ECE {INTERNAL['ece']:.3f}. Class-balanced ECE {INTERNAL['ece_balanced']:.3f}.")
    ax=axes(fig,h,111,84,64,31)
    clean(ax)
    d=blood_source(3,"d")
    ax.plot([0,1],[0,1],color=MUTED,ls=(0,(3,2)),lw=.55)
    scale=lambda n:32*np.sqrt(n/cm.sum())
    ax.scatter(d.mean_confidence,d.accuracy,s=scale(d.n),color=TEAL)
    ax.set(xlim=(-.01,1.05),ylim=(-.02,1.065),xticks=[0,.25,.5,.75,1],yticks=[0,.25,.5,.75,1])
    ax.set_xlabel("Mean confidence",labelpad=2)
    ax.set_ylabel("Observed accuracy",labelpad=2)
    ax.legend([Line2D([0],[0],color=TEAL,marker="o",ls="",ms=np.sqrt(scale(n))) for n in (10,100,1000)],
              ["10","100","1,000"],title="Images per bin",loc="lower right",frameon=False,
              fontsize=5.8,title_fontsize=5.8,handlelength=.8,borderpad=.22)
    return fig


def blood_s1():
    h=61
    fig=canvas(h)
    label(fig,h,5,3,"Red-cell candidates used for scale matching",size=7,bold=True)
    label(fig,h,5,7.4,"Each tile spans twice the equivalent diameter of the detected object.",color=MUTED)
    source=blood_source("S1","a")
    tiles=tile_data("S1")
    k=0
    for site,col,x in [("Munich",BLUE,5),("Barcelona",ORANGE,93)]:
        label(fig,h,x,13.2,site,size=7,bold=True,color=col)
        for group,y,ylabel,outline,desc in [
            ("kept",25,20.2,"#8CA4AF","Retained candidates"),
            ("dropped",51,46.2,ORANGE,"Excluded candidates")]:
            n=source.loc[(source.source==site)&(source.kind==group),"n_shown"].item()
            label(fig,h,x,ylabel,f"{desc} (n = {n})",size=5.9,color=MUTED)
            for i in range(n):
                patch_tile(fig,h,x+6.05*(i%14),y+6.05*(i//14),5.65,tiles[k+i],outline)
            k+=n
    assert k==len(tiles)==112
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "figures/publication")
    output = parser.parse_args().out
    output.mkdir(parents=True, exist_ok=True)

    for name, figure in [
        ("Blood_Fig1", blood1()), ("Blood_Fig2", blood2()), ("Blood_Fig3", blood3()),
        ("Blood_Cells_Fig4", draw_blood()), ("Blood_FigS1", blood_s1())
    ]:
        check_bounds(figure)
        assert not any(line.get_visible() for ax in figure.axes for line in ax.get_ygridlines())
        figure.savefig(output / f"{name}.svg", metadata={"Date": None})
        figure.savefig(output / f"{name}.png", dpi=600)
        plt.close(figure)


if __name__ == "__main__":
    main()
