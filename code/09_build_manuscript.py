"""Fills manuscript_source.md with the numbers in summary.json and writes the tracked and clean manuscripts."""
import csv
import json
import re

import numpy as np

import config as C

ORIGINAL_ORDER = ["wang", "sharma", "salem", "jambhekar", "taherisadr", "maitra", "kutlu", "fanous",
                  "vgg", "resnet", "szegedy2015", "szegedy2016", "gseca"]          # numbering of the published article
NEW_REFS = {
    "acevedo2019": "Acevedo, A., Alférez, S., Merino, A., Puigví, L., & Rodellar, J. (2019). Recognition of peripheral blood cell images using convolutional neural networks. Computer Methods and Programs in Biomedicine, 180, 105020. https://doi.org/10.1016/j.cmpb.2019.105020",
    "matek2019": "Matek, C., Schwarz, S., Spiekermann, K., & Marr, C. (2019). Human-level recognition of blast cells in acute myeloid leukaemia with convolutional neural networks. Nature Machine Intelligence, 1(11), 538–544. https://doi.org/10.1038/s42256-019-0101-9",
    "zech": "Zech, J. R., Badgeley, M. A., Liu, M., Costa, A. B., Titano, J. J., & Oermann, E. K. (2018). Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: A cross-sectional study. PLOS Medicine, 15(11), e1002683. https://doi.org/10.1371/journal.pmed.1002683",
    "geirhos": "Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., & Wichmann, F. A. (2020). Shortcut learning in deep neural networks. Nature Machine Intelligence, 2(11), 665–673. https://doi.org/10.1038/s42256-020-00257-z",
    "kaggle": "Kothwal, S. S. (2025). Blood Cell images for Cancer detection, version 2 [Data set]. Kaggle. https://www.kaggle.com/datasets/sumithsingh/blood-cell-images-for-cancer-detection [TO CONFIRM BY AUTHORS: access date]",
    "acevedo2020": "Acevedo, A., Merino, A., Alférez, S., Molina, Á., Boldú, L., & Rodellar, J. (2020). A dataset of microscopic peripheral blood cell images for development of automatic recognition systems. Data in Brief, 30, 105474. https://doi.org/10.1016/j.dib.2020.105474",
    "tcia": "Matek, C., Schwarz, S., Marr, C., & Spiekermann, K. (2019). A single-cell morphological dataset of leukocytes from AML patients and non-malignant controls [Data set]. The Cancer Imaging Archive. https://doi.org/10.7937/tcia.2019.36f5o9ld",
    "zou": "Zou, G. Y., & Donner, A. (2008). Construction of confidence limits about effect measures: A general approach. Statistics in Medicine, 27(10), 1693–1702. https://doi.org/10.1002/sim.3095",
    "tellez": "Tellez, D., Litjens, G., Bándi, P., Bulten, W., Bokhorst, J.-M., Ciompi, F., & van der Laak, J. (2019). Quantifying the effects of data augmentation and stain color normalization in convolutional neural networks for computational pathology. Medical Image Analysis, 58, 101544. https://doi.org/10.1016/j.media.2019.101544",
}
FIGURES = {f"FIGURE {i}.": f"figures/{n}.png" for i, n in enumerate(
    ["Figure1_data_and_design", "Figure2_search_and_training", "Figure3_internal_test", "Figure4_external_validation"], 1)}

S = json.load(open(C.OUT / "summary.json"))
D, DM, DB, SC = S["data"], S["data"]["munich"], S["data"]["barcelona"], S["data"]["scale"]
M = S["models"]
pk = S["primary_model"]
P = M[pk]
PI, PE = P["internal"], P["external"]
NAME = {"selected": "GSECA-selected", "default": "a-priori"}
SHARED = [c for c in C.CLASSES if c in C.BARC_SHARED.values()]
NICE = {"basophil": "basophils", "erythroblast": "erythroblasts", "monocyte": "monocytes", "myeloblast": "myeloblasts",
        "seg_neutrophil": "segmented neutrophils"}


def pct(x, d=1):
    return "–" if x is None or not np.isfinite(x) else f"{100 * x:.{d}f}%"


def ci(c, d=1):
    return "–" if c is None or not all(np.isfinite(c)) else f"{100 * c[0]:.{d}f}–{100 * c[1]:.{d}f}%"


def num(x, d=3):
    return f"{x:.{d}f}"


def lr_text(x):
    e = int(round(np.log10(x)))
    return f"10⁻{str(-e).translate(str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹'))}" if 10.0 ** e == x else f"{x:g}"


def sg(x):
    """Signed number with a typographic minus."""
    return (f"{x:+.2f}" if x != 0 and abs(x) < 0.05 else f"{x:+.1f}").replace("-", "−")


def seed_list(seeds):
    return (f"seed {seeds[0]}" if len(seeds) == 1 else f"seeds {seeds[0]}–{seeds[-1]}" if seeds == list(range(seeds[0], seeds[-1] + 1))
            else "seeds " + ", ".join(map(str, seeds)))


def p_text(p):
    """'*P* < 0.001' or '*P* = 0.03' (two significant digits, never rounded down to a threshold)."""
    return "*P* < 0.001" if p < 0.001 else f"*P* = {p:.2g}"


def paired_sentence(pr, a, b, where, key):
    """Balanced-accuracy difference (paired bootstrap) and, for accuracy, the exact McNemar test, on the same images and seeds."""
    c, d = pr[key], pr[f"{key}_balanced_accuracy"]
    n = c["only_first_correct"] + c["only_second_correct"]
    return (f"On the {where}, the balanced accuracy of the {a} configuration differed from that of the {b} configuration by "
            f"{sg(100 * d['difference'])} percentage points (95% CI {sg(100 * d['ci'][0])} to {sg(100 * d['ci'][1])}, paired bootstrap; "
            f"{seed_list(pr['seeds'])}). Their accuracies were {pct(c['accuracy_first'])} and {pct(c['accuracy_second'])}; "
            f"{n:,} images were classified correctly by only one of them ({c['only_first_correct']:,} by the {a} and "
            f"{c['only_second_correct']:,} by the {b} configuration; exact McNemar test, {p_text(c['exact_p'])}).")


# a diverged final or control run is reported and left out of its ensemble, not replaced (rule fixed in advance)
want = {"default": ("final_default", C.FINAL_SEEDS), "selected": ("final_selected", C.FINAL_SEEDS),
        **{c["name"]: (f"control_{c['name']}", C.CONTROL_SEEDS) for c in C.CONTROLS}}
div = {k: [s for s in seeds if f"{pre}_seed{s}" in S["diverged_runs"]] for k, (pre, seeds) in want.items()}
if not C.SMOKE:                                      # the text describes complete runs only
    short = {k: (M[k]["n_seeds"] if k in M else 0, len(seeds)) for k, (pre, seeds) in want.items()
             if (M[k]["n_seeds"] if k in M else 0) + len(div[k]) != len(seeds)}
    assert not short, f"unfinished runs (finished, planned): {short}"
    assert len(S["code_versions"]) == 1, f"training runs come from different code versions: {S['code_versions']}"
DESC = {"default": "a-priori configuration", "selected": "GSECA-selected configuration", "background_only": "centre-masked control",
        "cell_only": "surround-masked control", "no_colour_aug": "control without colour augmentation"}
dv = [f"seed {s} of the {DESC[k]}" for k, ss in div.items() for s in ss]
V0 = {"final_diverged_sentence": (f"Training diverged for {len(dv)} run{'s' if len(dv) > 1 else ''} ({'; '.join(dv)}); "
                                  f"{'these were' if len(dv) > 1 else 'it was'} left out of the averages, as planned." if dv else
                                  "No final or control run diverged.")}

sc = DM["split_counts"]
V = {**V0, "seed": str(C.SEED), "ctl_seeds": str(len(C.CONTROL_SEEDS)), "cap": f"{C.CAP_PER_CLASS:,}", "planned_seeds": str(len(C.FINAL_SEEDS)),
     "n_munich_total": f"{DM['n_annotations']:,}", "n_used": f"{DM['n_used']:,}"}
av = DM["available_after_dedup"]
V.update(avail_blast=f"{av['myeloblast']:,}", avail_neut=f"{av['seg_neutrophil']:,}", avail_mono=f"{av['monocyte']:,}",
         avail_baso=f"{av['basophil']:,}", avail_ery=f"{av['erythroblast']:,}")
dmg = DM["damaged_files_in_five_classes"]
V["n_damaged_sentence"] = (f"{len(dmg)} image{'s' if len(dmg) > 1 else ''} ({', '.join(f.split('/')[-1] for f in dmg)}) did not match the "
                           f"published checksum after download and {'were' if len(dmg) > 1 else 'was'} excluded, and these counts are after "
                           "that exclusion." if dmg else "every image matched the published checksum.")
nd, nn = DM["n_exact_copies_removed"], DM["n_near_duplicate_pairs"]
V["dup_sentence"] = ((f"{nd} exact cop{'ies' if nd != 1 else 'y'} (identical decoded pixels) among all images of the five classes {'were' if nd != 1 else 'was'} removed before sampling, and "
                      if nd else "No exact copies (identical decoded pixels) were found among all images of the five classes before sampling, and ")
                     + ("no near-duplicate pairs (perceptual hash confirmed by a pixel correlation of at least 0.95 under any rotation or "
                        f"reflection) were detected among the {V['n_used']} selected images." if nn == 0 else
                        f"{nn} near-duplicate pairs (perceptual hash confirmed by a pixel correlation of at least 0.95 under any rotation or "
                        "reflection) were detected among the selected images and each kept within one partition."))
for part in ("train", "val", "test"):
    V[f"n_{part}"] = f"{sum(v[part] for v in sc.values()):,}"
nb_, ne_ = sc["basophil"]["test"], sc["erythroblast"]["test"]
V["rare_test_images"] = f"{nb_} test images each" if nb_ == ne_ else f"{nb_} and {ne_} test images"
V.update(n_test_baso=str(sc["basophil"]["test"]), n_test_ery=str(sc["erythroblast"]["test"]), n_val_baso=str(sc["basophil"]["val"]),
         n_val_ery=str(sc["erythroblast"]["val"]), n_val_blast=str(sc["myeloblast"]["val"]))
bc = DB["counts"]
V.update(ext_n_baso=f"{bc['shared:basophil']:,}", ext_n_ery=f"{bc['shared:erythroblast']:,}", ext_n_mono=f"{bc['shared:monocyte']:,}",
         ext_n_neut=f"{bc['shared:seg_neutrophil']:,}", n_ext=f"{sum(v for k, v in bc.items() if k.startswith('shared:')):,}",
         n_other=f"{sum(v for k, v in bc.items() if k.startswith('other:')):,}")
import pandas as pd
bconf = pd.read_csv(C.RESULTS / "barcelona_label_conflicts_removed.csv")
ex = DB["exact_copies_removed_by_set"]
GROUP = {**C.BARC_SHARED, **C.BARC_OTHER}
conf_txt = ""
if len(bconf):
    pairs = [" and ".join(sorted({GROUP[t] for t in g.subtype})) for _, g in bconf.groupby("sha")]
    conf_txt = (f"; {len(bconf)} images that occur under two cell types ({'; '.join(pairs)}) were removed because their label is uncertain")
V["barc_dup_sentence"] = (f"after removal of {ex['shared']} exact cop{'ies' if ex['shared'] != 1 else 'y'} (identical decoded pixels)"
                          + (f"; {ex['other']} further copies were removed from the six other groups" if ex["other"] else "") + conf_txt)
dr = SC["n_candidates_dropped"]
V.update(rbc_n_img=f"{C.RBC['n_images_per_source']:,}", rbc_m_px=f"{SC['munich_rbc_median_px']:.1f}", rbc_m_um=f"{SC['munich_rbc_um']:.1f}",
         rbc_b_px=f"{SC['barcelona_rbc_median_px']:.1f}", scale=f"{SC['scale_factor']:.3f}", crop_b=str(int(round(C.CROP / SC["scale_factor"]))),
         rbc_m_n=f"{SC['munich_n_rbc']:,}", rbc_b_n=f"{SC['barcelona_n_rbc']:,}", rbc_m_nimg=f"{SC['munich_n_rbc_images']:,}",
         rbc_b_nimg=f"{SC['barcelona_n_rbc_images']:,}", rbc_drop_m=f"{dr['Munich']:,}", rbc_drop_b=f"{dr['Barcelona']:,}",
         rbc_cand_m=f"{SC['munich_n_rbc'] + dr['Munich']:,}", rbc_cand_b=f"{SC['barcelona_n_rbc'] + dr['Barcelona']:,}",
         scale_ci=f"{S['scale_factor_ci'][0]:.3f}–{S['scale_factor_ci'][1]:.3f}")
pe_ = D["pilot_exposure"]
V.update(pilot_munich_test=f"{sum(pe_['munich']['test'].values()):,}", pilot_munich_test_train=f"{pe_['munich']['test']['train']:,}",
         pilot_barc_shared=f"{sum(v for k, v in pe_['barcelona'].items() if k.startswith('shared:')):,}",
         pilot_barc_other=f"{sum(v for k, v in pe_['barcelona'].items() if k.startswith('other:')):,}")

# background shortcut within Munich
B = S["shortcut_baselines"]["background_colour"]
F = S["frozen"]
V["bgrf_sentence"] = (f"the background colour alone gave a balanced accuracy of {pct(B['balanced_accuracy'])} on the test set (chance 20%) "
                      f"and an AUC of {num(B['blast_auc'])} for myeloblast versus the other classes"
                      + (", so the background carries some class information even within one hospital." if B["balanced_accuracy"] > 0.25 or B["blast_auc"] > 0.6
                         else ", close to chance."))
V["frozen_bg_bal"] = pct(F["background"]["balanced_accuracy"])
ra = DM["reannotation"]
V["reannot_sentence"] = (f"For the {ra['n_images']:,} images of the five classes that the collection's authors had re-annotated, the first "
                         f"of two further examiners agreed with the reference label for {pct(ra['agree_first'] / ra['n_images'])} of them and "
                         f"the second for {pct(ra['agree_second'] / ra['n_images'])}; these images were selected by the collection's authors, "
                         "are not a random sample and do not correspond to the evaluation sets of this study.")

# primary model, internal
bl = PI["blast"]
V.update(pm_name=NAME[pk], pm_name_upper=NAME[pk].upper(), pm_seeds=str(P["n_seeds"]), pm_correct=f"{PI['correct']:,}", pm_n=f"{PI['n']:,}",
         pm_acc=pct(PI["accuracy"]), pm_ci=ci(PI["accuracy_ci"]), pm_bal=pct(PI["balanced_accuracy"]), pm_bal_ci=ci(PI["balanced_accuracy_ci"]),
         pm_f1=num(PI["macro_f1"]), pm_f1_ci=f"{num(PI['macro_f1_ci'][0])}–{num(PI['macro_f1_ci'][1])}", pm_ece=num(PI["ece"]),
         pm_ece_bal=num(PI["ece_balanced"]), pm_bal4=pct(PI["balanced_accuracy_shared4"]),
         blast_tp=f"{bl['tp']:,}", blast_n=f"{bl['n_blasts']:,}", blast_sens=pct(bl["sensitivity"]), blast_sens_ci=ci(bl["sensitivity_ci"]),
         blast_fp=f"{bl['fp']:,}", nonblast_n=f"{bl['n_non_blasts']:,}", blast_spec=pct(bl["specificity"]), blast_spec_ci=ci(bl["specificity_ci"]),
         blast_auc=num(bl["auc"]), blast_auc_ci=f"{num(bl['auc_ci'][0])}–{num(bl['auc_ci'][1])}",
         rec_baso=pct(PI["per_class"]["basophil"]["recall"]), rec_ery=pct(PI["per_class"]["erythroblast"]["recall"]),
         int_fp_rate=pct(1 - bl["specificity"]))
ss = P["seed_summary"]["balanced_accuracy"]
V["pm_seed_bal"] = f"{pct(ss['mean'])} ± {100 * ss['sd']:.1f} percentage points" if P["n_seeds"] > 1 else "–"
cm = np.array(PI["confusion"])
err = PI["n"] - PI["correct"]
if err:
    off = sorted([(cm[i, j], i, j) for i in range(5) for j in range(5) if i != j and cm[i, j]], reverse=True)
    parts = [f"{NICE[C.CLASSES[i]]} predicted as {NICE[C.CLASSES[j]]} ({n_})" for n_, i, j in off[:2]]
    V["pm_errors_sentence"] = f"The most frequent of its {err} errors were {' and '.join(parts)}."
else:
    V["pm_errors_sentence"] = "It made no errors."
wp = PI["without_pilot_images"]
V["pilot_int_sentence"] = (f"Without the {wp['n_left_out']:,} test images that the feasibility check had used, the balanced accuracy was "
                           f"{pct(wp['balanced_accuracy'])}, the myeloblast sensitivity {pct(wp['blast_sensitivity'])} and the specificity "
                           f"{pct(wp['blast_specificity'])} (n = {wp['n']:,}).")
npil = {c: v for c, v in PE["not_scored_in_pilot"].items() if v["n"]}
V["pilot_ext_sentence"] = ("Restricted to external images that the feasibility check had not scored, recall was "
                           + ", ".join(f"{pct(v['recall'])} for {NICE[c]} (n = {v['n']:,})" for c, v in npil.items())
                           + ("; every segmented neutrophil had been scored by the check." if not PE["not_scored_in_pilot"]["seg_neutrophil"]["n"] else ".")
                           if npil else "")
DF = M.get("default")
pr = S["paired"].get("selected_vs_default")
if DF:
    V.update(df_bal=pct(DF["internal"]["balanced_accuracy"]), df_bal_ci=ci(DF["internal"]["balanced_accuracy_ci"]),
             df_ext_bal=pct(DF["external"]["balanced_accuracy"]), df_ext_bal_ci=ci(DF["external"]["balanced_accuracy_ci"]))
    V["cmp_int_sentence"] = paired_sentence(pr, "GSECA-selected", "a-priori", "internal test set", "internal") if pr else ""
    V["cmp_ext_sentence"] = paired_sentence(pr, "GSECA-selected", "a-priori", "external images", "external").replace("On the", "on the", 1) if pr else ""
else:                                                    # every run of the a-priori configuration diverged
    V.update(df_bal="– (all runs diverged)", df_bal_ci="–", df_ext_bal="– (all runs diverged)", df_ext_bal_ci="–",
             cmp_int_sentence="", cmp_ext_sentence="no comparison is possible.")
V["frozen_full_bal"] = f"a balanced accuracy of {pct(F['full']['balanced_accuracy'])}"
EXT4 = ["basophil", "erythroblast", "monocyte", "seg_neutrophil"]
if DF:
    dpc = DF["external"]["per_class"]
    V["ext_df_recall_sentence"] = ("The external recall of the a-priori configuration was " + ", ".join(f"{pct(dpc[c]['recall'])} for {NICE[c]}" for c in EXT4[:-1])
                                   + f" and {pct(dpc[EXT4[-1]]['recall'])} for {NICE[EXT4[-1]]}.")
else:
    V["ext_df_recall_sentence"] = ""
if DF and pr:
    pe_ = pr["external_balanced_accuracy"]
    strong = abs(pe_["difference"]) >= 0.05 and not pe_["ci"][0] <= 0 <= pe_["ci"][1]
    _sr = M[pk]["seed_summary"]; _dr = DF["seed_summary"]
    below_both = (_sr["balanced_accuracy"]["range"][1] < _dr["balanced_accuracy"]["range"][0]
                  and _sr["external_balanced_accuracy"]["range"][1] < _dr["external_balanced_accuracy"]["range"][0])
    V["abstract_df_sentence"] = (f"A fixed a-priori configuration reached balanced accuracies of {pct(DF['internal']['balanced_accuracy'])} internally and "
                                 f"{pct(DF['external']['balanced_accuracy'])} externally"
                                 + ("; every single model of the GSECA-selected configuration was below every single a-priori model on both test "
                                    "sets, so the study gives no evidence that GSECA improves on a default, and external transfer depended strongly "
                                    "on the training configuration." if below_both else "."))
else:
    V["abstract_df_sentence"] = ""
V["frozen_ext_bal"] = f"an external balanced accuracy of {pct(F['full']['external']['balanced_accuracy'])}"

# external
V.update(ext_correct=f"{PE['correct']:,}", ext_acc=pct(PE["accuracy"]), ext_ci=ci(PE["accuracy_ci"]), ext_bal=pct(PE["balanced_accuracy"]),
         ext_bal_ci=ci(PE["balanced_accuracy_ci"]), ext_blast_n=f"{PE['called_blast']:,}", ext_blast_rate=pct(PE["called_blast_rate"]),
         ext_blast_ci=ci(PE["called_blast_ci"]), ext_blast_rate_cm=pct(PE["called_blast_rate_class_mean"]))
for c, k in [("basophil", "baso"), ("erythroblast", "ery"), ("monocyte", "mono"), ("seg_neutrophil", "neut")]:
    V[f"ext_rec_{k}"] = f"{pct(PE['per_class'][c]['recall'])} ({ci(PE['per_class'][c]['recall_ci'])})"
conf = [(PE["confusion"][c][j], c, C.CLASSES[j]) for c in SHARED for j in range(5) if C.CLASSES[j] != c and PE["confusion"][c][j]]
conf.sort(reverse=True)
V["ext_confusion_sentence"] = ("The most frequent errors were " + " and ".join(
    f"{NICE[a]} called {NICE[b]} ({n_:,})" for n_, a, b in conf[:2]) + "." if conf else "There were no errors.")
og = PE["other_groups"]
hi = max(og.items(), key=lambda kv: kv[1]["called_blast_rate"])
lo = min(og.items(), key=lambda kv: kv[1]["called_blast_rate"])
V["other_sentence"] = (f"Among the six normal leukocyte types that the network had not been trained on, the proportion called myeloblasts "
                       f"ranged from {pct(lo[1]['called_blast_rate'])} ({lo[0]}s, n = {lo[1]['n']:,}) to {pct(hi[1]['called_blast_rate'])} "
                       f"({hi[0]}s, n = {hi[1]['n']:,})")
um = PE["unmatched_scale"]
V.update(unm_bal=pct(um["balanced_accuracy"]), unm_blast=pct(um["called_blast_rate"]))
_ur, _mr = um["recall"], {c: PE["per_class"][c]["recall"] for c in um["recall"]}
_gain = [c for c in _ur if _mr[c] - _ur[c] > 0.05]; _loss = [c for c in _ur if _ur[c] - _mr[c] > 0.02]
V["unm_class_sentence"] = (("Scale matching helped " + " and ".join(f"{NICE[c]} ({pct(_ur[c])} without and {pct(_mr[c])} with it)" for c in _gain)
                            + ("" if not _loss else ", whereas recall without it was slightly higher for "
                               + " and ".join(f"{NICE[c]} ({pct(_ur[c])} versus {pct(_mr[c])})" for c in _loss)) + ".") if _gain else "")
ctl_seed_text = seed_list(C.CONTROL_SEEDS)
V["ctl_seed_list"] = ctl_seed_text
pn = S["paired"].get("default_control_seeds_vs_no_colour_aug")
V["noaug_sentence"] = (f"Trained without colour augmentation (a-priori configuration, {seed_list(pn['seeds'])}), the network reached an internal "
                       f"balanced accuracy of {pct(pn['b_internal_balanced_accuracy'])} and an external balanced accuracy of "
                       f"{pct(pn['b_external_balanced_accuracy'])}, and it called {pct(pn['b_external_called_blast_rate'])} of the external cells "
                       f"myeloblasts, compared with {pct(pn['a_internal_balanced_accuracy'])}, {pct(pn['a_external_balanced_accuracy'])} and {pct(pn['a_external_called_blast_rate'])} with "
                       f"colour augmentation and the same seeds (difference in external balanced accuracy, without minus with augmentation, "
                       f"{sg(-100 * pn['external_balanced_accuracy']['difference'])} percentage points, 95% CI "
                       f"{sg(-100 * pn['external_balanced_accuracy']['ci'][1])} to {sg(-100 * pn['external_balanced_accuracy']['ci'][0])})."
                       if pn else "The control without colour augmentation could not be estimated because its runs or those of the a-priori "
                       "configuration diverged.")

# controls: each compared with the a-priori configuration over the seeds that finished on both sides
MISSING = "– (all runs diverged)"
bgm, cem = M.get("background_only"), M.get("cell_only")
pbg, pce = S["paired"].get("default_control_seeds_vs_background_only"), S["paired"].get("default_control_seeds_vs_cell_only")
own_seeds = lambda g: "" if g["seeds"] == list(C.CONTROL_SEEDS) else f"; {seed_list(g['seeds'])}"
V.update(bgft_bal=pct(bgm["internal"]["balanced_accuracy"]) if bgm else MISSING,
         bgft_bal_ci=ci(bgm["internal"]["balanced_accuracy_ci"]) + own_seeds(bgm) if bgm else "–",
         bgft_auc=num(bgm["internal"]["blast"]["auc"]) if bgm else "–")
if pce:                                                  # both sides averaged over the seeds finished by both models
    V["surround_sentence"] = (f"With the surround masked it reached {pct(pce['b_internal_balanced_accuracy'])} "
                              f"({ci(pce['b_internal_balanced_accuracy_ci'])}), compared with {pct(pce['a_internal_balanced_accuracy'])} "
                              f"({ci(pce['a_internal_balanced_accuracy_ci'])}) for full images with the same configuration and "
                              f"{seed_list(pce['seeds'])}" + ("" if pce["seeds"] == list(C.CONTROL_SEEDS) else
                                                               " (the seeds that finished for both inputs)") + ". "
                              + (lambda d, e: f"The difference, surround masked minus full image, was {sg(-100 * d['difference'])} percentage points "
                                 f"internally (95% CI {sg(-100 * d['ci'][1])} to {sg(-100 * d['ci'][0])}) and {sg(-100 * e['difference'])} externally "
                                 f"({sg(-100 * e['ci'][1])} to {sg(-100 * e['ci'][0])}; external balanced accuracy {pct(pce['b_external_balanced_accuracy'])} "
                                 f"and {pct(pce['a_external_balanced_accuracy'])}).")(pce["internal_balanced_accuracy"], pce["external_balanced_accuracy"]))
elif cem:
    V["surround_sentence"] = (f"With the surround masked it reached {pct(cem['internal']['balanced_accuracy'])} "
                              f"({ci(cem['internal']['balanced_accuracy_ci'])}; {seed_list(cem['seeds'])}); no full-image run with the same "
                              "seeds finished, so the two inputs could not be compared.")
else:
    V["surround_sentence"] = "Every run with the surround masked diverged."
mq = S["mask_qc"]
V["mask_qc_sentence"] = (f"In every Munich class, on average at most {pct(max(q['mean_share_outside'] for q in mq['by_class'].values()))} of the "
                         f"stained pixels lay outside the disc ({pct(max(q['mean_share_outside'] for q in mq['barcelona_by_class'].values()))} for "
                         f"the scale-matched Barcelona images), but in up to {pct(max(q['share_images_over_20pct_outside'] for q in mq['by_class'].values()))} "
                         f"of the images of a Munich class more than a fifth did. Moreover, the disc covers {pct(mq['disc_area_share'], 0)} of the "
                         "image, so the surround-masked input still contains much of the background near the cell. The two inputs therefore "
                         "separate the centre of the image from its surround rather than the cell from the background.")

pm_name_txt = "GSECA-selected" if pk == "selected" else "a-priori"
# single-model (seed) ranges: the intervals condition on the trained networks
def seed_rng(k, key):
    r = M[k]["seed_summary"][key]
    return r["range"][0], r["range"][1], r["mean"]
s_lo, s_hi, s_mn = seed_rng(pk, "external_balanced_accuracy")
V["sel_ext_seed_range"] = f"single models {100 * s_lo:.1f}–{pct(s_hi)}"
si_lo, si_hi, _ = seed_rng(pk, "balanced_accuracy")
SHARED_IDX = [C.CLASSES.index(c) for c in ["basophil", "erythroblast", "monocyte", "seg_neutrophil"]]
def single_shared4(model_key):
    """Internal balanced accuracy over the four shared classes (five outputs) of each single model."""
    out = []
    for sd in M[model_key]["seeds"]:
        d = pd.read_csv(C.OUT / "runs" / f"final_{model_key}_seed{sd}" / "test_predictions.csv")
        pred = d[[f"p{i}" for i in range(len(C.CLASSES))]].to_numpy().argmax(1)
        out.append(np.mean([(pred[d.y == k] == k).mean() for k in SHARED_IDX]))
    return out
if DF:
    d_lo, d_hi, d_mn = seed_rng("default", "external_balanced_accuracy")
    V["ext_seed_sentence"] = (f"Single models of the {pm_name_txt} configuration reached external balanced accuracies of {100 * s_lo:.1f}–{pct(s_hi)} "
                              f"(mean {pct(s_mn)}), and single models of the a-priori configuration {100 * d_lo:.1f}–{pct(d_hi)} (mean {pct(d_mn)})"
                              + ("; every single model of the selected configuration was below every single model of the a-priori configuration"
                                 if s_hi < d_lo else "")
                              + (". Averaging the probabilities over seeds raised the external balanced accuracy of the a-priori configuration above "
                                 "that of each of its single models." if DF["external"]["balanced_accuracy"] > d_hi else "."))
else:
    V["ext_seed_sentence"] = ""
K = C.CLAIM
V.update(claim_sens=f"{100 * K['blast_sensitivity']:.0f}%", claim_spec=f"{100 * K['blast_specificity']:.0f}%",
         claim_ext_bal=f"{100 * K['external_balanced_accuracy']:.0f}%", claim_ext_calls=f"{100 * K['external_blast_calls']:.0f}%")
_int_ok = bl["sensitivity"] >= K["blast_sensitivity"] and bl["specificity"] >= K["blast_specificity"]
_bal_ok, _calls_ok = PE["balanced_accuracy"] >= K["external_balanced_accuracy"], PE["called_blast_rate"] <= K["external_blast_calls"]
V["abstract_claim_clause"] = (f"{'at or above' if _bal_ok else 'below'} the pre-specified {V['claim_ext_bal']} required to claim transfer")
V["abstract_calls_clause"] = f"(limit {V['claim_ext_calls']})"
_df_ok = bool(DF) and DF["external"]["balanced_accuracy"] >= K["external_balanced_accuracy"] and DF["external"]["called_blast_rate"] <= K["external_blast_calls"]
V["df_criteria_sentence"] = ("The a-priori configuration met both external criteria, but because it was not the primary model, transfer is not claimed."
                             if _df_ok and not (_bal_ok and _calls_ok) else "")
V["claim_result_sentence"] = (f"The internal criteria fixed in advance (Section 3.5) were {'met' if _int_ok else 'not met'}; of the external criteria, "
                              f"the proportion of normal cells called myeloblasts ({pct(PE['called_blast_rate'])}) was {'within' if _calls_ok else 'above'} "
                              f"the limit of {V['claim_ext_calls']} and the balanced accuracy ({pct(PE['balanced_accuracy'])}) was "
                              f"{'at or above' if _bal_ok else 'below'} the required {V['claim_ext_bal']}.")
import pyarrow.parquet as pq
from collections import Counter
_sub = Counter(r["cell_subtype"] for r in pq.read_table(C.BARC_PARQUET, columns=["cell_subtype"]).to_pylist())
_used = set(C.BARC_SHARED) | set(C.BARC_OTHER)
_ex = {k: v for k, v in _sub.items() if k not in _used}
V["barc_excluded_sentence"] = (f"The remaining {sum(_ex.values()):,} images ({_ex.get('PLATELET', 0):,} platelets, {_ex.get('IG', 0):,} immature granulocytes "
                               f"and {_ex.get('NEUTROPHIL', 0):,} neutrophils without a subtype label) were not used."
                               if set(_ex) <= {"PLATELET", "IG", "NEUTROPHIL"} else
                               f"The remaining {sum(_ex.values()):,} images (groups {', '.join(sorted(_ex))}) were not used.")
V["fig2_diverged"] = "crosses, diverged runs; " if any(r["diverged"] for r in S["gseca"]["log"]) else ""
og_ = PE["other_groups"]
V["abstract_other_sentence"] = (f"Of normal cell types absent from training, {pct(og_['lymphocyte']['called_blast_rate'])} of lymphocytes and "
                                f"{pct(og_['promyelocyte']['called_blast_rate'])} of promyelocytes were called myeloblasts.")
pn_ = S["paired"].get("default_control_seeds_vs_no_colour_aug")
V["disc_aug_sentence"] = (f"Colour augmentation was associated with much better external transfer of the a-priori configuration ({seed_list(pn_['seeds'])}: "
                          f"{pct(pn_['a_external_balanced_accuracy'])} with and {pct(pn_['b_external_balanced_accuracy'])} without it), but the selected "
                          "configuration, which was also trained with it, still transferred poorly. "
                          if pn_ and -pn_["external_balanced_accuracy"]["ci"][1] < -0.05 and PE["balanced_accuracy"] < K["external_balanced_accuracy"] else "")

# discussion sentences that depend on the direction of the results
gap = PI["balanced_accuracy_shared4"] - PE["balanced_accuracy"]       # same four classes, five outputs, on both sites
V["disc_transfer_sentence"] = (
    (f"Over the same four classes, balanced accuracy was {abs(100 * gap):.1f} percentage points {'lower' if gap > 0 else 'higher'} on the "
     "external images than on the internal test set. " if abs(gap) > 0.01 else
     "Over the same four classes, balanced accuracy was similar on the external images and on the internal test set. ")
    + "The two sites differ in laboratory, staining, imaging system, donors and annotators at once, so this comparison cannot assign "
      "the difference to any one of them. "
    + ((lambda g2, gs: f"With the a-priori configuration the corresponding difference was {abs(100 * g2):.1f} percentage points for the "
        f"seed-averaged model and {100 * gs:.1f} percentage points on average for its single models, so the size of the drop depended on how the "
        "network was trained and not on the site difference alone." if abs(gap) - max(abs(g2), abs(gs)) > 0.05 else "")
       (DF["internal"]["balanced_accuracy_shared4"] - DF["external"]["balanced_accuracy"],
        float(np.mean(single_shared4("default"))) - seed_rng("default", "external_balanced_accuracy")[2]) if DF else ""))
bgd = pd.read_csv(C.FIG_OUT / "Figure1_data_and_design_d_source_data.csv")
bgm_ = bgd[bgd.source == "Munich"]
dark = bgm_[bgm_.brightness < 180]
V["n_dark"], V["n_dark_blast"] = len(dark), int((dark.cls == "myeloblast").sum())
V["dark_sentence"] = (f"In an exploratory observation made after inspecting Figure 1d (all selected images; threshold chosen by eye), {len(dark):,} Munich images had a darker background than the rest (mean background brightness below "
                      f"180 on the 0–255 scale), and {V['n_dark_blast']:,} ({pct(V['n_dark_blast'] / len(dark))}) of them were myeloblasts, "
                      f"compared with {pct((bgm_.cls == 'myeloblast').mean())} of all selected images; such backgrounds may come from the smears "
                      "of a few patients. " if len(dark) else "")
V["disc_background_sentence"] = (
    (f"With the centre of the image masked, the network still recognised myeloblasts with an AUC of {num(bgm['internal']['blast']['auc'])}, "
     "so the surround carries information about the class. " if bgm["internal"]["blast"]["auc"] > 0.6 else
     f"With the centre of the image masked, the network recognised myeloblasts with an AUC of {num(bgm['internal']['blast']['auc'])}. ")
    + V["dark_sentence"] + "Because the surround also contains parts of the cell and neighbouring cells, and images of one patient may fall into both training "
      "and test sets, this control cannot show how much of the internal blast detection rests on the smear background rather than on the "
      "cell; the external test, whose normal cells come from healthy individuals, cannot separate the two either."
    if bgm else "The centre-masked control could not be estimated because all its runs diverged.")
_ord = sorted(og.items(), key=lambda kv: -kv[1]["called_blast_rate"])
V["disc_other_phrase"] = (f"most often {_ord[0][0]}s ({pct(_ord[0][1]['called_blast_rate'])}) and {_ord[1][0]}s ({pct(_ord[1][1]['called_blast_rate'])}), "
                         f"and less often myelocytes ({pct(og['myelocyte']['called_blast_rate'])})")
G = S["gseca"]
log = G["log"]
if pr:
    pb, pe = pr["internal_balanced_accuracy"], pr["external_balanced_accuracy"]
    inside = pb["ci"][0] <= 0 <= pb["ci"][1]
    sm = pr["seed_matched_balanced_accuracy_differences"]
    di_lo, di_hi, _ = seed_rng("default", "balanced_accuracy")
    seeds_txt = (f"; each of the {len(M[pk]['seeds'])} selected single models was below each of the {len(M['default']['seeds'])} a-priori single models "
                 f"({100 * si_lo:.1f}–{pct(si_hi)} versus {100 * di_lo:.1f}–{pct(di_hi)})" if si_hi < di_lo else
                 f"; single models reached {100 * si_lo:.1f}–{pct(si_hi)} (selected) and {100 * di_lo:.1f}–{pct(di_hi)} (a-priori)")
    txt = (f"The GSECA-selected configuration had an internal balanced accuracy {abs(100 * pb['difference']):.1f} percentage points "
           f"{'lower' if pb['difference'] < 0 else 'higher'} than the a-priori configuration (difference {sg(100 * pb['difference'])}, 95% CI {sg(100 * pb['ci'][0])} to {sg(100 * pb['ci'][1])}, paired bootstrap; "
           f"{'the interval includes zero' if inside else 'the interval excludes zero'}){seeds_txt}. On the external images the difference "
           f"was {sg(100 * pe['difference'])} percentage points ({sg(100 * pe['ci'][0])} to {sg(100 * pe['ci'][1])}). ")
    if DF:
        spc, dpc = M[pk]["external"]["per_class"], DF["external"]["per_class"]
        diffs = sorted(EXT4, key=lambda c: spc[c]["recall"] - dpc[c]["recall"])
        big = [c for c in diffs if dpc[c]["recall"] - spc[c]["recall"] >= 0.10][:2]
        if big and pe["difference"] < 0:
            txt += ("Most of this external difference came from " + " and ".join(
                f"{NICE[c]} ({pct(spc[c]['recall'])} recognised by the selected and {pct(dpc[c]['recall'])} by the a-priori configuration)"
                for c in big) + ". ")
    cand = [r for r in log if not r["diverged"] and np.isfinite(r["val_loss_balanced"])]
    best_b = min(cand, key=lambda r: r["val_loss_balanced"])
    sel_b = next(r for r in cand if r["lr"] == G["lr"] and r["batch_size"] == G["batch_size"] and r["epochs"] == G["epochs"])
    if best_b is not sel_b and sel_b["val_loss_balanced"] > 1.5 * best_b["val_loss_balanced"]:
        txt += (f"The search criterion may explain part of this: the validation loss averaged over images is dominated by the three large "
                f"classes, and on the validation set the class-balanced validation loss of the selected configuration was "
                f"{sel_b['val_loss_balanced']:.3f}, whereas the lowest among the candidates was {best_b['val_loss_balanced']:.3f} (learning "
                f"rate {lr_text(best_b['lr'])}, batch size {best_b['batch_size']}, {best_b['epochs']} epochs). This observation was made "
                "after the test results were known; it uses validation data only and was not used to change the primary model. ")
    hist = pd.read_csv(C.OUT / "training_histories.csv")
    fin = hist.sort_values("epoch").groupby(["model", "seed"]).tail(1).groupby("model").val_loss_unweighted.mean()
    sel_name = "selected" if "selected" in fin.index else None
    if sel_name and "default" in fin.index and fin["default"] < fin[sel_name]:
        V["val_loss_final"] = {k: float(fin[k]) for k in ("default", sel_name)}
        txt += (f"A second post-hoc observation on validation data: even by the search criterion, the final runs of the a-priori "
                f"configuration had a lower mean validation loss ({fin['default']:.3f}) than those of the selected configuration "
                f"({fin[sel_name]:.3f}, against a single-seed search value of {G['val_loss']:.3f}). The leading candidates of the search "
                "differed by about as much as runs with different seeds, so evaluating each candidate with one seed limited the search. ")
    fe = F["full"]["external"]["balanced_accuracy"]
    V["disc_frozen_sentence"] = ""
    if PE["balanced_accuracy"] - fe < 0.10:
        V["disc_frozen_sentence"] = (f"Externally, the selected configuration ({pct(PE['balanced_accuracy'])}) was {'only ' if PE['balanced_accuracy'] > fe else ''}"
                f"{abs(100 * (PE['balanced_accuracy'] - fe)):.1f} percentage points {'above' if PE['balanced_accuracy'] > fe else 'below'} frozen ImageNet "
                f"features with a logistic head ({pct(fe)}). ")
    txt += ("The comparisons with the a-priori configuration set one selected configuration against one fixed alternative, which differs in "
            "three hyperparameters at once, so they do not show whether GSECA is better or worse than other search methods with the same budget. ")
    V["disc_search_phrase"] = txt
else:
    V["disc_search_phrase"] = "The hyperparameter search could not be compared with the a-priori configuration, because no seed finished for both."

# conclusion: wording fixed in advance by the thresholds in config.CLAIM
K = C.CLAIM
internal_ok = bl["sensitivity"] >= K["blast_sensitivity"] and bl["specificity"] >= K["blast_specificity"]
external_ok = PE["called_blast_rate"] <= K["external_blast_calls"] and PE["balanced_accuracy"] >= K["external_balanced_accuracy"]
head = (f"A fine-tuned InceptionV3, with hyperparameters chosen by GSECA on validation data, recognised myeloblasts among single-cell images of peripheral blood from one hospital with a sensitivity of "
        f"{pct(bl['sensitivity'])} and a specificity of {pct(bl['specificity'])}; on images of normal cells from another hospital it "
        f"reached a balanced accuracy of {pct(PE['balanced_accuracy'])}, {'at or above' if PE['balanced_accuracy'] >= K['external_balanced_accuracy'] else 'below'} "
        f"the {100 * K['external_balanced_accuracy']:.0f}% fixed in advance for claiming transfer, and called {pct(PE['called_blast_rate'])} of them myeloblasts. ")
pe_c = pr["external_balanced_accuracy"] if (DF and pr) else None
_worse = bool(DF) and (M[pk]["seed_summary"]["balanced_accuracy"]["range"][1] < DF["seed_summary"]["balanced_accuracy"]["range"][0]
                       and M[pk]["seed_summary"]["external_balanced_accuracy"]["range"][1] < DF["seed_summary"]["external_balanced_accuracy"]["range"][0])
V["conclusion_df_sentence"] = ((f"The a-priori configuration, trained on the same data, reached an external balanced accuracy of "
                               f"{pct(DF['external']['balanced_accuracy'])}, so transfer to another laboratory depended strongly on how the "
                               "network was trained, and the size of the external drop could not be predicted from internal accuracy or from the validation loss "
                               "used for selection. "
                               if pe_c and abs(pe_c["difference"]) >= 0.05 and not pe_c["ci"][0] <= 0 <= pe_c["ci"][1] else "")
                               + ("In this study every single model of the GSECA-selected configuration was below every single model of a fixed a-priori "
                                  "configuration, internally and externally, so the study gives no evidence that GSECA improves on a conventional default. "
                                  if _worse else ""))
V["conclusion_branch"] = "internal+external" if internal_ok and external_ok else "internal only" if internal_ok else "neither"
V["conclusion_sentence"] = head + {
    "internal+external": "These results are consistent with single-cell blast recognition as one component of automated cytomorphology, "
                         "although the image-level split and possible cues from the smear background may make the internal results optimistic. ",
    "internal only": "These results are consistent with single-cell blast recognition within one collection, although the image-level split "
                     "and possible cues from the smear background may make them optimistic; the results on images from another laboratory indicate "
                     "that a network developed at one site has to be checked at each new site before it is used there. ",
    "neither": "At this level of performance the network is not yet suitable as a component of automated blast recognition. ",
}[V["conclusion_branch"]] + V["conclusion_df_sentence"] + (f"Normal cell types outside the five classes were often called myeloblasts (lymphocytes "
    f"{pct(PE['other_groups']['lymphocyte']['called_blast_rate'])}, promyelocytes {pct(PE['other_groups']['promyelocyte']['called_blast_rate'])}); "
    "external sensitivity for blasts and patient-level evaluation remain to be established.")

# search
G = S["gseca"]
log = G["log"]
V.update(gs_candidates=str(G["n_candidates"]), gs_cycles=str(G["n_cycles"]), gs_runs=str(G["n_training_runs"]),
         gs_epochs=str(G["total_epochs_trained"]), gs_lr=lr_text(G["lr"]), gs_bs=str(G["batch_size"]), gs_ep=str(G["epochs"]),
         gs_val_loss=f"{G['val_loss']:.4f}")
def lr_list(rs):
    x = [lr_text(v) for v in sorted({r["lr"] for r in rs}, reverse=True)]
    return x[0] if len(x) == 1 else ", ".join(x[:-1]) + " and " + x[-1]


dvg = [r for r in log if r["diverged"]]
low = [r for r in log if not r["diverged"] and r["val_bal_acc"] < 0.5]
parts = ([f"{len(dvg)} diverged (learning rate {lr_list(dvg)})"] if dvg else []) + \
        ([f"{len(low)} trained without diverging but stayed below 50% validation balanced accuracy (learning rate {lr_list(low)})"] if low else [])
V["gs_diverged_sentence"] = f"Of the {len(log)} candidates, {' and '.join(parts)}." if parts else ""
rows = ["| Order | Cycle | Learning rate | Batch size | Epochs | Validation loss (per image) | Validation loss (class-balanced) | "
        "Validation balanced accuracy | Errors | Training loss |", "|---|---|---|---|---|---|---|---|---|---|"]
for r in log:
    mark = "**" if (r["lr"], r["batch_size"], r["epochs"]) == (G["lr"], G["batch_size"], G["epochs"]) else ""
    fin = lambda x: "diverged" if r["diverged"] or not np.isfinite(x) else f"{x:.4f}"
    rows.append(f"| {mark}{r['order']}{mark} | {r['cycle']} | {lr_text(r['lr'])} | {r['batch_size']} | {r['epochs']} | {fin(r['val_loss'])} | "
                f"{fin(r['val_loss_balanced'])} | {'–' if r['diverged'] else pct(r['val_bal_acc'])} | {'–' if r['diverged'] else r['val_errors']} | "
                f"{fin(r['train_loss'])} |")
rows.append("\nThe selected configuration is in bold; candidates were compared by the validation loss per image (cross-entropy averaged "
            "over validation images). The class-balanced loss is shown for information. The training loss is class-weighted and accumulated "
            "during the last epoch. Cycle 0 is the starting point.")
V["TABLE_SEARCH"] = "\n".join(rows)

rows = ["| Class | Internal n | Precision | Recall (95% CI) | F1 | Specificity | AUC | External n | External recall (95% CI) | Called myeloblast |",
        "|---|---|---|---|---|---|---|---|---|---|"]
for c in C.CLASSES:
    r = PI["per_class"][c]
    e = PE["per_class"].get(c)
    ext = (f"{e['n']:,} | {pct(e['recall'])} ({ci(e['recall_ci'])}) | {pct(e['called_blast_rate'])}" if e else "– | – | –")
    rows.append(f"| {C.CLASS_LABELS[C.CLASSES.index(c)]} | {r['support']:,} | {pct(r['precision'])} | {pct(r['recall'])} ({ci(r['recall_ci'])}) | "
                f"{pct(r['f1'])} | {pct(r['specificity'])} | {num(r['auc'])} | {ext} |")
rows.append(f"\nInternal: accuracy {pct(PI['accuracy'])} ({PI['correct']:,}/{PI['n']:,}; 95% CI {ci(PI['accuracy_ci'])}), balanced accuracy "
            f"{pct(PI['balanced_accuracy'])}. External: accuracy {pct(PE['accuracy'])} ({PE['correct']:,}/{PE['n']:,}), balanced accuracy "
            f"{pct(PE['balanced_accuracy'])}. AUC values are one-versus-rest. Recall intervals are exact (Clopper–Pearson)."
            + (" Precision is not defined (–) for a class that was never predicted; its F1 is then 0."
               if any(not np.isfinite(r["precision"]) for r in PI["per_class"].values()) else "")
            + " The external set has no myeloblasts.")
V["TABLE_PERCLASS"] = "\n".join(rows)

rows = ["| Model | Input | Seeds | Internal accuracy (95% CI) | Internal balanced accuracy | Myeloblast AUC | External balanced accuracy | External cells called myeloblast |",
        "|---|---|---|---|---|---|---|---|"]
for v, lab in [("full", "full image"), ("background", "centre masked"), ("cell", "surround masked")]:
    f = F[v]
    ext = (f"{pct(f['external']['balanced_accuracy'])} | {pct(f['external']['called_blast_rate'])}" if "external" in f else "– | –")
    rows.append(f"| Frozen features + logistic regression | {lab} | – | {pct(f['accuracy'])} ({ci(f['accuracy_ci'])}) | "
                f"{pct(f['balanced_accuracy'])} ({ci(f.get('balanced_accuracy_ci'))}) | {num(f['blast']['auc'])} | {ext} |")
LAB = {"default": ("Fine-tuned, a-priori configuration", "full image"), "selected": ("Fine-tuned, GSECA-selected", "full image"),
       "no_colour_aug": ("Fine-tuned, a-priori, no colour augmentation", "full image"),
       "background_only": ("Fine-tuned, a-priori configuration", "centre masked"), "cell_only": ("Fine-tuned, a-priori configuration", "surround masked")}
LAB["default_control_seeds"] = (f"Fine-tuned, a-priori configuration, {ctl_seed_text} (comparator of the controls)", "full image")
for k in ["selected", "default", "default_control_seeds", "no_colour_aug", "cell_only", "background_only"]:
    if k in M:
        g = M[k]
        i, e = g["internal"], g["external"]
        rows.append(f"| {LAB[k][0]} | {LAB[k][1]} | {', '.join(map(str, g['seeds']))} | {pct(i['accuracy'])} ({ci(i['accuracy_ci'])}) | "
                    f"{pct(i['balanced_accuracy'])} ({ci(i['balanced_accuracy_ci'])}) | {num(i['blast']['auc'])} | "
                    f"{pct(e['balanced_accuracy'])} ({ci(e['balanced_accuracy_ci'])}) | {pct(e['called_blast_rate'])} |")
u = PE["unmatched_scale"]
rows.append(f"| {LAB[pk][0]}, external images without scale matching | full image | {', '.join(map(str, P['seeds']))} | – | – | – | "
            f"{pct(u['balanced_accuracy'])} | {pct(u['called_blast_rate'])} |")
rows.append(f"\nInternal test set n = {PI['n']:,} (five classes); external images n = {PE['n']:,} (four classes, scale-matched unless stated). "
            "Fine-tuned models: probabilities averaged over the listed seeds. "
            + ("The controls are compared with the a-priori configuration averaged over the same seeds. "
               if all(M[k]["seeds"] == M["default_control_seeds"]["seeds"] for k in ("no_colour_aug", "cell_only", "background_only")
                      if k in M and "default_control_seeds" in M)
               else "Some runs diverged, so the rows average different seeds; the paired comparisons in the text use only the seeds "
                    "that finished for both models. ")
            + "Masked inputs were also used for the external images. Balanced-accuracy intervals are MOVER "
            "intervals from per-class Wilson intervals. A classifier that picks one of the five outputs at random has a balanced accuracy of 20% "
            "on both test sets.")
V["TABLE_MODELS"] = "\n".join(rows)

TE, RE = [t["environment"] for t in S["training_environments"]], S["report_environment"]
uniq = lambda key: list(dict.fromkeys(e[key] for e in TE))
mem_word = lambda e: "unified memory" if e["os"].startswith("macOS") else "RAM"
soft = lambda e: f"Python {e['python']}, PyTorch {e['torch']} and torchvision {e['torchvision']}"
train_soft = "; ".join(dict.fromkeys(soft(e) for e in TE))
same = all(soft(e) == soft(RE) and e["device"] == RE["device"] for e in TE)
V["software_sentence"] = (f"The networks were trained and scored with {train_soft} on the hardware in Table 2; the baselines and the "
                          f"evaluation used scikit-learn {__import__('sklearn').__version__}." if same else
                          f"The networks were trained with {train_soft} on the hardware in Table 2. The evaluation and the figures "
                          f"were computed with Python {RE['python']}, PyTorch {RE['torch']}, torchvision {RE['torchvision']} and "
                          f"scikit-learn {__import__('sklearn').__version__} on {RE['chip']} ({RE['os']}).")
V.update(hardware="; ".join(uniq("os")) + " (" + "; ".join(uniq("chip")) + ")",
         accelerator="; ".join(uniq("device")),
         ram="; ".join(dict.fromkeys(f"{e['ram_gb']} GB" + (" (unified memory)" if mem_word(e) != "RAM" else "") for e in TE if e["ram_gb"])) or "–")
if len(TE) > 1:                                          # e.g. cloud sessions on different machines
    V["software_sentence"] += (" The training runs were spread over " + str(len(TE)) + " machine configurations, listed in Table 2; "
                               "the run-to-machine assignment is recorded with the training records.")

# -------- assemble
src = (C.ROOT / "manuscript_source.md").read_text()
missing = sorted(set(re.findall(r"\{\{(\w+)\}\}", src)) - set(V))
assert not missing, f"no value for {missing}"
text = re.sub(r"\{\{(\w+)\}\}", lambda m: V[m.group(1)], src)

body, refs_src = text.split("## REFERENCES")
old = dict(re.findall(r"^\{REF:(\w+)\} (.+)$", refs_src, flags=re.M))
assert set(old) == set(ORIGINAL_ORDER), set(old) ^ set(ORIGINAL_ORDER)
keys = []
for k in re.findall(r"\{R:(\w+)\}", re.sub(r"~~.+?~~", "", body, flags=re.S)):
    if k not in keys:
        keys.append(k)
known = set(old) | set(NEW_REFS)
assert not set(keys) - known, set(keys) - known
assert not known - set(keys), f"uncited: {known - set(keys)}"
num_ = {k: i + 1 for i, k in enumerate(keys)}
entries = [f"[{num_[k]}] {old[k]}" if k in old else f"**【[{num_[k]}] {NEW_REFS[k]}】**" for k in keys]
note = "**【References are renumbered in order of first citation; results/reference_renumbering.csv maps the original numbers.】**"
text = (re.sub(r"\{R:(\w+)\}", lambda m: str(num_[m.group(1)]), body) + "## REFERENCES\n\n" + note + "\n\n" + "\n\n".join(entries) + "\n")
with open(C.OUT / "reference_renumbering.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["new_number", "original_number", "key"])
    for k in keys:
        w.writerow([num_[k], ORIGINAL_ORDER.index(k) + 1 if k in old else "new", k])

fig_dir = "figures_smoke" if C.SMOKE else "figures"
for tag, path in {**FIGURES, "【SUPPLEMENTARY FIGURE S1.": "figures/FigureS1_red_cell_check.png"}.items():
    marker = f"**{tag}"
    assert text.count(marker) == 1, tag
    assert (C.ROOT / path.replace("figures", fig_dir)).exists(), f"missing figure {path}"
    text = text.replace(marker, f"【![]({path.replace('figures', fig_dir)})】\n\n{marker}")
if C.SMOKE:                                              # a smoke manuscript must never be mistaken for results
    text = ("> **SMOKE TEST – NOT RESULTS.** Built from a few training batches per epoch to check the code; every number below is "
            "meaningless.\n\n" + text)
assert text.count("~~") % 2 == 0 and text.count("【") == text.count("】"), "unbalanced markup"

suffix = "_SMOKE" if C.SMOKE else ""
text = re.sub(r"〔(.+?)〕", r"*[\1]*", text)                  # editor notes: shown in the tracked version only
(C.ROOT / f"manuscript_revised_tracked{suffix}.md").write_text(text)
clean = text.replace(note + "\n\n", "")
clean = re.sub(r"~~.+?~~", "", clean, flags=re.S)
clean = re.sub(r"\*\[[^\]]*replaced by[^\]]*\]\*", "", clean)
clean = re.sub(r"\*\*【(.*?)】\*\*", r"\1", clean, flags=re.S)
clean = clean.replace("【", "").replace("】", "")
clean = re.sub(r"\*\*\s*\*\*", "", clean)
clean = re.sub(r"[ \t]+([,.;:)])", r"\1", clean)
clean = re.sub(r"[ \t]{2,}", " ", clean)
clean = re.sub(r"[ \t]+$", "", clean, flags=re.M)
clean = re.sub(r"\n{3,}", "\n\n", clean)
assert "~~" not in clean and "{{" not in clean and "{R:" not in clean
(C.ROOT / f"manuscript_revised_clean{suffix}.md").write_text(clean)
json.dump(V, open(C.OUT / "manuscript_values.json", "w"), indent=1, ensure_ascii=False)
print(f"references {len(keys)} (new {sum(k in NEW_REFS for k in keys)}); clean words {len(clean.split())}")
