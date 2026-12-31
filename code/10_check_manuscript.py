"""Checks the built manuscript. Structure and protocol checks must always pass (non-zero exit otherwise, also in a
smoke run). Claim checks test that every sentence whose wording depends on the results matches the numbers; a FAIL
there means the generating rule in 09_build_manuscript.py or manuscript_source.md must be fixed."""
import json
import re
import sys

import config as C

S = json.load(open(C.OUT / "summary.json"))
V = json.load(open(C.OUT / "manuscript_values.json"))
suffix = "_SMOKE" if C.SMOKE else ""
clean = (C.ROOT / f"manuscript_revised_clean{suffix}.md").read_text()
tracked = (C.ROOT / f"manuscript_revised_tracked{suffix}.md").read_text()
M, pk = S["models"], S["primary_model"]
PI, PE = M[pk]["internal"], M[pk]["external"]
res = []


def check(kind, name, ok, detail=""):
    res.append((kind, name, bool(ok), detail))


body = clean.split("## REFERENCES")[0]
# ---------- structure
check("structure", "no unfilled placeholders", "{{" not in clean and "{R:" not in clean)
check("structure", "markup balanced in tracked text", tracked.count("~~") % 2 == 0 and tracked.count("【") == tracked.count("】"))
check("structure", "no editor notes in clean text", "〔" not in clean and "*[" not in clean)
bad = sorted(set(re.findall(r"\bnan\b|\binf\b|= <|= >|NaN", body)))
check("structure", "no nan, inf or '= <' in the text", not bad, str(bad))
figs = re.findall(r"!\[\]\(([^)]+)\)", clean)
want_figs = [f"Figure{i}_" for i in range(1, 5)] + ["FigureS1_"]
check("structure", "figures 1-4 and S1 embedded once each, in order",
      len(figs) == len(want_figs) and all(w in f for w, f in zip(want_figs, figs)), str(figs))
check("structure", "every embedded figure exists", all((C.ROOT / f).exists() for f in figs))
cited = {int(n) for g in re.findall(r"\[(\d+(?:, \d+)*)\]", body) for n in g.split(", ")}
listed = {int(n) for n in re.findall(r"^\[(\d+)\] ", clean.split("## REFERENCES")[1], flags=re.M)}
check("structure", "citations and reference list match", cited == listed, f"cited only {sorted(cited - listed)}, listed only {sorted(listed - cited)}")
check("structure", "smoke manuscripts carry the warning", ("SMOKE TEST – NOT RESULTS" in clean) == C.SMOKE)
for s in ["99.20%", "99.87%", "AUC of all classes reached 1.00", "Wright-Giemsa", "early cancer screening", "seg_neutrophil",
          "DE_COUNT", "Kaggle archive", "any given threshold", "the external test does not share this problem"]:
    check("structure", f"removed: '{s}'", s not in clean)

# ---------- protocol
check("protocol", "diverged runs (if any) are named in the text",
      all(f"seed {r.rsplit('seed', 1)[1]}" in V["final_diverged_sentence"] for r in S["diverged_runs"]), str(S["diverged_runs"]))
check("protocol", "all training runs and the search come from one code version", len(S["code_versions"]) == 1, str(list(S["code_versions"])))
check("protocol", "search folders hold no test or external predictions", not S["search_dirs_with_test_or_external_predictions"],
      str(S["search_dirs_with_test_or_external_predictions"]))
check("protocol", "every planned seed finished or diverged",
      all(len(S["finished_seeds"][k]) + sum(r.startswith(("final_" if k in ("default", "selected") else "control_") + k + "_seed") for r in S["diverged_runs"])
          == len(v) for k, v in S["planned_seeds"].items()))
check("protocol", "primary model is the GSECA-selected configuration", pk == "selected")

# ---------- claims that depend on the results
mq = S["mask_qc"]
check("claim", "4.5 mask sentence quotes the largest class means",
      V["mask_qc_sentence"].count("%") >= 3 and f"{100 * max(q['mean_share_outside'] for q in mq['by_class'].values()):.1f}%" in V["mask_qc_sentence"])
for c in ("basophil", "erythroblast"):
    r = PI["per_class"][c]["recall_ci"]
    check("claim", f"'{c} recalls have wide intervals' (internal CI width >= 15 points)", r[1] - r[0] >= 0.15, f"{r}")
    check("claim", f"'external test has over 1,000 {c}s'", S["data"]["barcelona"]["counts"][f"shared:{c}"] > 1000)
sc = S["data"]["scale"]
check("claim", "'median red-cell diameters agree after scaling' (by construction)",
      abs(sc["barcelona_rbc_median_px"] * sc["scale_factor"] - sc["munich_rbc_median_px"]) < 1e-6)
check("claim", "'Barcelona crop covers the Munich field' (crop not larger than the image)", C.CROP / sc["scale_factor"] <= 360,
      f"{C.CROP / sc['scale_factor']:.1f}")
K, bl = C.CLAIM, PI["blast"]
internal_ok = bl["sensitivity"] >= K["blast_sensitivity"] and bl["specificity"] >= K["blast_specificity"]
external_ok = PE["called_blast_rate"] <= K["external_blast_calls"] and PE["balanced_accuracy"] >= K["external_balanced_accuracy"]
branch = "internal+external" if internal_ok and external_ok else "internal only" if internal_ok else "neither"
check("claim", "conclusion wording matches the pre-set thresholds", V["conclusion_branch"] == branch,
      f"text '{V['conclusion_branch']}', numbers '{branch}'")
b = S["shortcut_baselines"]["background_colour"]
check("claim", "4.1 background clause matches the numbers",
      ("carries some class information" in V["bgrf_sentence"]) == (b["balanced_accuracy"] > 0.25 or b["blast_auc"] > 0.6))
pr = S["paired"].get("selected_vs_default")
if pr:
    pb = pr["internal_balanced_accuracy"]
    check("claim", "discussion search sentence matches the paired bootstrap", ("includes zero" in V["disc_search_phrase"]) == (pb["ci"][0] <= 0 <= pb["ci"][1]))
gap = PI["balanced_accuracy_shared4"] - PE["balanced_accuracy"]
check("claim", "discussion transfer sentence matches the four-class comparison",
      ("similar" in V["disc_transfer_sentence"]) == (abs(gap) <= 0.01) and
      (abs(gap) <= 0.01 or (("lower" in V["disc_transfer_sentence"]) == (gap > 0))))
if pr:
    pe = pr["external_balanced_accuracy"]
    strong = abs(pe["difference"]) >= 0.05 and not pe["ci"][0] <= 0 <= pe["ci"][1]
    _sr, _dr = M[pk]["seed_summary"], M["default"]["seed_summary"]
    below_both = (_sr["balanced_accuracy"]["range"][1] < _dr["balanced_accuracy"]["range"][0]
                  and _sr["external_balanced_accuracy"]["range"][1] < _dr["external_balanced_accuracy"]["range"][0])
    check("claim", "abstract and conclusion 'every single model below' match the seed ranges",
          ("each selected run had lower balanced accuracy than every fixed run" in V["abstract_df_sentence"]) == below_both
          and ("each selected run had lower balanced accuracy than every fixed run" in V["conclusion_sentence"]) == below_both)
    check("claim", "conclusion a-priori sentence present only if the external difference is clear",
          bool(V["conclusion_df_sentence"]) == strong)
    sm = pr["seed_matched_balanced_accuracy_differences"]
    check("claim", "discussion 'each selected single model below each a-priori model' matches the internal seed ranges",
          ("was below each of the" in V["disc_search_phrase"]) == (_sr["balanced_accuracy"]["range"][1] < _dr["balanced_accuracy"]["range"][0]))
    check("claim", "abstract and conclusion state whether the external transfer criterion was met",
          (("below the pre-specified" in V["abstract_claim_clause"]) == (PE["balanced_accuracy"] < K["external_balanced_accuracy"]))
          and ("fixed in advance for claiming transfer" in V["conclusion_sentence"]))
sr, dr = M[pk]["seed_summary"]["external_balanced_accuracy"]["range"], M["default"]["seed_summary"]["external_balanced_accuracy"]["range"]
check("claim", "'every single model of the selected configuration was below' matches the seed ranges",
      ("every single model of the selected" in V["ext_seed_sentence"]) == (sr[1] < dr[0]), f"{sr} vs {dr}")
check("claim", "pre-set criteria sentence matches the thresholds",
      ("were met" in V["claim_result_sentence"]) == internal_ok
      and ("below the required" in V["claim_result_sentence"]) == (PE["balanced_accuracy"] < K["external_balanced_accuracy"])
      and ("within the limit" in V["claim_result_sentence"]) == (PE["called_blast_rate"] <= K["external_blast_calls"]))
og_ = PE["other_groups"]
check("claim", "abstract and conclusion quote the lymphocyte and promyelocyte rates",
      all(f"{100 * og_[g]['called_blast_rate']:.1f}%" in x for g in ("lymphocyte", "promyelocyte")
          for x in (clean.split("**Abstract:**")[1].split("**Keywords:**")[0], V["conclusion_sentence"])))
check("claim", "removed: 'cell types outside the five classes ... remain to be established'", "performance on cell types outside the five classes" not in clean)
import pandas as pd
bgd = pd.read_csv(C.FIG_OUT / "Figure1_data_and_design_d_source_data.csv")
dk = bgd[(bgd.source == "Munich") & (bgd.brightness < 180)]
check("claim", "dark-background numbers match the Figure 1d source data",
      V["n_dark"] == len(dk) and V["n_dark_blast"] == int((dk.cls == "myeloblast").sum()) and (not len(dk) or f"{len(dk):,} Munich images" in clean))
abstract = clean.split("**Abstract:**")[1].split("**Keywords:**")[0]
check("structure", "abstract has at most 310 words", len(abstract.split()) <= 310, str(len(abstract.split())))
check("claim", "abstract numbers are in the abstract",
      all(V[k] in abstract for k in ("pm_bal", "blast_sens", "blast_spec", "blast_auc", "ext_bal", "ext_blast_rate")))

w = max(len(r[1]) for r in res)
hard = soft = 0
for kind, name, ok, detail in res:
    print(f"{'PASS' if ok else 'FAIL'}  {kind:9s} {name:{w}s}  {detail if not ok else ''}")
    hard += (not ok) and kind in ("structure", "protocol")
    soft += (not ok) and kind == "claim"
print(f"\n{len(res) - hard - soft}/{len(res)} checks passed")
sys.exit(1 if hard or (soft and not C.SMOKE) else 0)
