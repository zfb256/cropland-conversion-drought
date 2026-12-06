"""Supplementary Tables S1-S9 as Markdown."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import ROOT

RES = ROOT / "results"
LAB = {"smci10": "SMCI1.0 10 cm", "smci50": "SMCI1.0 50 cm", "smci100": "SMCI1.0 100 cm", "cci": "ESA CCI surface", "sm": "GLEAM root zone",
       "sms": "GLEAM surface", "pml_etr": "PML transpiration share", "et": "GLEAM transpiration", "pml_ec": "PML transpiration", "p": "Precipitation",
       "pet": "Reference ET", "spei": "SPEI-3", "ndvi": "GIMMS NDVI", "ndvi250": "MODIS NDVI", "evi250": "MODIS EVI", "lai500": "MODIS LAI",
       "vcf_tree": "VCF tree cover (pp)", "vcf_nontree": "VCF non-tree vegetation (pp)", "sif": "GOSIF SIF", "s_gleam": "GLEAM evaporative stress S",
       "lst": "MODIS daytime LST", "ssebop": "SSEBop ET"}
COMP = {"chronic": "Chronic", "acute": "Drought amplification"}
DEF = {"orig": "Original", "persist": "Persistent", "filtered": "Filtered", "single": "Single switch", "persist_forest": "Persistent forest"}
ADJ = {"year": "Year", "region2": "Region-year", "region": "Region-year"}
TWO = ["orig", "persist"]


def f(x, d=3):
    if pd.isna(x):
        return ""
    x = round(float(x), d) + 0.0  # no negative zero
    return (f"{x:,.0f}" if d == 0 and abs(x) >= 10000 else f"{x:.{d}f}").replace("-", "−")


def pv(p):
    return "" if pd.isna(p) else "< 0.001" if p < 0.001 else f(p)


def full(r):
    return f"{f(r.est)} ({f(r.ci_lo)}, {f(r.ci_hi)}); {pv(r.p)}"


def bh(p):
    o = p.sort_values()
    return (o * len(p) / np.arange(1, len(p) + 1))[::-1].cummin().reindex(p.index)


def table(rows, heads):
    return "\n".join(["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def wide(d, keys, col, order, cell, labels, heads, names):
    """One row per combination of keys (in file order), one column per value of col."""
    g = {k: s.set_index(col) for k, s in d.groupby(keys, sort=False)}
    rows = []
    for k, s in g.items():
        rows.append([lab(x) for lab, x in zip(labels, k if isinstance(k, tuple) else (k,))] + [cell(s.loc[c]) if c in s.index else "" for c in order])
    return table(rows, heads + [names[c] for c in order])


def smp(x):
    return "All" if x == "all cells" else "Upland"


def main():
    comp, var, adj = COMP.get, LAB.get, ADJ.get
    cap = "Entries: estimate (95% CI); p."
    D3 = {"orig": "Original", "persist": "Persistent", "difference": "Persistent minus original"}
    md = ["# Supporting information", "", "Tables S1-S9 of the article.", "",
          "![](../figures/figS1_components.png)", "",
          "**Fig. S1.** The two response components within a growing season (illustrative values). Months adjacent to drought are excluded.", ""]

    # S1 stability
    r = pd.read_csv(RES / "definitions_continuous_reversal.csv").set_index("treatment")
    items = [("mean_1999", "Mean converted share 1999 (%)", 100, 1), ("mean_2004", "Mean converted share 2004 (%)", 100, 1),
             ("mean_2021", "Mean converted share 2021 (%)", 100, 1), ("share_changes_negative", "Negative year-to-year changes, 2002–2021 (%)", 100, 1),
             ("gross_up", "Sum of increases (cell equivalents)", 1, 0), ("gross_down", "Sum of decreases (cell equivalents)", 1, 0)]
    ks = ["orig", "persist", "filtered", "single"]
    px = pd.read_csv(RES / "definitions_continuous_reversal_pixels.csv")
    px = px[px.year.isin([1995, 2000, 2005, 2010, 2015, 2020])]
    st = pd.read_csv(RES / "product_comparison_stability.csv").set_index(["product", "definition"])
    it9 = [("crop_1990", "Cropland 1990 (%)", 100, 1), ("mean_1999", "Mean converted share 1999 (%)", 100, 1), ("mean_2004", "Mean converted share 2004 (%)", 100, 1),
           ("mean_2018", "Mean converted share 2018 (%)", 100, 1), ("share_changes_negative", "Negative year-to-year changes, 2002–2018 (%)", 100, 1),
           ("gross_up", "Sum of increases (cell equivalents)", 1, 0), ("gross_down", "Sum of decreases (cell equivalents)", 1, 0)]
    c9 = [("clcd", "orig"), ("clcd", "persist"), ("yrcc", "orig"), ("yrcc", "persist")]
    ag = pd.read_csv(RES / "product_comparison_agreement.csv")
    q = pd.read_csv(RES / "definition_differences_stock.csv").iloc[0]
    tm = pd.read_csv(RES / "product_comparison_timing.csv").set_index(["definition", "quantity"])
    on = tm.loc[("persist", "mean year of onset, cells above 5% in both")]
    va = pd.read_csv(RES / "product_disagreement_variants.csv")
    pz = pd.read_csv(RES / "product_disagreement_pixels.csv").set_index("quantity").value
    ip = [("points valid in both products", "Points", 0, 0), ("converted in CLCD", "Converted in CLCD", 0, 0), ("converted in YRCC_LPLC", "Converted in YRCC_LPLC", 0, 0),
          ("converted in both", "Converted in both", 0, 0), ("share of CLCD conversion also converted in YRCC_LPLC", "Converted in CLCD: also converted in YRCC_LPLC (%)", 100, 0),
          ("share of YRCC_LPLC conversion also converted in CLCD", "Converted in YRCC_LPLC: also converted in CLCD (%)", 100, 0), ("kappa", "Kappa, converted or not", 1, 2),
          ("both: same onset within 2 years", "Converted in both: onsets within two years (%)", 100, 0), ("both: same onset within 5 years", "Converted in both: onsets within five years (%)", 100, 0),
          ("both: median CLCD minus YRCC_LPLC onset", "Converted in both: median onset in CLCD minus YRCC_LPLC (years)", 1, 0), ("both: correlation of onset", "Converted in both: correlation of onset", 1, 2),
          ("YRCC_LPLC conversion: cropland in CLCD 1990", "Converted in YRCC_LPLC: cropland in CLCD in 1990 (%)", 100, 0),
          ("YRCC_LPLC conversion: grassland in CLCD 1990", "Converted in YRCC_LPLC: grassland in CLCD in 1990 (%)", 100, 0),
          ("CLCD conversion: cropland in YRCC_LPLC 1990", "Converted in CLCD: cropland in YRCC_LPLC in 1990 (%)", 100, 0)]
    rv0 = pd.read_csv(RES / "product_disagreement_recovery.csv")
    n10 = {"clcd_orig": "CLCD, original", "clcd_persist": "CLCD, persistent", "yrcc_persist": "YRCC_LPLC, persistent"}
    a10 = {"year": "Year effects", "region2": "Region-year effects (main)", "region2 + cell trends": "With cell-specific trends", "first differences": "First differences"}
    md += ["**Table S1.** Stability and agreement of mapped conversion. (a) CLCD by definition, 4895 cells. Of the random points (60,000) mapped as converted in 2021 under the "
           f"original definition, {100 * q.share_of_2021_converted_in_1999:.0f}% were also mapped as converted in 1999.", "",
           table([[n] + [f(abs(r.loc[k, c]) * m if c == "gross_down" else r.loc[k, c] * m, d) for k in ks] for c, n, m, d in items], ["Quantity"] + [DEF[k] for k in ks]), "",
           "(b) CLCD pixels mapped as converted in a given year under the original definition that are mapped as cropland again in at least one later year up to 2022.", "",
           table([[int(x.year), f"{x.converted_pixels / 1e6:.1f}", f(100 * x.cropland_again_by_2022, 1)] for x in px.itertuples()],
                 ["Year", "Converted pixels (million)", "Cropland again by 2022 (%)"]), "",
           "(c) CLCD and YRCC_LPLC on the 4161 common cells, records cut at 2022.", "",
           table([[n] + [f(abs(st.loc[k, c]) * m, d) for k in c9] for c, n, m, d in it9],
                 ["Quantity", "CLCD, original", "CLCD, persistent", "YRCC_LPLC, original", "YRCC_LPLC, persistent"]), "",
           "(d) Correlation between the two products. Changes over three and five years: all windows within 2001–2018.", "",
           table([[DEF[x.definition], f(x.corr_level_2018, 2), f(x.corr_yearly_change, 2), f(x.corr_change_2001_2018, 2)] for x in ag.itertuples()],
                 ["Definition", "Share in 2018 (cells)", "Annual changes 2002–2018 (cell-years)", "Change from 2001 to 2018 (cells)"]), "",
           table([[DEF[k]] + [f(tm.loc[(k, c), "corr"], 2) for c in ("change over 3 years", "change over 5 years", "share net of cell and region-year effects")] for k in TWO],
                 ["Definition", "Changes over three years", "Changes over five years", "Share net of cell and region-year effects, all cell-years 2002–2018"]), "",
           f"In the {int(on.cells)} cells with a persistent share above 5% in both products in 2018, the mean year of onset (1991–2018) correlated at {f(on['corr'], 2)} and was on "
           f"average {f(on.clcd_minus_yrcc_years, 1)} years later in CLCD.", "",
           "Variants of the persistent definition in both products (onset: cells with a share above 5% in both).", "",
           table([[DEF[x.definition], f(x.corr_yearly_change, 2), f(x.corr_mean_onset, 2), int(x.cells_onset)] for x in va.itertuples()],
                 ["Definition", "Annual changes 2002–2018", "Mean year of onset", "Cells (onset)"]), "",
           "(e) Persistent conversion at individual 30 m pixels: random points in the common cells that are valid in every map of both products, 1990–2022.", "",
           table([[n, f"{pz[k]:.0f}" if m == 0 else f(pz[k] * m, d)] for k, n, m, d in ip], ["Quantity", "Value"]), "",
           "(f) Share of a true effect proportional to converted area that the continuous design recovers if one product or definition is correct and another is used "
           "(common cells, 2002–2018; 1 = full recovery). Entries: estimate (95% CI); p for a recovery of zero.", "",
           wide(rv0[rv0.quantity == "recovery"].assign(pair=lambda d: d.truth.map(n10) + " → " + d.used.map(n10)), ["months", "pair"], "adjust", list(a10), full,
                [{"bg": "Background", "dry": "Drought"}.get, str], ["Months", "Assumed correct → used"], a10), "",
           "Correlation between the persistent shares of the two products, net of the same effects, on the background-month cell-years used in estimation: "
           + "; ".join(f"{a10[x.adjust].lower()} {f(x.est, 2)} ({f(x.ci_lo, 2)}, {f(x.ci_hi, 2)})" for x in rv0[(rv0.quantity == "correlation") & (rv0.months == "bg")].itertuples()) + ".", ""]

    # S2 independent classes
    lc = pd.read_csv(RES / "landcover_check.csv", index_col=0)
    rv = pd.read_csv(RES / "definition_differences_reversing.csv").set_index("group").loc["reversing, vegetation in CLCD 2021"]
    nm = {"persist": "Persistent", "persist, forest": "Persistent, forest", "persist, grass/shrub": "Persistent, grassland or shrubland",
          "persist, onset <=2000": "Persistent, onset up to 2000", "persist, onset 2001-2004": "Persistent, onset 2001–2004",
          "persist, onset 2005-2012": "Persistent, onset 2005–2012", "persist, onset 2013-2021": "Persistent, onset 2013–2021",
          "reversing": "Reversing", "stable": "Stable cropland"}
    cs = {"wc2021_crop": "WorldCover cropland", "wc2021_veg": "WorldCover vegetation", "fcs2000_veg": "FCS vegetation 2000",
          "fcs2010_veg": "FCS vegetation 2010", "fcs2021_veg": "FCS vegetation 2021", "fcs_crop2000_to_veg2021": "FCS cropland 2000 and vegetation 2021"}
    rows = [[n, int(lc.loc[k, "n"])] + [f(100 * lc.loc[k, c], 1) for c in cs] for k, n in nm.items()]
    rows.insert(8, ["Reversing, vegetation in CLCD in 2021", int(rv.n), f(100 * rv.wc_crop, 1), f(100 * rv.wc_veg, 1), f(100 * rv.fcs2000_veg, 1), "—", f(100 * rv.fcs2021_veg, 1), "—"])
    md += ["**Table S2.** Classes in WorldCover (2021) and GLC_FCS30D (FCS) at random points grouped by their CLCD history, in % of points. "
           "Vegetation: forest, shrubland or grassland. Persistent, forest: points mapped as forest in most years after onset.", "", table(rows, ["Group", "Points"] + list(cs.values())), ""]

    # S3 NDVI timing
    t = pd.read_csv(RES / "landcover_timing.csv")
    tn = {"after": "Mean of years 1 to 5", "pretrend": "Trend over years −5 to −1 (per year)"}
    ft = pd.read_csv(RES / "definition_differences_fcstiming.csv")
    t8 = {"years 1 to 5": "Mean of years 1 to 5", "years 6 to 8": "Mean of years 6 to 8", "pretrend": "Trend over years −5 to −1 (per year)"}
    g8 = {"changed in both products": "Also changed in GLC_FCS30D", "other": "Other"}
    md += ["**Table S3.** June–September MODIS NDVI at persistent points of CLCD (onset 2005–2016) relative to stable cropland points of the same region and "
           "year and to the mean of the five years before onset. (a) All 1183 points, by year relative to onset.", "",
           table([[tn.get(x.term, str(x.term).replace("-", "−")), f(x.est, 4), f"{f(x.ci_lo, 4)}, {f(x.ci_hi, 4)}", pv(x.p)] for x in t.itertuples()],
                 ["Year relative to onset", "NDVI", "95% CI", "p"]), "",
           "(b) Points that GLC_FCS30D also changes from cropland in 2000 to vegetation in 2021, and the others.", "",
           table([[g8[x.points_group], int(x.points), t8[x.term], f(x.est, 4), f"{f(x.ci_lo, 4)}, {f(x.ci_hi, 4)}", pv(x.p)] for x in ft.itertuples()],
                 ["Points", "Number", "Quantity", "NDVI", "95% CI", "p"]), ""]

    # S4 vegetation by definition
    dv = pd.read_csv(RES / "definition_differences_diffveg.csv")
    fs = pd.read_csv(RES / "definitions_continuous_firststage.csv")
    fs = fs[fs.adjust == "region2"]
    mon = {"bg": "Background", "dry": "Drought", "annual": "Annual"}
    md += ["**Table S4.** Vegetation, temperature and evapotranspiration response per 10 pp of converted share in CLCD by definition (continuous design, fixed "
           "baseline, region-year effects, 2002–2021). Standardised units; VCF in percentage points. " + cap + " (a) Two definitions and their difference.", "",
           wide(dv, ["var", "months", "sample"], "term", list(D3), full, [var, mon.get, smp], ["Variable", "Months", "Cells"], D3), "",
           "(b) Tree and non-tree cover, annual.", "",
           wide(fs[fs["var"].str.startswith("vcf")], ["var", "sample"], "treatment", TWO, full, [var, smp], ["Variable", "Cells"], DEF), "",
           "(c) Variants of the persistent definition, background months, all cells.", "",
           wide(fs[(fs.months == "bg") & (fs["sample"] == "all cells") & fs["var"].isin(["ndvi250", "evi250", "lai500", "sif", "pml_ec"])], ["var"], "treatment",
                ["persist", "filtered", "single"], full, [var], ["Variable"], DEF), ""]

    # S5 vegetation, trend checks
    tv = {"baseline": "Main", "cell trends": "Cell-specific trends", "first differences": "First differences", "lead test": "With three-year lead"}
    term = {"c": "Converted share", "lead3": "Lead"}
    vt = pd.read_csv(RES / "definitions_designs_vegtrends.csv")
    t9 = pd.read_csv(RES / "product_comparison_trends.csv")
    n9 = {"clcd_orig": "CLCD, original", "clcd_persist": "CLCD, persistent", "yrcc_persist": "YRCC_LPLC, persistent"}
    md += ["**Table S5.** Vegetation response in background months with alternative treatments of trends (continuous design, region-year effects, all cells, "
           "per 10 pp). " + cap + " (a) CLCD, all study cells with valid outcomes, 2002–2021.", "",
           wide(vt[vt["sample"] == "all cells"], ["var", "variant", "term"], "treatment", TWO, full, [var, tv.get, term.get], ["Variable", "Specification", "Term"], DEF), "",
           "(b) Two products, common cells, 2002–2018.", "",
           wide(t9, ["var", "variant", "term"], "treatment", list(n9), full, [var, tv.get, term.get], ["Variable", "Specification", "Term"], n9), "",
           "(c) Tree and non-tree cover (VCF, annual, percentage points), common cells, 2002–2018.", "",
           wide(pd.read_csv(RES / "product_disagreement_vcf.csv"), ["var", "variant", "term"], "treatment", list(n9), full, [var, tv.get, term.get], ["Variable", "Specification", "Term"], n9), ""]

    # S6 two products
    v9, s9 = pd.read_csv(RES / "product_comparison_veg.csv"), pd.read_csv(RES / "product_comparison_soil.csv")
    s9["q"] = s9.groupby(["sample", "adjust", "term"]).p.transform(bh)
    np9 = {"clcd_persist": "CLCD", "yrcc_persist": "YRCC_LPLC", "yrcc_persist - clcd_persist": "YRCC_LPLC minus CLCD"}
    withq = lambda x: full(x) + ("" if pd.isna(x.q) or "-" in str(x.name) else f"; q {pv(x.q)}")
    md += ["**Table S6.** Response per 10 pp of persistent converted share in CLCD and YRCC_LPLC and the difference between them (continuous design, fixed "
           "baseline, common cells, 2002–2018; 4055 cells with valid outcomes, 4029 for drought amplification). " + cap + " (a) Vegetation, temperature and evapotranspiration, background months (VCF: annual, percentage points).", "",
           wide(v9, ["var", "sample", "adjust"], "term", list(np9), full, [var, smp, adj], ["Variable", "Cells", "Adjustment"], np9), "",
           "(b) Soil moisture and transpiration share; q: Benjamini–Hochberg over the eight outcomes.", "",
           wide(s9, ["component", "var", "sample", "adjust"], "term", list(np9), withq, [comp, var, smp, adj], ["Component", "Product", "Cells", "Adjustment"], np9), ""]

    # S7 binary
    sp = pd.read_csv(RES / "definitions_designs_spec.csv")
    ctl = {"all": "All", "notyet": "Later-converted"}
    rc = pd.read_csv(RES / "definitions_designs_recovery.csv")
    sm = pd.read_csv(RES / "smoothing_recovery.csv")
    md += ["**Table S7.** Binary design in CLCD. (a) The 64 specifications under each definition, 2002–2021. " + cap, "",
           wide(sp, ["component", "var", "baseline", "controls", "adjust"], "treatment", TWO, full, [comp, var, str.capitalize, ctl.get, adj],
                ["Component", "Product", "Baseline", "Controls", "Adjustment"], DEF), "",
           "(b) Share of an effect proportional to converted area that the design recovers, with the mean converted share of treated and control cell-years. Only treated cells with at least three unconverted years enter, so fewer cells are used than are classed as treated in Section 3.2.", "",
           table([[DEF[x.treatment], COMP[x.component], ctl[x.controls], ADJ[x.adjust], f(x.recovery, 2), f(x.conv_treated), f(x.conv_control), int(x.treated_cells)]
                  for x in rc.itertuples()], ["Definition", "Component", "Controls", "Adjustment", "Recovery", "Treated share", "Control share", "Treated cells"]), "",
           "(c) Share recovered by the continuous design when the effect is smoothed over 1 (none), 3 or 5 cells (original definition, GLEAM root-zone moisture, 2002–2022; this sensitivity calculation also uses 2022, which GLEAM v4.3a and CLCD cover although the main analysis ends in 2021).", "",
           table([[COMP[x.component], int(x.kernel_cells), f(x.continuous_year, 2), f(x.continuous_region2, 2)] for x in sm.itertuples()],
                 ["Component", "Kernel (cells)", "Year effects", "Region-year effects"]), ""]

    # S8 continuous soil, CLCD
    m = pd.read_csv(RES / "definitions_continuous_main.csv")
    m = m[m.treatment.isin(TWO)]
    main8 = (m["var"] != "sms") & ~((m["var"] == "cci") & (m.component == "acute"))
    m["q"] = m[main8].groupby(["sample", "adjust", "treatment"]).p.transform(bh)
    ds = pd.read_csv(RES / "definition_differences_diffsoil.csv")
    ds = ds[ds.term == "difference"].assign(treatment="difference", adjust="region2")
    a = pd.concat([m, ds])
    a = a[a.component.isin(COMP) & ~((a["var"] == "cci") & (a.component == "acute"))]
    mv = pd.read_csv(RES / "definitions_designs_moving.csv")
    mv["q"] = mv.groupby(["sample", "adjust", "treatment"]).p.transform(bh)
    tr = pd.read_csv(RES / "definitions_designs_trends.csv")
    wq = lambda x: full(x) + ("" if pd.isna(x.q) else f"; q {pv(x.q)}")
    md += ["**Table S8.** Continuous design in CLCD, 2002–2021: response per 10 pp of converted share by definition. Entries: estimate (95% CI); p; "
           "Benjamini–Hochberg q over the eight main outcomes (none for GLEAM surface). (a) Fixed baseline; the difference was computed for the main specification.", "",
           wide(a, ["component", "var", "sample", "adjust"], "treatment", list(D3), wq, [comp, var, smp, adj], ["Component", "Product", "Cells", "Adjustment"], D3), "",
           "(b) Moving baseline; treatment: converted share minus its mean over the preceding five years.", "",
           wide(mv, ["component", "var", "sample", "adjust"], "treatment", TWO, wq, [comp, var, smp, adj], ["Component", "Product", "Cells", "Adjustment"], DEF), "",
           "(c) Alternative treatments of trends, fixed baseline, region-year effects, all cells.", "",
           wide(tr, ["component", "var", "variant", "term"], "treatment", TWO, full, [comp, var, tv.get, term.get],
                ["Component", "Product", "Specification", "Term"], DEF), ""]

    pl = pd.read_csv(RES / "definitions_designs_placebo.csv")
    p10, c10 = pd.read_csv(RES / "product_disagreement_placebo.csv"), pd.read_csv(RES / "product_disagreement_cci_adjusted.csv")
    md += ["**Table S9.** Outcomes that conversion should not change (continuous design, fixed baseline, per 10 pp). " + cap + " (a) CLCD, 2002–2021.", "",
           wide(pl, ["component", "var", "sample", "adjust"], "treatment", TWO, full, [comp, var, smp, adj],
                ["Component", "Variable", "Cells", "Adjustment"], DEF), "",
           "(b) Two products, common cells, 2002–2018.", "",
           wide(p10, ["component", "var", "sample", "adjust"], "term", list(n9), full, [comp, var, smp, adj], ["Component", "Variable", "Cells", "Adjustment"], n9), "",
           "(c) Chronic component of ESA CCI surface soil moisture with background-month precipitation and SPEI-3 as covariates (persistent definition, region-year effects, "
           "all common cells, 2002–2018). Not corrected for multiple outcomes.", "",
           wide(c10, ["covariates"], "term", list(np9), full, [lambda x: x[0].upper() + x[1:]], ["Covariates"], np9), ""]
    (RES / "supplementary_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("wrote supplementary_tables.md")


if __name__ == "__main__":
    main()
