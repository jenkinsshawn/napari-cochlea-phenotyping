"""Results of a finished run, read from its results folder: group comparisons with their warnings, validation cards
and the tables per cell and per field. No Qt here, so the rules can be tested on their own.

Which P is shown: the mouse-level permutation P (every mouse's turn-adjusted mean, labels shuffled across mice). The
mixed-model P is kept as a second column; where the model estimates no spread between mice its P is too narrow, and
the warning says so.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from math import comb
from typing import Dict, List, Optional

import pandas as pd

# Plain names for the measures (anything not listed is shown with underscores replaced)
LABELS = {
    "ihc_per_100um": "inner hair cells per 100 um", "ihc_spacing_um": "inner hair cell spacing (um)",
    "outer_hair_cells_per_100um": "outer hair cells per 100 um",
    "OHC1_per_100um": "row 1 outer hair cells per 100 um", "OHC2_per_100um": "row 2 outer hair cells per 100 um",
    "OHC3_per_100um": "row 3 outer hair cells per 100 um", "OHC1_spacing_um": "row 1 spacing (um)",
    "OHC2_spacing_um": "row 2 spacing (um)", "OHC3_spacing_um": "row 3 spacing (um)",
    "row1_to_2_um": "row 1 to row 2 distance (um)", "row2_to_3_um": "row 2 to row 3 distance (um)",
    "calb2_edge_to_row1_um": "Calb2 band edge to row 1 (um)",
    "ihc_bundle_height_standing_um": "inner hair cell bundle height, standing bundles (um)",
    "ihc_bundle_length_um": "inner hair cell bundle length (um)", "ihc_bundle_length_standing_um": "inner hair cell bundle length, standing (um)",
    "ihc_bundle_lean_standing_deg": "inner hair cell bundle lean, standing (degrees)",
    "ihc_share_lying_flat": "share of inner hair cell bundles lying flat", "ihc_bundles_complete_share": "share of inner hair cell bundles complete",
    "ihc_bundle_brightness": "inner hair cell bundle brightness", "ohc1_bundle_height_um": "row 1 outer hair cell bundle height (um)",
    "ohc_bundle_span_um": "outer hair cell bundle span (um)", "ohc_bundle_bend_depth_um": "outer hair cell bundle bend depth (um)",
    "ohc_bundles_readable_share": "share of outer hair cell bundles readable",
    "pillar_head_width_um": "pillar head width (um)", "pillar_heads_per_100um": "pillar heads per 100 um", "pillar_width_sd_um": "pillar head width spread (um)",
    "ihc_nucleus_area_um2": "inner hair cell nucleus area (um2)", "ihc_nucleus_volume_um3": "inner hair cell nucleus volume (um3)",
    "ihc_nuclei_measured_share": "share of inner hair cells with a measured nucleus", "ihc_calb2_over_background": "inner hair cell Calb2 over background",
}

# Status levels, in the order they are listed
LEVELS = ["validated", "validated, more variable", "partly checked", "quality check", "not validated"]
LEVEL_COLORS = {"validated": "#2e7d32", "validated, more variable": "#558b2f", "partly checked": "#b26a00",
                "quality check": "#757575", "not validated": "#c62828"}

TABLES = {   # results files shown in the tab: label -> file name in the results folder
    "group comparisons": "group_comparisons.csv", "fields": "feature_table_fields.csv",
    "inner hair cells": "ihc_stereocilia_cells_v2.csv", "outer hair cells and rows": "hair_cell_rows_cells.csv",
    "outer hair cell bundles": "ohc_bundles_v2_cells.csv", "row 1 bundle heights": "ohc1_bundle_height_cells.csv",
    "inner hair cell nuclei": "ihc_nuclei_cells.csv", "validation cards": "validation_cards.csv",
    "imaging settings": "imaging_settings_by_field.csv",
    "every image (mouse, genotype, flags)": "fields_index.csv",
    "phenotype statistics (all measures, all turns and each turn)": "phenotype_statistics_all.csv",
    "whole-panel tests": "phenotype_panel_multivariate.csv", "principal components": "phenotype_panel_principal_components.csv",
    "bundle measures per bundle": "bundle_phenotypes_cells.csv", "bundle measure robustness": "bundle_phenotype_robustness.csv",
    "hair cell surface and bundle direction per cell": "hair_cell_surface_polarity_cells.csv",
    "field values of every measure": "phenotype_field_values_long.csv",
    "phenotype statistics, noise adjusted": "phenotype_statistics_all_noise_adjusted.csv",
    "noise adjustment: depth and slope effects": "noise_adjustment_effects.csv", "image quality per field": "field_quality.csv",
    "outer hair cell row straightness and order": "row_order_fields.csv",
    "hair cell nuclei and chromatin per cell": "hair_cell_nuclei_cells.csv", "hair cell identity per cell": "hair_cell_identity_cells.csv",
    "least reliable bundles (ranking)": "bundle_reliability_cells.csv",
    "maturity along the cochlea, per field": "maturity_fields.csv", "maturity along the cochlea, per mouse": "maturity_mice.csv",
    "maturity along the cochlea, tests": "maturity_tests.csv", "maturity along the cochlea, phenotypes used": "maturity_panel.csv",
}

KINDS = ("difference in average", "difference in change along the cochlea")


def label(measure: str) -> str:
    return LABELS.get(measure, measure.replace("_", " "))


def status_level(status: Optional[str], validation: Optional[str] = None) -> str:
    """The status level of a measure: the 'status' column when the run wrote one, otherwise read from the start of its
    validation note (runs before 14 Nov 2026)."""
    if isinstance(status, str) and status in LEVELS:
        return status
    t = (validation or "").strip().lower() if isinstance(validation, str) else ""
    if "not checked" in t or "not validated" in t: return "not validated"
    if t.startswith(("validated, more variable", "usable, more variable")): return "validated, more variable"
    if t.startswith(("validated", "usable")): return "validated"
    if t.startswith(("not at target", "not validated", "not usable", "brightness ratio")): return "not validated"
    if t.startswith(("quality check", "descriptive")): return "quality check"
    if t.startswith(("middle and base", "partly")): return "partly checked"
    if t.startswith("as "): return "partly checked"
    return "not validated"


def smallest_p(n_mice: int, n_control: int, n_group: int) -> float:
    """Smallest P the mouse-level permutation test can give: one arrangement out of all ways of choosing the control
    and the compared group from the mice in the comparison."""
    if n_control < 1 or n_group < 1 or n_control + n_group > n_mice:
        return float("nan")
    return 1.0 / (comb(n_mice, n_control) * comb(n_mice - n_control, n_group))


@dataclass
class Comparison:
    measure: str
    group: str
    control_median: float
    group_median: float
    difference: float
    p: float
    p_adjusted: float
    p_model: float
    mice_control: int
    mice_group: int
    level: str
    note: str
    warnings: List[str] = field(default_factory=list)
    family: str = ""
    cell_type: str = ""
    difference_adjusted: float = float("nan")
    p_noise_adjusted: float = float("nan")
    name: str = ""
    kind: str = "difference in average"

    @property
    def label(self) -> str:
        return self.name or label(self.measure)


def _mouse_counts(ft: Optional[pd.DataFrame], measure: str, group: str, control: str):
    if ft is None or measure not in ft:
        return None
    d = ft[ft[measure].notna() & ft.group.notna()]
    if "damaged" in d: d = d[~d.damaged.astype(bool)]
    return d.mouse.nunique(), d[d.group == control].mouse.nunique(), d[d.group == group].mouse.nunique()


def comparisons(G: pd.DataFrame, ft: Optional[pd.DataFrame] = None, control: str = "control") -> List[Comparison]:
    """One entry per row of group_comparisons.csv, with the warnings that apply to it."""
    out = []
    for _, r in G.iterrows():
        lvl = status_level(r.get("status"), r.get("validation"))
        w = []
        if lvl == "not validated": w.append("not validated: " + str(r.get("validation", "")))
        elif lvl == "partly checked": w.append("partly checked: " + str(r.get("validation", "")))
        note = r.get("model_note")
        if isinstance(note, str) and note.strip(): w.append(note.strip())
        im = r.get("imaging_settings")
        if isinstance(im, str) and im.strip(): w.append(im.strip())
        n = _mouse_counts(ft, r["measure"], r["vs_control"], control); nc = ng = 0
        if n is not None:
            nm, nc, ng = n; sp = smallest_p(nm, nc, ng)
            if sp == sp and sp > 0.05:
                w.append(f"with {nc} control and {ng} {r['vs_control']} mice the smallest possible P is {sp:.2f}")
        if not (r.get("p_permutation") == r.get("p_permutation")):
            w.append("no mouse-level P: fewer than 2 mice in a group")
        out.append(Comparison(measure=r["measure"], group=r["vs_control"], control_median=r.get("control_median"),
                              group_median=r.get("group_median"), difference=r.get("mouse_level_difference"),
                              p=r.get("p_permutation"), p_adjusted=r.get("p_permutation_adjusted"), p_model=r.get("p_model"),
                              mice_control=nc, mice_group=ng, level=lvl, note=str(r.get("validation", "")), warnings=w))
    out.sort(key=lambda c: (LEVELS.index(c.level), c.p if c.p == c.p else 2.0))
    return out


HAND_FAMILIES = ("density (corrected hand reference)", "inner hair cell organization (hand scores)", "inner hair cell height (hand clicks)")
CELLS = {"IHC": "inner hair cells", "OHC1": "outer row 1", "OHC2": "outer row 2", "OHC3": "outer row 3", "all": "all hair cells"}


def _readable():
    """Readable measure names from the pipeline's measure_names.py, when the scripts folder is found."""
    try:
        import importlib, sys
        from ._run import find_scripts_folder
        sc = find_scripts_folder()
        if sc and sc not in sys.path: sys.path.insert(0, sc)
        return importlib.import_module("measure_names").readable
    except Exception:
        return lambda m: m.replace("_", " ")


def phenotype_comparisons(T: pd.DataFrame, A: Optional[pd.DataFrame] = None, fields_used: str = "flagged fields left out",
                          kind: str = KINDS[0]) -> List[Comparison]:
    """One entry per measure and group against the control, from phenotype_statistics_all.csv (all turns, damaged
    fields left out), with the noise-adjusted difference and P from phenotype_statistics_all_noise_adjusted.csv.
    kind "difference in change along the cochlea": each group's change from apex to base (base turn mean minus apex
    turn mean) against the control's change, with the genotype by place P (slope on place by genotype)."""
    if kind == KINDS[1]:
        return along_cochlea_comparisons(T, fields_used)
    key = ["family", "cell_type", "measure"]
    T = T[(T.fields == fields_used) & (T.turn == "all turns") & T.tested.astype(bool)]
    Ai = A[(A.fields == fields_used) & (A.turn == "all turns")].set_index(key) if A is not None else None
    groups = [c[:-5] for c in T.columns if c.endswith("_mean")]
    if len(groups) < 2: return []
    control, others = groups[0], groups[1:]; readable = _readable(); out = []
    for _, r in T.iterrows():
        fam = str(r.family)
        lvl = "not validated" if ("not validated" in fam or r.get("robustness") == "unstable") else ("validated" if fam in HAND_FAMILIES else "partly checked")
        ad = Ai.loc[tuple(r[key])] if Ai is not None and tuple(r[key]) in Ai.index else None
        for g in others:
            t = g.replace("-", "_")
            if f"{t}_difference" not in r: continue
            d, da = r[f"{t}_difference"], (ad[f"{t}_difference"] if ad is not None else float("nan"))
            w = []
            if lvl == "not validated": w.append("not validated: " + ("no hand check for this family" if "not validated" in fam else "unstable under the processing changes"))
            if da == da and d == d and abs(da - d) > 0.2 * max(abs(d), 1e-9):
                w.append(f"noise adjustment (surface depth and slope) changes the difference from {d:.3g} to {da:.3g}")
            out.append(Comparison(measure=r.measure, group=g, control_median=r.get(f"{control}_mean"), group_median=r.get(f"{g}_mean"), difference=d,
                                  p=r.get(f"{t}_P"), p_adjusted=r.get(f"{t}_P_adj"), p_model=float("nan"), mice_control=0, mice_group=0,
                                  level=lvl, note=f"{fam}; three-group P {r.get('P_three_group'):.3g}", warnings=w, family=fam, cell_type=str(r.cell_type),
                                  difference_adjusted=da, p_noise_adjusted=(ad[f"{t}_P"] if ad is not None else float("nan")),
                                  name=f"{readable(r.measure)} ({CELLS.get(r.cell_type, r.cell_type)})"))
    out.sort(key=lambda c: (LEVELS.index(c.level), c.p if c.p == c.p else 2.0))
    return out


def along_cochlea_comparisons(T: pd.DataFrame, fields_used: str = "flagged fields left out") -> List[Comparison]:
    key = ["family", "cell_type", "measure"]
    T = T[T.fields == fields_used]
    if "P_genotype_by_place" not in T: return []
    groups = [c[:-5] for c in T.columns if c.endswith("_mean")]
    if len(groups) < 2: return []
    control, others = groups[0], groups[1:]; readable = _readable(); out = []
    by_turn = {tn: d.set_index(key) for tn, d in T.groupby("turn")}
    allt = T[(T.turn == "all turns") & T.tested.astype(bool) & T.P_genotype_by_place.notna()]
    if "base" not in by_turn or "apex" not in by_turn: return []
    for _, r in allt.iterrows():
        k = tuple(r[key]); fam = str(r.family)
        if k not in by_turn["base"].index or k not in by_turn["apex"].index: continue
        b, a = by_turn["base"].loc[k], by_turn["apex"].loc[k]
        if isinstance(b, pd.DataFrame): b = b.iloc[0]
        if isinstance(a, pd.DataFrame): a = a.iloc[0]
        lvl = "not validated" if ("not validated" in fam or r.get("robustness") == "unstable") else ("validated" if fam in HAND_FAMILIES else "partly checked")
        dc = b.get(f"{control}_mean") - a.get(f"{control}_mean")
        for g in others:
            dg = b.get(f"{g}_mean") - a.get(f"{g}_mean")
            w = ["not validated: no hand check for this family"] if lvl == "not validated" else []
            out.append(Comparison(measure=r.measure, group=g, control_median=dc, group_median=dg, difference=dg - dc,
                                  p=r.get("P_genotype_by_place"), p_adjusted=r.get("P_genotype_by_place_adj"), p_model=float("nan"),
                                  mice_control=0, mice_group=0, level=lvl, kind=KINDS[1],
                                  note=f"{fam}; change from apex to base (base minus apex turn mean); genotype by place P across all groups",
                                  warnings=w, family=fam, cell_type=str(r.cell_type), name=f"{readable(r.measure)} ({CELLS.get(r.cell_type, r.cell_type)})"))
    out.sort(key=lambda c: (LEVELS.index(c.level), c.p if c.p == c.p else 2.0))
    return out


def maturity_summary(M: Optional[pd.DataFrame], T: Optional[pd.DataFrame], fields_used: str = "flagged fields left out") -> Optional[dict]:
    """Gradient slope per mouse (1 = control base-to-apex gradient, 0 = none) and its tests, from maturity_mice.csv and
    maturity_tests.csv (all phenotypes), or None when the run has no maturity step."""
    if M is None or T is None or M.empty: return None
    m = M[(M.fields_set == fields_used) & (M.phenotype_class == "all phenotypes")]
    t = T[(T.fields_set == fields_used) & (T.phenotype_class == "all phenotypes") & (T.measure == "gradient slope")]
    if m.empty: return None
    slopes = {g: d.sort_values("mouse")[["mouse", "slope"]].values.tolist() for g, d in m.groupby("group")}
    tests = {r.comparison: float(r.P) for r in t.itertuples()}
    return dict(slopes=slopes, tests=tests, phenotypes=int(t.phenotypes.iloc[0]) if len(t) else 0)


@dataclass
class Results:
    folder: str
    tables: Dict[str, str]
    control: str = "control"
    run_info: dict = field(default_factory=dict)

    def read(self, name: str) -> Optional[pd.DataFrame]:
        p = self.tables.get(name)
        return pd.read_csv(p) if p and os.path.exists(p) else None

    def comparisons(self, kind: str = KINDS[0]) -> List[Comparison]:
        T = self.read("phenotype statistics (all measures, all turns and each turn)")
        if T is not None and not T.empty and "tested" in T:
            return phenotype_comparisons(T, self.read("phenotype statistics, noise adjusted"), kind=kind)
        if kind != KINDS[0]: return []
        G = self.read("group comparisons")
        if G is None or G.empty: return []
        return comparisons(G, self.read("fields"), self.control)

    def maturity(self) -> Optional[dict]:
        return maturity_summary(self.read("maturity along the cochlea, per mouse"), self.read("maturity along the cochlea, tests"))

    def missing(self) -> List[str]:
        return [k for k, p in self.tables.items() if not os.path.exists(p)]


def open_results(folder: str) -> Results:
    """The results of the run in folder (a run's RESULTS folder)."""
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"no results folder at {folder}")
    tables = {k: os.path.join(folder, f) for k, f in TABLES.items()}
    control, info = "control", {}
    ds = os.path.join(folder, "dataset_settings.json")
    if os.path.exists(ds):
        with open(ds, encoding="utf-8") as fh:
            control = json.load(fh).get("control_group") or control
    runs = sorted(f for f in os.listdir(folder) if f.startswith("run_info_") and f.endswith(".json"))
    if runs:
        with open(os.path.join(folder, runs[-1]), encoding="utf-8") as fh:
            info = json.load(fh)
        control = (info.get("settings", {}) or {}).get("CONTROL_GROUP") or control
    return Results(folder=folder, tables=tables, control=control, run_info=info)
