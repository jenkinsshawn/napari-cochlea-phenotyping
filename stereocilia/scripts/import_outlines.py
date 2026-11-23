"""Spatial statistics and group tests for hair cells outlined or detected by another tool.

Input, one of
  --table CELLS.csv   one row per hair cell: field, cell, x, y (pixels), row (IHC, OHC1, OHC2 or OHC3); optional
                      columns mouse, turn (apex, middle, base), area_um2, direction_deg and any numeric measures
  --labels FOLDER     one label image per field (<field>.tif, .tiff, .png or .npy; 0 = background, each cell its own
                      number) together with --rows ROWS.csv (field, cell, row; optional direction_deg and measures).
                      Centers and areas come from the label images.
direction_deg is the direction of the bundle (cell center to kinocilium or V vertex) in image pixel coordinates:
degrees from +x (right) toward +y (down), as atan2(dy, dx) on pixel rows and columns.

Options
  --pixel-um 0.108    pixel size (um)
  --groups G.csv      columns mouse, group (default: column group of the cell table)
  --control NAME      control group (default: control)
  --damaged D.csv     fields to leave out of the "flagged fields left out" results (column field)
  --out FOLDER        results folder (created)

The row frame (distance along and across the rows) is a curve fitted through the inner hair cells (the first row
of outer hair cells, or all cells, when a field has fewer than four inner hair cells). The analyses are those of
spatial_stats.py and spatial_covariance.py: spacing, gaps and doubles, stagger, orientation from direction_deg,
clustering of misoriented cells and of gaps, correlograms, Moran's I, the fitted correlation range, row coupling.
Field values are compared between groups with the mouse as the unit (mouse means, exact relabeling of mice), as in
phenotype_statistics.py.

Outputs in FOLDER: spatial\\cells_spatial.csv, spatial\\fields_spatial.csv, spatial\\covariance_mouse.csv,
spatial\\correlogram_field.csv, spatial\\correlogram_mouse.csv, spatial\\moran_field.csv,
spatial\\row_coupling_field.csv, spatial\\heatmaps\\<field>.png, group_tests.csv

Run from the scripts folder:
    python import_outlines.py --table hcat_cells.csv --pixel-um 0.108 --groups groups.csv --out D:\\study\\harp_spatial
"""
import argparse, glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

ROWS = ["IHC", "OHC1", "OHC2", "OHC3"]
KNOWN = {"field", "cell", "x", "y", "row", "mouse", "group", "turn", "direction_deg", "label"}


def from_labels(folder, rows_csv, px):
    from skimage.measure import regionprops
    rows = pd.read_csv(rows_csv)
    out = []
    for path in sorted(glob.glob(os.path.join(folder, "*"))):
        name, ext = os.path.splitext(os.path.basename(path))
        if ext.lower() not in (".tif", ".tiff", ".png", ".npy"): continue
        if ext.lower() == ".npy":
            lab = np.load(path)
        else:
            from skimage.io import imread
            lab = imread(path)
        lab = np.asarray(lab).astype(np.int64)
        if lab.ndim == 3: lab = lab.max(0)
        props = pd.DataFrame([dict(field=name, cell=r.label, x=r.centroid[1], y=r.centroid[0], area_um2=r.area * px * px)
                              for r in regionprops(lab)])
        if len(props): out.append(props)
    if not out: raise SystemExit(f"no label images (.tif, .png, .npy) in {folder}")
    cells = pd.concat(out, ignore_index=True)
    rows["field"] = rows.field.astype(str); rows["cell"] = rows.cell.astype(int)
    return cells.merge(rows, on=["field", "cell"], how="inner", suffixes=("", "_table"))


def row_frame(c, SS):
    """Distance along and across the rows and the bundle direction in the row frame (notch_deg, as spatial_stats)."""
    out = []
    for f, s in c.groupby("field"):
        s = s.copy(); s["along_um"] = 0.0; s["across_um"] = 0.0
        s = SS.smooth_row_frame(s)
        # across points toward the outer rows, as in Harp's own row frame
        inner = s[s.row == "IHC"].across_um.mean() if (s.row == "IHC").any() else s[s.row == "OHC1"].across_um.mean()
        outer = s[s.row.isin(["OHC2", "OHC3"])].across_um.mean() if s.row.isin(["OHC2", "OHC3"]).any() else s[s.row == "OHC1"].across_um.mean()
        if np.isfinite(inner) and np.isfinite(outer) and outer < inner:
            s["across_um"] = -s.across_um; s["across_dx"] = -s.across_dx; s["across_dy"] = -s.across_dy
        if "direction_deg" in s:
            th = np.radians(s.direction_deg.values.astype(float)); vx, vy = np.cos(th), np.sin(th)
            s["notch_deg"] = np.degrees(np.arctan2(vx * s.along_dx + vy * s.along_dy, vx * s.across_dx + vy * s.across_dy))
        out.append(s)
    return pd.concat(out, ignore_index=True)


def group_tests(F, PS, control):
    """F: long table of field values (field, mouse, group, turn, family, cell_type, measure, value)."""
    groups = sorted(F.group.dropna().unique())
    PS.GR = ([control] if control in groups else []) + [g for g in groups if g != control]
    if len(PS.GR) < 2 or control not in groups:
        print(f"group tests not run: need the control group {control!r} and another group"); return pd.DataFrame()
    res = []
    F = F[F.group.isin(PS.GR)]
    for (fam, ct, m), d in F.groupby(["family", "cell_type", "measure"]):
        if d.mouse.nunique() < 3 or d.value.nunique() < 3: continue
        for r in PS.analyze(d): r.update(family=fam, cell_type=ct, measure=m); res.append(r)
    T = pd.DataFrame(res)
    if len(T):
        a = T.turn == "all turns"
        for col in [c for c in T.columns if c in ("P_three_group", "P_genotype_by_turn") or (c.endswith("_P") and not c.endswith("two_groups_only_P"))]:
            T[col + "_adj"] = np.nan
            for _, idx in T[a].groupby(["family", "cell_type"]).groups.items(): T.loc[idx, col + "_adj"] = PS.bh(T.loc[idx, col].values)
    return T


def field_values(cells, fields, out, meta):
    """Field values used as phenotypes: spacing, orientation, clustering, Moran's I, row coupling."""
    L = []
    def add(df, ctcol, fam, cols):
        for m in cols:
            if m in df: L.append(df[["field", ctcol, m]].rename(columns={ctcol: "cell_type", m: "value"}).dropna().assign(family=fam, measure=m))
    for rw in ROWS:
        cols = [c for c in fields if c.startswith(rw + "_")]
        sub = fields[["field"] + cols].rename(columns={c: c[len(rw) + 1:] for c in cols}).assign(cell_type=rw)
        add(sub, "cell_type", "spatial: spacing and packing", ["spacing_cv", "regularity_index", "gaps", "doubles"])
        add(sub, "cell_type", "spatial: orientation", ["notch_R", "notch_circ_sd_deg", "notch_drift_deg_per_100um", "notch_share_pointing_inward"])
    allf = fields.assign(cell_type="all")
    add(allf, "cell_type", "spatial: spacing and packing", ["row_distance_IHC_OHC1_um", "row_distance_OHC1_OHC2_um", "row_distance_OHC2_OHC3_um",
        "stagger_OHC2_vs_OHC1", "stagger_OHC3_vs_OHC2", "ohc_interior_share_6_neighbors", "gap_joins_along_ratio", "gap_pairs_across_ratio"])
    add(allf, "cell_type", "spatial: orientation", ["local_misorient_median_deg", "flag_misoriented_ratio", "flag_misoriented_next_to_gap_ratio"])
    mp = os.path.join(out, "moran_field.csv")
    if os.path.exists(mp) and os.path.getsize(mp) > 5:
        mo = pd.read_csv(mp)
        if len(mo):
            MO = mo.pivot_table(index=["field", "cell_type"], columns="measure", values="moran_I").reset_index()
            add(MO, "cell_type", "spatial: similarity of neighboring cells (Moran's I)", [c for c in MO.columns if c not in ("field", "cell_type")])
    rp = os.path.join(out, "row_coupling_field.csv")
    if os.path.exists(rp) and os.path.getsize(rp) > 5:
        rc = pd.read_csv(rp)
        if len(rc):
            RC = rc.pivot_table(index=["field", "rows"], columns="measure", values="spearman").reset_index()
            add(RC, "rows", "spatial: coupling between rows", [c for c in RC.columns if c not in ("field", "rows")])
    F = pd.concat(L, ignore_index=True) if L else pd.DataFrame(columns=["field", "cell_type", "value", "family", "measure"])
    return F.merge(meta, on="field", how="left")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--table"); src.add_argument("--labels")
    ap.add_argument("--rows", help="with --labels: table with columns field, cell, row")
    ap.add_argument("--pixel-um", type=float, required=True)
    ap.add_argument("--groups"); ap.add_argument("--control", default="control"); ap.add_argument("--damaged")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.labels and not a.rows: ap.error("--labels needs --rows (field, cell, row)")

    import spatial_stats as SS
    import spatial_covariance as SC
    import phenotype_statistics as PS
    sp_out = os.path.join(a.out, "spatial"); os.makedirs(sp_out, exist_ok=True)
    SS.PX = a.pixel_um; SS.OUT = sp_out; SS.FIG = sp_out
    c = pd.read_csv(a.table) if a.table else from_labels(a.labels, a.rows, a.pixel_um)
    missing = {"field", "cell", "x", "y", "row"} - set(c.columns)
    if missing: raise SystemExit(f"the cell table needs columns {sorted(missing)}")
    c["field"] = c.field.astype(str); c["row"] = c.row.astype(str).str.strip()
    bad = sorted(set(c.row) - set(ROWS))
    if bad: print(f"rows other than {ROWS} left out: {bad}")
    c = c[c.row.isin(ROWS)].copy()
    if "area_um2" not in c: c["area_um2"] = np.nan
    if "mouse" not in c: c["mouse"] = c.field.str.split(r"[ _]", regex=True).str[0]
    if a.groups:
        g = pd.read_csv(a.groups); c["group"] = c.mouse.astype(str).map(dict(zip(g.iloc[:, 0].astype(str), g.iloc[:, 1].astype(str))))
    if "turn" not in c: c["turn"] = "all"
    damaged = set(pd.read_csv(a.damaged).field.astype(str)) if a.damaged else set()
    SS.DAMAGED = {f: "listed in --damaged" for f in damaged}
    extra = [k for k in c.columns if k not in KNOWN and k not in ("area_um2",) and pd.api.types.is_numeric_dtype(c[k])]
    c = row_frame(c, SS)

    cells, recs = [], []
    for f, s in c.groupby("field"):
        cc, rec, _ = SS.run_field(f, s.drop(columns=["mouse", "group", "turn"], errors="ignore"), draw=False)
        if cc is None: print(f"  {f}: fewer than 10 hair cells, left out"); continue
        cells.append(cc.merge(s[["cell"] + [k for k in extra if k not in cc]], on="cell", how="left") if extra else cc); recs.append(rec)
    if not cells: raise SystemExit("no field with 10 or more hair cells")
    cells = pd.concat(cells, ignore_index=True); fields = pd.DataFrame(recs)
    cells.to_csv(os.path.join(sp_out, "cells_spatial.csv"), index=False); fields.to_csv(os.path.join(sp_out, "fields_spatial.csv"), index=False)

    measures = {"area_um2": "apical surface area (um2)"}
    if "notch_deg" in cells and cells.notch_deg.notna().any(): measures["dev_deg"] = "bundle direction, deviation from row mean (degrees)"
    measures.update({k: k for k in extra})
    meta = c.groupby("field")[["mouse", "group", "turn"]].first().reset_index()
    SC.analyze_cells(cells, damaged, sp_out, measures, mouse=meta.set_index("field").mouse.to_dict().get, verbose=False)

    SC.heatmaps(cells, measures, os.path.join(sp_out, "heatmaps"))
    F = field_values(cells, fields, sp_out, meta)
    tests = []
    for label, drop in (("flagged fields left out", True), ("all fields", False)):
        T = group_tests(F[~F.field.isin(damaged)] if drop else F, PS, a.control)
        if len(T): T.insert(0, "fields", label); tests.append(T)
    if tests:
        T = pd.concat(tests, ignore_index=True); T.to_csv(os.path.join(a.out, "group_tests.csv"), index=False)
        print(f"fields {len(fields)}, hair cells {len(cells)}, group tests {int((T.turn == 'all turns').sum())}; results in {a.out}")
    else:
        print(f"fields {len(fields)}, hair cells {len(cells)}; no group tests (add --groups); results in {a.out}")


if __name__ == "__main__":
    main()
