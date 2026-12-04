"""Outer hair cell bundle shape (bowl fit) for the hair cells of the second row frame.

Hair cells and rows: hair_cell_rows_classify.classify (row classifiers, second frame). Each outer hair cell (a plate
peak) is linked to the cell outline under it (hand-corrected outlines where they exist, else work\\cells\\v1); outlines holding two or more hair cells, or none,
are split between their hair cells, each pixel to the nearest cell (split_outline = True; a second point within
0.4 x the typical neighbour spacing is the same cell found twice and is marked 'duplicate point'); points with no
outline under them get a stand-in outline (a disc of 0.45 x the neighbour spacing without other cells'
pixels; standin_outline = True). The outlines used are saved to WORK\\ohc_bundle_outlines\\<field>.npy. The bowl fit is bundle_trace.fit_bowl on that outline, unchanged, so cells in the 96-cell
hand reference get the same fit as before (span 0.26 um and bend depth 0.24 um median error; within target in 4
of 6 reference fields). Row direction at each cell: spatial_stats.smooth_row_frame through the inner hair cells of
the second frame. Measures from bundle_trace.bowl_measures; curve_q20 >= 0.55 marks a readable bundle.
Apex fields are measured but not used for group comparisons (the fit misses the targets there).

Output: results\\ohc_bundles_v2_cells.csv (one row per outer hair cell).
Run from the scripts folder:
    python ohc_bundles_v2.py               (all fields)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_settings as S
import glob, os, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bundle_trace as bt
import hair_cell_rows as hr
import hair_cell_rows_classify as hrc
import spatial_stats as ss

RESULTS = S.RESULTS
GATE = 0.55
DUP_FRAC = 0.4     # two hair cell points closer than this x the typical neighbour spacing are one cell
STANDIN_FRAC = 0.45  # stand-in outline radius for a hair cell with no outline, x the typical neighbour spacing


def split_shared_outlines(oh, F, dup_frac=DUP_FRAC):
    """Outlines holding two or more outer hair cells (cells merged in segmentation) are split between them: each pixel
    of the outline goes to its nearest hair cell, and each part gets a new label in F["lab"], so every cell gets its own
    bowl fit (the readable gate still applies). Two points closer than dup_frac x the field's typical spacing between
    neighbouring outer hair cells are one cell found twice: the one nearer the outline centre is kept and the other is
    marked 'duplicate point'. Columns: split_outline (True for cells on a split part), duplicate (True for the dropped
    copy)."""
    lab = F["lab"].copy(); oh = oh.copy(); oh["split_outline"] = False; oh["duplicate"] = False
    P = oh[["x", "y"]].to_numpy(float)
    if len(P) > 3:
        d = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)); np.fill_diagonal(d, np.inf); spacing = float(np.median(d.min(1)))
    else:
        spacing = np.inf
    nxt = int(lab.max()) + 1
    for ol, g in oh[oh.outline > 0].groupby("outline"):
        if len(g) < 2:
            continue
        ys, xs = np.nonzero(lab == ol); cy, cx = ys.mean(), xs.mean()
        idx = list(g.sort_values(by=["x"]).index)
        # duplicates: drop the copy farther from the outline centre
        keep = []
        for i in sorted(idx, key=lambda k: np.hypot(oh.at[k, "x"] - cx, oh.at[k, "y"] - cy)):
            if all(np.hypot(oh.at[i, "x"] - oh.at[k, "x"], oh.at[i, "y"] - oh.at[k, "y"]) >= dup_frac * spacing for k in keep):
                keep.append(i)
            else:
                oh.at[i, "duplicate"] = True; oh.at[i, "outline"] = -1
        if len(keep) < 2:
            continue
        Q = oh.loc[keep, ["x", "y"]].to_numpy(float)
        near = np.argmin((xs[:, None] - Q[None, :, 0]) ** 2 + (ys[:, None] - Q[None, :, 1]) ** 2, axis=1)
        for j, k in enumerate(keep):
            lab[ys[near == j], xs[near == j]] = nxt; oh.at[k, "outline"] = nxt; oh.at[k, "split_outline"] = True; nxt += 1
    # points with no outline under them (the outline step missed the cell): a stand-in outline, a disc of
    # STANDIN_FRAC x the typical neighbour spacing around the point, without pixels of other cells
    oh["standin_outline"] = False
    if np.isfinite(spacing):
        R = STANDIN_FRAC * spacing; yy, xx = np.mgrid[:lab.shape[0], :lab.shape[1]]
        for i in oh.index[(oh.outline == 0) & ~oh.duplicate]:
            x, y = oh.at[i, "x"], oh.at[i, "y"]
            y0, y1, x0, x1 = int(max(y - R - 1, 0)), int(y + R + 2), int(max(x - R - 1, 0)), int(x + R + 2)
            disc = ((yy[y0:y1, x0:x1] - y) ** 2 + (xx[y0:y1, x0:x1] - x) ** 2 <= R * R) & (lab[y0:y1, x0:x1] == 0)
            if disc.sum() >= 100:
                sub = lab[y0:y1, x0:x1]; sub[disc] = nxt; oh.at[i, "outline"] = nxt; oh.at[i, "standin_outline"] = True; nxt += 1
    F["lab"] = lab
    return oh


def field_cells(fl, F):
    z, co = hrc.classify(fl, F)
    if z is None: return None
    oh = z[z.row.isin(["OHC1", "OHC2", "OHC3"])].copy()
    lab = F["lab"]; oh["outline"] = lab[oh.y.values.astype(int), oh.x.values.astype(int)]
    oh = split_shared_outlines(oh, F)
    n = oh.groupby("outline").size(); oh["shared"] = (oh.outline > 0) & (oh.outline.map(n) > 1)
    ic = hr.inner_cells(fl, co)
    if len(ic):
        e, u, ok = co(ic.x.values, ic.y.values)
        ih = pd.DataFrame(dict(cell=-(np.arange(len(ic)) + 1), row="IHC", x=ic.x.values, y=ic.y.values, along_um=ic.u.values, across_um=e))
    else:
        ih = pd.DataFrame(columns=["cell", "row", "x", "y", "along_um", "across_um"])
    ohk = oh[~oh.duplicate]
    t = pd.concat([ih, pd.DataFrame(dict(cell=ohk.outline.values, row=ohk.row.values, x=ohk.x.values, y=ohk.y.values, along_um=ohk.u.values, across_um=ohk.e.values))], ignore_index=True)
    t[["x", "y", "along_um", "across_um"]] = t[["x", "y", "along_um", "across_um"]].astype(float)   # empty parts come back as object
    t = ss.smooth_row_frame(t)
    return oh, t


def main(fields=None):
    fields = fields or [os.path.basename(f)[:-10] for f in sorted(glob.glob(os.path.join(S.WORK, 'ihc_stacks', '*_cells.csv')))]
    rows = []; t0 = time.time()
    for i, fl in enumerate(fields, 1):
        try:
            F = bt.field_maps_bowl(fl); r = field_cells(fl, F)
        except Exception as e:
            print(f"{i}/{len(fields)} {fl}: failed ({e})", flush=True); continue
        if r is None:
            print(f"{i}/{len(fields)} {fl}: no frame", flush=True); continue
        oh, t = r; n_fit = 0
        od = os.path.join(S.WORK, "ohc_bundle_outlines"); os.makedirs(od, exist_ok=True)
        np.save(os.path.join(od, fl + ".npy"), F["lab"])    # outlines used here (split and stand-in parts), for pictures
        for _, c in oh.iterrows():
            base = dict(field=fl, x=c.x, y=c.y, row=c.row, outline=int(c.outline), shared=bool(c.shared),
                        split_outline=bool(c.split_outline), standin_outline=bool(c.standin_outline))
            if c.duplicate:
                rows.append(dict(base, status="duplicate point")); continue
            if c.outline == 0 or c.shared or (F["lab"] == c.outline).sum() < 100 or "along_dx" not in t:
                rows.append(dict(base, status="no single outline")); continue
            f = bt.fit_bowl(F["I_bowl"], F["lab"], int(c.outline))
            if f is None:
                rows.append(dict(base, status="no fit")); continue
            m = bt.bowl_measures(f, ss.row_frame(t, int(c.outline)))
            rows.append(dict(base, status="fitted", readable=bool(m.get("curve_q20", 0) >= GATE), **m)); n_fit += 1
        print(f"{i}/{len(fields)} {fl}: {len(oh)} outer hair cells, {n_fit} fitted ({time.time() - t0:.0f} s)", flush=True)
    out = pd.DataFrame(rows); out.to_csv(os.path.join(RESULTS, "ohc_bundles_v2_cells.csv"), index=False)
    print("done", flush=True); return out


if __name__ == "__main__":
    main()
