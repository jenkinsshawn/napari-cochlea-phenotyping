"""How far hair cell measures stay alike along and across the rows: a fitted spatial covariance per mouse.

For each mouse, cell type and measure, the values of all cells in the mouse's fields are modeled as

    value = field-row mean + field slope along the row + b1 depth + b2 slope + e,   corr(e_i, e_j) = (1 - nugget) * exp(-h_ij),
    h_ij = sqrt((distance along the row / range_along)^2 + (distance across the rows / range_across)^2)

with nugget the share of the variance that is not shared with any neighbor (cell-to-cell scatter and measurement
error), fields independent of each other, and the parameters estimated by restricted maximum likelihood. Values are
standardized within each field and row first, so rows with different typical sizes do not create correlation. A linear change along the row within each field (the
place gradient) is part of the mean, so the correlation describes neighbors beyond the gradient. Local
depth and slope of the tissue surface are covariates, because they change smoothly across a field and would otherwise
appear as spatial correlation. Outer hair cells (rows 1 to 3 together) give a range along and a range across the
rows; inner hair cells form one row and give a range along the row only. Bundle direction (outer
hair cells) is each bundle's deviation from its row mean direction, from the symmetry axis of the V (spatial_stats.py).
Within a field hand-clicked directions vary by about 9 degrees (SD); the automatic deviations follow the hand ones at
Spearman 0.55 and add about 10 degrees of their own scatter, which lowers the fitted similarity of neighbors.

Per mouse, cell type and measure it reports
    range_along_um, range_across_um   distance over which the shared correlation falls by a factor e
    nugget_share                      share of the variance not shared with neighbors
    neighbor_corr_along               implied correlation of next-door cells in a row (median spacing)
    neighbor_corr_across              implied correlation of a cell and the nearest cell in the next row
    effective_cells                   effective number of independent cells, 1' R^-1 1 summed over fields
    effective_share                   effective_cells / cells
    lr_spatial, p_spatial             likelihood ratio against independent cells and its approximate P (chi-square
                                      with as many degrees of freedom as correlation parameters; conservative at the
                                      boundary)
Fields marked damaged in the settings are left out of the "flagged fields left out" fits.

Outputs
    results\\spatial\\covariance_mouse.csv   one row per field set, mouse, cell type and measure
    results\\spatial\\covariance_field.csv   effective number of cells per field
    results\\spatial\\correlogram_field.csv  correlation of cell pairs by distance (4 um bins to 40 um), along the row
                                         (same row) and across the rows (different rows), per field
    results\\spatial\\correlogram_mouse.csv  the same pooled over the fields of each mouse
    results\\spatial\\row_coupling_field.csv  coupling between rows: each cell matched to the nearest cell along in the
                                         next row (within half a spacing; inner hair cells and first row, first and
                                         second, second and third), Spearman correlation of the values, P from
                                         shuffling the values within the second row (1,999 shuffles)
    figures\\spatial\\heatmaps\\<field>.png   each measure on the row frame: every cell colored by its value standardized
                                         within its row, over a smoothed surface (Gaussian kernel, 6 um)
    results\\spatial\\moran_field.csv        global Moran's I per field (neighbors: Delaunay edges among outer hair cells
                                         up to twice the spacing; next-door cells for inner hair cells), with P from
                                         shuffling values within rows

Run from the scripts folder:   python spatial_covariance.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_settings as S
import warnings
import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
warnings.filterwarnings("ignore")

OUT = os.path.join(S.RESULTS, "spatial")
OHC = ["OHC1", "OHC2", "OHC3"]
MIN_CELLS = 20                  # fewer cells in a mouse: not fitted
RANGE_BOUNDS_UM = (0.5, 200.0)
NUCLEUS_MATCH_PX = 30           # outer hair cell nucleus to cell center, pixels (cells are about 80 pixels apart)
IHC_NUCLEUS_MATCH_PX = 45       # inner hair cell nucleus center to cell top, pixels (half the cell spacing)
CELL_MEASURES = {               # column in the cell table: readable name
    "span_um": "bundle span (um)",
    "v_angle_deg": "bundle V angle (degrees)",
    "height_median_um": "bundle height (um)",
    "bundle_area_um2": "bundle area (um2)",
    "area_um2": "apical surface area (um2)",
    "nucleus_volume_um3": "nucleus volume (um3)",
    "nucleus_elongation": "nucleus elongation",
    "nucleus_sphericity": "nucleus sphericity",
    "nucleus_chromatin_glcm_contrast": "nucleus chromatin GLCM contrast",
    "dev_deg": "bundle direction, deviation from row mean (degrees)",
}
ORIENTATION_ONLY_OHC = {"dev_deg"}
FIELD_SETS = (("flagged fields left out", True), ("all fields", False))
CORRELOGRAM_BINS_UM = np.arange(0, 44, 4)
N_SHUFFLE = 9999
N_COUPLING_SHUFFLE = 1999
RNG = np.random.default_rng(20261123)


# ---------------- model ----------------
def corr_matrix(a, c, ra, rc, nug, aniso):
    da = (a[:, None] - a[None, :]) / ra
    h = np.sqrt(da ** 2 + (((c[:, None] - c[None, :]) / rc) ** 2 if aniso else 0.0))
    R = (1 - nug) * np.exp(-h)
    R[np.diag_indices_from(R)] = 1.0
    return R


def unpack(th, aniso):
    ra = np.exp(th[0]); rc = np.exp(th[1]) if aniso else np.inf
    nug = 1 / (1 + np.exp(-th[-1]))
    return ra, rc, nug


def neg_reml(th, blocks, aniso, p_total):
    """Negative restricted log likelihood with the variance profiled out. blocks: list of (y, X, along, across)."""
    ra, rc, nug = unpack(th, aniso)
    ld = 0.0; XtRX = []; XtRy = []; yRy = 0.0; n = 0
    for y, X, a, c in blocks:
        R = corr_matrix(a, c, ra, rc, nug, aniso)
        try:
            Lc = np.linalg.cholesky(R)
        except np.linalg.LinAlgError:
            return 1e12
        ld += 2 * np.log(np.diag(Lc)).sum()
        Ri_X = np.linalg.solve(Lc.T, np.linalg.solve(Lc, X)); Ri_y = np.linalg.solve(Lc.T, np.linalg.solve(Lc, y))
        XtRX.append(X.T @ Ri_X); XtRy.append(X.T @ Ri_y); yRy += y @ Ri_y; n += len(y)
    return _profile(ld, XtRX, XtRy, yRy, n, p_total)


def _profile(ld, XtRX, XtRy, yRy, n, p_total):
    A = np.zeros((p_total, p_total)); b = np.zeros(p_total)
    for M, v in zip(XtRX, XtRy):
        A += M; b += v
    try:
        beta = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return 1e12
    rss = yRy - b @ beta
    if rss <= 0: return 1e12
    sign, ldA = np.linalg.slogdet(A)
    if sign <= 0: return 1e12
    df = n - p_total
    return 0.5 * (df * np.log(rss / df) + ld + ldA)


def build_blocks(d, measure, covariates, gradient=True):
    """One block per field: standardized values, design (field-row means + shared covariates), coordinates."""
    groups = d.groupby(["field", "row"]).ngroup().values
    p_rows = groups.max() + 1
    fidx = d.groupby("field").ngroup().values
    p_grad = (fidx.max() + 1) if gradient else 0
    cov = [c for c in covariates if c in d and d[c].notna().all() and d[c].std() > 0]
    p_total = p_rows + p_grad + len(cov)
    blocks = []
    for f, s in d.groupby("field"):
        y = s["z"].values.astype(float)
        X = np.zeros((len(s), p_total)); X[np.arange(len(s)), groups[s.index.values]] = 1.0
        if gradient:            # linear change along the row within the field (the place gradient)
            X[:, p_rows + fidx[s.index.values[0]]] = (s.along_um - s.along_um.mean()).values / 100.0
        for k, cname in enumerate(cov):
            X[:, p_rows + p_grad + k] = (s[cname] - d[cname].mean()).values / d[cname].std()
        blocks.append((y, X, s.along_um.values.astype(float), s.across_um.values.astype(float)))
    return blocks, p_total, cov


def fit(d, measure, aniso, covariates=("local_depth_um", "local_slope_deg"), gradient=True):
    """REML fit for one mouse, cell type and measure; d has field, row, along_um, across_um and the measure."""
    d = d[np.isfinite(d[measure])].copy()
    sd = d.groupby(["field", "row"])[measure].transform("std")
    d["z"] = (d[measure] - d.groupby(["field", "row"])[measure].transform("mean")) / sd.where(sd > 0)
    d = d[np.isfinite(d.z)]
    d = d[d.groupby(["field", "row"]).z.transform("size") >= 3].reset_index(drop=True)
    if len(d) < MIN_CELLS:
        return None
    blocks, p_total, cov = build_blocks(d, measure, covariates, gradient)
    n = len(d)
    lo, hi = np.log(RANGE_BOUNDS_UM)
    bounds = [(lo, hi)] + ([(lo, hi)] if aniso else []) + [(-6, 6)]
    best = None
    for ra0 in (3.0, 10.0, 30.0):
        for nug0 in (-1.0, 1.0):
            th0 = [np.log(ra0)] + ([np.log(ra0)] if aniso else []) + [nug0]
            r = optimize.minimize(neg_reml, th0, args=(blocks, aniso, p_total), method="L-BFGS-B", bounds=bounds)
            if best is None or r.fun < best.fun: best = r
    ra, rc, nug = unpack(best.x, aniso)
    # independent cells: nugget share 1
    null = _profile_independent(blocks, p_total)
    lr = max(0.0, 2 * (null - best.fun)); k = 3 if aniso else 2
    spacing = np.nanmedian(np.concatenate([np.diff(np.sort(s.along_um.values)) for _, s in d.groupby(["field", "row"])]))
    across_nn = np.nan
    if aniso:
        gaps = []
        for f, s in d.groupby("field"):
            med = s.groupby("row").across_um.median().sort_values().values
            gaps += list(np.diff(med))
        across_nn = float(np.median(gaps)) if gaps else np.nan
    ess = []
    for (f, s), (y, X, a, c) in zip(d.groupby("field"), blocks):
        R = corr_matrix(a, c, ra, rc, nug, aniso); one = np.ones(len(a))
        ess.append((f, len(a), float(one @ np.linalg.solve(R, one))))
    return dict(cells=n, fields_n=len(blocks), covariates=";".join(cov),
                range_along_um=ra, range_across_um=rc if aniso else np.nan, nugget_share=nug,
                neighbor_corr_along=(1 - nug) * np.exp(-spacing / ra),
                neighbor_corr_across=(1 - nug) * np.exp(-across_nn / rc) if aniso and np.isfinite(across_nn) else np.nan,
                effective_cells=sum(e for _, _, e in ess), effective_share=sum(e for _, _, e in ess) / n,
                lr_spatial=lr, p_spatial=float(stats.chi2.sf(lr, k - 0)) if lr > 0 else 1.0,
                at_bound=bool(np.any(np.isclose(best.x[:-1], [b[0] for b in bounds[:-1]])) or np.any(np.isclose(best.x[:-1], [b[1] for b in bounds[:-1]])))), ess


# ---------------- correlograms and global Moran's I ----------------
def standardized(d, measure):
    d = d[np.isfinite(d[measure])].copy()
    g = d.groupby(["field", "row"])[measure]
    sd = g.transform("std")
    d["z"] = (d[measure] - g.transform("mean")) / sd.where(sd > 0)
    return d[np.isfinite(d.z) & (d.groupby(["field", "row"]).z.transform("size") >= 3)]


def correlogram(s):
    """Sums of products of standardized values by distance class, for pairs in the same row and in different rows."""
    a, c, z, r = s.along_um.values, s.across_um.values, s.z.values, s.row.to_numpy(dtype=str)
    iu = np.triu_indices(len(z), 1)
    dist = np.hypot(a[:, None] - a[None, :], c[:, None] - c[None, :])[iu]
    prod = (z[:, None] * z[None, :])[iu]; same = (r[:, None] == r[None, :])[iu]
    out = []
    for direction, m in (("along the row", same), ("across the rows", ~same)):
        for lo, hi in zip(CORRELOGRAM_BINS_UM[:-1], CORRELOGRAM_BINS_UM[1:]):
            sel = m & (dist > lo) & (dist <= hi)
            out.append(dict(direction=direction, dist_from_um=lo, dist_to_um=hi, pairs=int(sel.sum()), sum_products=float(prod[sel].sum())))
    return out


def neighbor_edges(s, ihc):
    a, c = s.along_um.values, s.across_um.values
    rowv = s.row.to_numpy(dtype=str); order = np.argsort(a); E = []
    spacing = np.nanmedian(np.concatenate([np.diff(np.sort(a[rowv == r])) for r in np.unique(rowv) if (rowv == r).sum() > 1]))
    if ihc or len(np.unique(rowv)) < 2:
        for r in np.unique(rowv):
            idx = np.flatnonzero(rowv == r); idx = idx[np.argsort(a[idx])]
            E += [(i, j) for i, j in zip(idx[:-1], idx[1:]) if a[j] - a[i] < 2 * spacing]
        return np.array(E, int).reshape(-1, 2)
    from scipy.spatial import Delaunay
    tri = Delaunay(np.c_[a, c])
    for t in tri.simplices:
        for i, j in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
            if np.hypot(a[i] - a[j], c[i] - c[j]) <= 2 * spacing: E.append((min(i, j), max(i, j)))
    return np.unique(np.array(E, int).reshape(-1, 2), axis=0)


def global_moran(s, ihc):
    E = neighbor_edges(s, ihc)
    if len(E) < 5: return None
    z = s.z.values; n = len(z); W = 2 * len(E)
    def moran(v):
        v = v - v.mean(); return n / W * 2 * (v[E[:, 0]] * v[E[:, 1]]).sum() / (v ** 2).sum()
    obs = moran(z)
    groups = [np.flatnonzero(s.row.to_numpy(dtype=str) == r) for r in np.unique(s.row.to_numpy(dtype=str))]
    null = np.empty(N_SHUFFLE)
    for k in range(N_SHUFFLE):
        v = z.copy()
        for g in groups: v[g] = z[RNG.permutation(g)]
        null[k] = moran(v)
    return dict(cells=n, edges=len(E), moran_I=obs, expected_I=float(null.mean()),
                p=float(((np.abs(null - null.mean()) >= abs(obs - null.mean())).sum() + 1) / (N_SHUFFLE + 1)))


def field_patterns(c, damaged, measures=None):
    measures = measures or CELL_MEASURES
    cg, mo = [], []
    for ct, rows_ in (("outer hair cells", OHC), ("IHC", ["IHC"])):
        for meas, name in measures.items():
            if meas not in c or (meas in ORIENTATION_ONLY_OHC and ct == "IHC"): continue
            d = standardized(c[c.row.isin(rows_)], meas)
            for f, s in d.groupby("field"):
                if len(s) < 10: continue
                s = s.reset_index(drop=True)
                base = dict(field=f, mouse=s["mouse"].iloc[0] if "mouse" in s else mouse_of(f), damaged=f in damaged, cell_type=ct, measure=name)
                cg += [dict(base, **r) for r in correlogram(s)]
                m = global_moran(s, ct == "IHC")
                if m: mo.append(dict(base, **m))
    cg = pd.DataFrame(cg); cg["correlation"] = cg.sum_products / cg.pairs.where(cg.pairs >= 10)
    return cg, pd.DataFrame(mo)


ROW_PAIRS = (("IHC", "OHC1"), ("OHC1", "OHC2"), ("OHC2", "OHC3"))


def row_coupling(c, damaged, measures=None):
    measures = measures or CELL_MEASURES
    from scipy.stats import rankdata
    out = []
    for meas, name in measures.items():
        if meas not in c: continue
        d = standardized(c, meas)
        for f, s in d.groupby("field"):
            rows = {r: g.sort_values("along_um") for r, g in s.groupby("row")}
            for a, b in ROW_PAIRS:
                if a not in rows or b not in rows or (meas in ORIENTATION_ONLY_OHC and "IHC" in (a, b)): continue
                ga, gb = rows[a], rows[b]
                if len(gb) < 3: continue
                spacing = np.median(np.diff(gb.along_um.values))
                j = np.abs(ga.along_um.values[:, None] - gb.along_um.values[None, :]).argmin(1)
                ok = np.abs(ga.along_um.values - gb.along_um.values[j]) < 0.5 * spacing
                if ok.sum() < 8: continue
                x = rankdata(ga.z.values[ok]); zb = gb.z.values; jj = j[ok]
                def rho(v): return float(np.corrcoef(x, rankdata(v[jj]))[0, 1])
                obs = rho(zb)
                null = np.array([rho(zb[RNG.permutation(len(zb))]) for _ in range(N_COUPLING_SHUFFLE)])
                out.append(dict(field=f, mouse=s["mouse"].iloc[0] if "mouse" in s else mouse_of(f), damaged=f in damaged, rows=f"{a}-{b}", measure=name,
                                pairs=int(ok.sum()), spearman=obs,
                                p=float(((np.abs(null) >= abs(obs) - 1e-12).sum() + 1) / (N_COUPLING_SHUFFLE + 1))))
    return pd.DataFrame(out)


HEATMAP_SIGMA_UM = 6.0
HEATMAP_REACH_UM = 9.0          # just over one cell spacing, so the surface joins along the rows


def heatmaps(c, measures, folder):
    """One figure per field: a panel per measure, cells colored by the value standardized within their row (z), over a
    kernel-smoothed surface drawn within HEATMAP_REACH_UM of a cell."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(folder, exist_ok=True)
    for f, s in c.groupby("field"):
        panels = []
        for meas, name in measures.items():
            if meas not in s or s[meas].notna().sum() < 10: continue
            d = standardized(s, meas)
            if len(d) >= 10: panels.append((name, d))
        if not panels: continue
        a0, a1 = s.along_um.min() - 6, s.along_um.max() + 6; c0, c1 = s.across_um.min() - 6, s.across_um.max() + 6
        ga, gc = np.meshgrid(np.arange(a0, a1, 1.0), np.arange(c0, c1, 1.0))
        ncol = 2 if len(panels) > 1 else 1; nrow = int(np.ceil(len(panels) / ncol))
        w_in = 6.0 * ncol; h_in = nrow * (6.0 * (c1 - c0) / (a1 - a0) + 0.6) + 1.0
        fig, axs = plt.subplots(nrow, ncol, figsize=(w_in, h_in), squeeze=False, sharex=True, sharey=True, layout="constrained")
        for ax, (name, d) in zip(axs.flat, panels):
            P = np.c_[d.along_um.values, d.across_um.values]; z = np.clip(d.z.values, -3, 3)
            D2 = (ga[..., None] - P[:, 0]) ** 2 + (gc[..., None] - P[:, 1]) ** 2
            w = np.exp(-D2 / (2 * HEATMAP_SIGMA_UM ** 2))
            surf = (w * z).sum(-1) / np.maximum(w.sum(-1), 1e-9)
            surf[np.sqrt(D2.min(-1)) > HEATMAP_REACH_UM] = np.nan
            ax.imshow(surf, origin="lower", extent=(a0, a1, c0, c1), cmap="RdBu_r", vmin=-2, vmax=2, alpha=0.55)
            sc = ax.scatter(P[:, 0], P[:, 1], c=z, cmap="RdBu_r", vmin=-2, vmax=2, s=16, edgecolors="0.25", linewidths=0.3)
            ax.set_title(name, fontsize=8, loc="left"); ax.set_aspect("equal"); ax.tick_params(labelsize=7)
        for ax in axs.flat[len(panels):]: ax.set_visible(False)
        for ax in axs[-1, :]: ax.set_xlabel("Distance along the row (um)", fontsize=8)
        for ax in axs[:, 0]: ax.set_ylabel("Across (um)", fontsize=8)
        cb = fig.colorbar(sc, ax=axs, location="bottom", shrink=0.35, aspect=30)
        cb.set_label("Value within its row (SD from the row mean)", fontsize=8); cb.ax.tick_params(labelsize=7)
        fig.suptitle(f, fontsize=9)
        fig.savefig(os.path.join(folder, f + ".png"), dpi=110, bbox_inches="tight"); plt.close(fig)

def _profile_independent(blocks, p_total):
    XtX = [X.T @ X for y, X, a, c in blocks]; Xty = [X.T @ y for y, X, a, c in blocks]
    yy = sum(y @ y for y, X, a, c in blocks); n = sum(len(y) for y, X, a, c in blocks)
    return _profile(0.0, XtX, Xty, yy, n, p_total)


# ---------------- data ----------------
def cell_table():
    """Hair cells with position in the row frame, bundle, surface and nucleus measures, and local depth and slope."""
    c = pd.read_csv(os.path.join(OUT, "cells_spatial.csv"))
    bp = os.path.join(S.RESULTS, "bundle_phenotypes_cells.csv")
    if os.path.exists(bp):
        b = pd.read_csv(bp, usecols=lambda k: k in ("field", "cell", "condition", "local_depth_um", "local_slope_deg"))
        if "condition" in b: b = b[b.condition == "base"]
        c = c.merge(b.drop(columns=[k for k in ("condition",) if k in b]).drop_duplicates(["field", "cell"]), on=["field", "cell"], how="left")
    npth = os.path.join(S.RESULTS, "hair_cell_nuclei_cells.csv")
    if os.path.exists(npth):
        nu = pd.read_csv(npth)
        # outer hair cell nuclei carry the center of their cell; inner hair cell nuclei (found from Calb2) are matched by
        # their own center, which lies under the tilted cell
        nu["mx"] = nu.cell_x.fillna(nu.x) if "cell_x" in nu else nu.x
        nu["my"] = nu.cell_y.fillna(nu.y) if "cell_y" in nu else nu.y
        keep = {"volume_um3": "nucleus_volume_um3", "elongation": "nucleus_elongation", "sphericity": "nucleus_sphericity",
                "chromatin_glcm_contrast": "nucleus_chromatin_glcm_contrast"}
        for v in keep.values(): c[v] = np.nan
        for (f, ct), s in nu.dropna(subset=["mx", "my"]).groupby(["field", "cell_type"]):
            m = np.flatnonzero(((c.field == f) & (c.row == ct)).values)
            if not len(m): continue
            tol = NUCLEUS_MATCH_PX if ct != "IHC" else IHC_NUCLEUS_MATCH_PX
            D = np.hypot(c.x.values[m][:, None] - s.mx.values[None, :], c.y.values[m][:, None] - s.my.values[None, :])
            ci, ni = linear_sum_assignment(np.where(D <= tol, D, 1e6))
            ok = D[ci, ni] <= tol
            for k, v in keep.items():
                if k in s: c.loc[c.index[m[ci[ok]]], v] = s[k].values[ni[ok]]
    return c


def mouse_of(field):
    if hasattr(S, "mouse_of"): return S.mouse_of(field)
    best = ""
    for m in S.MICE:
        if field.startswith(m) and len(m) > len(best): best = m
    return best or field.split(" ")[0]


def analyze_cells(c, damaged, out, measures=None, mouse=None, verbose=True):
    """Covariance fits, correlograms, Moran's I and row coupling for a cells table (field, row, along_um, across_um and
    measure columns); results go to the folder out."""
    measures = measures or CELL_MEASURES
    c = c.copy(); c["mouse"] = c.field.map(mouse or mouse_of)
    rows, ess_rows = [], []
    for label, drop in FIELD_SETS:
        cc = c[~c.field.isin(damaged)] if drop else c
        for m_, dm in cc.groupby("mouse"):
            for ct, rows_ in (("outer hair cells", OHC), ("IHC", ["IHC"])):
                dd = dm[dm.row.isin(rows_)]
                for meas, name in measures.items():
                    if meas not in dd or (meas in ORIENTATION_ONLY_OHC and ct == "IHC"): continue
                    res = fit(dd[["field", "row", "along_um", "across_um", meas] + [k for k in ("local_depth_um", "local_slope_deg") if k in dd]],
                              meas, aniso=(ct != "IHC"))
                    if res is None: continue
                    r, ess = res
                    rows.append(dict(fields=label, mouse=m_, cell_type=ct, measure=name, **r))
                    if drop:
                        ess_rows += [dict(mouse=m_, cell_type=ct, measure=name, field=f, cells=n, effective_cells=e) for f, n, e in ess]
            if verbose: print(f"  {label}: {m_} fitted", flush=True)
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "covariance_mouse.csv"), index=False)
    pd.DataFrame(ess_rows).to_csv(os.path.join(out, "covariance_field.csv"), index=False)
    cg, mo = field_patterns(c, damaged, measures)
    if len(cg):
        cg.drop(columns="sum_products").to_csv(os.path.join(out, "correlogram_field.csv"), index=False)
        cm = (cg[~cg.damaged].groupby(["mouse", "cell_type", "measure", "direction", "dist_from_um", "dist_to_um"])
              [["pairs", "sum_products"]].sum().reset_index())
        cm["correlation"] = cm.sum_products / cm.pairs.where(cm.pairs >= 10)
        cm.drop(columns="sum_products").to_csv(os.path.join(out, "correlogram_mouse.csv"), index=False)
    mo.to_csv(os.path.join(out, "moran_field.csv"), index=False)
    row_coupling(c, damaged, measures).to_csv(os.path.join(out, "row_coupling_field.csv"), index=False)
    if verbose: print(f"covariance fits: {len(rows)}")


def main():
    c = cell_table()
    analyze_cells(c, set(dict(S.DAMAGED)), OUT)
    heatmaps(c, CELL_MEASURES, os.path.join(S.FIGURES, "spatial", "heatmaps"))



if __name__ == "__main__":
    main()
