"""Harp ribbon synapse step: CtBP2 ribbons (and GluR2 patches) per inner hair cell.

For each confocal stack in a stain table (ribbon_image_stains.csv: stem, file, sub,
ch0..ch3 = stain on each channel, pillar_side = image direction from the IHC row to the
pillar side, blank if not set), this script
  1. finds CtBP2 maxima in 3D (difference of Gaussians set in micrometres, so any pixel
     size works) and caches them (--cache);
  2. finds inner hair cell nuclei: DAPI blobs scored by the Calb2 around them, a curve
     fitted through the bright ones (one row), gaps in the row filled with dimmer blobs;
  3. gives each maximum to the IHC whose long axis passes closest (within AXIS_REACH_UM),
     with its height along that axis (+ = below the nucleus centre) and side (+ = pillar);
  4. scores each maximum in a cell by contrast to a surrounding shell ('shell', 'fold')
     and keeps those above a per-image cut;
  5. if GluR2 is stained, finds GluR2 puncta and pairs each ribbon with the nearest
     GluR2 punctum within PAIR_UM.

Outputs per image in --out: <stem>_cells.csv (per IHC), _ribbons.csv (kept ribbons),
_maxima_in_cells.csv (all candidates with scores), _nucleus_blobs.csv, _qc.png, and
ribbon_cells_all.csv. Finished images are skipped unless --redo.
"""
import argparse, os, sys, time, traceback, warnings
os.environ.setdefault('OMP_NUM_THREADS', '4')
warnings.filterwarnings('ignore', message='KMeans is known')
import numpy as np, pandas as pd
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from skimage.segmentation import watershed

# ---- parameters (micrometres) -------------------------------------------------
S1 = (0.25, 0.08)      # DoG inner sigma (z, xy)
S2 = (0.80, 0.35)      # DoG outer sigma (z, xy)
PEAK_UM = (0.5, 0.25)  # half-size of the local-maximum footprint (z, xy)
NOISE_WIN_UM = (2.0, 3.0)  # window for the local noise (z, xy)
SCORE_MIN = 10.0       # local contrast needed (valley between modes on JW1753)
FLOOR_MAD = 8.0        # and DoG above this many whole-volume MADs
CELL_GRID_UM = 0.25    # xy grid for cells and nuclei
NUC_SIGMA_UM = 1.5     # DAPI smoothing for nucleus blobs
SHELL_IN_UM, SHELL_OUT_UM = 4.0, 6.5  # Calb2 shell around a nucleus blob
NUC_MIN_SEP_UM = 3.5   # DAPI blob peaks at least this far apart
IHC_FILL_FRAC = 0.12   # Calb2 level for nuclei added on the row
GAP_FACTOR = 1.4       # a cell is whole only if both neighbours on the row are within this x the usual spacing
ROW_TOL_UM = 5.0       # IHC nuclei within this of the fitted row
AXIS_SLAB_UM = 15.0    # Calb2 voxels within this of the row (across) used for a cell's axis
AXIS_REACH_UM = 8.0    # ribbons within this of a cell's axis line belong to it
HEIGHT_REACH_UM = 16.0
WIDE_AXIS_UM = 10.0    # candidates saved for later tuning: within this of a cell axis
WIDE_HEIGHT_UM = 20.0  # and within this of its nucleus along the axis # and within this of its nucleus along the axis
NUC_SPLIT_UM = 5.0     # nuclei centres at least this far apart
CELL_REACH_UM = 1.5    # ribbons up to this far outside the Calb2 signal still count
NUC_RADIUS_UM = 3.0    # maxima this close to the nucleus centre are nuclear CtBP2
EDGE_UM = 6.0          # nucleus this close to the xy border = cell cut by the image
BIG_CELL = 1.3         # cell region this many times the image median = probably two cells
IHC_CALB2_FRAC = 0.45  # IHC nuclei: Calb2 around them, between image median (0) and the brightest (1)
SHELL_UM = (0.5, 1.2)  # shell for the punctum contrast (inner, outer radius)
VALLEY_RATIO = 1.5     # ribbon peak must be this much higher than the valley
CAND_MIN_SHELL = 3.0   # candidates saved with shell contrast above this
GLUR2_CORE_UM = 0.4    # GluR2 looked for within this of the ribbon centre
GLUR2_SHELL_UM = (0.8, 1.5)
MID_BOX_UM = 20.0      # box around a nucleus searched for the cell's Calb2
MID_PERP_UM = 6.0      # Calb2 voxels within this of the cell axis
MID_BAND_UM = 1.0      # height band for the midline at a candidate's height
CROP_XY_UM = 7.0       # hand-count crops: +- this around the cell axis
CROP_BELOW_UM = 20.0   # and from the nucleus centre to this far below it
RIBBON_MIN_SHELL = 8.0 # fixed cut: 0.5 false spots per cell in the above-nucleus control region (35 images, 3 Dec 2026)
RIBBON_HEIGHT_UM = (4.0, 16.0)  # ribbon region below the nucleus centre along the cell axis
RIBBON_AXIS_UM = 10.0  # and within this of the axis
SC_MIN = 5.0           # lowest allowed shell-contrast cut
PAIR_UM = 0.8          # ribbon - GluR2 pairing distance
STRIP_UM = 40.0        # strip height for puncta detection

# ---- anatomy measured from each image ---------------------------------------------------------------
# Distances that describe the cells are not fixed: with --measure-anatomy, each image's inner hair cell nucleus radius r
# (blob scale of the DAPI signal at the nuclei found on the row) sets the size scale, and every anatomical distance is
# its reference value times r / R_REF. R_REF = 3.70 um is the median r over Emily's 37 images (3 Dec 2026), so a typical
# cell gets the distances the step used before. Row spacing and cell base are measured and reported but do not set
# distances: spacing rises when cells are lost (a phenotype), and the Calb2 cell base followed the ribbons only loosely
# (r = 0.53 with each image's 90th-percentile ribbon height).
R_REF = 3.70                     # um; median blob-scale IHC nucleus radius, Emily's 37 images
DIST_REF = dict(NUC_SIGMA_UM=1.5, NUC_MIN_SEP_UM=3.5, SHELL_IN_UM=4.0, SHELL_OUT_UM=6.5, NUC_RADIUS_UM=3.0,
                CELL_REACH_UM=1.5, NUC_SPLIT_UM=5.0, ROW_TOL_UM=5.0, AXIS_SLAB_UM=15.0, AXIS_REACH_UM=8.0,
                WIDE_AXIS_UM=10.0, RIBBON_AXIS_UM=10.0, EDGE_UM=6.0, MID_PERP_UM=6.0, CROP_XY_UM=7.0,
                HEIGHT_REACH_UM=16.0, WIDE_HEIGHT_UM=20.0, MID_BOX_UM=20.0, CROP_BELOW_UM=20.0)
RIBBON_HEIGHT_REF = (4.0, 16.0)
ROW_END_FILL_UM = 12.0          # dimmer nuclei added on the row up to this far past its ends
R_RANGE = (0.5, 2.0)             # a measured r outside this many R_REF is not used (reference distances kept, noted)
ANATOMY = {}
DUMP_DIR = None                  # --dump: folder for small binned DAPI/Calb2 volumes (for checking the anatomy step)
MEASURE = False                  # --measure-anatomy turns this on; off = the reference distances for every image


def set_anatomy(r=None, force=False):
    """Set the module's anatomical distances from a measured nucleus radius r (um)."""
    if not (MEASURE or force):
        return
    if r is None or not np.isfinite(r) or not (R_RANGE[0] * R_REF <= r <= R_RANGE[1] * R_REF):
        r = R_REF; ANATOMY['scale_note'] = 'reference (radius not measured or out of range)'
    k = r / R_REF; g = globals()
    for name, v in DIST_REF.items():
        g[name] = v * k
    g['RIBBON_HEIGHT_UM'] = (RIBBON_HEIGHT_REF[0] * k, RIBBON_HEIGHT_REF[1] * k)
    ANATOMY['scale'] = k


def reset_anatomy():
    ANATOMY.clear(); set_anatomy(R_REF, force=True); ANATOMY.clear()


reset_anatomy()


def row_spacing(u):
    """Cell spacing along the row (um) that is not inflated by missing cells: gaps longer than 1.5x the lower
    quartile gap are left out before the median."""
    g = np.diff(np.sort(np.asarray(u, float))); g = g[g > 0]
    if len(g) < 3:
        return np.nan
    k = g[g < 1.5 * np.percentile(g, 25)]
    return float(np.median(k)) if len(k) >= 2 else float(np.median(g))


def nucleus_radius(dpd, centres_um, pz, g, sig_um=np.arange(0.8, 3.61, 0.2), max_nuclei=12):
    """Nucleus radius (um) by blob scale: at each nucleus centre, the scale-normalised Laplacian of the DAPI signal
    (physical units) is largest at sigma = r / sqrt(3) for a solid ball, whatever the chromatin texture inside.
    Median over nuclei; NaN if fewer than 3 nuclei can be measured."""
    out = []
    hw = (int(np.ceil(3 * sig_um[-1] / pz)), int(np.ceil(3 * sig_um[-1] / g)))
    centres_um = np.asarray(centres_um)[:: max(1, int(np.ceil(len(centres_um) / max_nuclei)))]
    for zc, yc, xc in centres_um:
        z, y, x = int(round(zc / pz)), int(round(yc / g)), int(round(xc / g))
        sl = (slice(max(0, z - hw[0]), z + hw[0] + 1), slice(max(0, y - hw[1]), y + hw[1] + 1), slice(max(0, x - hw[1]), x + hw[1] + 1))
        v = dpd[sl].astype(np.float32); c = (z - sl[0].start, y - sl[1].start, x - sl[2].start)
        if min(v.shape) < 3:
            continue
        resp = []
        for s in sig_um:
            sg = (s / pz, s / g, s / g); lap = 0.0
            for ax, sp in enumerate((pz, g, g)):
                o = [0, 0, 0]; o[ax] = 2
                lap = lap + ndi.gaussian_filter(v, sg, order=o, mode='nearest')[c] / sp ** 2
            resp.append(-s ** 2 * lap)
        resp = np.array(resp); k = int(np.argmax(resp))
        if 0 < k < len(sig_um) - 1 and resp[k] > 0:
            a_, b_, c_ = resp[k - 1], resp[k], resp[k + 1]; den = a_ - 2 * b_ + c_
            off = 0.5 * (a_ - c_) / den if den < 0 else 0.0           # parabolic peak between scale steps
            out.append(np.sqrt(3) * (sig_um[k] + np.clip(off, -0.5, 0.5) * (sig_um[1] - sig_um[0])))
    return float(np.median(out)) if len(out) >= 3 else np.nan


SIDE_WORDS = {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1),
              'up-right': (-1, 1), 'up-left': (-1, -1), 'down-right': (1, 1), 'down-left': (1, -1)}


# ---- reading -------------------------------------------------------------------
def open_stack(path):
    """Return (reader(c) -> ZYX uint16 array, nC, (pz, pxy))."""
    if path.lower().endswith('.nd2'):
        import nd2
        h = nd2.ND2File(path)
        vs = h.voxel_size()
        a = h.to_dask()
        order = list(h.sizes)
        if order[:2] != ['Z', 'C']:
            raise ValueError(f'unexpected axes {order}')
        return (lambda c: np.asarray(a[:, c].compute())), h.sizes['C'], (vs.z, vs.x), h
    import h5py
    h = h5py.File(path, 'r')
    im = h['DataSetInfo/Image'].attrs
    g = lambda k: b''.join(im[k]).decode()
    X, Z = int(g('X')), int(g('Z'))
    pxy = (float(g('ExtMax0')) - float(g('ExtMin0'))) / X
    pz = (float(g('ExtMax2')) - float(g('ExtMin2'))) / Z
    nC = len([k for k in h['DataSet/ResolutionLevel 0/TimePoint 0'] if k.startswith('Channel')])
    Y = int(g('Y'))
    rd = lambda c: h[f'DataSet/ResolutionLevel 0/TimePoint 0/Channel {c}/Data'][:Z, :Y, :X]
    return rd, nC, (pz, pxy), h


# ---- puncta --------------------------------------------------------------------
def detect_puncta(v, pz, pxy):
    """3D puncta: DoG local maxima scored against local noise. v: ZYX float32."""
    sig1 = (S1[0] / pz, S1[1] / pxy, S1[1] / pxy)
    sig2 = (S2[0] / pz, S2[1] / pxy, S2[1] / pxy)
    fp = (max(1, round(PEAK_UM[0] / pz)), max(1, round(PEAK_UM[1] / pxy)), max(1, round(PEAK_UM[1] / pxy)))
    win = (max(3, round(NOISE_WIN_UM[0] / pz)), max(3, round(NOISE_WIN_UM[1] / pxy)), max(3, round(NOISE_WIN_UM[1] / pxy)))
    Y = v.shape[1]
    strip = max(64, int(STRIP_UM / pxy)); pad = int(4.0 / pxy)
    # whole-volume noise from a subsample
    sub = v[:, ::max(1, Y // 512), ::max(1, v.shape[2] // 512)]
    ds = ndi.gaussian_filter(sub, (sig1[0], 1, 1)) - ndi.gaussian_filter(sub, (sig2[0], 1, 1))
    rows = []
    med_all, mad_all = [], []
    for y0 in range(0, Y, strip):
        a0, a1 = max(0, y0 - pad), min(Y, y0 + strip + pad)
        blk = v[:, a0:a1]
        d = ndi.gaussian_filter(blk, sig1) - ndi.gaussian_filter(blk, sig2)
        med = float(np.median(d[:, ::4, ::4])); mad = float(np.median(np.abs(d[:, ::4, ::4] - med))) * 1.4826 + 1e-6
        med_all.append(med); mad_all.append(mad)
        neg = np.minimum(d, 0)
        lrms = np.sqrt(np.maximum(ndi.uniform_filter(neg * neg, size=win), 0)) * np.sqrt(2) + 1e-6
        pk = peak_local_max(d, footprint=np.ones(tuple(2 * f + 1 for f in fp)), threshold_abs=med + 4 * mad,
                            exclude_border=False)
        if len(pk) == 0:
            continue
        core = (pk[:, 1] + a0 >= y0) & (pk[:, 1] + a0 < min(Y, y0 + strip))
        pk = pk[core]
        dv = d[tuple(pk.T)]
        rows.append(pd.DataFrame(dict(z=pk[:, 0], y=pk[:, 1] + a0, x=pk[:, 2], dog=dv,
                                      score=dv / lrms[tuple(pk.T)], peak=blk[tuple(pk.T)],
                                      dog_mad=dv / mad)))
    P = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=['z', 'y', 'x', 'dog', 'score', 'peak', 'dog_mad'])
    P['kept'] = (P.score > SCORE_MIN) & (P.dog_mad > FLOOR_MAD)
    return P


def punctum_volume(v, P, pz, pxy, half_um=(0.8, 0.5)):
    """Half-maximum volume (um3) and integrated intensity above local background of each punctum."""
    hz, hy = max(1, round(half_um[0] / pz)), max(1, round(half_um[1] / pxy))
    vol, integ = [], []
    for z, y, x in P[['z', 'y', 'x']].to_numpy(int):
        b = v[max(0, z - hz):z + hz + 1, max(0, y - hy):y + hy + 1, max(0, x - hy):x + hy + 1].astype(np.float32)
        bg = np.percentile(b, 20); pkv = v[z, y, x] - bg
        m = (b - bg) > 0.5 * pkv
        lab_, _ = ndi.label(m)
        c = lab_[min(z, hz), min(y, hy), min(x, hy)]
        m = lab_ == c if c else m
        vol.append(m.sum() * pz * pxy * pxy); integ.append(float((b[m] - bg).sum()))
    P = P.copy(); P['vol_um3'] = vol; P['integrated'] = integ
    return P


def shell_contrast(v, P, pz, pxy, r_in=SHELL_UM[0], r_out=SHELL_UM[1], with_fold=False, core_um=None):
    """(core - median of a surrounding shell) / MAD of the shell, per punctum; with_fold also
    returns (core - offset) / (shell median - offset), offset = 1st percentile of nonzero voxels.
    Axial distances are halved because the axial blur is about twice the lateral."""
    hz = int(np.ceil(r_out * 2 / pz)); hy = int(np.ceil(r_out / pxy))
    zz, yy, xx = np.mgrid[-hz:hz + 1, -hy:hy + 1, -hy:hy + 1]
    rr = np.sqrt((zz * pz / 2) ** 2 + (yy * pxy) ** 2 + (xx * pxy) ** 2)
    shell = (rr > r_in) & (rr <= r_out); core = rr <= (core_um if core_um else max(pxy, 0.1) * 1.5)
    nz = v[:, ::7, ::7]; nz = nz[nz > 0]; off = float(np.percentile(nz, 1)) if len(nz) else 0.0
    Z, Y, X = v.shape; out, fold = [], []
    for z, y, x in P[['z', 'y', 'x']].to_numpy(int):
        b = np.full(shell.shape, np.nan, np.float32)
        zs = slice(max(0, z - hz), min(Z, z + hz + 1)); ys = slice(max(0, y - hy), min(Y, y + hy + 1)); xs = slice(max(0, x - hy), min(X, x + hy + 1))
        b[zs.start - (z - hz):zs.stop - (z - hz), ys.start - (y - hy):ys.stop - (y - hy), xs.start - (x - hy):xs.stop - (x - hy)] = v[zs, ys, xs]
        s = b[shell]; s = s[~np.isnan(s) & (s > 0)]
        if len(s) < 10:
            out.append(np.nan); fold.append(np.nan); continue
        med = np.median(s); mad = np.median(np.abs(s - med)) * 1.4826 + 1e-6
        c = np.nanmax(b[core]) if core_um else np.nanmean(b[core])
        out.append((c - med) / mad); fold.append((c - off) / max(med - off, 1.0))
    if with_fold:
        return np.array(out, float), np.array(fold, float)
    return np.array(out, float)


def score_cut(s, return_info=False):
    """Cut between the noise group and the ribbon group of log10(shell contrast).
    Smoothed histogram (0.05 bins); the ribbon group is the highest peak above contrast
    SC_MIN; the cut is the lowest point between it and the noise peak. If the ribbon
    peak is not at least VALLEY_RATIO x the valley, the image has no clear ribbon group."""
    s = np.asarray(s, float); s = s[np.isfinite(s) & (s > 1)]
    info = dict(cut=SC_MIN, clear=False, peak=np.nan, valley_ratio=np.nan)
    if len(s) < 50:
        return (SC_MIN, info) if return_info else SC_MIN
    x = np.log10(s); edges = np.arange(0, x.max() + 0.1, 0.05)
    hcount, _ = np.histogram(x, edges); hs = ndi.gaussian_filter1d(hcount.astype(float), 1.5)
    ctr = (edges[:-1] + edges[1:]) / 2
    noise = int(np.argmax(hs))
    up = np.where(ctr > np.log10(SC_MIN))[0]; up = up[up > noise + 2]
    if len(up) == 0:
        return (SC_MIN, info) if return_info else SC_MIN
    # ribbon peak: local maximum above SC_MIN with the largest height
    loc = [i for i in up if 0 < i < len(hs) - 1 and hs[i] >= hs[i - 1] and hs[i] >= hs[i + 1]]
    if not loc:
        return (SC_MIN, info) if return_info else SC_MIN
    pk = max(loc, key=lambda i: hs[i])
    v = noise + int(np.argmin(hs[noise:pk + 1]))
    ratio = hs[pk] / max(hs[v], 0.5)
    cut = float(max(SC_MIN, 10 ** ctr[v]))
    info = dict(cut=cut, clear=bool(ratio >= VALLEY_RATIO), peak=float(10 ** ctr[pk]), valley_ratio=float(ratio))
    return (cut, info) if return_info else cut


# ---- cells -------------------------------------------------------------------
def bin_xy(v, f):
    if f == 1:
        return v.astype(np.float32)
    Z, Y, X = v.shape
    return v[:, :Y // f * f, :X // f * f].reshape(Z, Y // f, f, X // f, f).mean((2, 4), dtype=np.float32)


def ball(r_um, pz, g):
    hz, hy = int(np.ceil(r_um / pz)), int(np.ceil(r_um / g))
    zz, yy, xx = np.mgrid[-hz:hz + 1, -hy:hy + 1, -hy:hy + 1]
    return np.sqrt((zz * pz) ** 2 + (yy * g) ** 2 + (xx * g) ** 2)


def fit_row(xy, w, tol=None, deg=3, iters=6):
    tol = ROW_TOL_UM if tol is None else tol
    """Robust curve through points xy (um): PCA frame, polynomial across(along), refit on inliers.
    Returns (inlier mask, function mapping points -> (arc coordinate, signed distance, unit tangent, unit normal))."""
    c = np.average(xy, 0, weights=w)
    _, _, vt = np.linalg.svd((xy - c) * np.sqrt(w)[:, None], full_matrices=False)
    t0, n0 = vt[0], np.array([-vt[0][1], vt[0][0]])
    u = (xy - c) @ t0; v = (xy - c) @ n0
    inl = np.ones(len(xy), bool)
    for _ in range(iters):
        d = min(deg, max(1, inl.sum() - 2))
        p = np.polyfit(u[inl], v[inl], d, w=w[inl])
        r = v - np.polyval(p, u)
        new = np.abs(r) < tol
        if new.sum() < 3 or (new == inl).all():
            inl = new if new.sum() >= 3 else inl; break
        inl = new
    dp = np.polyder(p)
    def frame(q):
        uq = (q - c) @ t0; vq = (q - c) @ n0
        slope = np.polyval(dp, uq)
        tan = (t0[None, :] + slope[:, None] * n0[None, :]); tan /= np.linalg.norm(tan, axis=1, keepdims=True)
        nor = np.stack([-tan[:, 1], tan[:, 0]], 1)
        dist = (vq - np.polyval(p, uq)) / np.sqrt(1 + slope ** 2)
        return uq, dist, tan, nor
    return inl, frame


def calb2_gap_cut(rel):
    """Calb2 level separating IHC nuclei from others: the largest ratio gap between sorted
    levels where the upper value lies in 0.15-0.8; IHC_CALB2_FRAC if no clear gap."""
    s = np.sort(rel[rel > 0.03])[::-1]
    best, cut = 1.5, IHC_CALB2_FRAC
    for i in range(2, len(s) - 1):
        if 0.15 <= s[i] <= 0.8:
            r = s[i] / max(s[i + 1], 0.03)
            if r > best:
                best, cut = r, float(np.sqrt(s[i] * max(s[i + 1], 0.03)))
    return cut


def find_ihc_row(calb2, dapi, pz, pxy):
    """IHC nuclei: DAPI blobs with bright Calb2 around them that lie on one row."""
    f = max(1, round(CELL_GRID_UM / pxy)); g = pxy * f
    cad = bin_xy(calb2, f); dpd = bin_xy(dapi, f)
    cas = ndi.gaussian_filter(cad, (0.5 / pz, 0.5 / g, 0.5 / g))
    valid = ndi.binary_erosion(ndi.gaussian_filter((dpd > 0).astype(np.float32), (1, 2, 2)) > 0.99, iterations=2)
    lc = np.log1p(np.maximum(cas, 0))
    cmask = (lc > threshold_otsu(lc[valid][::7])) & valid
    cmask = ndi.binary_opening(cmask, iterations=2)
    # DAPI blobs at nucleus scale
    dps = ndi.gaussian_filter(dpd, (NUC_SIGMA_UM / pz, NUC_SIGMA_UM / g, NUC_SIGMA_UM / g))
    dv_ = dps[valid][::7]
    dthr = np.percentile(dv_, 60)
    pk = peak_local_max(dps, min_distance=max(1, int(NUC_MIN_SEP_UM / g)), threshold_abs=dthr, exclude_border=False)
    pk = pk[valid[tuple(pk.T)]]
    if len(pk) < 3:
        return None
    # Calb2 in a shell around each blob (cytoplasm) against the image's Calb2 range
    R = ball(SHELL_OUT_UM, pz, g); shell = (R > SHELL_IN_UM) & (R <= SHELL_OUT_UM)
    hz, hy = (np.array(R.shape) // 2)[:2]
    Z, Y, X = cas.shape; sc = []
    for z, y, x in pk:
        z0, z1 = max(0, z - hz), min(Z, z + hz + 1); y0, y1 = max(0, y - hy), min(Y, y + hy + 1); x0, x1 = max(0, x - hy), min(X, x + hy + 1)
        s = shell[z0 - (z - hz):z1 - (z - hz), y0 - (y - hy):y1 - (y - hy), x0 - (x - hy):x1 - (x - hy)]
        sc.append(float(np.median(cas[z0:z1, y0:y1, x0:x1][s])))
    sc = np.array(sc)
    bg, top = np.percentile(cas[valid][::7], 50), np.percentile(sc, 98)
    rel = (sc - bg) / (top - bg + 1e-9)
    cand = rel > calb2_gap_cut(rel)
    if cand.sum() < 3:
        return None
    phys = pk * [pz, g, g]
    xy = phys[cand][:, 1:]; w = np.clip(rel[cand], 0.05, None)
    inl, frame = fit_row(xy, w)
    idx = np.where(cand)[0][inl]
    # one nucleus per IHC: along the row, drop the dimmer of two closer than NUC_SPLIT_UM
    u, _, _, _ = frame(phys[idx][:, 1:]); o = np.argsort(u); keep = []
    for i in o:
        if keep and abs(u[i] - u[keep[-1]]) < NUC_SPLIT_UM:
            if rel[idx[i]] > rel[idx[keep[-1]]]:
                keep[-1] = i
            continue
        keep.append(i)
    idx = list(idx[keep])
    # fill gaps along the row with dimmer blobs on it
    uall, dall, _, _ = frame(phys[:, 1:])
    on_row = np.where((np.abs(dall) < ROW_TOL_UM) & (rel > IHC_FILL_FRAC))[0]
    for i in on_row[np.argsort(-rel[on_row])]:
        if i in idx:
            continue
        uu = uall[idx]
        if np.min(np.abs(uu - uall[i])) >= NUC_SPLIT_UM and uall[i] > uu.min() - ROW_END_FILL_UM * ANATOMY.get('scale', 1.0) and uall[i] < uu.max() + ROW_END_FILL_UM * ANATOMY.get('scale', 1.0):
            idx.append(i)
    idx = np.array(idx)
    N = pd.DataFrame(dict(cell=np.arange(1, len(idx) + 1), Zc=phys[idx, 0], Yc=phys[idx, 1], Xc=phys[idx, 2], calb2_rel=rel[idx]))
    return dict(N=N, frame=frame, cmask=cmask, valid=valid, f=f, g=g, cas=cas, dpd=dpd, cad=cad,
                blobs=pd.DataFrame(dict(Z=phys[:, 0], Y=phys[:, 1], X=phys[:, 2], calb2_rel=rel, ihc=np.isin(np.arange(len(pk)), idx))))


def assign(P, row, pz, pxy, shape_xy, pillar_word):
    """Each punctum goes to the IHC whose long axis (through its nucleus) passes closest,
    among the three nearest nuclei along the row; height along that axis (+ = basal),
    side across it (+ = pillar)."""
    N, frame, cmask, f, g = row['N'], row['frame'], row['cmask'], row['f'], row['g']
    P = P.copy()
    P['Z'] = P.z * pz; P['Y'] = P.y * pxy; P['X'] = P.x * pxy
    zi = np.clip(P.z.to_numpy(int), 0, cmask.shape[0] - 1)
    yi = np.clip(P.y.to_numpy(int) // f, 0, cmask.shape[1] - 1)
    xi = np.clip(P.x.to_numpy(int) // f, 0, cmask.shape[2] - 1)
    reach = ndi.binary_dilation(cmask, iterations=max(1, round(CELL_REACH_UM / g)))
    inside = reach[zi, yi, xi]
    uP, dP, _, _ = frame(P[['Y', 'X']].to_numpy(float))
    uN, dN, tN, _ = frame(N[['Yc', 'Xc']].to_numpy(float))
    o = np.argsort(uN); cells_o = N.cell.to_numpy()[o]; uNs = uN[o]
    half = np.median(np.diff(uNs)) / 2 if len(uNs) > 1 else 5.0
    # cell axes from Calb2 voxels in each cell's slab along the row
    vox = np.argwhere(cmask[:, ::2, ::2]) * [pz, 2 * g, 2 * g]
    uv, dv, _, _ = frame(vox[:, 1:])
    raw_axes = {}
    for k, cid in enumerate(cells_o):
        m = (np.abs(uv - uNs[k]) < half) & (np.abs(dv - dN[o][k]) < AXIS_SLAB_UM)
        if m.sum() < 50:
            continue
        q = vox[m]; _, _, vv = np.linalg.svd(q - q.mean(0), full_matrices=False)
        t3 = np.array([0.0, tN[o][k][0], tN[o][k][1]])
        a_ = vv[0] - t3 * np.dot(vv[0], t3); a_ /= np.linalg.norm(a_)
        raw_axes[cid] = a_
    P['cell'] = 0; P['in_nucleus'] = False; P['height_um'] = np.nan; P['side_um'] = np.nan
    P['u_um'] = uP; P['across_um'] = dP
    H, W = shape_xy
    N = N.copy()
    N['edge'] = (N.Yc < EDGE_UM) | (N.Xc < EDGE_UM) | (N.Yc > H * pxy - EDGE_UM) | (N.Xc > W * pxy - EDGE_UM)
    N['row_end'] = N.cell.isin(set(cells_o[[0, -1]]))
    gaps = np.diff(uNs); sp = np.median(gaps) if len(gaps) else np.nan
    gl = pd.Series(np.maximum(np.r_[np.inf, gaps], np.r_[gaps, np.inf]), index=cells_o)
    N['spacing_um'] = sp; N['gap_next'] = N.cell.map(gl); N['gap_ok'] = N.gap_next < GAP_FACTOR * sp
    if len(raw_axes) < 2:
        return P, N, None
    # one consistent sense for all axes, then a shared median axis smoothed with each cell's own
    A = np.array(list(raw_axes.values())); ref = A[np.argmax(np.abs(A).sum(1))]
    A = np.where((A @ ref)[:, None] < 0, -A, A); mean_ax = np.median(A, 0); mean_ax /= np.linalg.norm(mean_ax)
    axes = {}
    for k, cid in enumerate(cells_o):
        t3 = np.array([0.0, tN[o][k][0], tN[o][k][1]])
        a_ = raw_axes.get(cid, mean_ax)
        a_ = a_ if np.dot(a_, mean_ax) >= 0 else -a_
        a_ = a_ + mean_ax; a_ = a_ - t3 * np.dot(a_, t3); a_ /= np.linalg.norm(a_)
        axes[cid] = a_
    Ni = N.set_index('cell')
    C3 = {cid: Ni.loc[cid, ['Zc', 'Yc', 'Xc']].to_numpy(float) for cid in cells_o}
    X3 = P[['Z', 'Y', 'X']].to_numpy(float)
    j = np.searchsorted(uNs, uP)
    best_d = np.full(len(P), np.inf); best_c = np.zeros(len(P), int); best_h = np.full(len(P), np.nan)
    for off in (-2, -1, 0, 1):
        jj = np.clip(j + off, 0, len(uNs) - 1)
        for k in np.unique(jj):
            m = np.where(jj == k)[0]
            cid = cells_o[k]; c = C3[cid]; a_ = axes[cid]
            r = X3[m] - c; h = r @ a_; perp = np.linalg.norm(r - np.outer(h, a_), axis=1)
            better = perp < best_d[m]
            best_d[m[better]] = perp[better]; best_c[m[better]] = cid; best_h[m[better]] = h[better]
    wide = (best_d < WIDE_AXIS_UM) & (np.abs(best_h) < WIDE_HEIGHT_UM)
    ok = inside & (best_d < AXIS_REACH_UM) & (np.abs(best_h) < HEIGHT_REACH_UM)
    P.loc[wide, 'cell'] = best_c[wide]; P['axis_um'] = best_d; P.loc[wide, 'height_um'] = best_h[wide]
    P['in_calb2'] = inside; P['default_region'] = ok
    # orient: ribbons sit basal of the nucleus
    hsign = 1.0
    if np.nanmedian(P.loc[ok, 'height_um']) < 0:
        hsign = -1.0; P['height_um'] = -P.height_um; axes = {c: -a_ for c, a_ in axes.items()}
    # cell base: how far each cell's Calb2 reaches below its nucleus centre along its axis (90th percentile),
    # median over cells; the height limits of the ribbon region then follow this image's cells
    bs = []
    for cid in cells_o:
        rv = vox - C3[cid]; hv = rv @ axes[cid]; pv = np.linalg.norm(rv - np.outer(hv, axes[cid]), axis=1)
        mv = (pv < AXIS_REACH_UM) & (hv > 0)
        if mv.sum() >= 50:
            bs.append(np.percentile(hv[mv], 90))
    ANATOMY['b_um'] = float(np.median(bs)) if len(bs) >= 3 else np.nan
    N['cell_base_um'] = ANATOMY.get("b_um", np.nan)
    # side direction: toward the pillar side if named; otherwise toward the row's
    # +normal at its middle (recorded as side_ref_y/x so the pillar side can be set later)
    dy, dx = SIDE_WORDS.get(pillar_word, (0, 0)); pil = np.array([0.0, dy, dx])
    if not pil.any():
        mid = len(cells_o) // 2
        n_mid = np.array([-tN[o][mid][1], tN[o][mid][0]])
        pil = np.array([0.0, n_mid[0], n_mid[1]])
    frames = {}
    for k, cid in enumerate(cells_o):
        t3 = np.array([0.0, tN[o][k][0], tN[o][k][1]])
        s = np.cross(t3, axes[cid]); s /= np.linalg.norm(s)
        if np.dot(s, pil) < 0:
            s = -s
        frames[cid] = (axes[cid], s, C3[cid])
        m = (P.cell == cid).to_numpy()
        if m.any():
            P.loc[m, 'side_um'] = (X3[m] - C3[cid]) @ s
    N['side_ref_y'] = round(float(pil[1]), 3); N['side_ref_x'] = round(float(pil[2]), 3)
    N['side_is_pillar'] = bool(pillar_word)
    return P, N, frames


def base_midline_side(P, row, frames, pz):
    """Side of each candidate measured from the middle of its own cell's Calb2 cross-section
    at the candidate's height (the cell midline), not from the nucleus centre."""
    cas, cmask, f, g = row['cas'], row['cmask'], row['f'], row['g']
    P = P.copy(); P['side_mid_um'] = np.nan; P['mid_n'] = 0
    if not frames:
        return P
    Zb, Yb, Xb = cmask.shape
    for cid, (a_, s_, c) in frames.items():
        m = (P.cell == cid).to_numpy()
        if not m.any():
            continue
        lo = np.maximum(np.floor((c - MID_BOX_UM) / [pz, g, g]).astype(int), 0)
        hi = np.minimum(np.ceil((c + MID_BOX_UM) / [pz, g, g]).astype(int), [Zb, Yb, Xb])
        sub = cmask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        vox = np.argwhere(sub)
        if len(vox) < 50:
            continue
        w = cas[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]][sub]
        q = (vox + lo) * [pz, g, g] - c
        hq = q @ a_; perp = np.linalg.norm(q - np.outer(hq, a_), axis=1); sq = q @ s_
        sel = perp < MID_PERP_UM
        q_h, q_s, q_w = hq[sel], sq[sel], w[sel]
        idx = np.where(m)[0]
        hp = P.height_um.to_numpy()[idx]; sp = P.side_um.to_numpy()[idx]
        for j, (hh, ss) in enumerate(zip(hp, sp)):
            if not np.isfinite(hh):
                continue
            band = np.abs(q_h - hh) < MID_BAND_UM
            if band.sum() < 20:
                continue
            mid = np.average(q_s[band], weights=q_w[band])
            P.iat[idx[j], P.columns.get_loc('side_mid_um')] = ss - mid
            P.iat[idx[j], P.columns.get_loc('mid_n')] = int(band.sum())
    return P


def export_crops(stem, chans, frames, N, C, pz, pxy, out, n_cells):
    """Small per-cell stacks for hand counting: each channel in `chans` (name -> ZYX array),
    a box of +-CROP_XY_UM around the cell axis and from the nucleus to CROP_BELOW_UM below it."""
    os.makedirs(os.path.join(out, 'crops'), exist_ok=True)
    use = C[C.use].copy()
    if not len(use) or not frames:
        return
    mid = use.Yc.median(), use.Xc.median()
    use['dmid'] = np.hypot(use.Yc - mid[0], use.Xc - mid[1])
    for cid in use.sort_values('dmid').cell.head(n_cells):
        a_, s_, c = frames[cid]
        base = c + a_ * CROP_BELOW_UM / 2
        hz = int(np.ceil((CROP_BELOW_UM / 2 + 3) / pz)); hy = int(np.ceil(CROP_XY_UM / pxy))
        z0, y0, x0 = (base / [pz, pxy, pxy]).astype(int)
        arrs = {}
        for nm, v in chans.items():
            Z, Y, X = v.shape
            sl = (slice(max(0, z0 - hz), min(Z, z0 + hz + 1)), slice(max(0, y0 - hy), min(Y, y0 + hy + 1)), slice(max(0, x0 - hy), min(X, x0 + hy + 1)))
            arrs[nm] = np.asarray(v[sl]).astype(np.uint16)
        origin = np.array([max(0, z0 - hz), max(0, y0 - hy), max(0, x0 - hy)])
        np.savez_compressed(os.path.join(out, 'crops', f'{stem}__cell{int(cid)}.npz'), origin=origin, pz=pz, pxy=pxy,
                            axis=a_, side=s_, nucleus=c, **arrs)


def pair(R, G, pz, pxy):
    from scipy.spatial import cKDTree
    R = R.copy(); R['glur2_um'] = np.nan
    if len(R) == 0 or len(G) == 0:
        return R
    t = cKDTree(G[['Z', 'Y', 'X']].to_numpy(float))
    dist, _ = t.query(R[['Z', 'Y', 'X']].to_numpy(float))
    R['glur2_um'] = dist; R['paired'] = dist <= PAIR_UM
    return R


# ---- one image ---------------------------------------------------------------------
def run_image(row, raw, out, redo=False, cache_dir=None, crops_n=0):
    stem = row['stem']
    reset_anatomy()
    fc = os.path.join(out, f'{stem}_cells.csv')
    if os.path.exists(fc) and not redo:
        print(f'{stem}: done before, skipped'); return
    t0 = time.time()
    path = os.path.join(raw, row['sub'] if isinstance(row['sub'], str) else '', row['file'])
    rd, nC, (pz, pxy), h = open_stack(path)
    stains = {row[f'ch{c}']: c for c in range(nC) if isinstance(row.get(f'ch{c}'), str) and row.get(f'ch{c}')}
    if 'CtBP2' not in stains or 'Calb2' not in stains or 'DAPI' not in stains:
        print(f'{stem}: skipped, needs CtBP2, Calb2 and DAPI (has {sorted(stains)})'); return
    ct = rd(stains['CtBP2']).astype(np.float32)
    cache = os.path.join(cache_dir or out, f'{stem}_ctbp2_maxima.csv.gz')
    sig = f'{ct.shape} {pz:.5f} {pxy:.5f}'
    tag = cache + '.txt'
    if os.path.exists(cache) and os.path.exists(tag) and open(tag).read().strip() == sig:
        P = pd.read_csv(cache)
    else:
        P = detect_puncta(ct, pz, pxy)
        P = P[P.dog_mad > FLOOR_MAD].reset_index(drop=True)
        P.to_csv(cache, index=False)
        with open(tag, 'w') as fh:
            fh.write(sig)
    print(f'{stem}: {len(P)} CtBP2 maxima  ({time.time()-t0:.0f} s)')
    calb2_v, dapi_v = rd(stains['Calb2']), rd(stains['DAPI'])
    row_ = find_ihc_row(calb2_v, dapi_v, pz, pxy)
    if row_ is None:
        print(f'{stem}: no inner hair cell row found'); return
    N0 = row_['N']
    r_m = nucleus_radius(row_['dpd'], N0[['Zc', 'Yc', 'Xc']].to_numpy(float), pz, row_['g'])
    s_m = row_spacing(row_['frame'](N0[['Yc', 'Xc']].to_numpy(float))[0])
    if DUMP_DIR:
        np.savez_compressed(os.path.join(DUMP_DIR, f'{stem}_grid.npz'), dapi=row_['dpd'].astype(np.float16), calb2=row_['cad'].astype(np.float16),
                            pz=pz, g=row_['g'], nuclei=N0[['Zc', 'Yc', 'Xc']].to_numpy(float))
    print(f'{stem}: first pass {len(N0)} IHC nuclei; measured nucleus radius {r_m:.2f} um, spacing {s_m:.2f} um')
    if MEASURE:
        set_anatomy(r=r_m)
        row2 = find_ihc_row(calb2_v, dapi_v, pz, pxy)
        if row2 is not None:
            row_ = row2
    ANATOMY.setdefault('r_measured_um', r_m); ANATOMY.setdefault('s_measured_um', s_m)
    del calb2_v, dapi_v
    row_['blobs'].to_csv(os.path.join(out, f'{stem}_nucleus_blobs.csv'), index=False)
    P, N, frames = assign(P, row_, pz, pxy, ct.shape[1:], row.get('pillar_side', '') or '')
    # leave out maxima inside the nucleus (CtBP2 also stains nuclei)
    if frames:
        dn = np.full(len(P), np.inf)
        for cid, (a_, s_, c) in frames.items():
            m = (P.cell == cid).to_numpy()
            dn[m] = np.linalg.norm(P.loc[m, ['Z', 'Y', 'X']].to_numpy(float) - c, axis=1)
        P['in_nucleus'] = dn < NUC_RADIUS_UM
    wide = (P.cell > 0) & ~P.in_nucleus
    P['shell'] = np.nan
    P['fold'] = np.nan
    sc_, fo_ = shell_contrast(ct, P[wide], pz, pxy, with_fold=True)
    P.loc[wide, 'shell'] = sc_; P.loc[wide, 'fold'] = fo_
    cut = RIBBON_MIN_SHELL
    # orient the cell axis: ribbons sit below the nucleus, so the side of the nucleus
    # with more high-contrast spots (same distance range, near the axis, in Calb2) is 'below'
    near = wide & P.in_calb2 & (P.axis_um < RIBBON_AXIS_UM) & (P.shell > cut)
    hgt = P.height_um.abs().between(*RIBBON_HEIGHT_UM)
    n_pos = int((near & hgt & (P.height_um > 0)).sum()); n_neg = int((near & hgt & (P.height_um < 0)).sum())
    if n_neg > n_pos:
        P['height_um'] = -P.height_um
        frames = {c: (-a_, s_, x_) for c, (a_, s_, x_) in frames.items()}
    # fixed ribbon region: below the nucleus along the cell axis, near the axis, inside Calb2
    cand = wide & P.in_calb2 & (P.axis_um < RIBBON_AXIS_UM) & P.height_um.between(*RIBBON_HEIGHT_UM)
    # control region: the same distance above the nucleus, where ribbons are not found
    ctrl = wide & P.in_calb2 & (P.axis_um < RIBBON_AXIS_UM) & P.height_um.between(-RIBBON_HEIGHT_UM[1], -RIBBON_HEIGHT_UM[0])
    _, cinfo = score_cut(P.loc[cand, 'shell'], return_info=True)   # reported only
    P['kept'] = cand & (P.shell > cut)
    P['control_hit'] = ctrl & (P.shell > cut)
    print(f'{stem}: {len(N)} IHC nuclei on the row, {int(cand.sum())} maxima in them, shell-contrast cut {cut:.1f}, {int(P.kept.sum())} ribbons')
    keep_cols = ['z', 'y', 'x', 'cell', 'height_um', 'side_um', 'side_mid_um', 'mid_n', 'axis_um', 'in_calb2', 'default_region', 'dog_mad', 'shell', 'fold']
    P = base_midline_side(P, row_, frames, pz)
    Pw = P.loc[wide & (P.shell > CAND_MIN_SHELL), keep_cols].copy()
    # GluR2 at each candidate: contrast of the GluR2 channel at the ribbon position, and
    # distance to the nearest GluR2 punctum (detected the same way as CtBP2)
    gl = None
    if 'GluR2' in stains:
        gl = rd(stains['GluR2']).astype(np.float32)
        gs, gf = shell_contrast(gl, Pw, pz, pxy, r_in=GLUR2_SHELL_UM[0], r_out=GLUR2_SHELL_UM[1], with_fold=True, core_um=GLUR2_CORE_UM)
        Pw['glur2_shell'] = gs; Pw['glur2_fold'] = gf
    Pw['pz'] = pz; Pw['pxy'] = pxy
    Pw.round(3).to_csv(os.path.join(out, f'{stem}_candidates.csv'), index=False)
    Pc = P.loc[cand, keep_cols]
    hist = []
    for nm in ('shell', 'fold'):
        x = np.log10(np.clip(Pc[nm].to_numpy(float), 1e-3, None)); x = x[np.isfinite(x)]
        cnt, ed = np.histogram(x, np.arange(-1, 3.0001, 0.05))
        hist.append(pd.DataFrame(dict(score=nm, log10_lo=ed[:-1].round(2), count=cnt)))
    pd.concat(hist).to_csv(os.path.join(out, f'{stem}_score_hist.csv'), index=False)
    K = punctum_volume(ct, P[P.kept].reset_index(drop=True), pz, pxy)
    K['score_cut'] = cut
    K['cut_clear'] = cinfo['clear']
    if gl is not None:
        G = detect_puncta(gl, pz, pxy); G = G[G.dog_mad > FLOOR_MAD].reset_index(drop=True)
        G['Z'] = G.z * pz; G['Y'] = G.y * pxy; G['X'] = G.x * pxy
        G['shell'] = shell_contrast(gl, G, pz, pxy)
        gcut = score_cut(G.shell); G = G[G.shell > gcut].copy()
        K = pair(K, G, pz, pxy)
        G.to_csv(os.path.join(out, f'{stem}_glur2.csv'), index=False)
    K['stem'] = stem
    K.to_csv(os.path.join(out, f'{stem}_ribbons.csv'), index=False)
    rows = []
    for _, n in N.iterrows():
        k = K[K.cell == n.cell]
        d = dict(stem=stem, cell=int(n.cell), calb2_rel=round(n.calb2_rel, 2), edge=bool(n.edge), row_end=bool(n.row_end),
                 gap_ok=bool(n.gap_ok), spacing_um=round(n.spacing_um, 2),
                 ribbons=len(k), below=int((k.height_um > 0).sum()), above=int((k.height_um <= 0).sum()),
                 control_spots=int((P.control_hit & (P.cell == n.cell)).sum()),
                 Yc=n.Yc, Xc=n.Xc, Zc=n.Zc)
        km = P[P.kept & (P.cell == n.cell)]
        d.update(mid_pos=int((km.side_mid_um > 0).sum()), mid_neg=int((km.side_mid_um <= 0).sum()))
        d.update(side_pos=int((k.side_um > 0).sum()), side_neg=int((k.side_um <= 0).sum()),
                 side_ref_y=n.side_ref_y, side_ref_x=n.side_ref_x, side_is_pillar=bool(n.side_is_pillar))
        if row.get('pillar_side'):
            d.update(pillar=int((k.side_um > 0).sum()), modiolar=int((k.side_um <= 0).sum()),
                     pillar_below=int(((k.side_um > 0) & (k.height_um > 0)).sum()),
                     modiolar_below=int(((k.side_um <= 0) & (k.height_um > 0)).sum()))
        if 'paired' in k:
            d.update(paired=int(k.paired.sum()), unpaired=int((~k.paired).sum()))
        d['ribbon_vol_um3_median'] = float(k.vol_um3.median()) if len(k) else np.nan
        rows.append(d)
    C = pd.DataFrame(rows)
    C['use'] = ~C.edge & ~C.row_end & C.gap_ok
    C['pz'] = pz; C['pxy'] = pxy
    C['score_cut'] = cut; C['cut_clear'] = cinfo['clear']; C['valley_ratio'] = cinfo['valley_ratio']
    # this image's measured anatomy and the distances it set (um)
    C['nucleus_radius_um'] = ANATOMY.get('r_measured_um', np.nan); C['row_spacing_robust_um'] = ANATOMY.get('s_measured_um', np.nan)
    C['cell_base_um'] = ANATOMY.get('b_um', np.nan)
    C['distance_scale'] = ANATOMY.get('scale', 1.0); C['anatomy'] = ANATOMY.get('scale_note', 'measured' if MEASURE else 'reference')
    C['ribbon_top_um'], C['ribbon_bottom_um'] = RIBBON_HEIGHT_UM; C['ribbon_axis_um'] = RIBBON_AXIS_UM
    C.to_csv(fc, index=False)
    if crops_n:
        chans = {'CtBP2': ct, 'Calb2': rd(stains['Calb2'])}
        if gl is not None:
            chans['GluR2'] = gl
        export_crops(stem, chans, frames, N, C, pz, pxy, out, crops_n)
    qc_picture(ct, rd(stains['Calb2']), K, N, frames, pxy, os.path.join(out, f'{stem}_qc.png'), stem, row_['blobs'])
    full = C[C.use]
    print(f'{stem}: {len(C)} IHC ({len(full)} whole cells), ribbons per IHC '
          f'{full.ribbons.mean() if len(full) else float("nan"):.1f}  ({time.time()-t0:.0f} s)')
    try:
        h.close()
    except Exception:
        pass


def qc_picture(ct, calb2, K, N, frames, pxy, out, stem, blobs):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    mp = ct.max(0); cm = calb2.max(0).astype(np.float32)
    fig, ax = plt.subplots(1, 2, figsize=(16, 8.4))
    for a, im, nm in [(ax[0], mp, 'CtBP2'), (ax[1], cm, 'Calb2')]:
        lo, hi = np.percentile(im[::4, ::4], [1, 99.8]); a.imshow(np.clip((im - lo) / (hi - lo + 1e-9), 0, 1), cmap='gray')
        a.set_title(f'{stem}  {nm}', fontsize=8); a.axis('off')
    k = K[K.cell > 0]
    cols = plt.cm.tab20(np.asarray(k.cell) % 20)
    ax[0].scatter(k.x, k.y, s=10, facecolors='none', edgecolors=cols, lw=0.7)
    b = blobs[~blobs.ihc]
    ax[1].scatter(b.X / pxy, b.Y / pxy, s=4, c='m', alpha=0.5, lw=0)
    for _, n in N.iterrows():
        y, x = n.Yc / pxy, n.Xc / pxy
        ax[1].text(x, y, str(int(n.cell)), color='r' if (n.edge or n.row_end) else 'y', fontsize=8, ha='center', va='center')
        if frames and n.cell in frames:
            s = frames[n.cell][1]
            ax[1].arrow(x, y, s[2] * 4 / pxy, s[1] * 4 / pxy, color='c', width=0.3 / pxy, head_width=1.2 / pxy)
    fig.tight_layout(); fig.savefig(out, dpi=70); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stains', required=True); ap.add_argument('--raw', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--only', default=None); ap.add_argument('--redo', action='store_true')
    ap.add_argument('--crops', type=int, default=0, help='export this many whole cells per image for hand counting')
    ap.add_argument('--part', default='1/1', help='i/n: run every n-th image starting at i (for parallel windows)')
    ap.add_argument('--cache', default=None, help='folder for the large CtBP2 maxima caches (default: --out)')
    ap.add_argument('--measure-anatomy', action='store_true', help='scale cell distances from each image (nucleus radius, spacing, cell base)')
    ap.add_argument('--dump', default=None, help='write small binned DAPI/Calb2 volumes here')
    a = ap.parse_args()
    global MEASURE, DUMP_DIR
    MEASURE = a.measure_anatomy; DUMP_DIR = a.dump
    if DUMP_DIR:
        os.makedirs(DUMP_DIR, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    if a.cache:
        os.makedirs(a.cache, exist_ok=True)
    T = pd.read_csv(a.stains, dtype=str).fillna('')
    print(f'{len(T)} images in the stain table; outputs to {a.out}')
    if a.only:
        T = T[T.stem.str.contains(a.only, regex=False)]
    i_, n_ = [int(v) for v in a.part.split('/')]
    T = T.iloc[i_ - 1::n_]
    for _, r in T.iterrows():
        try:
            run_image(r, a.raw, a.out, a.redo, a.cache, a.crops)
        except Exception:
            print(f"{r['stem']}: failed"); traceback.print_exc()
        sys.stdout.flush()
    cs = [pd.read_csv(os.path.join(a.out, f)) for f in os.listdir(a.out) if f.endswith('_cells.csv')]
    if cs:
        pd.concat(cs).to_csv(os.path.join(a.out, 'ribbon_cells_all.csv'), index=False)


if __name__ == '__main__':
    main()
