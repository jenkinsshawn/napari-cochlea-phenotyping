"""Stereocilia bundles segmented in 3D from the detector's voxel probabilities, with 3D measures and a confidence score.

Input (from pipeline_settings): WORK\\bundle_prob\\<field>.npz (prob: planes x Y x X, 0-255, planes at offsets_um of the
paint stack), WORK\\paint_stacks\\<field>.npz (phalloidin, offsets_um), WORK\\bundles_detector\\<field>_bundles.npy/.csv.
For each bundle, the voxels with probability >= P_MIN, at least TOP_LOW_UM above the cell surface, inside the bundle's
outline widened by GROW_UM, are joined in 3D and the largest connected piece is the bundle. Distances along the optical
axis are nominal plane steps x Z_SCALE (true distance).
Measures per bundle: volume_um3, surface_um2 (marching cubes), height_max_um, height_mean_um, footprint_um2,
length_um / width_um / depth_um (extent along the bundle's three principal axes: 4 SD), compactness (sphere surface of
the same volume / surface, 1 = sphere), solidity_3d (volume / convex hull volume), phalloidin_mean (relative to the
field's 99.9th percentile), confidence (mean detector probability in the bundle, 0-1), pieces_3d (connected pieces
before the largest was kept).
Output: RESULTS\\bundle_3d_cells.csv.   Run (imaging env, scripts folder):  python bundle_3d.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_settings as S
import glob
import numpy as np, pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull
from skimage.measure import marching_cubes, mesh_surface_area

PROB = os.path.join(S.WORK, "bundle_prob"); PAINT = os.path.join(S.WORK, "paint_stacks"); BUND = os.path.join(S.WORK, "bundles_detector")
P_MIN = 0.5; TOP_LOW_UM = 0.3; GROW_UM = 0.5
ZS = float(getattr(S, "Z_SCALE", 1.0))


def field_bundles(fld, p_min=P_MIN):
    pr = np.load(os.path.join(PROB, fld + ".npz")); prob = pr["prob"].astype(np.float32) / 255.0
    pz = np.load(os.path.join(PAINT, fld + ".npz")); phal = pz["phal"].astype(np.float32); off = pz["offsets_um"]
    lab = np.load(os.path.join(BUND, fld + "_bundles.npy")); tab = pd.read_csv(os.path.join(BUND, fld + "_bundles.csv"))
    px = S.PX_UM; dz = abs(off[0] - off[1]) * ZS; ref = np.percentile(phal, 99.9)
    keep_planes = off >= TOP_LOW_UM; grow = int(round(GROW_UM / px)); rows = []
    for _, r in tab.iterrows():
        if "found" in r and not bool(r["found"]): continue
        m2 = lab == int(r.cell)
        if m2.sum() < 20: continue
        ys, xs = np.nonzero(m2); pad = grow + 2
        y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, m2.shape[0]); x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, m2.shape[1])
        foot = ndi.binary_dilation(m2[y0:y1, x0:x1], iterations=grow)
        p = prob[:, y0:y1, x0:x1]; v = (p >= p_min) & foot[None] & keep_planes[:, None, None]
        cc, n = ndi.label(v, structure=np.ones((3, 3, 3)))
        o = dict(field=fld, cell=int(r.cell), row=r.row, pieces_3d=int(n))
        if n == 0: rows.append(o); continue
        sizes = ndi.sum(v, cc, range(1, n + 1)); bv = cc == (1 + int(np.argmax(sizes)))
        zz, yy, xx = np.nonzero(bv); hz = off[zz] * ZS
        o.update(volume_um3=float(bv.sum() * px * px * dz), height_max_um=float(hz.max()), height_mean_um=float(hz.mean()),
                 footprint_um2=float(bv.any(axis=0).sum() * px * px), confidence=float(p[bv].mean()),
                 phalloidin_mean=float(phal[:, y0:y1, x0:x1][bv].mean() / ref))
        pts = np.c_[xx * px, yy * px, hz]
        if len(pts) >= 10:
            ev = np.sort(np.linalg.eigvalsh(np.cov(pts.T)))[::-1]; ext = 4 * np.sqrt(np.maximum(ev, 0))
            o.update(length_um=float(ext[0]), width_um=float(ext[1]), depth_um=float(ext[2]))
            try:
                vv = np.pad(bv, 1).astype(np.float32); verts, faces, _, _ = marching_cubes(vv, 0.5, spacing=(dz, px, px))
                sa = mesh_surface_area(verts, faces); o["surface_um2"] = float(sa)
                o["compactness"] = float(np.pi ** (1 / 3) * (6 * o["volume_um3"]) ** (2 / 3) / sa) if sa > 0 else np.nan
            except Exception: pass
            try:
                hull = ConvexHull(pts + np.random.default_rng(0).normal(0, 1e-6, pts.shape)); o["solidity_3d"] = float(o["volume_um3"] / hull.volume) if hull.volume > 0 else np.nan
            except Exception: pass
        rows.append(o)
    return rows


def main(fields=None):
    if fields is None:
        fields = [os.path.basename(f)[:-12] for f in sorted(glob.glob(os.path.join(BUND, "*_bundles.npy")))]
    allrows = []
    for f in fields:
        if not (os.path.exists(os.path.join(PROB, f + ".npz")) and os.path.exists(os.path.join(PAINT, f + ".npz"))): print(f"{f}: skipped"); continue
        rr = field_bundles(f); allrows += rr; print(f"{f}: {len(rr)} bundles", flush=True)
    out = pd.DataFrame(allrows); out.to_csv(os.path.join(S.RESULTS, "bundle_3d_cells.csv"), index=False); print("wrote", len(out)); return out


if __name__ == "__main__":
    main(sys.argv[1:] or None)
