"""Test of opening ring outlines of outer hair cell bundles by height.

For each field with painted strokes, the bundle outlines are made as in measure_bundles.py, keeping
the height above the plate of every outline pixel. For each cutoff, outline pixels lower than the
cutoff are removed only where the outline closes into a ring, and the largest piece is kept. The border rule
(measure_bundles.open_ring_border) instead removes low outline pixels on the cell's own outline edge. Scores:
share of outer hair cell outlines that close into a ring (0.3 um2 or more enclosed), share of red
stroke pixels inside the outline, and share of outline pixels more than 0.5 um from any red stroke
(bundles with a red stroke only). Writes RESULTS/ring_fix_check.csv.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import ndimage as ndi
import pipeline_settings as S
import measure_bundles as mb
mb.USE_DETECTOR = True
mb.RING_OPEN_UM = 0.0                 # outlines as detected; the cutoffs below are applied here

STROKES = os.path.join(S.ANNOTATIONS, "bundle_strokes") if hasattr(S, "ANNOTATIONS") else r"E:\Webber_confocal\annotations\bundle_strokes"
CUTS = [0.0, 0.9, 1.2, 1.5, 2.0]
BORDER_UM = [0.4, 0.8]                # border rule: band around the cell outline (about 1 and 2 blur widths)
kept = {}
_orig = mb.detector_layer
def _keep(field, cells, ids, px):
    r = _orig(field, cells, ids, px); kept["hz"] = r[1]; return r
mb.detector_layer = _keep


def smooth_outline(m, sigma=1.3):
    """As in bundle_phenotypes.py: holes filled, largest piece, edge smoothed."""
    m = ndi.binary_fill_holes(m); lab_, n = ndi.label(m)
    if n > 1: m = lab_ == (1 + int(np.argmax(ndi.sum(m, lab_, range(1, n + 1)))))
    return ndi.binary_fill_holes(ndi.gaussian_filter(m.astype(np.float32), sigma) > 0.5)


def ring_area(m, px):
    return (ndi.binary_fill_holes(ndi.binary_closing(m, iterations=3)).sum() - m.sum()) * px * px


def open_ring(m, hz, cut, px):
    if cut <= 0 or ring_area(m, px) < 0.3:
        return m
    hole = ndi.binary_fill_holes(ndi.binary_closing(m, iterations=3)) & ~m
    edge = ndi.binary_dilation(hole, iterations=3) & m            # outline pixels around the enclosed hole
    m2 = m & ~(edge & (hz < cut))
    lab, n = ndi.label(m2)
    if n == 0:
        return m
    return lab == (np.bincount(lab.ravel())[1:].argmax() + 1)


rows = []
for fn in sorted(f for f in os.listdir(STROKES) if f.endswith("_strokes.npz")):
    field = fn[:-len("_strokes.npz")]
    if not os.path.exists(os.path.join(mb.PROB, field + ".npz")):
        continue
    b, out, layer, hair_lab, info = mb.measure_field(field)
    hz = kept["hz"]; px = float(np.load(os.path.join(mb.FIELDS, field + ".npz"))["voxel_um"][2])
    s = np.load(os.path.join(STROKES, fn)); red = np.zeros(out.shape, bool)
    i = s["idx"]; red[i[1][s["val"] == 1], i[2][s["val"] == 1]] = True
    near_red = ndi.distance_transform_edt(~red) * px <= 0.5
    for _, c in b[b.found.astype(bool) & b.row.str.startswith("OHC")].iterrows():
        m0 = out == c.cell
        sl = ndi.find_objects(m0.astype(int))[0]
        sl = tuple(slice(max(0, q.start - 15), q.stop + 15) for q in sl)
        m0 = m0[sl]; h = hz[sl]; rd = red[sl] & (ndi.binary_dilation(m0, iterations=20)); nr = near_red[sl]
        cl = hair_lab[sl] == c.cell
        rules = [("height", cut) for cut in CUTS] + [("border", b_um) for b_um in BORDER_UM]
        for rule, cut in rules:
            m = open_ring(m0, h, cut, px) if rule == "height" else mb.open_ring_border(m0, h, cl, px, band_um=cut)
            ms = smooth_outline(m)
            rows.append(dict(field=field, cell=c.cell, row=c.row, rule=rule, cut=cut, ring=ring_area(m, px) >= 0.3,
                             area_um2=m.sum() * px * px, red_px=int(rd.sum()),
                             red_inside=float((rd & m).sum() / rd.sum()) if rd.sum() else np.nan,
                             far_share=float((m & ~nr).sum() / m.sum()) if rd.sum() else np.nan,
                             area_smooth_um2=ms.sum() * px * px,
                             red_inside_smooth=float((rd & ms).sum() / rd.sum()) if rd.sum() else np.nan,
                             far_share_smooth=float((ms & ~nr).sum() / ms.sum()) if rd.sum() else np.nan))
    print(field, len(b), flush=True)

d = pd.DataFrame(rows); d.to_csv(os.path.join(S.RESULTS, "ring_fix_check.csv"), index=False)
st = d[d.red_px > 20]
print(d.groupby(["rule", "cut"]).agg(ring=("ring", "mean"), area=("area_um2", "median")).round(3).to_string())
print(st.groupby(["rule", "cut"]).agg(n=("cell", "size"), red_inside=("red_inside", "mean"), far=("far_share", "mean"),
      area_smooth=("area_smooth_um2", "median"), red_inside_smooth=("red_inside_smooth", "mean"), far_smooth=("far_share_smooth", "mean")).round(3).to_string())
