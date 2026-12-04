r"""Banner and icon for Harp: the fitted outer hair cell bundle curves (rows 1, 2 and 3) on the phalloidin image of a
control field, the rows turned to run across.

Each curve is Harp's own V fit (stereocilia\scripts\bundle_trace.fit_bowl on the cell's outline, the fit behind span,
bend depth and opening angle in ohc_bundles_v2_cells.csv), drawn only for cells whose fit is readable
(curve_q20 >= 0.55). These curves do not use the bundle detector masks, so masks that close the V into a ring
cannot show up here. An outer hair cell (any row) without a readable fit counts as a gap. The script looks at every
control field given and every window along the rows, uses the window with the fewest gaps and the most curves, and
prints what it chose.

Run from this folder (needs the work drive and the scripts folder next to this repo folder):
    python make_banner.py [--work E:\Webber_confocal\work_ihc_log_2026-11-14] [--fields "AR524 Ocm, Calb2 Phall P1 60X BASE;..."]
Writes harp_banner.png and harp_icon.png here and in ..\src\napari_cochlea_phenotyping\resources.
"""
import argparse, os, shutil, sys
import numpy as np, pandas as pd
from scipy import ndimage as ndi
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from skimage.draw import line

OUT = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(OUT)), "stereocilia", "scripts")
sys.path.insert(0, SCRIPTS)
import bundle_trace as bt

CONTROLS = ["AR524 Ocm, Calb2 Phall P1 60X BASE", "AR524 Ocm, Calb2 Phall P1 60X MIDDLE", "AR524 Ocm, Calb2 Phall P1 60X APEX",
            "AR1064 Ocm Calb2 Phall P1 60X BASE", "AR1064 Ocm Calb2 Phall P1 60X MIDDLE", "AR1064 Ocm Calb2 Phall P1 60X APEX",
            "AR1064 Ocm Calb2 Phall P1 60X APEX (2)"]
RESULTS = r"C:\Users\sje66200\OneDrive - Creighton University\Projects\02_webber_lab\02_confocal\04_analysis\02_hair_cell_phenotypes_smad3_beta_catenin\results"
ap = argparse.ArgumentParser()
ap.add_argument("--work", default=r"E:\Webber_confocal\work_ihc_log_2026-11-14", help="work folder with paint_stacks (picture)")
ap.add_argument("--cells", default=os.path.join(RESULTS, "ohc_bundles_v2_cells.csv"))
ap.add_argument("--fields", default=";".join(CONTROLS), help="fields to choose from, separated by ;")
a = ap.parse_args()
RES = os.path.join(os.path.dirname(OUT), "src", "napari_cochlea_phenotyping", "resources")
COL = {"OHC1": (0.25, 0.95, 0.80), "OHC2": (1.0, 0.80, 0.25), "OHC3": (1.0, 0.45, 0.85)}
V = pd.read_csv(a.cells)
V = V[V.row.isin(list(COL))].copy()
V["ok"] = (V.status == "fitted") & (V.readable.astype(str) == "True")


def windows(field):
    """Best window of one field from the table alone: (gaps, -curves, start, width, angle, centre, height)."""
    t = V[V.field == field]
    if t.ok.sum() < 8: return None
    c = t[t.row == "OHC1"][["x", "y"]].to_numpy(float); c0 = c.mean(0)
    u = np.linalg.svd(c - c0, full_matrices=False)[2][0]; u = u if u[0] >= 0 else -u
    s = (t[["x", "y"]].to_numpy(float) - c0) @ u
    width = min(12.5 * np.median(np.diff(np.sort(s[(t.row == "OHC1").to_numpy()]))), np.ptp(s) + 1)   # about 12 cells
    best = None
    for s0 in np.arange(s.min(), s.max() - width + 2, 4):
        inw = (s >= s0) & (s < s0 + width)
        key = (int((inw & ~t.ok.to_numpy()).sum()), -int((inw & t.ok.to_numpy()).sum()))
        if best is None or key < best[0]: best = (key, s0)
    return best[0][0], best[0][1], best[1], width, u, c0


cands = []
for f in [x.strip() for x in a.fields.split(";") if x.strip()]:
    w = windows(f)
    if w: cands.append((w[0], w[1], f) + w[2:]); print(f"{f}: best window {w[0]} gaps, {-w[1]} curves")
gaps, neg, field, s0, width, u, c0 = sorted(cands, key=lambda r: (r[0], r[1]))[0]
print(f"chosen: {field} ({gaps} gaps, {-neg} curves in view)")

pz = np.load(os.path.join(a.work, "paint_stacks", field + ".npz")); off = pz["offsets_um"]; sel = (off >= 0.3) & (off <= 6.0)
top = pz["phal"][sel].astype(np.float32).max(axis=0); lo, hi = np.percentile(top, [1, 99.7]); top = np.clip((top - lo) / (hi - lo), 0, 1) ** 1.6
rgb = np.repeat(top[..., None], 3, axis=2) * 0.75
F = bt.field_maps_bowl(field)
import pipeline_settings as PS                       # outlines used by ohc_bundles_v2.py (split and stand-in parts)
_ol = os.path.join(PS.WORK, "ohc_bundle_outlines", field + ".npy")
if os.path.exists(_ol):
    F["lab"] = np.load(_ol)
t = V[(V.field == field) & V.ok]
s = (t[["x", "y"]].to_numpy(float) - c0) @ u
drawn = 0
for (_, c), si in zip(t.iterrows(), s):
    if not (s0 - 2 <= si <= s0 + width + 2): continue
    if not (F["lab"] == int(c.outline)).any(): continue    # outline not in this map (table from an older run)
    fit = bt.fit_bowl(F["I_bowl"], F["lab"], int(c.outline))
    if fit is None: continue
    P = np.round(fit["points"]).astype(int); m = np.zeros(top.shape, bool)
    for (x1, y1), (x2, y2) in zip(P[:-1], P[1:]):
        rr, cc = line(y1, x1, y2, x2); k = (rr >= 0) & (rr < m.shape[0]) & (cc >= 0) & (cc < m.shape[1]); m[rr[k], cc[k]] = True
    m = ndi.binary_dilation(m, iterations=1)
    rgb[m] = COL[c.row]; drawn += 1
ang = np.degrees(np.arctan2(u[1], u[0]))
rot = np.stack([ndi.rotate(rgb[..., k], ang, reshape=True, order=1) for k in range(3)], axis=-1)
# window in rotated coordinates: rotate the window centre the same way
H0, W0 = top.shape; th = np.radians(ang)
R = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
ctr_in = np.array([W0 / 2, H0 / 2]); ctr_out = np.array([rot.shape[1] / 2, rot.shape[0] / 2])
mid = c0 + u * (s0 + width / 2)
q = R @ (mid - ctr_in) + ctr_out                      # x, y of the window centre in the rotated picture
hv = V[V.field == field][["x", "y"]].to_numpy(float); hq = (R @ (hv - ctr_in).T).T + ctr_out
H = int(np.ptp(hq[:, 1]) + 2 * 0.15 * width); Wd = int(width)
y0 = int(max(np.mean(hq[:, 1]) - H / 2, 0)); x0 = int(max(q[0] - Wd / 2, 0))
crop = rot[y0:y0 + H, x0:x0 + Wd]
print(f"{drawn} curves drawn; banner {crop.shape[1]} x {crop.shape[0]} px")
fig, ax = plt.subplots(figsize=(crop.shape[1] / 100, crop.shape[0] / 100), dpi=200); ax.imshow(np.clip(crop, 0, 1), interpolation="lanczos"); ax.axis("off")
fig.subplots_adjust(0, 0, 1, 1); fig.savefig(os.path.join(OUT, "harp_banner.png"), facecolor="black"); plt.close(fig)
sq = min(crop.shape[:2]); ic = crop[:, crop.shape[1] // 2 - sq // 2: crop.shape[1] // 2 + sq // 2]
fig, ax = plt.subplots(figsize=(2, 2), dpi=128); ax.imshow(np.clip(ic, 0, 1), interpolation="lanczos"); ax.axis("off")
fig.subplots_adjust(0, 0, 1, 1); fig.savefig(os.path.join(OUT, "harp_icon.png"), facecolor="black"); plt.close(fig)
if os.path.isdir(RES):
    for f in ("harp_banner.png", "harp_icon.png"):
        if os.path.exists(os.path.join(RES, f)) or f == "harp_banner.png":
            shutil.copy(os.path.join(OUT, f), os.path.join(RES, f))
print("written to", OUT, "and", RES)
