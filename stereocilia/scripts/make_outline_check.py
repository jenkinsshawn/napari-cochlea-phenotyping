"""Blind check of inner hair cell bundle outlines: the detector outline against the height-based outline.

Height-based outline: brightest phalloidin 3.0 to 4.5 um above the cell surface, inside the area nearest each inner
hair cell (within 6 um), above 35% of the way from that area's background (20th percentile) to its peak (99.5th);
pieces under 0.3 um2 and pieces lying mostly more than 5 um from every inner hair cell are dropped.
Each item shows the same picture twice (brightest phalloidin 0.3 to 6 um above the surface), one outline on each side,
sides in random order. Four items are shown again later with the sides swapped.
Output: ANNOTATIONS\ihc_outline_check\items.npz (pictures) and key.csv (which method is on the left).
Run (imaging env, scripts folder):  python make_outline_check.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_settings as S
import numpy as np, pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

OUT = os.path.join(S.ANNOTATIONS, "ihc_outline_check"); PX = S.PX_UM
N_PER_GROUP, N_REPEAT, HALF_UM, UP = 14, 4, 10.0, 3


def ihc_centers(fld):
    ty = pd.read_csv(os.path.join(S.WORK, "cells", "types", fld + "_types.csv")); ty = ty[ty.row == "IHC"]
    ty = ty.assign(k=np.where(ty.inner_cell_id > 0, ty.inner_cell_id, -ty.cell))
    return ty.groupby("k").agg(y=("y", "mean"), x=("x", "mean"), cells=("cell", lambda s: list(s))).reset_index()


def height_outlines(fld, lo_um=3.0, hi_um=4.5, frac=0.35, band_um=6.0, stray_um=5.0):
    pz = np.load(os.path.join(S.WORK, "paint_stacks", fld + ".npz")); off = pz["offsets_um"]; phal = pz["phal"].astype(np.float32)
    proj = phal[(off >= lo_um) & (off <= hi_um)].max(axis=0); C = ihc_centers(fld)
    yy, xx = np.mgrid[:proj.shape[0], :proj.shape[1]]
    d, i = cKDTree(C[["y", "x"]].values).query(np.c_[yy.ravel(), xx.ravel()]); d = d.reshape(proj.shape) * PX; i = i.reshape(proj.shape)
    out = np.zeros(proj.shape, np.int32)
    for j in range(len(C)):
        reg = (i == j) & (d <= band_um)
        if reg.sum() < 50: continue
        v = proj[reg]; bg = np.percentile(v, 20); pk = np.percentile(v, 99.5); b = reg & (proj >= bg + frac * (pk - bg))
        lb, n = ndi.label(b)
        for k in range(1, n + 1):
            pc = lb == k
            if pc.sum() * PX * PX >= 0.3 and np.median(d[pc]) <= stray_um: out[pc] = j + 1
    return out, C


def view(fld):
    pz = np.load(os.path.join(S.WORK, "paint_stacks", fld + ".npz")); off = pz["offsets_um"]
    top = pz["phal"][(off >= 0.3) & (off <= 6.0)].astype(np.float32).max(axis=0)
    lo, hi = np.percentile(top, [1, 99.8]); return np.clip((top - lo) / (hi - lo), 0, 1)


def panel(img, mask, cy, cx):
    H = int(HALF_UM / PX); h, w = img.shape
    y0, x0 = min(max(cy - H, 0), h - 2 * H), min(max(cx - H, 0), w - 2 * H)
    im = np.kron(img[y0:y0 + 2 * H, x0:x0 + 2 * H], np.ones((UP, UP)))
    m = np.kron(mask[y0:y0 + 2 * H, x0:x0 + 2 * H].astype(np.uint8), np.ones((UP, UP), np.uint8)).astype(bool)
    edge = m & ~ndi.binary_erosion(m, iterations=2)
    rgb = np.dstack([im] * 3); rgb[edge] = (0.2, 1.0, 1.0)
    return (rgb * 255).astype(np.uint8)


def main():
    os.makedirs(OUT, exist_ok=True)
    ft = pd.read_csv(os.path.join(S.RESULTS, "feature_table_fields.csv")); ft["damaged"] = ft.damaged.fillna(False).astype(bool)
    trained = {f[:-12] for f in os.listdir(os.path.join(S.ANNOTATIONS, "bundle_strokes")) if f.endswith("_strokes.npz")}
    ft = ft[~ft.damaged & ft.group.notna() & ~ft.field.isin(trained)]
    rng = np.random.default_rng(20261117); cand = []
    for _, r in ft.iterrows():
        C = ihc_centers(r.field)
        for j, c in C.iterrows(): cand.append(dict(field=r.field, group=r.group, turn=r.turn, j=j, y=c.y, x=c.x, cells=c.cells))
    cand = pd.DataFrame(cand); pick = []
    for g, d in cand.groupby("group"): pick.append(d.iloc[rng.choice(len(d), size=min(N_PER_GROUP, len(d)), replace=False)])
    pick = pd.concat(pick).sample(frac=1, random_state=1).reset_index(drop=True)
    cache, imgs, key = {}, [], []
    for _, r in pick.iterrows():
        if r.field not in cache:
            lab = np.load(os.path.join(S.WORK, "bundles_detector", r.field + "_bundles.npy")); ho, _ = height_outlines(r.field); cache[r.field] = (lab, ho, view(r.field))
        lab, ho, img = cache[r.field]
        det = np.isin(lab, r.cells); hb = ho == (r.j + 1)
        pts = np.argwhere(det | hb); cy, cx = (pts.mean(0).astype(int) if len(pts) else (int(r.y), int(r.x)))
        a, b = panel(img, det, cy, cx), panel(img, hb, cy, cx)
        left = "detector" if rng.random() < 0.5 else "height-based"
        L, Rr = (a, b) if left == "detector" else (b, a)
        gap = np.full((L.shape[0], 12, 3), 255, np.uint8); imgs.append(np.concatenate([L, gap, Rr], axis=1))
        key.append(dict(item=len(key) + 1, field=r.field, group=r.group, turn=r.turn, inner_hair_cell=int(r.j), left=left,
                        detector_found=bool(det.any()), height_found=bool(hb.any()), repeat_of=np.nan))
    for k in rng.choice(len(key), size=N_REPEAT, replace=False):        # repeats with the sides swapped
        im = imgs[k]; w = (im.shape[1] - 12) // 2; imgs.append(np.concatenate([im[:, w + 12:], im[:, w:w + 12], im[:, :w]], axis=1))
        kk = dict(key[k]); kk.update(item=len(key) + 1, left="height-based" if key[k]["left"] == "detector" else "detector", repeat_of=key[k]["item"]); key.append(kk)
    np.savez_compressed(os.path.join(OUT, "items.npz"), images=np.stack(imgs))
    pd.DataFrame(key).to_csv(os.path.join(OUT, "key.csv"), index=False)
    print(len(key), "items written to", OUT)


if __name__ == "__main__":
    main()
