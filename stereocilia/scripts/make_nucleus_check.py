"""Items for the blind check of hair cell nucleus outlines (check_nuclei.py).

Picks N_PER nuclei of each hair cell type (inner hair cells and outer rows 1-3, hair_cell_nuclei_cells.csv) from
undamaged fields, at most PER_FIELD per field and type, at random (fixed seed). Each item shows the DAPI of one nucleus
from above (its widest plane) and from the side, 12 um wide and 12 um high, with the automatic outline in cyan.
Writes ANNOTATIONS\nucleus_check\items.npz (images) and key.csv (item, field, label, cell type).
Run (imaging env, scripts folder):  python make_nucleus_check.py      (reads the DAPI of up to 12 fields, a few minutes)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_settings as S
import numpy as np, pandas as pd
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries
import nuclei_cellpose as NC

DIR = os.path.join(S.ANNOTATIONS, "nucleus_check"); N_PER, PER_FIELD, MAX_FIELDS, HALF_UM = 10, 2, 12, 6.0


def panel(P, L, lab, half):
    zz, yy, xx = np.nonzero(L == lab); zc, yc, xc = int(np.median(zz)), int(np.median(yy)), int(np.median(xx))
    zw = np.bincount(zz).argmax()
    ny, nx = L.shape[1:]; yc = min(max(yc, half), ny - half); xc = min(max(xc, half), nx - half)   # crops stay inside the image
    y0, y1, x0, x1 = yc - half, yc + half, xc - half, xc + half
    hz = int(round(HALF_UM / (0.6 * S.Z_SCALE))); z0, z1 = max(zc - hz, 0), min(zc + hz, L.shape[0])
    top = P[zw, y0:y1, x0:x1]; tm = L[zw, y0:y1, x0:x1] == lab
    side = P[z0:z1, int(np.median(yy)), x0:x1]; sm = L[z0:z1, int(np.median(yy)), x0:x1] == lab
    lo, hi = np.percentile(top, [1, 99.8]); sc = lambda a: np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    def rgb(a, m):
        im = np.repeat(sc(a)[..., None], 3, axis=2); b = find_boundaries(m, mode="outer"); im[b] = [0, 1, 1]; return im
    side = ndi.zoom(rgb(side, sm), (0.6 * S.Z_SCALE / 0.2166, 1, 1), order=0)   # equal scale in height and width
    t = rgb(top, tm); H = max(t.shape[0], side.shape[0]); pad = lambda a: np.pad(a, ((0, H - a.shape[0]), (0, 4), (0, 0)))
    return np.concatenate([pad(t), pad(side)], axis=1)


def main():
    rng = np.random.default_rng(20261117); os.makedirs(DIR, exist_ok=True)
    C = pd.read_csv(os.path.join(S.RESULTS, "hair_cell_nuclei_cells.csv"))
    bad = set(getattr(S, "DAMAGED", {})); C = C[~C.field.isin(bad)]
    flds = rng.permutation(C.field.unique())[:MAX_FIELDS]; C = C[C.field.isin(flds)]
    per = [g.sample(min(PER_FIELD, len(g)), random_state=1) for _, g in C.groupby(["cell_type", "field"])]
    per = pd.concat(per); pick = pd.concat([g.sample(min(N_PER, len(g)), random_state=2) for _, g in per.groupby("cell_type")])
    pick = pick.sample(frac=1, random_state=3).reset_index(drop=True); imgs = []; half = int(round(HALF_UM / 0.2166))
    for f, g in pick.groupby("field"):
        P = NC.flattened_planes(f); L = np.load(os.path.join(S.WORK, "nuclei_v3_gpu", f + "_nuclei.npz"))["labels"]
        for i, r in g.iterrows(): imgs.append((i, panel(P, L, int(r.label), half)))
    imgs = [im for _, im in sorted(imgs, key=lambda t: t[0])]
    H = max(i.shape[0] for i in imgs); W = max(i.shape[1] for i in imgs)
    arr = np.stack([np.pad(i, ((0, H - i.shape[0]), (0, W - i.shape[1]), (0, 0))) for i in imgs]).astype(np.float32)
    np.savez_compressed(os.path.join(DIR, "items.npz"), images=arr)
    pick.assign(item=np.arange(1, len(pick) + 1))[["item", "field", "label", "cell_type"]].to_csv(os.path.join(DIR, "key.csv"), index=False)
    print(f"nucleus check: {len(pick)} items", pick.cell_type.value_counts().to_dict())


if __name__ == "__main__":
    main()
