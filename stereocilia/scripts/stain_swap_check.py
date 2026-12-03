r"""stain_swap_check.py - is phalloidin on the channel Harp thinks it is?

Harp takes the stain on each colour channel from the file name and the lab's filter convention (Cy5 = phalloidin,
TRITC = Calb2). The files do not record which dye went on which channel, and now and then the two are swapped
(AR448 apex and AR717 middle, Dec 2026). A swap makes every later step measure the wrong stain without an error.

The check uses what each stain looks like. Phalloidin outlines the top of every cell, so its projection is a network
of closed, cell-sized loops (a honeycomb). Calb2 fills cell bodies and makes few such loops. For the two channels
labelled Phalloidin and Calb2, the script counts closed loops of 3-80 um2 (sizes in um from each field's own pixel
size) per 1000 um2. If the channel labelled Calb2 has more loops than the one labelled Phalloidin, the field is
flagged with the swap that fits. Nothing is changed automatically: a flagged field is fixed once in the settings
(STAINS_BY_FIELD) and rerun from the fields step.

    python stain_swap_check.py --work E:\Webber_confocal\work\fields --out <folder>
    (several --work folders may be given; reads only the <field>.npz files written by make_field_pictures.py)

Writes stain_swap_check.csv (one row per field) and prints the flagged fields with the settings line to add.
"""
import argparse, glob, os, sys
import numpy as np, pandas as pd
from scipy import ndimage as ndi
from skimage.filters import sato, threshold_otsu
from skimage.morphology import skeletonize, remove_small_objects

LOOP_UM2 = (3.0, 80.0)      # apical areas of hair cells and supporting cells, newborn to adult mouse
RIDGE_UM = (0.3, 0.6)       # cell-border line widths (phalloidin junction width about 0.4 um)
MARGIN = 1.5                # flag only when the Calb2-labelled channel has this many times the loops


def loops_per_1000um2(im, px):
    """Closed loops of cell size in the bright-line network of a projection (im: 2D, px: um per pixel)."""
    im = im.astype(np.float32)
    lo, hi = np.percentile(im, [1, 99.7]); im = np.clip((im - lo) / max(hi - lo, 1e-6), 0, 1)
    r = sato(im, sigmas=[s / px for s in RIDGE_UM], black_ridges=False)
    m = r > threshold_otsu(r[::4, ::4])
    m = remove_small_objects(m, max_size=max(4, int(round(2.0 / px))) - 1)   # drop specks under about 2 um of line
    sk = skeletonize(m)
    sk = ndi.binary_dilation(sk, iterations=1)
    holes, n = ndi.label(~sk)
    if n == 0:
        return 0.0, 0
    area = ndi.sum(np.ones_like(holes), holes, range(1, n + 1)) * px * px
    # loops touching the image edge are not closed
    edge = np.unique(np.r_[holes[0], holes[-1], holes[:, 0], holes[:, -1]])
    ok = (area >= LOOP_UM2[0]) & (area <= LOOP_UM2[1]) & ~np.isin(np.arange(1, n + 1), edge)
    total = im.size * px * px
    return float(ok.sum() / total * 1000.0), int(ok.sum())


def check_field(path):
    d = np.load(path, allow_pickle=False)
    stains = [str(s) for s in d["stains"]]; chans = [str(c) for c in d["channels"]]
    px = float(d["voxel_um"][2]); mp = d["maxproj"]
    row = dict(field=os.path.basename(path)[:-4], channels=";".join(chans), stains=";".join(stains), pixel_um=round(px, 4))
    if "Phalloidin" not in stains or "Calb2" not in stains:
        row.update(result="not checked (needs channels labelled Phalloidin and Calb2)"); return row
    ip, ic = stains.index("Phalloidin"), stains.index("Calb2")
    lp, np_ = loops_per_1000um2(mp[ip], px); lc, nc = loops_per_1000um2(mp[ic], px)
    row.update(phalloidin_channel=chans[ip], calb2_channel=chans[ic], loops_phalloidin=round(lp, 2),
               loops_calb2=round(lc, 2), loop_ratio=round(lp / max(lc, 1e-3), 2))
    if lc > MARGIN * max(lp, 1e-3):
        row.update(result="probably swapped",
                   fix=f'"{row["field"]}": {{"{chans[ip]}": "Calb2", "{chans[ic]}": "Phalloidin"}}')
    elif lp > MARGIN * max(lc, 1e-3):
        row.update(result="as labelled")
    else:
        row.update(result="unclear: look at the field picture")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", action="append", required=True, help="folder with <field>.npz (WORK\\fields); repeatable")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for w in a.work:
        for p in sorted(glob.glob(os.path.join(w, "*.npz"))):
            try:
                r = check_field(p); r["work"] = w
            except Exception as e:
                r = dict(field=os.path.basename(p)[:-4], work=w, result=f"error: {e}")
            rows.append(r); print(f'{r["field"]}: {r["result"]}', flush=True)
    t = pd.DataFrame(rows); t.to_csv(os.path.join(a.out, "stain_swap_check.csv"), index=False)
    sw = t[t.result == "probably swapped"]
    print(f"\n{len(t)} fields; {len(sw)} probably swapped; {int(t.result.str.startswith('unclear').sum())} unclear")
    if len(sw):
        print("Add to STAINS_BY_FIELD in the settings, then rerun from the fields step:")
        for f in sw.fix:
            print("   ", f)


if __name__ == "__main__":
    sys.exit(main())
