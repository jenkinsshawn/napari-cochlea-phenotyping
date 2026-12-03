"""How often outer hair cell bundle masks close into a ring (the two arms of the V joined around a hole).

Reads the bundle detector's saved masks (WORK\\bundles_detector\\<field>_bundles.npy and _bundles.csv) and, for every
outer hair cell bundle, measures the hole it encloses:
  closed         the mask itself encloses a hole of at least MIN_HOLE_UM2
  nearly_closed  not closed, but a 1-pixel closing (a gap of about 2 pixels between the arm tips) makes such a hole
The V-shape measures (span, bend depth, opening angle, arm ratio) do not use these masks: they come from
bundle_trace.fit_bowl, an open curve fitted to the phalloidin image. Masks matter for bundle area, presence and the
pictures drawn from them.

Writes, to --out: bundle_rings_cells.csv (one row per bundle), bundle_rings_fields.csv (share per field and group) and
bundle_rings_examples.png (the closed bundles with the largest holes, each beside its mask).

Run from the scripts folder:
    python bundle_ring_check.py --settings <settings.py> --out <folder>
"""
import argparse, glob, os, sys

ap = argparse.ArgumentParser()
ap.add_argument("--settings", default=None)
ap.add_argument("--out", required=True)
ap.add_argument("--examples", type=int, default=40)
a = ap.parse_args()
if a.settings:
    os.environ["CONFOCAL_SETTINGS"] = os.path.abspath(a.settings)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import ndimage as ndi
import pipeline_settings as S

MIN_HOLE_UM2 = 0.05
OHC_ROWS = ("OHC1", "OHC2", "OHC3")
BUNDLES = os.path.join(S.WORK, "bundles_detector")
STACKS = os.path.join(S.WORK, "paint_stacks")


def hole_area(m, close_iter):
    mc = ndi.binary_closing(m, iterations=close_iter) if close_iter else m
    return int((ndi.binary_fill_holes(mc) & ~mc).sum())


def main():
    os.makedirs(a.out, exist_ok=True)
    px2 = S.PX_UM ** 2; rows = []; crops = []
    for p in sorted(glob.glob(os.path.join(BUNDLES, "*_bundles.npy"))):
        field = os.path.basename(p)[:-len("_bundles.npy")]
        tp = os.path.join(BUNDLES, field + "_bundles.csv")
        if not os.path.exists(tp):
            continue
        lab = np.load(p); tab = pd.read_csv(tp)
        if "row" not in tab or "cell" not in tab:
            continue
        objs = ndi.find_objects(lab)
        for r in tab[tab.row.isin(OHC_ROWS)].itertuples():
            c = int(r.cell)
            if c <= 0 or c > len(objs) or objs[c - 1] is None:
                continue
            sl = tuple(slice(max(s.start - 4, 0), s.stop + 4) for s in objs[c - 1])
            m = lab[sl] == c
            h0, h1 = hole_area(m, 0) * px2, hole_area(m, 1) * px2
            state = "closed" if h0 >= MIN_HOLE_UM2 else "nearly_closed" if h1 >= MIN_HOLE_UM2 else "open"
            rows.append(dict(field=field, group=S.group_of(field), row=r.row, cell=c, area_um2=round(m.sum() * px2, 3),
                             hole_um2=round(h0, 3), hole_after_closing_um2=round(h1, 3), state=state))
            if state == "closed":
                crops.append((h0, field, sl, c))
    C = pd.DataFrame(rows)
    C.to_csv(os.path.join(a.out, "bundle_rings_cells.csv"), index=False)
    if not len(C):
        print("no outer hair cell bundles found in", BUNDLES); return
    F = (C.assign(closed=C.state == "closed", nearly=C.state == "nearly_closed")
          .groupby(["group", "field"], dropna=False).agg(bundles=("cell", "size"), closed=("closed", "sum"), nearly_closed=("nearly", "sum")).reset_index())
    F["closed_share"] = (F.closed / F.bundles).round(3); F["nearly_closed_share"] = (F.nearly_closed / F.bundles).round(3)
    F.to_csv(os.path.join(a.out, "bundle_rings_fields.csv"), index=False)
    G = C.groupby(C.group.fillna("no group")).state.value_counts(normalize=True).unstack(fill_value=0).round(3)
    print(f"{len(C)} outer hair cell bundles in {C.field.nunique()} fields"); print(G.to_string())
    # examples: phalloidin top view (paint stack, 0.3-6 um above the surface) beside the mask
    crops = sorted(crops, key=lambda x: -x[0])[:a.examples]
    if crops:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        n = len(crops); cols = 8; rws = int(np.ceil(n / cols))
        fig, axs = plt.subplots(rws, cols * 2, figsize=(cols * 2 * 1.2, rws * 1.3)); axs = np.atleast_2d(axs)
        cache = {}
        for k, (h0, field, sl, c) in enumerate(crops):
            if field not in cache:
                sp = os.path.join(STACKS, field + ".npz")
                if os.path.exists(sp):
                    z = np.load(sp); off = z["offsets_um"]; sel = (off >= 0.3) & (off <= 6.0)
                    cache[field] = z["phal"][sel].astype(np.float32).max(0)
                else:
                    cache[field] = None
                lab_ = np.load(os.path.join(BUNDLES, field + "_bundles.npy")); cache[field + "_lab"] = lab_
            top = cache[field]; lab_ = cache[field + "_lab"]
            ax1, ax2 = axs[k // cols, 2 * (k % cols)], axs[k // cols, 2 * (k % cols) + 1]
            if top is not None:
                im = top[sl]; lo, hi = np.percentile(im, [1, 99.7]); ax1.imshow(np.clip((im - lo) / max(hi - lo, 1), 0, 1), cmap="gray")
            ax2.imshow(lab_[sl] == c, cmap="gray"); ax1.set_title(f"{field[:10]} {c}", fontsize=5); ax2.set_title(f"hole {h0:.2f} um2", fontsize=5)
        for ax in axs.ravel():
            ax.axis("off")
        fig.tight_layout(); fig.savefig(os.path.join(a.out, "bundle_rings_examples.png"), dpi=150); plt.close(fig)
    print("written to", a.out)


if __name__ == "__main__":
    main()
