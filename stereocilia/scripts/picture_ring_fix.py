"""Outer hair cell bundle outlines before and after the rim below the bundle is removed (measure_bundles.open_ring),
on the bundles marked as rings in annotations\\bundle_strokes\\ring_bundles.csv. Writes RESULTS/ring_fix_examples.png."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from skimage.segmentation import find_boundaries
import pipeline_settings as S
import measure_bundles as mb

mb.USE_DETECTOR = True
rings = pd.read_csv(r"E:\Webber_confocal\annotations\bundle_strokes\ring_bundles.csv")
fields = rings.field.value_counts().index[:3]
panels = []
for f in fields:
    res = {}
    for cut in (0.0, mb.RING_OPEN_UM):
        mb.RING_OPEN_UM_SAVE = mb.RING_OPEN_UM; mb.RING_OPEN_UM = cut
        b, out, layer, hair_lab, info = mb.measure_field(f); res[cut] = out
        mb.RING_OPEN_UM = mb.RING_OPEN_UM_SAVE
    for _, r in rings[rings.field == f].head(4).iterrows():
        y, x = int(r.y), int(r.x); h = 40
        sl = (slice(max(y - h, 0), y + h), slice(max(x - h, 0), x + h))
        panels.append((f, r.cell, layer[sl], res[0.0][sl] == r.cell, res[mb.RING_OPEN_UM][sl] == r.cell))
n = len(panels); cols = 4; rws = int(np.ceil(n / cols))
fig, axs = plt.subplots(rws, cols, figsize=(cols * 2.2, rws * 2.2))
for ax in np.ravel(axs): ax.axis("off")
for ax, (f, c, im, a, bb) in zip(np.ravel(axs), panels):
    lo, hi = np.percentile(im, [1, 99.7]); rgb = np.dstack([np.clip((im - lo) / (hi - lo + 1e-9), 0, 1)] * 3)
    rgb[find_boundaries(a, mode="inner")] = [1.0, 0.25, 0.25]
    rgb[find_boundaries(bb, mode="inner")] = [0.2, 0.9, 1.0]
    ax.imshow(rgb); ax.set_title(f"{f.split()[0]} {f.split()[-1]} cell {c}", fontsize=6)
fig.tight_layout(); fig.savefig(os.path.join(S.RESULTS, "ring_fix_examples.png"), dpi=200)
print("saved", n)
