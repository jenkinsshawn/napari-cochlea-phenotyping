r"""
import_paint_results.py

Turns the browser painting files (Webber Lab - Annotation\bundle_paint_v1\Results\<batch>__<rater>.csv) into stroke
files in the same form as paint_bundles.py writes (idx = plane, y, x; val 1 = bundle, 2 = not bundle; heights_um), one
folder per painter: E:\Webber_confocal\annotations\bundle_strokes_<rater>\<field>_strokes.npz. Tiles marked damaged are
left out. Where two overlapping tiles disagree on a pixel, the pixel is left out. Also writes paint_summary.csv (per
field and painter: tiles done, minutes, bundle and not-bundle pixels).

    python import_paint_results.py --results "...\bundle_paint_v1\Results" --key E:\Webber_confocal\annotations\bundle_paint_v1\key.csv --out <folder>
"""
import argparse, glob, os, re
from pathlib import Path
import numpy as np
import pandas as pd

HEIGHTS = np.round(np.arange(6.0, -1.81, -0.3), 2)     # paint_stacks planes, top to bottom


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--key", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    key = pd.read_csv(a.key).set_index("code")
    fs = sorted(glob.glob(os.path.join(a.results, "*.csv")))
    if not fs:
        raise SystemExit("no results files in " + a.results)
    # the latest save of a batch holds all of its paint; keep rows from each rater's last file per batch only
    last = {}
    for f in fs:
        b, r = Path(f).stem.split("__"); r = re.sub(r"\s*\(\d+\)$", "", r)
        last[(b, r)] = f if (b, r) not in last or os.path.getmtime(f) > os.path.getmtime(last[(b, r)]) else last[(b, r)]
    summ = []
    for (b, r), f in sorted(last.items()):
        x = pd.read_csv(f, dtype={"note": str}); tl = x[x.kind == "tile"]; pt = x[x.kind == "paint"].copy()
        pt = pt[~pt.code.isin(tl.code[tl.flag == 1])]
        for c in ["height_um", "y", "x0", "x1", "value"]:
            pt[c] = pd.to_numeric(pt[c])
        for field, g in pt.groupby(pt.code.map(key.field)):
            vox = {}
            for row in g.itertuples():
                k = key.loc[row.code]; plane = int(np.argmin(np.abs(HEIGHTS - row.height_um)))
                for xx in range(int(row.x0), int(row.x1) + 1):
                    v = (plane, int(row.y + k.y0), int(xx + k.x0))
                    vox[v] = row.value if vox.get(v, row.value) == row.value else -1
            vv = [(v, val) for v, val in vox.items() if val > 0]
            idx = np.array([v for v, _ in vv], dtype=np.int16).T.reshape(3, -1)
            val = np.array([val for _, val in vv], dtype=np.uint8)
            od = Path(a.out) / f"bundle_strokes_{r}"; od.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(od / f"{field}_strokes.npz", idx=idx, val=val, heights_um=HEIGHTS)
            summ.append(dict(batch=b, rater=r, field=field, tiles_done=int(tl.done.sum()), tiles_damaged=int(tl.flag.sum()),
                             minutes=round(tl.seconds.sum() / 60, 1), bundle_px=int((val == 1).sum()),
                             not_bundle_px=int((val == 2).sum()), conflicting_px=int(sum(v == -1 for v in vox.values()))))
    s = pd.DataFrame(summ); s.to_csv(Path(a.out) / "paint_summary.csv", index=False); print(s.to_string(index=False))


if __name__ == "__main__":
    main()
