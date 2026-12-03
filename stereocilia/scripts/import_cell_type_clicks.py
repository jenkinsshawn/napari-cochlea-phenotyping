r"""
import_cell_type_clicks.py

Reads the hand typing files (Webber Lab - Annotation\cell_types_v1\Results\<batch>__<rater>.csv), matches every click
to Harp's cell outline under it (the outlines shown on the page) and writes, per rater:
  <out>\cell_type_clicks.csv     every click with its field, outline (cell, 0 = no outline there), hand type and Harp's type
  <out>\cell_type_labels.csv     one row per outline that got clicks: the hand type (the most common if clicked twice)
  <out>\cell_type_agreement.csv  per field: clicks, clicks on no outline (cells Harp missed), and how often Harp's type
                                 matches the hand type, by type
Images marked damaged are left out. Only each rater's latest file per batch is read.

    python import_cell_type_clicks.py --results "...\cell_types_v1\Results" --key E:\Webber_confocal\annotations\cell_types_v1\key.csv --out E:\Webber_confocal\annotations\cell_types_v1
"""
import argparse, glob, os, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
HAND = {"IHC": "IHC", "O1": "OHC1", "O2": "OHC2", "O3": "OHC3", "HC?": "hair cell"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--key", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    key = pd.read_csv(a.key).set_index("code")
    last = {}
    for f in sorted(glob.glob(os.path.join(a.results, "*.csv"))):
        b, r = Path(f).stem.split("__"); r = re.sub(r"\s*\(\d+\)$", "", r)
        if (b, r) not in last or os.path.getmtime(f) > os.path.getmtime(last[(b, r)]): last[(b, r)] = f
    if not last: raise SystemExit("no results files in " + a.results)
    C, AG = [], []
    sys.path.insert(0, str(HERE))
    for (b, r), f in sorted(last.items()):
        x = pd.read_csv(f, dtype={"note": str, "type": str}); im = x[x.kind == "image"]; ck = x[x.kind == "click"].copy()
        for code, g in ck.groupby("code"):
            if (im[im.code == code].flag == 1).any(): continue
            k = key.loc[code]; os.environ["CONFOCAL_SETTINGS"] = k.settings
            import importlib, pipeline_settings as S; importlib.reload(S)
            lab = np.load(S.cell_labels_path(k.field)).astype(np.int32)
            ty = pd.read_csv(os.path.join(S.WORK, "cells", "types", k.field + "_types.csv"))[["cell", "row"]]
            g = g.assign(field=k.field, rater=r, hand=g.type.map(HAND))
            yy = np.clip(np.round(g.y.astype(float)).astype(int), 0, lab.shape[0] - 1); xx = np.clip(np.round(g.x.astype(float)).astype(int), 0, lab.shape[1] - 1)
            g["cell"] = lab[yy, xx]; g = g.merge(ty.rename(columns={"row": "harp"}), on="cell", how="left"); g.loc[g.cell == 0, "harp"] = "no outline"
            C.append(g)
            on = g[g.cell > 0]; rec = dict(rater=r, field=k.field, clicks=len(g), clicks_without_outline=int((g.cell == 0).sum()),
                                          outlines_clicked_twice=int(on.cell.duplicated().sum()))
            for h in ["IHC", "OHC1", "OHC2", "OHC3"]:
                s = on[on.hand == h]; rec[f"{h}_clicked"] = len(s); rec[f"{h}_harp_same"] = round(float((s.harp == h).mean()), 3) if len(s) else np.nan
            AG.append(rec)
    C = pd.concat(C, ignore_index=True); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    C.to_csv(out / "cell_type_clicks.csv", index=False)
    L = (C[C.cell > 0].groupby(["rater", "field", "cell"]).hand.agg(lambda s: s.value_counts().index[0]).reset_index())
    L.to_csv(out / "cell_type_labels.csv", index=False)
    A = pd.DataFrame(AG); A.to_csv(out / "cell_type_agreement.csv", index=False); print(A.to_string(index=False))


if __name__ == "__main__":
    main()
