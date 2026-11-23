"""Import of hair cells from another tool: label images of synthetic fields with known spacing and orientation."""
import os, sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
skimage = pytest.importorskip("skimage")
from skimage.draw import disk

PX = 0.108
ROWS = (("IHC", 0.0, 9.5), ("OHC1", 20.0, 8.7), ("OHC2", 29.0, 8.7), ("OHC3", 38.0, 8.7))   # row, across (um), spacing (um)


def synthetic_field(rng, spread_deg):
    lab = np.zeros((600, 1000), np.int32); rows, k = [], 0
    for row, across, spacing in ROWS:
        for a in np.arange(5, 100, spacing):
            y_um = 8 + across + 0.002 * (a - 50) ** 2 + rng.normal(0, 0.3)       # gently curved rows
            x_um = a + rng.normal(0, 0.3)
            k += 1; rr, cc = disk((y_um / PX, x_um / PX), 3.0 / PX, shape=lab.shape); lab[rr, cc] = k
            # bundle toward the outer rows (+y in the image), scattered by spread_deg
            rows.append(dict(cell=k, row=row, direction_deg=90 + rng.normal(0, spread_deg) if row != "IHC" else np.nan))
    return lab, pd.DataFrame(rows)


def test_import_from_label_images(tmp_path):
    import import_outlines
    rng = np.random.default_rng(3)
    lab_dir = tmp_path / "labels"; lab_dir.mkdir(); tables, groups = [], []
    for g, spread in (("control", 8), ("mutant", 35)):
        for m in range(3):
            mouse = f"{g[0].upper()}{m}"
            lab, t = synthetic_field(rng, spread)
            np.save(lab_dir / f"{mouse}_apex.npy", lab)
            tables.append(t.assign(field=f"{mouse}_apex")); groups.append(dict(mouse=mouse, group=g))
    pd.concat(tables).to_csv(tmp_path / "rows.csv", index=False)
    pd.DataFrame(groups).to_csv(tmp_path / "groups.csv", index=False)
    out = tmp_path / "out"
    import_outlines.main(["--labels", str(lab_dir), "--rows", str(tmp_path / "rows.csv"), "--pixel-um", str(PX),
                          "--groups", str(tmp_path / "groups.csv"), "--out", str(out)])
    F = pd.read_csv(out / "spatial" / "fields_spatial.csv")
    assert len(F) == 6
    assert np.allclose(F.OHC1_spacing_median_um, 8.7, atol=0.3) and np.allclose(F.IHC_spacing_median_um, 9.5, atol=0.3)
    assert np.allclose(F.row_distance_OHC1_OHC2_um, 9.0, atol=0.5)
    ctl = F.field.str.startswith("C"); assert F[ctl].OHC1_notch_R.min() > F[~ctl].OHC1_notch_R.max()
    # bundles point toward the outer rows: across direction, notch near 0 degrees, none pointing inward
    assert (F[ctl].OHC1_notch_share_pointing_inward == 0).all()
    T = pd.read_csv(out / "group_tests.csv")
    r = T[(T.fields == "all fields") & (T.turn == "all turns") & (T.cell_type == "OHC1") & (T.measure == "notch_R")].iloc[0]
    assert r.mutant_difference < 0 and r.mutant_P == pytest.approx(0.1)        # 3 against 3 mice: smallest possible P
