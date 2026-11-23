"""Spatial covariance fit: recovery on synthetic fields of known correlation, and agreement with R nlme.

Run from the scripts folder:   python -m pytest tests
"""
import os, shutil, subprocess, sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import spatial_covariance as SC


def synthetic(ra, rc, nugget, rng, fields=3, rows=3, cells=15, spacing=8.7, row_gap=9.0):
    out = []
    for f in range(fields):
        a = np.tile(np.arange(cells) * spacing, rows) + rng.normal(0, 1, rows * cells)
        c = np.repeat(np.arange(rows) * row_gap, cells) + rng.normal(0, 0.8, rows * cells)
        R = SC.corr_matrix(a, c, ra, rc, nugget, True)
        y = np.linalg.cholesky(R) @ rng.normal(size=len(a))
        out.append(pd.DataFrame(dict(field=f"F{f}", row=np.repeat([f"OHC{k + 1}" for k in range(rows)], cells),
                                     along_um=a, across_um=c, v=y + np.repeat(np.arange(rows), cells))))
    return pd.concat(out, ignore_index=True)


@pytest.mark.parametrize("ra,rc,nugget", [(20, 8, 0.4), (10, 30, 0.6)])
def test_neighbor_correlation_recovered(ra, rc, nugget):
    rng = np.random.default_rng(1)
    fits = [SC.fit(synthetic(ra, rc, nugget, rng), "v", True, covariates=(), gradient=False)[0] for _ in range(12)]
    truth = (1 - nugget) * np.exp(-8.7 / ra)
    assert abs(np.median([f["neighbor_corr_along"] for f in fits]) - truth) < 0.1


def test_independent_cells():
    rng = np.random.default_rng(2)
    fits = [SC.fit(synthetic(5, 5, 0.999, rng), "v", True, covariates=())[0] for _ in range(12)]
    assert np.median([f["neighbor_corr_along"] for f in fits]) < 0.1
    assert np.mean([f["p_spatial"] < 0.05 for f in fits]) <= 0.1
    assert all(0.0 < f["effective_share"] <= 1.0 + 1e-9 for f in fits)


def _rscript():
    exe = shutil.which("Rscript")
    if exe is None:
        for root in (r"C:\Program Files\R", os.path.expandvars(r"%LOCALAPPDATA%\Programs\R")):
            if os.path.isdir(root):
                for v in sorted(os.listdir(root), reverse=True):
                    cand = os.path.join(root, v, "bin", "Rscript.exe")
                    if os.path.exists(cand): return cand
    return exe


@pytest.mark.parametrize("gradient", [False, True])
def test_matches_nlme(tmp_path, gradient):
    exe = _rscript()
    if exe is None or subprocess.run([exe, "-e", "library(nlme)"], capture_output=True).returncode != 0:
        pytest.skip("R with nlme not found")
    rng = np.random.default_rng(7)
    d = synthetic(15, 1e9, 0.5, rng)
    d = d[d.row == "OHC1"].reset_index(drop=True)
    r = SC.fit(d, "v", False, covariates=(), gradient=gradient)[0]
    d["z"] = (d.v - d.groupby(["field", "row"]).v.transform("mean")) / d.groupby(["field", "row"]).v.transform("std")
    d.to_csv(tmp_path / "d.csv", index=False)
    form = "z ~ fr - 1 + fr:I((along_um - ave(along_um, fr)) / 100)" if gradient else "z ~ fr - 1"
    script = f"""suppressMessages(library(nlme)); d <- read.csv("{(tmp_path / 'd.csv').as_posix()}"); d$fr <- factor(paste(d$field, d$row))
m <- gls({form}, data = d, correlation = corExp(form = ~ along_um | field, nugget = TRUE, value = c(10, 0.3)), method = "REML")
m0 <- gls({form}, data = d, method = "REML")
cs <- coef(m$modelStruct$corStruct, unconstrained = FALSE); cat(cs[1], cs[2], 2 * (logLik(m) - logLik(m0)))"""
    (tmp_path / "check.R").write_text(script)
    out = subprocess.run([exe, str(tmp_path / "check.R")], capture_output=True, text=True).stdout.split()
    rng_r, nug_r, lr_r = map(float, out[:3])
    assert abs(r["range_along_um"] - rng_r) < 0.01 * rng_r
    assert abs(r["nugget_share"] - nug_r) < 0.005
    assert abs(r["lr_spatial"] - lr_r) < 0.01
