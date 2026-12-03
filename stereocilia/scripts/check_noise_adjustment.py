"""Check of the noise adjustment in phenotype_statistics.py (--adjust-noise) on the real bundle positions.

Synthetic bundle values = effect of local surface depth and slope (0, 0.5 or 1 SD) + a real bundle measure shuffled
across all bundles (so it carries no position, mouse or genotype pattern). For every split of the mice into a group of
3 and the rest, the group difference is computed as in phenotype_statistics (field medians centered on their turn,
averaged per mouse). Reported per cell type, technical strength and analysis (unadjusted, adjusted):
  confound_correlation   correlation over splits between the group difference and the groups' difference in mean depth
  null_difference_sd     SD of the group differences over splits (no true difference), in SD of the shuffled measure
  shift_recovered        (difference with a true shift added to the group of 3 before the analysis - difference
                         without) / shift, averaged over splits (1 = the adjustment keeps a real difference)
Writes RESULTS\noise_adjustment_check.csv.   Run (imaging env, scripts folder):  python check_noise_adjustment.py
"""
import os, sys, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import phenotype_statistics as PS
R = PS.R; COV = PS.NOISE_COVARIATES


def mouse_values(df, col):
    fm = df.groupby(["field", "turn", "mouse"])[col].median().reset_index()
    fm["c"] = fm[col] - fm.groupby("turn")[col].transform("mean")
    return fm.groupby("mouse").c.mean()


def diffs(mv, splits):
    return np.array([mv[s].mean() - mv.drop(s).mean() for s in splits])


def main(reps=20, seed=1, shift=1.0):
    rng = np.random.default_rng(seed)
    FT = PS.field_info(None)
    B = pd.read_csv(os.path.join(R, "bundle_phenotypes_cells.csv")).query("condition == 'base'").copy()
    B = B.merge(FT[["turn", "mouse", "damaged"]], left_on="field", right_index=True)
    B = B[~B.damaged.fillna(False).astype(bool) & B.mouse.notna()].dropna(subset=COV)
    mice = sorted(B.mouse.unique()); splits = [list(s) for s in itertools.combinations(mice, 3)]
    rows = []
    for rw in ["IHC", "OHC1"]:
        g0 = B[B.row == rw].copy(); z = {c: (g0[c] - g0[c].median()) / g0[c].std() for c in COV}
        dgap = diffs(mouse_values(g0, "local_depth_um").reindex(mice), splits)
        base = pd.to_numeric(g0["glcm_contrast_d1"], errors="coerce").values
        for strength in [0.0, 0.5, 1.0]:
            for rep in range(reps):
                g = g0.copy(); e = rng.permutation(base); g["sim"] = (e - np.nanmean(e)) / np.nanstd(e) + strength * (z[COV[0]] + 0.5 * z[COV[1]]) / np.sqrt(1.25)
                for lab in ["unadjusted", "adjusted"]:
                    df = PS.noise_adjust(g, "row", ["sim"])[0] if lab == "adjusted" else g
                    d0 = diffs(mouse_values(df, "sim").reindex(mice), splits)
                    rec = []
                    for s in splits[::4]:
                        gs = g.copy(); gs.loc[gs.mouse.isin(s), "sim"] += shift
                        ds = PS.noise_adjust(gs, "row", ["sim"])[0] if lab == "adjusted" else gs
                        mv = mouse_values(ds, "sim").reindex(mice); rec.append((mv[s].mean() - mv.drop(s).mean() - d0[splits.index(s)]) / shift)
                    rows.append(dict(cell_type=rw, technical_sd=strength, rep=rep, analysis=lab, confound_correlation=float(np.corrcoef(d0, dgap)[0, 1]),
                                     null_difference_sd=float(d0.std()), shift_recovered=float(np.mean(rec))))
    out = pd.DataFrame(rows); out.to_csv(os.path.join(R, "noise_adjustment_check.csv"), index=False)
    print(out.groupby(["cell_type", "technical_sd", "analysis"])[["confound_correlation", "null_difference_sd", "shift_recovered"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
