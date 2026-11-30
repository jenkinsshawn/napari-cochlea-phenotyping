"""Maturity along the cochlea: where each field sits on the control base-to-apex gradient.

At P1 the cochlear base is more mature than the apex, and many hair cell phenotypes change steadily from apex to base.
For every phenotype of phenotype_field_values_long.csv that follows place in control cochleae (|Pearson r| >= R_MIN
over control fields, same slope sign in each control mouse), the control fields give a line of value on place (% of
cochlear length from the apex). Each field's value is read back on that line as the place a control cochlea would have
that value (clipped to EQ_CLIP); a control mouse is always read on the line of the other control mice only. A field's
maturity-equivalent place is the median over the phenotypes, and its lag is real place minus that place. Per mouse, the
gradient slope is the slope of maturity-equivalent place on real place (1 = the control gradient, 0 = no gradient).
Genotypes are compared by reassigning genotype across the mice (as in phenotype_statistics.py). Phenotypes are chosen on
control mice only, so the choice cannot favor a genotype difference.

Output (RESULTS): maturity_panel.csv, maturity_fields.csv, maturity_mice.csv, maturity_tests.csv.
"""
import os, sys
from itertools import combinations
import numpy as np, pandas as pd
import pipeline_settings as S

R_MIN = 0.8
EQ_CLIP = (-50.0, 150.0)
CONTROL = "control"


def phenotype_class(fam, ct):
    if "V shape" in fam: return "outer hair cell V shape"
    if str(ct) == "IHC": return "inner hair cell"
    if fam.startswith("bundle panel"): return "outer hair cell bundle panel"
    return "other"


def assignments(groups):
    """Every assignment of the group labels to the mice with the observed group sizes."""
    labs = list(groups); n = len(labs); names = sorted(set(labs)); sizes = [labs.count(g) for g in names]; out = []
    def rec(avail, j, cur):
        if j == len(names) - 1:
            a = cur.copy(); a[list(avail)] = j; out.append(a); return
        for c in combinations(sorted(avail), sizes[j]):
            a = cur.copy(); a[list(c)] = j; rec(avail - set(c), j + 1, a)
    rec(set(range(n)), 0, np.full(n, -1)); codes = np.array([names.index(g) for g in labs])
    return names, codes, out


def fstat(x, lab):
    gs = np.unique(lab); m = x.mean()
    b = sum((lab == g).sum() * (x[lab == g].mean() - m) ** 2 for g in gs); w = sum(((x[lab == g] - x[lab == g].mean()) ** 2).sum() for g in gs)
    return b / w if w > 0 else np.inf


def tests(M, value="slope"):
    d = M.dropna(subset=[value]); names, codes, A = assignments(d.group.tolist()); x = d[value].values; rows = []
    f0 = fstat(x, codes); rows.append(dict(comparison="three groups", P=float(np.mean([fstat(x, a) >= f0 - 1e-12 for a in A])), assignments=len(A)))
    ci = names.index(CONTROL)
    for g in names:
        if g == CONTROL: continue
        gi = names.index(g); obs = x[codes == gi].mean() - x[codes == ci].mean()
        nul = np.array([x[a == gi].mean() - x[a == ci].mean() for a in A])
        rows.append(dict(comparison=f"{g} against control", difference=obs, P=float(np.mean(np.abs(nul) >= abs(obs) - 1e-12)), assignments=len(A)))
    return rows


def main(argv=None):
    R = S.RESULTS; L = pd.read_csv(os.path.join(R, "phenotype_field_values_long.csv"))
    L = L.dropna(subset=["value", "place_pct_from_apex"]); L["key"] = L.family + " | " + L.cell_type.astype(str) + " | " + L.measure
    out = []
    for fields_label, keep in (("flagged fields left out", ~L.flagged.astype(str).str.lower().eq("true")), ("all fields", pd.Series(True, index=L.index))):
        D = L[keep]; c = D[D.group == CONTROL]; panel = []
        for k, g in c.groupby("key"):
            if len(g) < 5 or g.value.std() == 0 or g.place_pct_from_apex.nunique() < 3: continue
            r = np.corrcoef(g.place_pct_from_apex, g.value)[0, 1]
            sl = [np.polyfit(h.place_pct_from_apex, h.value, 1)[0] for _, h in g.groupby("mouse") if h.place_pct_from_apex.nunique() >= 2]
            if abs(r) >= R_MIN and len(sl) >= 2 and len(set(np.sign(sl))) == 1:
                panel.append(dict(key=k, family=g.family.iloc[0], cell_type=g.cell_type.iloc[0], measure=g.measure.iloc[0], control_r=r,
                                  phenotype_class=phenotype_class(g.family.iloc[0], g.cell_type.iloc[0])))
        PN = pd.DataFrame(panel); P = D[D.key.isin(PN.key)]; eq = []
        for k, g in P.groupby("key"):
            for f, h in g.groupby("field"):
                ref = g[(g.group == CONTROL) & (g.mouse != h.mouse.iloc[0])]
                if ref.place_pct_from_apex.nunique() < 2: continue
                b, a = np.polyfit(ref.place_pct_from_apex, ref.value, 1)
                if b == 0: continue
                eq.append(dict(key=k, field=f, mouse=h.mouse.iloc[0], group=h.group.iloc[0], turn=h.turn.iloc[0], place=h.place_pct_from_apex.iloc[0],
                               eq_place=float(np.clip((h.value.iloc[0] - a) / b, *EQ_CLIP))))
        E = pd.DataFrame(eq).merge(PN[["key", "phenotype_class"]], on="key")
        for cls, Ec in [("all phenotypes", E)] + list(E.groupby("phenotype_class")):
            F = Ec.groupby(["group", "mouse", "turn", "field", "place"]).agg(maturity_equivalent_place=("eq_place", "median"), phenotypes=("key", "nunique")).reset_index()
            F["lag"] = F.place - F.maturity_equivalent_place
            M = F.groupby(["group", "mouse"]).apply(lambda h: pd.Series(dict(
                slope=np.polyfit(h.place, h.maturity_equivalent_place, 1)[0] if h.place.nunique() >= 2 else np.nan,
                base_lag=h.loc[h.turn == "base", "lag"].mean(), apex_lag=h.loc[h.turn == "apex", "lag"].mean(), fields=len(h))), include_groups=False).reset_index()
            for frame, name in ((F, "fields"), (M, "mice")):
                out.append((name, frame.assign(fields_set=fields_label, phenotype_class=cls)))
            for t in tests(M):
                out.append(("tests", pd.DataFrame([dict(fields_set=fields_label, phenotype_class=cls, measure="gradient slope", phenotypes=int(Ec.key.nunique()), **t)])))
            bl = M.dropna(subset=["base_lag"]).rename(columns={"base_lag": "v"})
            if bl.group.nunique() >= 2:
                for t in tests(bl, "v"):
                    out.append(("tests", pd.DataFrame([dict(fields_set=fields_label, phenotype_class=cls, measure="lag at the base", phenotypes=int(Ec.key.nunique()), **t)])))
        out.append(("panel", PN.assign(fields_set=fields_label)))
    for name in ("panel", "fields", "mice", "tests"):
        pd.concat([f for n, f in out if n == name], ignore_index=True).to_csv(os.path.join(R, f"maturity_{name}.csv"), index=False)
    T = pd.concat([f for n, f in out if n == "tests"]); s = T[(T.fields_set == "flagged fields left out") & (T.phenotype_class == "all phenotypes")]
    print(s[["measure", "comparison", "difference", "P"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
