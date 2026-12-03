r"""
make_cell_type_batches.py

Hand typing of hair cells for Harp's cell-type step. One browser file per image (no install): the phalloidin cell tops
at heights from 0.9 um below to 3.0 um above the surface, with Calb2, Ocm or PMCA2 and Harp's cell outlines as layers
that can be turned on. The rater chooses a type with its number key (inner hair cell, outer hair cell row 1, 2 or 3,
hair cell with unclear row) and clicks the middle of each cell top. Results: <batch>__<rater>.csv in Results;
import_cell_type_clicks.py matches the clicks to Harp's outlines.

    python make_cell_type_batches.py --settings E:\Webber_confocal\settings_sample_2026-12-01.py --fields "AR1014,AR1073" --out "...\Webber Lab - Annotation" --key E:\Webber_confocal\annotations\cell_types_v1
"""
import argparse, base64, io, json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

TASK = "cell_types_v1"
HERE = Path(__file__).resolve().parent
TEMPLATE = Path(r"C:\Users\sje66200\OneDrive - Creighton University\Projects\02_webber_lab\01_fibsem\04_analysis\00_shared_tools\review_kit\click_cells_template.html")
TYPES = [dict(key="1", short="IHC", label="Inner hair cell", hint="the single row on the inner side", color="#e879f9"),
         dict(key="2", short="O1", label="Outer hair cell, row 1", hint="the outer row next to the pillar cells", color="#4ade80"),
         dict(key="3", short="O2", label="Outer hair cell, row 2", hint="", color="#38bdf8"),
         dict(key="4", short="O3", label="Outer hair cell, row 3", hint="the outermost row", color="#facc15"),
         dict(key="5", short="HC?", label="Hair cell, row unclear", hint="clearly a hair cell (bundle on top), row not clear", color="#f97316")]
INTRO = ("Each item is one confocal image of a newborn mouse cochlea seen from above. Click the middle of the top of every "
         "hair cell and give it its type: inner hair cell (one row, on the inner side), or outer hair cell row 1, 2 or 3 "
         "(row 1 is nearest the inner hair cells). Hair cells carry a stereocilia bundle on top; move up 0.6 to 2 um to see "
         "it. Calb2 (magenta) is brightest in inner hair cells but can also fill outer hair cells, so decide by position "
         "and bundle, not by color alone. Leave supporting cells unclicked. Clicks do not need an outline under them.")


def jpg(a, q=88):
    b = io.BytesIO(); Image.fromarray(a).save(b, format="JPEG", quality=q); return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def png(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, format="PNG", optimize=True); return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def u8(a, lo=1, hi=99.7, g=0.8):
    a = a.astype(np.float32); l, h = np.percentile(a[::2, ::2], [lo, hi]); return (np.clip((a - l) / max(h - l, 1), 0, 1) ** g * 255).astype(np.uint8)


def colored(a, rgb):
    m = u8(a).astype(np.float32) / 255; return (m[..., None] * np.array(rgb, np.float32)).astype(np.uint8)


def item(S, field, code):
    ps = np.load(os.path.join(S.WORK, "paint_stacks", field + ".npz")); off = np.round(ps["offsets_um"], 2); o = np.argsort(off)
    off, ph = off[o], ps["phal"][o]; sel = (off >= -0.9) & (off <= 3.0); off, ph = off[sel], ph[sel].astype(np.float32)
    band = ph[(off >= 0) & (off <= 2.4)]; lo, hi = np.percentile(band[:, ::4, ::4], [1, 99.8])
    planes = [jpg((np.clip((p - lo) / (hi - lo), 0, 1) ** 0.8 * 255).astype(np.uint8)) for p in ph]
    fz = np.load(os.path.join(S.WORK, "fields", field + ".npz"), allow_pickle=True); st = S.roles(fz["stains"])
    calb2 = jpg(colored(fz["maxproj"][st.index("hc_body")], (255, 0, 255))) if "hc_body" in st else None
    g = [s for s in st if s in ("ohc_marker", "bundle_marker")]
    green = jpg(colored(fz["maxproj"][st.index(g[0])], (0, 255, 0))) if g else None
    lab = np.load(S.cell_labels_path(field)).astype(np.int32)
    edge = (ndi.grey_dilation(lab, 3) != ndi.grey_erosion(lab, 3)) & (ndi.grey_dilation(lab, 3) > 0)
    rgba = np.zeros(lab.shape + (4,), np.uint8); rgba[edge] = (34, 211, 238, 170)
    h, w = ph.shape[1:]
    return dict(code=code, w=int(w), h=int(h), heights=[float(v) for v in off], start=int(np.argmin(np.abs(off - 0.6))),
                planes=planes, calb2=calb2, green=green, egfp=(g[0] if g else ""), outlines=png(rgba))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", required=True); ap.add_argument("--fields", default="", help="comma-separated starts of field names; default all")
    ap.add_argument("--out", required=True); ap.add_argument("--key", required=True); ap.add_argument("--start", type=int, default=1, help="first batch number")
    ap.add_argument("--template", default=str(TEMPLATE)); ap.add_argument("--examples", default=str(HERE / "cell_type_examples"))
    a = ap.parse_args()
    os.environ["CONFOCAL_SETTINGS"] = os.path.abspath(a.settings); sys.path.insert(0, str(HERE)); import pipeline_settings as S
    fields = sorted(f[:-4] for f in os.listdir(os.path.join(S.WORK, "paint_stacks")) if f.endswith(".npz"))
    if a.fields: fields = [f for f in fields if any(f.startswith(x.strip()) for x in a.fields.split(","))]
    tpl = Path(a.template).read_text(encoding="utf-8"); root = Path(a.out) / TASK
    (root / "Batches").mkdir(parents=True, exist_ok=True); (root / "Results").mkdir(exist_ok=True); Path(a.key).mkdir(parents=True, exist_ok=True)
    ex = []
    exd = Path(a.examples)
    if (exd / "examples.csv").exists():
        for r in pd.read_csv(exd / "examples.csv").itertuples():
            ex.append(dict(label=r.label, images=["data:image/jpeg;base64," + base64.b64encode((exd / r.file).read_bytes()).decode()]))
    keyf = Path(a.key) / "key.csv"; key = pd.read_csv(keyf) if keyf.exists() else pd.DataFrame(columns=["code", "batch", "field", "settings"])
    qf = root / f"queue_{TASK}.csv"; q = pd.read_csv(qf) if qf.exists() else pd.DataFrame()
    rows = []
    for n, f in enumerate(fields, a.start):
        code = f"I{n:03d}"; bid = f"{TASK}_b{n:02d}"
        it = item(S, f, code)
        data = dict(batch=bid, rater="", items=[it], types=TYPES, examples=ex, px_um=float(S.PX_UM))
        html = (tpl.replace("__TITLE__", "Which hair cell is which?").replace("__INTRO__", INTRO).replace("__TASK__", TASK)
                .replace("__DATA__", json.dumps(data)))
        out = root / "Batches" / f"{bid}.html"; out.write_text(html, encoding="utf-8")
        key = pd.concat([key[key.code != code], pd.DataFrame([dict(code=code, batch=bid, field=f, settings=os.path.abspath(a.settings))])])
        rows.append(dict(Title=bid, Project="Confocal (Harp)", Task=TASK, TaskType="click", Batch=n, Items=1, AssignedTo="", Status="Ready", File=out.name))
        print(f"wrote {out.name} ({out.stat().st_size / 1e6:.1f} MB)", flush=True)
    key.to_csv(keyf, index=False)
    q = pd.concat([q[~q.get("Title", pd.Series(dtype=str)).isin([r["Title"] for r in rows])] if len(q) else q, pd.DataFrame(rows)]); q.to_csv(qf, index=False)


if __name__ == "__main__":
    main()
