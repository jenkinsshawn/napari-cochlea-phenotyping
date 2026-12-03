r"""
make_paint_batches.py

Builds the bundle painting job for the browser (no install): one self-contained HTML file per field, each field cut into
3 x 3 overlapping tiles about 40 um across, with the 27 phalloidin images at fixed heights above and below the cell-top
surface (paint_stacks, 0.3 um apart, 1.8 um below to 6.0 um above). The rater paints bundle (red) and not bundle (blue:
cell-top rim, cuticular plate, cell borders) at every height where they show, and saves <batch>__<rater>.csv into
Results. import_paint_results.py turns those files into stroke files for train_bundle_detector.py.

Tiles carry codes only (F07-3); the field key goes to --key.

    python make_paint_batches.py --out "C:\Users\sje66200\OneDrive - Creighton University\Webber Lab - Annotation" --key E:\Webber_confocal\annotations\bundle_paint_v1
"""
import argparse, base64, io, json, os, glob
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

TASK = "bundle_paint_v1"
WORK = r"E:\Webber_confocal\work_ihc_log_2026-11-14"
STROKES = r"E:\Webber_confocal\annotations\bundle_strokes"
KIT = r"C:\Users\sje66200\OneDrive - Creighton University\Projects\02_webber_lab\01_fibsem\04_analysis\00_shared_tools\review_kit"
PX_UM = 0.1083
OVERLAP = 24                                   # pixels shared with the next tile (2.6 um)
DAMAGED = ["AR1064 Ocm Calb2 Phall P1 60X APEX", "AR47 Calb2 PMCA2 Phall P1 60X BASE",
           "JW5436 (2)Calb2 PMCA2 Phall P1 60X APEX"]
# unpainted fields first, a field Shawn painted every few batches (agreement between painters)
ORDER = [
    "AR170 (CRE bcatMUT) Calb2, oncm, phall P1 60X APEX", "AR454 Calb2 PMCA2 Phall P1 60X MIDDLE",
    "AR454 Calb2 PMCA2 Phall P1 60X APEX (3)",
    "AR524 Ocm, Calb2 Phall P1 60X BASE", "JW5436 (2)Calb2 PMCA2 Phall P1 60X BASE",
    "AR1383-2 Calb2 PMCA2 Phall P1 60X MIDDLE", "AR524 Ocm, Calb2 Phall P1 60X MIDDLE",
    "AR170 (CRE bcatMUT) Calb2, oncm, phall P1 60X BASE", "JW5436 (2)Calb2 PMCA2 Phall P1 60X MIDDLE",
    "AR47 Calb2 PMCA2 Phall P1 60X MIDDLE", "JW5436 Calb2 PMCA2 Phall P1 60X middle",
    "AR1064 Ocm Calb2 Phall P1 60X APEX (2)", "AR454 Calb2 PMCA2 Phall P1 60X APEX (2)",
    "AR1383-2 Calb2 PMCA2 Phall P1 60X BASE", "AR1064 Ocm Calb2 Phall P1 60X MIDDLE",
    "JW5436 Calb2 PMCA2 Phall P1 60X Apex (3)", "AR1383-2 Calb2 PMCA2 Phall P1 60X APEX (3)",
    "JW5436 Calb2 PMCA2 Phall P1 60X Apex", "AR47 Calb2 PMCA2 Phall P1 60X APEX",
    "AR454 Calb2 PMCA2 Phall P1 60X BASE", "AR1064 Ocm Calb2 Phall P1 60X BASE",
    "AR1383-2 Calb2 PMCA2 Phall P1 60X APEX (4)", "JW5436 Calb2 PMCA2 Phall P1 60X base",
    "AR524 Ocm, Calb2 Phall P1 60X APEX", "JW5436 Calb2 PMCA2 Phall P1 60X Apex (2)",
]
INTRO = ("Each tile is about 40 um of the organ of Corti seen from above, at one height at a time (0.3 um steps, from "
         "1.8 um below to 6.0 um above the top of the hair cells). Paint every hair cell bundle red at each height where "
         "you can see it, and paint the cell-top rim, cuticular plate and cell borders blue where they could be mistaken "
         "for bundle. Outer hair cell bundles are V shaped and usually clearest 0.6 to 2.4 um up; inner hair cell bundles "
         "sit 2 to 5 um up. Read the guide (examples button) before the first tile.")


def jpg(a, q=90):
    b = io.BytesIO(); Image.fromarray(a).save(b, format="JPEG", quality=q); return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def png(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, format="PNG"); return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def load(field):
    z = np.load(os.path.join(WORK, "paint_stacks", field + ".npz"))
    h = np.round(z["offsets_um"], 2); o = np.argsort(h)          # ascending height
    st = z["phal"][o].astype(np.float32); h = h[o]
    band = st[(h >= 0) & (h <= 3)]
    lo, hi = np.percentile(band[:, ::4, ::4], [1, 99.8])
    u8 = (np.clip((st - lo) / (hi - lo), 0, 1) ** 0.8 * 255).astype(np.uint8)
    return u8, h


def tiles(n):
    e = np.linspace(0, n, 4).round().astype(int)
    return [(max(0, e[i] - OVERLAP), min(n, e[i + 1] + OVERLAP)) for i in range(3)]


def examples():
    d = Path(__file__).with_name("paint_examples"); t = pd.read_csv(d / "examples.csv")
    return [dict(label=r.label, hint=r.hint, images=["data:image/png;base64," + base64.b64encode((d / r.file).read_bytes()).decode()])
            for r in t.itertuples()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--key", required=True)
    ap.add_argument("--template", default=str(Path(KIT) / "paint_page_template.html"))
    ap.add_argument("--only", type=int, default=0, help="first N fields only (test)")
    ap.add_argument("--results-url", default="")
    a = ap.parse_args()
    tpl = Path(a.template).read_text(encoding="utf-8")
    root = Path(a.out) / TASK; (root / "Batches").mkdir(parents=True, exist_ok=True); (root / "Results").mkdir(exist_ok=True)
    Path(a.key).mkdir(parents=True, exist_ok=True)
    have = {os.path.basename(f)[:-4] for f in glob.glob(os.path.join(WORK, "paint_stacks", "*.npz"))}
    assert set(ORDER) <= have and not set(ORDER) & set(DAMAGED), "field list"
    ex = examples(); keyrows, qrows = [], []
    for b, field in enumerate(ORDER[:a.only or None], 1):
        u8, h = load(field); n = u8.shape[1]
        ov = u8[(h >= 0.6) & (h <= 2.4)].max(0)
        overview = jpg(np.array(Image.fromarray(ov).resize((270, 270), Image.BILINEAR)), 85)
        items = []
        for ti, (yy, xx) in enumerate([(r, c) for r in tiles(n) for c in tiles(n)], 1):
            code = f"F{b:02d}-{ti}"
            items.append(dict(code=code, y0=int(yy[0]), x0=int(xx[0]), w=int(xx[1] - xx[0]), h=int(yy[1] - yy[0]),
                              heights=[float(v) for v in h], start=int(np.argmin(np.abs(h - 1.2))),
                              planes=[jpg(u8[k, yy[0]:yy[1], xx[0]:xx[1]]) for k in range(len(h))]))
            keyrows.append(dict(code=code, batch=f"{TASK}_b{b:02d}", field=field, y0=yy[0], x0=xx[0], y1=yy[1], x1=xx[1],
                                painted_by_shawn=os.path.exists(os.path.join(STROKES, field + "_strokes.npz"))))
        bid = f"{TASK}_b{b:02d}"
        data = dict(batch=bid, rater="", items=items, examples=ex, px_um=PX_UM, field_px=n, overview=overview,
                    results_url=a.results_url)
        html = (tpl.replace("__TITLE__", "Paint the hair cell bundles").replace("__INTRO__", INTRO).replace("__TASK__", TASK)
                .replace("__RATER__", "").replace("__DATA__", json.dumps(data)))
        f = root / "Batches" / f"{bid}.html"; f.write_text(html, encoding="utf-8")
        qrows.append(dict(Title=bid, Project="Confocal (Harp)", Task=TASK, TaskType="paint", Batch=b, Items=len(items),
                          AssignedTo="", Status="Ready", File=f.name))
        print(f"wrote {f.name} ({f.stat().st_size / 1e6:.1f} MB)", flush=True)
    pd.DataFrame(qrows).to_csv(root / f"queue_{TASK}.csv", index=False)
    pd.DataFrame(keyrows).to_csv(Path(a.key) / "key.csv", index=False)
    print("wrote queue and key")


if __name__ == "__main__":
    main()
