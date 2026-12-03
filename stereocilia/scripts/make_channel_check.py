r"""
make_channel_check.py

Channel check for every 60X phalloidin image in Y:\From confocal\Dominika (list: channel_check_list.csv). For each image
it reads every third plane, makes a maximum projection of each channel and saves one picture with the channels side by
side, labeled by filter name only (EGFP, TRITC, Cy5, DAPI). Then it packs the pictures into browser batches in
Webber Lab - Annotation\channel_check_v1 (one question per image: which channel shows phalloidin and which the Calb2
inner hair cell row). Pictures already made are skipped, so the run can be stopped and started again.

Run in the imaging env, on campus or on the VPN (Y: must be mapped):
    python make_channel_check.py
    python make_channel_check.py --only 5        (first 5 images, to test)
    python make_channel_check.py --batches-only  (rebuild the batches from the pictures already made)
"""
import argparse, base64, io, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
TASK = "channel_check_v1"
WORK = Path(r"E:\Webber_confocal\annotations\channel_check")
OUT = Path(r"C:\Users\sje66200\OneDrive - Creighton University\Webber Lab - Annotation")
TEMPLATE = Path(r"C:\Users\sje66200\OneDrive - Creighton University\Projects\02_webber_lab\01_fibsem\04_analysis\00_shared_tools\review_kit\classify_page_template.html")
PANEL = 560          # pixels per channel panel
STRIDE = 3           # every third plane (0.9 um apart at 0.3 um steps)
BATCH = 90           # images per batch (about 20 minutes)

KEYS = [
    dict(key="1", label="Cy5 phalloidin / TRITC Calb2", hint="the usual: stereocilia and cell borders in Cy5, the filled inner hair cell row in TRITC"),
    dict(key="2", label="TRITC phalloidin / Cy5 Calb2", hint="swapped: stereocilia and cell borders in TRITC, the filled inner hair cell row in Cy5"),
    dict(key="3", label="Other arrangement", hint="phalloidin or Calb2 in another channel, or one of them missing; say which in the note"),
    dict(key="4", label="Damaged or unusable", hint="folded, torn, mostly debris, out of focus, or no hair cells in view"),
    dict(key="0", label="Can't tell", hint=""),
]
INTRO = ("Each item is one confocal image of a newborn mouse cochlea. The four pictures are the four color channels, "
         "each projected from top to bottom and labeled by its filter name. Phalloidin shows the stereocilia bundles and "
         "the borders of every cell, like a honeycomb. Calb2 fills the bodies of the single row of inner hair cells (and "
         "sometimes, more faintly, the outer hair cells). Say which channel holds which. DAPI shows nuclei; EGFP shows "
         "Ocm or PMCA2 in the outer hair cells.")


def font(size):
    for f in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def scaled(m):
    m = m.astype(np.float32); lo, hi = np.percentile(m[::2, ::2], [1, 99.7])
    return (np.clip((m - lo) / max(hi - lo, 1), 0, 1) ** 0.8 * 255).astype(np.uint8)


def picture(path):
    import nd2
    with nd2.ND2File(path) as f:
        sz = dict(f.sizes); names = [c.channel.name for c in f.metadata.channels]
        d = f.to_dask(); keep = list(sz)
        for ax in [k for k in sz if k not in ("Z", "C", "Y", "X")]:      # several positions or time points: the first
            i = keep.index(ax); d = d[(slice(None),) * i + (0,)]; keep.pop(i)
        if "Z" in keep:
            zi = keep.index("Z"); idx = [slice(None)] * d.ndim; idx[zi] = slice(0, None, STRIDE)
            proj = d[tuple(idx)].max(axis=zi).compute()
        else:
            proj = d.compute()
        if "C" not in keep:
            proj = proj[None]; names = names[:1] or ["channel"]
        nz = sz.get("Z", 1)
    tiles = []
    for c in range(proj.shape[0]):
        im = Image.fromarray(scaled(proj[c])); im.thumbnail((PANEL, PANEL))
        t = Image.new("L", (PANEL, PANEL + 34), 0); t.paste(im, ((PANEL - im.size[0]) // 2, 34))
        ImageDraw.Draw(t).text((8, 4), names[c] if c < len(names) else f"channel {c + 1}", fill=255, font=font(24))
        tiles.append(t)
    W = len(tiles) * PANEL + (len(tiles) - 1) * 8
    sheet = Image.new("L", (W, PANEL + 34), 60)
    for i, t in enumerate(tiles):
        sheet.paste(t, (i * (PANEL + 8), 0))
    return sheet, names, nz


def data_url(p):
    return "data:image/jpeg;base64," + base64.b64encode(Path(p).read_bytes()).decode()


def page_template():
    t = TEMPLATE.read_text(encoding="utf-8")
    _rep = t.replace
    def need(x):
        if x not in t: raise SystemExit("classify_page_template.html has changed; update page_template(): " + x[:60])
    for x in ["autophagy_v1 › Results", 'side views through the center</div>', 'd===0?"center slice (8 nm pixels)"',
              ".ring{", ".sb{", ".sbl{", ":root{--m:600px;", '<div class="box" id="mainbox"', 'r.setProperty("--m",m+"px");',
              'oninput="setSlice(+this.value)">']:
        need(x)
    # one wide picture per item: no slice slider, side views, circle or scale bar; results folder of this task
    t = t.replace("autophagy_v1 › Results", TASK + " › Results")
    t = t.replace('<div class="panel"><div class="cap">side views through the center</div>', '<div class="panel" style="display:none"><div class="cap">side views through the center</div>')
    t = t.replace('d===0?"center slice (8 nm pixels)"', 'd===0?"the four channels of one image, each projected top to bottom"')
    t = t.replace('.ring{', '.ring{display:none;').replace('.sb{', '.sb{display:none;').replace('.sbl{', '.sbl{display:none;')
    t = t.replace(':root{--m:600px;', ':root{--m:600px;--mw:1200px;')
    t = t.replace('<div class="box" id="mainbox" style="width:var(--m);height:var(--m)"><img id="mainimg" style="width:var(--m);height:var(--m)">',
                  '<div class="box" id="mainbox" style="width:var(--mw)"><img id="mainimg" style="width:var(--mw)">')
    t = t.replace('r.setProperty("--m",m+"px");', 'r.setProperty("--m",m+"px");r.setProperty("--mw",Math.max(700,W-340)+"px");')
    t = t.replace('<input type="range" id="slice" min="0" max="0" value="0" oninput="setSlice(+this.value)">',
                  '<input type="range" id="slice" min="0" max="0" value="0" oninput="setSlice(+this.value)" style="display:none">')
    return t


def build(lst, work, out):
    tpl = page_template(); root = out / TASK
    (root / "Batches").mkdir(parents=True, exist_ok=True); (root / "Results").mkdir(exist_ok=True)
    done = lst[[(work / "items" / (c + ".jpg")).exists() for c in lst.code]]
    rng = np.random.default_rng(20261201); order = rng.permutation(len(done)); done = done.iloc[order]
    ex = []
    exdir = HERE / "channel_check_examples"
    if (exdir / "examples.csv").exists():
        for r in pd.read_csv(exdir / "examples.csv").itertuples():
            ex.append(dict(label=r.label, images=[data_url(exdir / r.file)]))
    blank = "data:image/gif;base64,R0lGODlhAQABAAAAACw="
    rows = []
    for b, s in enumerate(range(0, len(done), BATCH), 1):
        chunk = done.iloc[s:s + BATCH]; bid = f"{TASK}_b{b:02d}"
        items = [dict(code=c, center=0, stack=[data_url(work / "items" / (c + ".jpg"))], xz=blank, yz=blank, wide=blank) for c in chunk.code]
        data = dict(batch=bid, rater="", items=items, keys=KEYS, examples=ex, slice_step_nm=0, repeat_share=0.05, results_url="")
        html = (tpl.replace("__TITLE__", "Which channel is which?").replace("__INTRO__", INTRO).replace("__RATER__", "")
                .replace("__DATA__", json.dumps(data)))
        f = root / "Batches" / f"{bid}.html"; f.write_text(html, encoding="utf-8")
        rows.append(dict(Title=bid, Project="Confocal (Harp)", Task=TASK, TaskType="classify", Batch=b, Items=len(chunk),
                         AssignedTo="", Status="Ready", File=f.name))
        print(f"wrote {f.name}: {len(chunk)} images ({f.stat().st_size / 1e6:.1f} MB)", flush=True)
    pd.DataFrame(rows).to_csv(root / f"queue_{TASK}.csv", index=False)
    print("queue:", root / f"queue_{TASK}.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", default=str(HERE / "channel_check_list.csv"))
    ap.add_argument("--work", default=str(WORK)); ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--only", type=int, default=0); ap.add_argument("--batches-only", action="store_true")
    a = ap.parse_args()
    lst = pd.read_csv(a.list); work = Path(a.work); (work / "items").mkdir(parents=True, exist_ok=True)
    if a.only: lst = lst.head(a.only)
    if not a.batches_only:
        log = work / "made.csv"; t0 = time.time()
        for i, r in enumerate(lst.itertuples(), 1):
            dst = work / "items" / (r.code + ".jpg")
            if dst.exists(): continue
            try:
                t = time.time(); sheet, names, nz = picture(r.source); sheet.save(dst, quality=85)
                rec = dict(code=r.code, source=r.source, channels=";".join(names), planes=nz, seconds=round(time.time() - t, 1), note="")
                print(f"{i}/{len(lst)} {r.code} {Path(r.source).name}: {rec['seconds']} s", flush=True)
            except Exception as e:
                rec = dict(code=r.code, source=r.source, channels="", planes=0, seconds=0, note=f"failed: {e!r}"[:300])
                print(f"{i}/{len(lst)} {r.code} {Path(r.source).name}: failed, {e!r}"[:300], flush=True)
            pd.DataFrame([rec]).to_csv(log, mode="a", header=not log.exists(), index=False)
        print(f"pictures done in {(time.time() - t0) / 60:.0f} min", flush=True)
    build(lst, work, Path(a.out))


if __name__ == "__main__":
    main()
