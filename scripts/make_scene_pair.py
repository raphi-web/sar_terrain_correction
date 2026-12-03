"""Blog figures 4–5: uncorrected vs terrain-corrected SAR scene pair, zoomed in by factor 2.

Crops the centre half of the scene (each axis), geocodes it with
sargeo.ortho.run_aoi in parallel DEM-row strips (resumable, strip stats cached),
then renders (white background, no axes, identical dB stretch):
  fig4_uncorrected.png  — raw GRD window (radar geometry)
  fig5_corrected.png    — ortho output (map geometry), same footprint

Run:
    conda run -n geo python scripts/make_scene_pair.py
"""
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import rasterio
from rasterio.windows import Window, transform as win_transform
from rasterio.enums import Resampling

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sargeo.ortho import run_aoi  # noqa: E402

DEM = os.path.join(ROOT, "dem_ellipsoidal.tif")
GRD = os.path.join(
    ROOT,
    "S1D_IW_GRDH_1SDV_20261031T165004_20261031T165029_005262_00A00B_5EE3_COG.SAFE",
    "S1D_IW_GRDH_1SDV_20261031T165004_20261031T165029_005262_00A00B_5EE3_COG.SAFE",
    "measurement",
    "s1d-iw-grd-vv-20261031t165004-20261031t165029-005262-00a00b-001-cog.tiff",
)
FIGOUT = os.path.join(ROOT, "docs", "figures")
SCRATCH = "/home/raphi/.hermes/cache/scratch/sar_scene_pair"
os.makedirs(SCRATCH, exist_ok=True)

# ---- centre-half window of the DEM-aligned scene extent (zoom = 2) ----------
meta = json.load(open(os.path.join(ROOT, "meta", "ortho_extent.json")))
with rasterio.open(DEM) as ds:
    dem_tf, crs = ds.transform, ds.crs
res = float(dem_tf.a)
col0_full = int(round((meta["E"][0] - dem_tf.c) / res))
row0_full = int(round((dem_tf.f - meta["N"][1]) / res))
nx, ny = meta["nx"], meta["ny"]
COL0 = col0_full + nx // 4
ROW0 = row0_full + ny // 4
W, H = nx // 2, ny // 2
STRIP = 683
NSTRIP = int(np.ceil(H / STRIP))

BG = "#ffffff"
FG = "#1f2430"
disp_w = 2800


def _strip(i):
    """Geocode one DEM-row strip (cached on disk); return its array + stats."""
    p = os.path.join(SCRATCH, f"strip_{i:02d}.tif")
    sj = os.path.join(SCRATCH, f"strip_{i:02d}.json")
    if not os.path.exists(p):
        t = time.time()
        stats = run_aoi(DEM, GRD, p, COL0, ROW0 + i * STRIP, W,
                        min(STRIP, H - i * STRIP))
        json.dump({"src_window": stats["src_window"],
                   "valid_frac": stats["valid_frac"]}, open(sj, "w"))
        print(f"strip {i} done in {time.time() - t:.0f} s "
              f"(valid {stats['valid_frac'] * 100:.1f}%)", flush=True)
    stats = json.load(open(sj))
    with rasterio.open(p) as ds:
        return ds.read(1), i, stats


def to_db(a):
    a = a.astype(np.float32)
    db = np.full(a.shape, np.nan, np.float32)
    m = a > 0
    db[m] = 20.0 * np.log10(a[m])
    return db


def save(arr, path, title, vmin, vmax):
    fig, ax = plt.subplots(figsize=(10.6, 10.6 * arr.shape[0] / arr.shape[1]))
    ax.imshow(arr, cmap="gray", vmin=vmin, vmax=vmax)
    ax.set_title(title, pad=10)
    ax.set_axis_off()
    fig.tight_layout(pad=0.4)
    fig.savefig(path, facecolor=BG, dpi=300)
    plt.close(fig)
    print("wrote", path, flush=True)


def main():
    print(f"crop window: col0={COL0} row0={ROW0} W={W} H={H} "
          f"({W * res / 1e3:.1f} x {H * res / 1e3:.1f} km) strips={NSTRIP}",
          flush=True)

    t0 = time.time()
    ctx = mp.get_context("fork")  # py3.14 defaults to forkserver (re-imports main)
    with ctx.Pool(min(NSTRIP, 6)) as pool:
        results = pool.map(_strip, range(NSTRIP))
    results.sort(key=lambda r: r[1])
    ortho = np.vstack([r[0] for r in results])
    print(f"geocoded {W}x{H} in {time.time() - t0:.0f} s", flush=True)

    # exact GRD source window: union over the strips actually sampled
    (y0, y1, x0, x1) = (1 << 30, 0, 1 << 30, 0)
    for _, _, st in results:
        sy0, sy1, sx0, sx1 = st["src_window"]
        y0, y1, x0, x1 = min(y0, sy0), max(y1, sy1), min(x0, sx0), max(x1, sx1)
    print(f"src window (line/pixel): y {y0}:{y1} x {x0}:{x1} "
          f"({x1 - x0} px x {y1 - y0} lines)", flush=True)

    # ---- render the two figures ---------------------------------------------
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "text.color": FG, "axes.titlecolor": FG, "font.size": 11,
        "axes.titlesize": 15, "axes.titleweight": "bold", "figure.dpi": 150,
    })

    # raw: decimate the exact src window with power-preserving average resampling
    with rasterio.open(GRD) as ds:
        sw = Window(x0, y0, x1 - x0, y1 - y0)
        dh = max(1, int(round(disp_w * (y1 - y0) / (x1 - x0))))
        raw = ds.read(1, window=sw, out_shape=(dh, disp_w),
                      resampling=Resampling.average)
    db_raw = to_db(raw)
    vmin, vmax = np.nanpercentile(db_raw, [2, 98])
    print(f"dB stretch: {vmin:.1f} .. {vmax:.1f}", flush=True)

    # corrected: decimate for display, same dB stretch
    dw = min(disp_w, W)
    dh2 = max(1, int(round(dw * H / W)))
    with rasterio.open(os.path.join(SCRATCH, f"strip_{(NSTRIP - 1):02d}.tif")) as ds:
        pass  # ensure strips exist; they're read below
    # rebuild the full ortho for display decimation (strips are already stitched)
    with rasterio.open(os.path.join(SCRATCH, f"strip_00.tif")) as ds0:
        pass
    # read ortho from scratch for decimation — reuse the stitched array if available
    corr = ortho  # reuse the already-stacked result
    # decimate:
    from rasterio.io import MemoryFile
    with MemoryFile() as memfile:
        out_tf = win_transform(Window(COL0, ROW0, W, H), dem_tf)
        with memfile.open(driver="GTiff", height=ortho.shape[0], width=ortho.shape[1],
                          count=1, dtype="uint16", crs=crs, transform=out_tf,
                          nodata=0) as dst:
            dst.write(ortho, 1)
        with memfile.open() as src:
            corr_disp = src.read(1, out_shape=(dh2, dw), resampling=Resampling.average)
    db_corr = to_db(corr_disp)

    # line 0 is the southern edge (ascending pass): flip so north is up,
    # matching the map panel where DEM row 0 is the northern edge.
    a_raw, a_corr = db_raw[::-1], db_corr
    save(a_raw, os.path.join(FIGOUT, "fig4_uncorrected.png"),
         "Uncorrected SAR-Scene", vmin, vmax)
    save(a_corr, os.path.join(FIGOUT, "fig5_corrected.png"),
         "Corrected SAR-Scene", vmin, vmax)
    print("done")


if __name__ == "__main__":
    main()