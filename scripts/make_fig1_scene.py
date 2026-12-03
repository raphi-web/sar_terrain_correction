"""Blog figure 1: Sentinel-1 GRD scene vs DEM hillshade, same footprint.

Run:
    conda run -n geo python scripts/make_fig1_scene.py
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyproj import Transformer
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import map_coordinates
import rasterio
from rasterio.enums import Resampling

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

OUT = os.path.join(ROOT, "docs", "figures")

BG = "#ffffff"
FG = "#1f2430"
C1, C2, C3, C4, C5 = "#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": FG, "axes.labelcolor": FG, "text.color": FG,
    "xtick.color": FG, "ytick.color": FG, "axes.grid": True,
    "grid.color": "#d9dde3", "grid.linewidth": 0.6,
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "legend.frameon": False, "figure.dpi": 150,
})

# ---- SAFE GRD (radar geometry) ------------------------------------------
safe = os.path.join(
    ROOT,
    "S1D_IW_GRDH_1SDV_20261031T165004_20261031T165029_005262_00A00B_5EE3_COG.SAFE",
    "S1D_IW_GRDH_1SDV_20261031T165004_20261031T165029_005262_00A00B_5EE3_COG.SAFE",
    "measurement",
    "s1d-iw-grd-vv-20261031t165004-20261031t165029-005262-00a00b-001-cog.tiff",
)
h, w = 800, 1260
with rasterio.open(safe) as ds:
    dn = ds.read(1, out_shape=(h, w), resampling=Resampling.average).astype(np.float32)
    nlines, nsamp = ds.height, ds.width
db = 20 * np.log10(np.maximum(dn, 1))
db[dn <= 0] = np.nan
vmin, vmax = np.nanpercentile(db, [2, 98])

# ---- DEM hillshade, mapped into the SAR image grid -----------------------
dem_path = os.path.join(ROOT, "dem_ellipsoidal.tif")
with rasterio.open(dem_path) as ds:
    dem = ds.read(1).astype(np.float32)
    dem[dem == ds.nodata] = np.nan
    dem_tf, dem_crs = ds.transform, ds.crs
gy, gx = np.gradient(dem, 26.03)
slope = np.arctan(np.hypot(gx, gy))
aspect = np.arctan2(-gx, gy)
az, alt = np.radians(315), np.radians(45)
hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)

from sargeo import io
G, _ = io.grid()
LAT, LON = 3, 4
PIX, LINE = 2, 1
g_lines, g_pix = np.unique(G[:, LINE]), np.unique(G[:, PIX])
order = np.lexsort((G[:, PIX], G[:, LINE]))
lat_g = G[order, LAT].reshape(len(g_lines), len(g_pix))
lon_g = G[order, LON].reshape(len(g_lines), len(g_pix))
ll, pp = np.meshgrid((np.arange(h) + 0.5) * nlines / h, (np.arange(w) + 0.5) * nsamp / w, indexing="ij")
q = np.column_stack([ll.ravel(), pp.ravel()])
lat_q = RegularGridInterpolator((g_lines, g_pix), lat_g, bounds_error=False, fill_value=None)(q)
lon_q = RegularGridInterpolator((g_lines, g_pix), lon_g, bounds_error=False, fill_value=None)(q)
e, n = Transformer.from_crs("EPSG:4326", dem_crs, always_xy=True).transform(lon_q, lat_q)
col, row = ~dem_tf * (e, n)
hs_sar = map_coordinates(hs, [row - 0.5, col - 0.5], order=1, cval=np.nan).reshape(h, w)
hs_sar[np.isnan(db)] = np.nan

# ---- render --------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.9))
ax[0].imshow(db[::-1], cmap="gray", vmin=vmin, vmax=vmax)
ax[0].set_title("Sentinel-1 IW GRD VV (dB)")
ax[1].imshow(hs_sar[::-1], cmap="gray", vmin=np.nanpercentile(hs_sar, 2), vmax=np.nanpercentile(hs_sar, 98))
ax[1].set_title("Copernicus DEM hillshade, same footprint")
for a in ax:
    a.set_facecolor(BG)
    a.set_axis_off()
fig.tight_layout()

out_path = os.path.join(OUT, "fig1_scene.png")
fig.savefig(out_path, bbox_inches="tight")
plt.close(fig)
print(f"wrote {out_path}")