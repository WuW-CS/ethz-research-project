"""
grid_airborne_ny.py - put the LISTOS GCAS NO2 swath pixels on a regular grid that is an exact
subdivision of the S5P L3 grid (LR), so that every LR cell contains exactly k x k HR cells.

Why this is needed
------------------
The airborne files (LISTOS-GCAS-NO2_..._250MX250M.h5) are NOT gridded: they hold ~200 000 swath pixels
per flight, each with its own centre (LAT/LON), four corners (CORNER_LAT/CORNER_LON), a time (TIME_STAMP,
UTC hours) and a below-aircraft NO2 vertical column (NO2_VCOLBELOWAIRCRAFT, molecules/cm2).
A super-resolution model needs regular arrays, so the pixels are binned onto an HR grid.

What the script does
--------------------
1. LR grid  = the grid of the S5P L3 GeoTIFFs exported from GEE (read from the file, never assumed).
   HR grid  = same origin and extent, pixel size divided by k  ->  HR shape = LR shape * k, exactly.
2. For every flight day it reads the airborne h5 file(s) and removes: fill values (-9999), cloudy pixels
   (CLOUDFLAG != 0) and pixels with invalid geolocation. Negative columns are kept (they are retrieval
   noise around zero, removing them would bias the cell means upwards).
3. Time matching: S5P overpass time = start time in the L3 file name + OVERPASS_OFFSET_MIN, only airborne
   pixels within +-DT_MIN of it are kept (the paper uses +-30 min).
4. Area-weighted binning: every pixel is a quadrilateral (its 4 corners). It is sampled with s x s points
   and each point carries area/s^2, so a pixel contributes to each HR cell in proportion to its overlap.
   Where two swaths overlap, both contribute (area-weighted mean), as in the paper's 250 m matrix.
5. If a day has several S5P files (two consecutive orbits can both see NYC), the file whose overpass gives
   the most usable LR cells is selected.
6. Writes one GeoTIFF per day (HR grid, same CRS as the LR file) and pairs_index.csv.

Output GeoTIFF bands (float32, NaN = no data), all on the HR grid
    1 no2_trop_col_mol_m2 : airborne NO2, mol/m2 (same unit as the GEE L3 band, so LR and HR are comparable)
    2 coverage            : covered area / cell area (1 = fully covered, >1 = overlapping swaths)
    3 time_utc_h          : area-weighted mean measurement time (UTC hours)
Band 1 is NaN where coverage < --min-hr-coverage.

Usage (run it from anywhere, paths are absolute)
------------------------------------------------
    python grid_airborne_ny.py
    python grid_airborne_ny.py --k 4 --days 20180719 20180806
    python grid_airborne_ny.py --column 1            # WRF-Chem based AMF instead of NAM-CMAQ
    python grid_airborne_ny.py --no-time-filter      # keep all airborne pixels of the day

Dependencies: numpy, h5py, rasterio

Choices worth knowing
---------------------
* k = 4 : with a 0.01 deg L3 grid the HR cell is 0.0025 deg = about 278 m (N-S) x 210 m (E-W) at 41 N,
  i.e. the native airborne pixel size (~250 m). A larger k would only interpolate, not add information.
* --column 0 (default) is the retrieval with the 12 km NAM-CMAQ a priori profile, the one used in
  Judd et al. (2020). Column 1 uses the 4 km WRF-Chem profile (README: [1] NAMCMAQ, [2] WRFCHEM).
* The overpass offset (11.6 min after the L3 file start time) is MY ESTIMATE, not a value from the paper:
  I assumed the file starts at the orbit's ascending node and NYC is ~41 degrees of orbital arc later.
  It is consistent with the paper's coincidence counts (0 on 5 Aug, few on 6 Aug) but check it if you
  can; with the +-30 min window an error of a few minutes does not matter. Per-pixel times are kept in
  band 3, so you can re-filter later.
"""
import argparse
import csv
import glob
import os
import re
from datetime import datetime

import h5py
import numpy as np
import rasterio
from rasterio.transform import Affine

# --------------------------------------------------------------------------- constants
FILL = -9999.0                       # fill value of all parameters (README)
MOLEC_CM2_PER_MOL_M2 = 6.02214076e19  # 1 mol/m2 = 6.022e23 molec / 1e4 cm2
M_PER_DEG_LAT = 111_132.0
M_PER_DEG_LON_EQ = 111_320.0         # multiply by cos(lat)
OVERPASS_OFFSET_MIN = 11.6           # S5P overpass over NYC = L3 file start + this (estimate, see docstring)
DT_MIN = 30.0                        # time window of the paper


# --------------------------------------------------------------------------- LR side
def read_lr(path):
    """Read a GEE L3 GeoTIFF: returns (array with NaN for no data, affine transform, crs)."""
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float64")
        nodata = src.nodata
        transform, crs = src.transform, src.crs
    if nodata is not None and np.isfinite(nodata):
        arr[arr == nodata] = np.nan
    arr[arr == 0] = np.nan           # exact 0 = masked pixel exported as 0 (same convention as the inspect script)
    return arr, transform, crs


def lr_start_time(path):
    """Start time of the S5P orbit parsed from the GEE file name (20180719T171554_...tif) -> (datetime, hours)."""
    m = re.match(r"(\d{8})T(\d{6})_", os.path.basename(path))
    if m is None:
        return None, None
    d = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    return d, d.hour + d.minute / 60 + d.second / 3600


class HRGrid:
    """HR grid = LR grid with pixels divided by k (same origin, so the subdivision is exact)."""

    def __init__(self, lr_transform, lr_shape, k):
        if abs(lr_transform.b) > 0 or abs(lr_transform.d) > 0 or lr_transform.e >= 0:
            raise ValueError("The LR GeoTIFF must be north-up (no rotation).")
        self.k = k
        self.lr_shape = lr_shape
        self.lr_transform = lr_transform
        self.transform = lr_transform * Affine.scale(1.0 / k, 1.0 / k)       # a/k, e/k, same origin
        self.x0, self.y0 = lr_transform.c, lr_transform.f
        self.dx, self.dy = lr_transform.a / k, -lr_transform.e / k           # both > 0, degrees
        self.shape = (lr_shape[0] * k, lr_shape[1] * k)
        rows = np.arange(self.shape[0])
        lat_c = self.y0 - (rows + 0.5) * self.dy
        # area of one HR cell in m2, per row (cells get narrower in metres towards the pole)
        self.cell_area_row = (self.dx * M_PER_DEG_LON_EQ * np.cos(np.deg2rad(lat_c))) * (self.dy * M_PER_DEG_LAT)

    @property
    def bounds(self):  # lon_min, lat_min, lon_max, lat_max
        return (self.x0, self.y0 - self.shape[0] * self.dy, self.x0 + self.shape[1] * self.dx, self.y0)


def block_valid_fraction(valid_hr, k):
    """Fraction of valid HR cells inside every LR cell (valid_hr is a bool array on the HR grid)."""
    h, w = valid_hr.shape
    return valid_hr.reshape(h // k, k, w // k, k).mean(axis=(1, 3))


# --------------------------------------------------------------------------- airborne side
def read_airborne(path, column, keep_cloudy=False):
    """Read one GCAS NO2 h5 file. Returns a dict of 1-D / (N,4) arrays containing only usable pixels."""
    with h5py.File(path, "r") as h:
        g = h["GEOLOCATION_PARAMETERS"]
        lat, lon = g["LAT"][:], g["LON"][:]
        clat, clon = g["CORNER_LAT"][:], g["CORNER_LON"][:]
        t = g["TIME_STAMP"][:]                                   # UTC hours
        vc = h["SCIENCE_PRODUCTS/NO2_VCOLBELOWAIRCRAFT"][:, column]   # molecules/cm2
        cf = h["SCENE_INFORMATION/CLOUDFLAG"][:]

    def good(a):  # finite and not the -9999 fill (negative real values must NOT be dropped)
        return np.isfinite(a) & (np.abs(a - FILL) > 0.5)

    n_total = vc.size
    ok_fill = good(vc) & good(t) & good(lat) & good(lon) & good(clat).all(1) & good(clon).all(1)
    ok_cloud = (cf == 0) if not keep_cloudy else np.ones_like(ok_fill)
    ok = ok_fill & ok_cloud
    info = dict(n_total=n_total, n_fill=int((~ok_fill).sum()),
                n_cloud=int((ok_fill & ~ok_cloud).sum()), n_kept=int(ok.sum()))
    return dict(clat=clat[ok], clon=clon[ok], t=t[ok], vc=vc[ok]), info


def order_corners(clat, clon):
    """Sort the 4 corners of every pixel by angle around its centre, so that they are in cyclic order
    whatever order the file stores them in (needed for the area and for the interpolation inside)."""
    cy = clat.mean(1, keepdims=True)
    cx = clon.mean(1, keepdims=True)
    ang = np.arctan2(clat - cy, (clon - cx) * np.cos(np.deg2rad(cy)))
    idx = np.argsort(ang, axis=1)
    return np.take_along_axis(clat, idx, 1), np.take_along_axis(clon, idx, 1)


def quad_area_m2(clat, clon):
    """Area of the quadrilaterals (shoelace formula in local metres)."""
    cy = clat.mean(1, keepdims=True)
    cx = clon.mean(1, keepdims=True)
    x = (clon - cx) * M_PER_DEG_LON_EQ * np.cos(np.deg2rad(cy))
    y = (clat - cy) * M_PER_DEG_LAT
    return 0.5 * np.abs((x * np.roll(y, -1, 1) - np.roll(x, -1, 1) * y).sum(1))


def subsample_points(clat, clon, s):
    """s x s points inside every quadrilateral (bilinear interpolation of the ordered corners) -> (N, s*s)."""
    u = (np.arange(s) + 0.5) / s
    U, V = np.meshgrid(u, u)
    U, V = U.ravel(), V.ravel()
    w = [(1 - U) * (1 - V), U * (1 - V), U * V, (1 - U) * V]
    lat = sum(clat[:, i:i + 1] * w[i] for i in range(4))
    lon = sum(clon[:, i:i + 1] * w[i] for i in range(4))
    return lat, lon


class DayData:
    """All usable airborne pixels of one flight day, with their HR cell indices precomputed."""

    def __init__(self, files, grid, column, s, keep_cloudy):
        parts, self.info = [], dict(n_total=0, n_fill=0, n_cloud=0, n_kept=0)
        for f in files:
            d, inf = read_airborne(f, column, keep_cloudy)
            parts.append(d)
            for key in self.info:
                self.info[key] += inf[key]
        cat = lambda name: np.concatenate([p[name] for p in parts]) if parts else np.empty(0)
        clat, clon = order_corners(np.concatenate([p["clat"] for p in parts]),
                                   np.concatenate([p["clon"] for p in parts]))
        self.t, self.vc = cat("t"), cat("vc")
        self.area = quad_area_m2(clat, clon)                                # (N,) m2
        plat, plon = subsample_points(clat, clon, s)                        # (N, s*s)
        self.rows = np.floor((grid.y0 - plat) / grid.dy).astype(np.int64)
        self.cols = np.floor((plon - grid.x0) / grid.dx).astype(np.int64)
        self.inside = ((self.rows >= 0) & (self.rows < grid.shape[0]) &
                       (self.cols >= 0) & (self.cols < grid.shape[1]))      # (N, s*s)
        self.n_sub = s * s
        self.centre_lat, self.centre_lon = clat.mean(1), clon.mean(1)
        self.grid = grid

    def grid_hr(self, pix_mask, min_cov):
        """Area-weighted binning of the selected pixels. Returns (no2 mol/m2, coverage, mean time) on the HR grid."""
        g = self.grid
        keep = self.inside & pix_mask[:, None]
        flat = (self.rows * g.shape[1] + self.cols)[keep]
        w = np.broadcast_to((self.area / self.n_sub)[:, None], keep.shape)[keep]          # m2 per sample point
        v = np.broadcast_to(self.vc[:, None], keep.shape)[keep]
        t = np.broadcast_to(self.t[:, None], keep.shape)[keep]
        n = g.shape[0] * g.shape[1]
        sw = np.bincount(flat, weights=w, minlength=n).reshape(g.shape)
        swv = np.bincount(flat, weights=w * v, minlength=n).reshape(g.shape)
        swt = np.bincount(flat, weights=w * t, minlength=n).reshape(g.shape)
        cov = sw / g.cell_area_row[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            no2 = swv / sw / MOLEC_CM2_PER_MOL_M2                           # molec/cm2 -> mol/m2
            tm = swt / sw
        bad = (cov < min_cov) | (sw == 0)
        no2[bad] = np.nan
        tm[sw == 0] = np.nan
        return no2, cov, tm


# --------------------------------------------------------------------------- output
def write_hr_tif(path, no2, cov, tm, grid, crs, tags):
    with rasterio.open(path, "w", driver="GTiff", height=grid.shape[0], width=grid.shape[1], count=3,
                       dtype="float32", crs=crs, transform=grid.transform, nodata=np.nan,
                       compress="deflate") as dst:
        for i, (arr, name) in enumerate([(no2, "no2_trop_col_mol_m2"), (cov, "coverage"),
                                         (tm, "time_utc_h")], start=1):
            dst.write(arr.astype("float32"), i)
            dst.set_band_description(i, name)
        dst.update_tags(**{k: str(v) for k, v in tags.items()})


def main():
    ap = argparse.ArgumentParser(description="Grid LISTOS GCAS NO2 swath pixels onto the S5P L3 grid / k.")
    ap.add_argument("--lr-dir", default="/scratch4/willwu/datas/NY", help="folder with the L3 GeoTIFFs from GEE")
    ap.add_argument("--air-dir", default="/scratch4/willwu/datas/NY/airbone", help="folder with the GCAS NO2 .h5 files")
    ap.add_argument("--out-dir", default=None, help="default: <lr-dir>/airbone_grid_k<k>")
    ap.add_argument("--k", type=int, default=4, help="subdivision factor: HR pixel = LR pixel / k (default 4)")
    ap.add_argument("--subsamples", type=int, default=4, help="s: every pixel is sampled with s x s points")
    ap.add_argument("--column", type=int, default=0, choices=[0, 1],
                    help="0 = NAM-CMAQ a priori (paper, default), 1 = WRF-Chem a priori")
    ap.add_argument("--min-hr-coverage", type=float, default=0.5,
                    help="an HR cell is valid if >= this fraction of its area is covered (default 0.5)")
    ap.add_argument("--min-lr-coverage", type=float, default=0.75,
                    help="an LR cell is usable if >= this fraction of its HR cells are valid (paper: 75 %%)")
    ap.add_argument("--overpass-offset-min", type=float, default=OVERPASS_OFFSET_MIN,
                    help="S5P overpass over NYC = L3 file start + this many minutes (estimate)")
    ap.add_argument("--dt-min", type=float, default=DT_MIN, help="time window around the overpass (minutes)")
    ap.add_argument("--no-time-filter", action="store_true", help="keep all airborne pixels of the day")
    ap.add_argument("--keep-cloudy", action="store_true", help="do not apply the CLOUDFLAG")
    ap.add_argument("--days", nargs="+", default=None, help="only these days, e.g. 20180719 20180806")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(args.lr_dir, f"airbone_grid_k{args.k}")
    os.makedirs(out_dir, exist_ok=True)

    # ------------------------------------------------------------------ inputs
    lr_files = sorted(glob.glob(os.path.join(args.lr_dir, "*.tif")))     # not recursive: skips L3_NO2_mean/
    air_files = sorted(glob.glob(os.path.join(args.air_dir, "LISTOS-GCAS-NO2_*_250MX250M.h5")))
    # keep only files that hold a vertical column (the Oct 2018 'RA' files only have NO2_SLCOL slant columns)
    def has_vcol(p):
        with h5py.File(p, "r") as h:
            return "SCIENCE_PRODUCTS/NO2_VCOLBELOWAIRCRAFT" in h
    no_v = [f for f in air_files if not has_vcol(f)]
    if no_v:
        print("skipped (no NO2_VCOLBELOWAIRCRAFT, slant column only):", [os.path.basename(f) for f in no_v])
    air_files = [f for f in air_files if f not in no_v]
    if not lr_files or not air_files:
        raise SystemExit(f"Nothing to do: {len(lr_files)} L3 files in {args.lr_dir}, "
                         f"{len(air_files)} airborne files in {args.air_dir}")

    air_by_day = {}
    for f in air_files:
        m = re.search(r"_(\d{8})_R\d+_(AM|PM)_", os.path.basename(f))
        if m:
            air_by_day.setdefault(m.group(1), []).append(f)

    lr_by_day = {}
    for f in lr_files:
        d, _ = lr_start_time(f)
        if d is not None:
            lr_by_day.setdefault(d.strftime("%Y%m%d"), []).append(f)

    lr0, lr_transform, lr_crs = read_lr(lr_files[0])
    lr_shape = lr0.shape
    grid = HRGrid(lr_transform, lr_shape, args.k)
    lat_mid = 0.5 * (grid.bounds[1] + grid.bounds[3])
    print(f"LR grid : {lr_shape[1]} x {lr_shape[0]} cells of {lr_transform.a:.5f} x {-lr_transform.e:.5f} deg, "
          f"CRS {lr_crs}")
    print(f"HR grid : {grid.shape[1]} x {grid.shape[0]} cells of {grid.dx:.5f} x {grid.dy:.5f} deg = "
          f"{grid.dx * M_PER_DEG_LON_EQ * np.cos(np.deg2rad(lat_mid)):.0f} m (E-W) x "
          f"{grid.dy * M_PER_DEG_LAT:.0f} m (N-S) at {lat_mid:.1f} N   (k = {args.k})")
    print(f"Box     : lon {grid.bounds[0]:.3f}..{grid.bounds[2]:.3f}, lat {grid.bounds[1]:.3f}..{grid.bounds[3]:.3f}\n")

    days = sorted(d for d in air_by_day if (args.days is None or d in args.days))
    index_rows = []

    for day in days:
        print(f"=== {day} " + "=" * 60)
        cands = lr_by_day.get(day, [])
        if not cands:
            print("  no S5P L3 file for this day -> skipped (airborne data cannot be paired)\n")
            continue

        dd = DayData(air_by_day[day], grid, args.column, args.subsamples, args.keep_cloudy)
        inf = dd.info
        print(f"  airborne files   : {[os.path.basename(f) for f in air_by_day[day]]}")
        print(f"  pixels           : total {inf['n_total']} | fill/invalid {inf['n_fill']} | cloudy {inf['n_cloud']} "
              f"| kept {inf['n_kept']}")
        if inf["n_kept"] == 0:
            print("  nothing usable -> skipped\n")
            continue
        in_box = dd.inside.any(1)
        print(f"  inside LR box    : {in_box.sum()} pixels ({in_box.mean():.1%}) | airborne time "
              f"{dd.t.min():.2f}..{dd.t.max():.2f} UTC")
        if in_box.any():
            la, lo = dd.centre_lat[in_box], dd.centre_lon[in_box]
            b = grid.bounds
            edge = 0.02          # degrees; transit/ferry legs cross the box edge, so only warn if MANY pixels are there
            near = (lo < b[0] + edge) | (lo > b[2] - edge) | (la < b[1] + edge) | (la > b[3] - edge)
            print(f"  data bbox in box : lon {lo.min():.3f}..{lo.max():.3f}, lat {la.min():.3f}..{la.max():.3f}"
                  + (f"   <-- {near.mean():.1%} of the pixels are within {edge} deg of the box edge: the raster may "
                     f"be cut by the LR box (consider a larger GEE region)" if near.mean() > 0.02 else ""))

        results = []
        for lr_path in cands:
            lr, _, _ = read_lr(lr_path)
            d0, h0 = lr_start_time(lr_path)
            t_ov = h0 + args.overpass_offset_min / 60
            mask = np.ones(dd.t.shape, bool) if args.no_time_filter else (np.abs(dd.t - t_ov) <= args.dt_min / 60)
            no2, cov, tm = dd.grid_hr(mask, args.min_hr_coverage)
            valid_hr = np.isfinite(no2)
            frac = block_valid_fraction(valid_hr, args.k)
            lr_ok = np.isfinite(lr) & (frac >= args.min_lr_coverage)
            res = dict(lr_path=lr_path, t_start=h0, t_ov=t_ov, n_pix=int(mask.sum()), n_hr=int(valid_hr.sum()),
                       n_lr=int(lr_ok.sum()), no2=no2, cov=cov, tm=tm)
            results.append(res)
            print(f"  candidate {os.path.basename(lr_path)}: start {h0:.2f} UTC -> overpass ~{t_ov:.2f} UTC | "
                  f"airborne pixels in window {res['n_pix']} | valid HR cells {res['n_hr']} | "
                  f"usable LR cells (S5P valid and >= {args.min_lr_coverage:.0%} HR coverage) {res['n_lr']}")

        best = max(results, key=lambda r: (r["n_lr"], r["n_hr"]))
        if best["n_lr"] == 0:
            print("  -> no usable LR cell for any S5P file (check the time window / overpass offset / S5P masking)\n")
        else:
            stem = os.path.splitext(os.path.basename(best["lr_path"]))[0]
            out_path = os.path.join(out_dir, f"{stem}_airborne_k{args.k}.tif")
            tags = dict(k=args.k, day=day, lr_file=best["lr_path"],
                        air_files=";".join(os.path.basename(f) for f in air_by_day[day]),
                        column=args.column, subsamples=args.subsamples,
                        min_hr_coverage=args.min_hr_coverage, min_lr_coverage=args.min_lr_coverage,
                        overpass_utc_h=f"{best['t_ov']:.4f}",
                        dt_min=("none" if args.no_time_filter else args.dt_min),
                        units="no2: mol/m2; coverage: area fraction; time: UTC hours")
            write_hr_tif(out_path, best["no2"], best["cov"], best["tm"], grid, lr_crs, tags)
            print(f"  -> selected {os.path.basename(best['lr_path'])}, written {out_path}\n")

        for r in results:
            index_rows.append(dict(day=day, lr_file=r["lr_path"], selected=int(r is best and best["n_lr"] > 0),
                                   hr_file=(out_path if (r is best and best["n_lr"] > 0) else ""),
                                   k=args.k, est_overpass_utc_h=round(r["t_ov"], 3),
                                   airborne_pixels_in_window=r["n_pix"], valid_hr_cells=r["n_hr"],
                                   usable_lr_cells=r["n_lr"]))

    if index_rows:
        idx_path = os.path.join(out_dir, "pairs_index.csv")
        with open(idx_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(index_rows[0].keys()))
            w.writeheader()
            w.writerows(index_rows)
        print(f"Index written: {idx_path}")


if __name__ == "__main__":
    main()