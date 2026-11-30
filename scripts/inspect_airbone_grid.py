"""
inspect_airborne_grid.py - check that the gridded airborne data (HR) and the S5P L3 data (LR) are sensible
and that the two grids really line up.

Run it after grid_airborne_ny.py. It reads <out-dir>/pairs_index.csv, and for every selected day saves
<out-dir>/figures/inspect_<day>.png, then one summary figure over all days (inspect_all_days.png).

Usage
-----
    python inspect_airborne_grid.py
    python inspect_airborne_grid.py --day 20180719
    python inspect_airborne_grid.py --out-dir /scratch4/willwu/datas/NY/airbone_grid_k4 --no-coast

Dependencies: numpy, matplotlib, rasterio (cartopy only for the optional coastline; it needs internet the
first time to download Natural Earth, otherwise the maps are drawn without coastline)

What every figure shows (all values in 1e15 molec/cm2, the unit of the paper; 1 mol/m2 = 60221 of these)
-------------------------------------------------------------------------------------------------------
Row 1  S5P L3 (LR) | airborne gridded (HR) | airborne averaged to the LR cells | S5P - airborne at LR
Row 2  HR coverage | mean measurement time | ZOOM on HR with the LR cell edges | ZOOM on LR with the same edges
Row 3  scatter S5P vs airborne@LR | value distributions | text: grid checks + statistics

How to read it
--------------
* Row 1, panels 1 and 3 must look like the same field at the same scale (the airborne one is only drawn where
  >= 75 % of the LR cell is covered). Plumes and the coastline must sit at the same place.
* The zoom is the grid test: LR edges (white lines) must cut the HR image into k x k blocks, and the LR
  value of a block must match the average colour of the HR cells inside it. A shifted or distorted image
  would mean the grids are misaligned.
* Panel S5P - airborne: expect S5P to be LOWER than the airborne data (blue), mostly over polluted cells.
  The paper finds S5P v1.2 low by about 19 % (median) with an RMA slope of about 0.68 and intercept
  +0.6e15, r2 = 0.96 (L2 footprints, cloud/albedo filters applied). Here S5P is the offline L3 product,
  regridded to 0.01 deg and without those filters, so expect a similar sign but not the same numbers.
* HR coverage should be ~1 inside the swaths (up to 2 where swaths overlap) and 0 outside.
* The time map shows when each cell was measured; it should stay within +-30 min of the overpass.
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")          # headless backend: required on a server (SSH)

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.collections import LineCollection
from matplotlib.gridspec import GridSpec

MOL15 = 6.02214076e19 / 1e15   # mol/m2 -> 1e15 molec/cm2
M_PER_DEG_LAT = 111_132.0
M_PER_DEG_LON_EQ = 111_320.0
NYC = (-74.0060, 40.7128)


# --------------------------------------------------------------------------- helpers
def read_lr(path):
    with rasterio.open(path) as src:
        a = src.read(1).astype("float64")
        nodata, tr = src.nodata, src.transform
    if nodata is not None and np.isfinite(nodata):
        a[a == nodata] = np.nan
    a[a == 0] = np.nan                       # same convention as the gridding script
    return a, tr


def load_coast(bounds):
    """Coastline segments (lon, lat) intersecting the box, or None if cartopy / the data is not available."""
    try:
        import cartopy.io.shapereader as shpreader
        path = shpreader.natural_earth(resolution="50m", category="physical", name="coastline")
        segs = []
        for geom in shpreader.Reader(path).geometries():
            for g in getattr(geom, "geoms", [geom]):
                xy = np.asarray(g.coords)
                if xy[:, 0].max() >= bounds[0] and xy[:, 0].min() <= bounds[2] and \
                        xy[:, 1].max() >= bounds[1] and xy[:, 1].min() <= bounds[3]:
                    segs.append(xy[:, :2])
        return segs
    except Exception as e:                                   # no cartopy, no internet, ...
        print(f"(coastline not available: {e.__class__.__name__}; maps drawn without it)")
        return None


def block_stats(arr, k):
    """Mean, std and valid fraction of the k x k HR cells inside every LR cell (NaN-aware, no warnings)."""
    h, w = arr.shape
    valid = np.isfinite(arr)
    a = np.where(valid, arr, 0.0)
    shape = (h // k, k, w // k, k)
    cnt = valid.reshape(shape).sum((1, 3))
    s1 = a.reshape(shape).sum((1, 3))
    s2 = (a ** 2).reshape(shape).sum((1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(cnt > 0, s1 / cnt, np.nan)
        var = np.where(cnt > 1, s2 / cnt - mean ** 2, np.nan)
    return mean, np.sqrt(np.clip(var, 0, None)), cnt / k ** 2


def rma(x, y):
    """Reduced major axis fit y = slope * x + intercept (the regression used in the paper) and r2."""
    r = np.corrcoef(x, y)[0, 1]
    slope = np.sign(r) * np.std(y) / np.std(x)
    return slope, np.mean(y) - slope * np.mean(x), r ** 2


def best_window(score, w):
    """Top-left (row, col) and size of the w x w window with the largest sum of `score`."""
    w = min(w, *score.shape)
    ii = np.pad(np.cumsum(np.cumsum(np.nan_to_num(score), 0), 1), ((1, 0), (1, 0)))
    sums = ii[w:, w:] - ii[:-w, w:] - ii[w:, :-w] + ii[:-w, :-w]
    r, c = np.unravel_index(np.argmax(sums), sums.shape)
    return int(r), int(c), w


def extent_of(tr, r0, r1, c0, c1):
    """imshow extent (left, right, bottom, top) of the pixel window [r0:r1, c0:c1] of a grid with transform tr."""
    return (tr.c + c0 * tr.a, tr.c + c1 * tr.a, tr.f + r1 * tr.e, tr.f + r0 * tr.e)


def show(ax, fig, img, ext, title, cmap, vmin, vmax, label, coast, lat_mid, bad="0.88"):
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad(bad)
    im = ax.imshow(img, extent=ext, origin="upper", cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest")
    if coast:
        ax.add_collection(LineCollection(coast, colors="k", linewidths=0.7))
    ax.plot(*NYC, marker="*", color="red", markeredgecolor="k", markersize=11)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect(1 / np.cos(np.deg2rad(lat_mid)))          # equal metres in x and y
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.tick_params(labelsize=7)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label(label, fontsize=8)
    cb.ax.tick_params(labelsize=7)
    return im


def draw_lr_edges(ax, tr_lr, r0, c0, w, color="w"):
    xs = tr_lr.c + (c0 + np.arange(w + 1)) * tr_lr.a
    ys = tr_lr.f + (r0 + np.arange(w + 1)) * tr_lr.e
    ax.vlines(xs, ys.min(), ys.max(), colors=color, linewidths=0.7)
    ax.hlines(ys, xs.min(), xs.max(), colors=color, linewidths=0.7)


# --------------------------------------------------------------------------- one day
def inspect_day(row, args, coast_cache):
    day = row["day"]
    with rasterio.open(row["hr_file"]) as s:
        hr, cov, tm = s.read(1).astype("float64"), s.read(2).astype("float64"), s.read(3).astype("float64")
        tr_hr, tags = s.transform, s.tags()
    lr, tr_lr = read_lr(row["lr_file"])
    k = int(tags["k"])
    min_cov = args.min_lr_coverage if args.min_lr_coverage is not None else float(tags.get("min_lr_coverage", 0.75))
    t_ov = float(tags["overpass_utc_h"])

    # ------------------------------------------------------------------ grid checks (the point of this script)
    checks = []
    ok_shape = hr.shape == (lr.shape[0] * k, lr.shape[1] * k)
    d_origin = max(abs(tr_hr.c - tr_lr.c), abs(tr_hr.f - tr_lr.f))
    d_pix = max(abs(tr_hr.a * k - tr_lr.a), abs(tr_hr.e * k - tr_lr.e))
    checks.append(f"HR shape = LR shape x k : {'OK' if ok_shape else 'FAIL'} ({hr.shape} vs {lr.shape} x {k})")
    checks.append(f"origin offset HR-LR    : {d_origin:.1e} deg {'OK' if d_origin < 1e-9 else 'FAIL'}")
    checks.append(f"k x HR pixel - LR pixel : {d_pix:.1e} deg {'OK' if d_pix < 1e-9 else 'FAIL'}")
    if not ok_shape:
        print(f"  !! {day}: grid shapes do not match, skipping figure")
        return None

    hr15, lr15 = hr * MOL15, lr * MOL15
    air_lr, std_lr, frac = block_stats(hr15, k)
    sel = np.isfinite(lr15) & (frac >= min_cov)
    air_sel = np.where(sel, air_lr, np.nan)
    valid_hr = np.isfinite(hr15)
    if not valid_hr.any():
        print(f"  !! {day}: no valid HR cell")
        return None

    lat_mid = 0.5 * (tr_hr.f + tr_hr.f + tr_hr.e * hr.shape[0])
    cell_m = (abs(tr_hr.a) * M_PER_DEG_LON_EQ * np.cos(np.deg2rad(lat_mid)), abs(tr_hr.e) * M_PER_DEG_LAT)

    # ------------------------------------------------------------------ crop around the airborne data
    rows, cols = np.where(valid_hr.any(1))[0], np.where(valid_hr.any(0))[0]
    m = args.margin
    r0, r1 = max(rows.min() // k - m, 0), min(rows.max() // k + 1 + m, lr.shape[0])
    c0, c1 = max(cols.min() // k - m, 0), min(cols.max() // k + 1 + m, lr.shape[1])
    ext = extent_of(tr_lr, r0, r1, c0, c1)
    crop_lr = lambda a: a[r0:r1, c0:c1]
    crop_hr = lambda a: a[r0 * k:r1 * k, c0 * k:c1 * k]

    vals = np.concatenate([hr15[valid_hr], lr15[sel]]) if sel.any() else hr15[valid_hr]
    vmax = max(float(np.nanpercentile(vals, 98)), 1.0)

    # ------------------------------------------------------------------ statistics
    if sel.sum() >= 3 and np.std(air_sel[sel]) > 0:
        x, y = air_sel[sel], lr15[sel]
        slope, icpt, r2 = rma(x, y)
        big = x > 1.0
        med_pct = float(np.median((y[big] - x[big]) / x[big]) * 100) if big.any() else np.nan
        stats = (f"S5P (y) vs airborne@LR (x), N = {sel.sum()} LR cells\n"
                 f"RMA: y = {slope:.2f} x {icpt:+.2f}  (r2 = {r2:.2f})\n"
                 f"mean S5P - airborne = {np.mean(y - x):+.2f}   median % diff = {med_pct:+.0f} %\n"
                 f"(paper, L2 footprints: y = 0.68 x +0.6, r2 = 0.96, median -19 %)")
    else:
        x = y = np.array([])
        slope = icpt = r2 = med_pct = np.nan
        stats = "not enough usable LR cells for a regression"

    # ------------------------------------------------------------------ figure
    fig = plt.figure(figsize=(22, 15))
    gs = GridSpec(3, 4, figure=fig, hspace=0.32, wspace=0.28)
    ax = lambda i, j: fig.add_subplot(gs[i, j])
    lab = "NO$_2$ (1e15 molec/cm$^2$)"
    fig.suptitle(f"{day}  -  {os.path.basename(row['lr_file'])}  -  k = {k}  "
                 f"(HR cell {cell_m[0]:.0f} m E-W x {cell_m[1]:.0f} m N-S)", fontsize=14, fontweight="bold")

    show(ax(0, 0), fig, crop_lr(lr15), ext, "S5P L3 (LR), all valid cells", "viridis", 0, vmax, lab,
         coast_cache, lat_mid)
    ax_hr = ax(0, 1)
    show(ax_hr, fig, crop_hr(hr15), ext, "airborne GCAS gridded (HR)", "viridis", 0, vmax, lab,
         coast_cache, lat_mid)
    show(ax(0, 2), fig, crop_lr(air_sel), ext, f"airborne averaged to LR cells (>= {min_cov:.0%} covered)",
         "viridis", 0, vmax, lab, coast_cache, lat_mid)
    d = lr15 - air_sel
    dmax = max(float(np.nanpercentile(np.abs(d[sel]), 98)), 0.5) if sel.any() else 1.0
    show(ax(0, 3), fig, crop_lr(d), ext, "S5P - airborne@LR", "RdBu_r", -dmax, dmax, "difference (1e15)",
         coast_cache, lat_mid)

    cov_show = np.where(cov > 0, cov, np.nan)
    show(ax(1, 0), fig, crop_hr(cov_show), ext, "HR coverage (area covered / cell area)", "magma_r", 0, 2,
         "coverage", coast_cache, lat_mid)
    tmin, tmax = np.nanmin(tm), np.nanmax(tm)
    show(ax(1, 1), fig, crop_hr(tm), ext, f"mean measurement time, overpass est. {t_ov:.2f} UTC", "plasma",
         tmin, max(tmax, tmin + 0.01), "UTC hours", coast_cache, lat_mid)

    # zoom on the best-covered, most structured 12 x 12 LR cells
    score = frac * (1 + np.nan_to_num(std_lr) / max(np.nanmax(std_lr), 1e-9))
    zr, zc, w = best_window(score, args.zoom_cells)
    zext = extent_of(tr_lr, zr, zr + w, zc, zc + w)
    za = ax(1, 2)
    zhr = hr15[zr * k:(zr + w) * k, zc * k:(zc + w) * k]
    show(za, fig, zhr, zext, f"ZOOM HR + LR cell edges ({w}x{w} LR cells)", "viridis", 0, vmax, lab, None, lat_mid)
    draw_lr_edges(za, tr_lr, zr, zc, w)
    zb = ax(1, 3)
    show(zb, fig, lr15[zr:zr + w, zc:zc + w], zext, "ZOOM LR (S5P) same window", "viridis", 0, vmax, lab, None, lat_mid)
    draw_lr_edges(zb, tr_lr, zr, zc, w)

    # scatter
    sa = ax(2, 0)
    if x.size:
        sa.scatter(x, y, s=5, alpha=0.35, color="tab:blue", edgecolors="none")
        lim = max(x.max(), y.max()) * 1.05
        sa.plot([0, lim], [0, lim], "k--", lw=1, label="1:1")
        sa.plot([0, lim], [icpt, slope * lim + icpt], "r-", lw=1.3, label="RMA fit")
        sa.set_xlim(0, lim)
        sa.set_ylim(min(0, y.min()), lim)
        sa.legend(fontsize=8)
    sa.set_xlabel("airborne averaged to LR cell (1e15)", fontsize=9)
    sa.set_ylabel("S5P L3 (1e15)", fontsize=9)
    sa.set_title("S5P vs airborne", fontsize=10, fontweight="bold")
    sa.grid(alpha=0.3)

    # distributions
    ha = ax(2, 1)
    top = vmax * 1.6
    bins = np.linspace(min(0, np.nanmin(hr15[valid_hr])), top, 50)
    ha.hist(hr15[valid_hr], bins=bins, density=True, alpha=0.55, label="airborne HR cells", color="tab:green")
    if sel.any():
        ha.hist(lr15[sel], bins=bins, density=True, alpha=0.55, label="S5P LR cells (usable)", color="tab:blue")
    ha.set_xlabel("NO$_2$ (1e15 molec/cm$^2$)", fontsize=9)
    ha.set_ylabel("density", fontsize=9)
    ha.set_title("value distributions", fontsize=10, fontweight="bold")
    ha.legend(fontsize=8)

    # text
    ta = ax(2, 2)
    ta.axis("off")
    area_km2 = valid_hr.sum() * cell_m[0] * cell_m[1] / 1e6
    lines = ["GRID CHECKS"] + checks + [
        "",
        "COVERAGE",
        f"valid HR cells : {valid_hr.sum()}  (~{area_km2:.0f} km2)",
        f"usable LR cells: {sel.sum()}  (S5P valid and >= {min_cov:.0%} HR coverage)",
        f"HR coverage in valid cells: median {np.nanmedian(cov[valid_hr]):.2f}, "
        f"95th pct {np.nanpercentile(cov[valid_hr], 95):.2f}",
        "",
        "TIME",
        f"overpass est. {t_ov:.2f} UTC, window +-{tags.get('dt_min', '?')} min",
        f"measurement time in valid cells {np.nanmin(tm[valid_hr]):.2f}..{np.nanmax(tm[valid_hr]):.2f} UTC",
        "",
        "VALUES (1e15 molec/cm2)",
        f"airborne HR: median {np.nanmedian(hr15[valid_hr]):.2f}, 95th pct {np.nanpercentile(hr15[valid_hr], 95):.2f}, "
        f"max {np.nanmax(hr15[valid_hr]):.1f}, negative cells {(hr15[valid_hr] < 0).sum()}",
        "",
        "COMPARISON",
        stats,
    ]
    ta.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=8.5,
            transform=ta.transAxes)

    # location of the zoom window on the airborne map
    ax_hr.add_patch(plt.Rectangle((zext[0], zext[2]), zext[1] - zext[0], zext[3] - zext[2], fill=False,
                                  edgecolor="red", linewidth=1.5))

    os.makedirs(args.fig_dir, exist_ok=True)
    out = os.path.join(args.fig_dir, f"inspect_{day}.png")
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  {day}: {valid_hr.sum()} HR cells, {sel.sum()} usable LR cells, "
          f"slope {slope:.2f}, r2 {r2:.2f}, median % diff {med_pct:+.0f}  -> {out}")
    for c in checks:
        print("     " + c)
    return dict(day=day, x=x, y=y, slope=slope, icpt=icpt, r2=r2, med=med_pct)


def main():
    ap = argparse.ArgumentParser(description="Inspect the gridded airborne data against the S5P L3 data.")
    ap.add_argument("--out-dir", default="/scratch4/willwu/datas/NY/airbone_grid_k4",
                    help="folder written by grid_airborne_ny.py (contains pairs_index.csv)")
    ap.add_argument("--fig-dir", default=None, help="default: <out-dir>/figures")
    ap.add_argument("--day", nargs="+", default=None, help="only these days, e.g. 20180719")
    ap.add_argument("--min-lr-coverage", type=float, default=None,
                    help="default: value stored in the GeoTIFF tags (0.75)")
    ap.add_argument("--margin", type=int, default=8, help="margin (LR cells) around the data in the maps")
    ap.add_argument("--zoom-cells", type=int, default=12, help="size of the zoom window in LR cells")
    ap.add_argument("--dpi", type=int, default=130)
    ap.add_argument("--no-coast", action="store_true", help="do not try to draw the coastline")
    args = ap.parse_args()
    args.fig_dir = args.fig_dir or os.path.join(args.out_dir, "figures")

    with open(os.path.join(args.out_dir, "pairs_index.csv")) as f:
        rows = [r for r in csv.DictReader(f) if r["selected"] == "1"]
    if args.day:
        rows = [r for r in rows if r["day"] in args.day]
    if not rows:
        raise SystemExit("No selected day in pairs_index.csv (nothing was written by the gridding script?)")

    with rasterio.open(rows[0]["hr_file"]) as s:
        b = s.bounds
    coast = None if args.no_coast else load_coast((b.left, b.bottom, b.right, b.top))

    results = []
    for r in rows:
        res = inspect_day(r, args, coast)
        if res is not None:
            results.append(res)

    # ------------------------------------------------------------------ all days together
    good = [r for r in results if r["x"].size]
    if good:
        X = np.concatenate([r["x"] for r in good])
        Y = np.concatenate([r["y"] for r in good])
        slope, icpt, r2 = rma(X, Y)
        fig, axs = plt.subplots(1, 2, figsize=(15, 6.5))
        cmap = plt.get_cmap("tab10")
        for i, r in enumerate(good):
            axs[0].scatter(r["x"], r["y"], s=5, alpha=0.4, color=cmap(i % 10),
                           label=f"{r['day']} (N={r['x'].size}, slope {r['slope']:.2f})")
        lim = max(X.max(), Y.max()) * 1.05
        axs[0].plot([0, lim], [0, lim], "k--", lw=1, label="1:1")
        axs[0].plot([0, lim], [icpt, slope * lim + icpt], "r-", lw=1.5, label=f"all: y = {slope:.2f}x {icpt:+.2f}, r2 {r2:.2f}")
        axs[0].set_xlim(0, lim)
        axs[0].set_ylim(min(0, Y.min()), lim)
        axs[0].set_xlabel("airborne averaged to LR cell (1e15 molec/cm2)")
        axs[0].set_ylabel("S5P L3 (1e15 molec/cm2)")
        axs[0].set_title("S5P L3 vs airborne, all days", fontweight="bold")
        axs[0].legend(fontsize=8)
        axs[0].grid(alpha=0.3)
        axs[1].bar([r["day"] for r in good], [r["slope"] for r in good], color=[cmap(i % 10) for i in range(len(good))])
        axs[1].axhline(1, color="k", ls="--", lw=1)
        axs[1].axhline(0.68, color="r", ls=":", lw=1, label="paper: 0.68 (L2, v1.2)")
        axs[1].set_ylabel("RMA slope S5P vs airborne")
        axs[1].set_title("slope per day", fontweight="bold")
        axs[1].tick_params(axis="x", rotation=45)
        axs[1].legend(fontsize=8)
        out = os.path.join(args.fig_dir, "inspect_all_days.png")
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"\nAll days: N = {X.size} LR cells, RMA y = {slope:.2f} x {icpt:+.2f}, r2 = {r2:.2f}  -> {out}")


if __name__ == "__main__":
    main()