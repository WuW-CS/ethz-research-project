"""
analyze_consistency_ny.py - how consistent are S5P L3 NO2 and airborne (GCAS) NO2? When is the correlation high / low?

For every paired day (output of grid_airborne_ny.py) the airborne map is block-averaged to the S5P grid (airborne@LR)
and compared with S5P on the usable cells (S5P valid and >= 75 % airborne coverage). Reported per day:
  N, mean S5P and airborne (1e15 molec/cm2), ratio S5P/airborne (bias), Pearson r, Spearman rho, RMA and OLS slopes,
  spread of the airborne field (std, cv), r_smooth (airborne smoothed to the S5P footprint before comparing),
  time offset flight - overpass, and ratio S5P/airborne per NO2 level (quintiles).
Within a day: tiles of --tile x --tile S5P cells (local bias ratio and local r).

Figures (outputs/consistency_ny/):
  consistency_scatter_all.png   S5P vs airborne@LR, one panel per day
  consistency_summary.png       r vs spread / level / time offset, bias vs NO2 level, r vs r_smooth ...
  consistency_maps_<day>.png    S5P | airborne@LR | S5P - airborne | local ratio S5P/airborne (tiles)
Tables: consistency_summary.csv, consistency_tiles.csv

Run (after grid_airborne_ny.py):   python scripts/analyze_consistency_ny.py
"""
import argparse
import csv
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from scipy.ndimage import gaussian_filter
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import data

DATAS = Path("/scratch4/willwu/datas/NY")
GRID_DIR = DATAS / "airbone_grid_k4"
OUT_DIR = ROOT / "outputs" / "consistency_ny"
MIN_LR_COVERAGE = 0.75
MARGIN = 2
TO_1E15 = 6.02214076e4            # mol/m2 -> 1e15 molec/cm2


def block_mean(a, k):
    h, w = a.shape
    valid = np.isfinite(a)
    shape = (h // k, k, w // k, k)
    cnt = valid.reshape(shape).sum((1, 3))
    s = np.where(valid, a, 0.0).reshape(shape).sum((1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, s / cnt, np.nan), cnt / k ** 2


def nan_smooth(a, sigma):
    valid = np.isfinite(a)
    w = gaussian_filter(valid.astype("float64"), sigma)
    s = gaussian_filter(np.where(valid, a, 0.0), sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(w > 0.05, s / w, np.nan)


def pearson(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if x.size > 2 and np.std(x) > 0 and np.std(y) > 0 else float("nan")


def load_pair(row):
    with rasterio.open(row["hr_file"]) as s:
        hr, tm, k = s.read(1).astype("float64"), s.read(3).astype("float64"), int(s.tags()["k"])
        overpass = float(s.tags()["overpass_utc_h"])
    lr = data.load_tif(row["lr_file"]) * TO_1E15
    air_lr, frac = block_mean(hr * TO_1E15, k)
    sel = np.isfinite(lr) & np.isfinite(air_lr) & (frac >= MIN_LR_COVERAGE)
    tm_lr, _ = block_mean(tm, k)
    return dict(day=row["day"], k=k, lr=lr, air=air_lr, sel=sel, frac=frac, tm=tm_lr, overpass=overpass)


def day_stats(p, sigma_smooth, tile):
    x, y, sel = p["lr"][p["sel"]], p["air"][p["sel"]], p["sel"]
    r = pearson(x, y)
    sx, sy = np.std(x), np.std(y)
    rma = np.sign(r) * sy / sx if sx > 0 else np.nan
    air_s = nan_smooth(np.where(sel, p["air"], np.nan), sigma_smooth)     # airborne smoothed to the S5P footprint
    ok = sel & np.isfinite(air_s)
    dt = (p["tm"][sel] - p["overpass"]) * 60
    st = dict(day=p["day"], n=int(sel.sum()), mean_s5p=float(x.mean()), mean_air=float(y.mean()),
              ratio=float(x.mean() / y.mean()), r=r, rho=pearson(rankdata(x), rankdata(y)),
              slope_rma=float(rma), slope_ols=float(r * sy / sx) if sx > 0 else np.nan,
              intercept_rma=float(y.mean() - rma * x.mean()), std_air=float(sy), std_s5p=float(sx),
              cv_air=float(sy / y.mean()), rmse=float(np.sqrt(np.mean((x - y) ** 2))),
              r_smooth=pearson(p["lr"][ok], air_s[ok]), dt_median_min=float(np.nanmedian(dt)),
              dt_spread_min=float(np.nanpercentile(dt, 95) - np.nanpercentile(dt, 5)))
    # S5P / airborne per NO2 level (quintiles of the airborne value)
    edges = np.quantile(y, np.linspace(0, 1, 6))
    lev = []
    for i in range(5):
        m = (y >= edges[i]) & (y <= edges[i + 1] if i == 4 else y < edges[i + 1])
        lev.append((float(y[m].mean()), float(x[m].mean() / y[m].mean())) if m.sum() > 5 else (np.nan, np.nan))
    # tiles
    tiles = []
    H, W = sel.shape
    for i in range(0, H, tile):
        for j in range(0, W, tile):
            m = sel[i:i + tile, j:j + tile]
            if m.sum() < 15:
                continue
            xs, ys = p["lr"][i:i + tile, j:j + tile][m], p["air"][i:i + tile, j:j + tile][m]
            tiles.append(dict(day=p["day"], i=i, j=j, n=int(m.sum()), mean_s5p=float(xs.mean()),
                              mean_air=float(ys.mean()), ratio=float(xs.mean() / ys.mean()),
                              r=pearson(xs, ys) if m.sum() >= 20 else float("nan")))
    return st, lev, tiles


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid-dir", type=Path, default=GRID_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--min-usable", type=int, default=50, help="min usable S5P cells for a day (default also keeps 16 Aug)")
    ap.add_argument("--tile", type=int, default=8, help="tile size in S5P cells (8 ~ 9 km)")
    ap.add_argument("--sigma-smooth", type=float, default=1.5, help="airborne smoothing in S5P cells ~ S5P footprint")
    ap.add_argument("--no-maps", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.grid_dir / "pairs_index.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["selected"] == "1"]
    pairs = [load_pair(r) for r in rows]
    pairs = [p for p in pairs if p["sel"].sum() >= args.min_usable]
    if not pairs:
        raise SystemExit("No usable day")

    stats, levels, tiles_all = [], {}, []
    for p in pairs:
        st, lev, tiles = day_stats(p, args.sigma_smooth, args.tile)
        stats.append(st)
        levels[p["day"]] = lev
        tiles_all += tiles
        p["tiles"] = tiles

    # ------------------------------------------------------------------ tables
    print(f"{'day':<9}{'N':>6}{'airb':>7}{'S5P':>7}{'S5P/air':>9}{'r':>6}{'rho':>6}{'slope':>7}{'std_air':>8}"
          f"{'cv':>6}{'r_smooth':>9}{'dt_min':>8}")
    for s in stats:
        print(f"{s['day']:<9}{s['n']:>6}{s['mean_air']:>7.2f}{s['mean_s5p']:>7.2f}{s['ratio']:>9.2f}{s['r']:>6.2f}"
              f"{s['rho']:>6.2f}{s['slope_rma']:>7.2f}{s['std_air']:>8.2f}{s['cv_air']:>6.2f}{s['r_smooth']:>9.2f}"
              f"{s['dt_median_min']:>+8.0f}")
    print("(NO2 in 1e15 molec/cm2; slope = RMA slope airborne vs S5P; r_smooth = r with the airborne smoothed to the S5P "
          f"footprint, sigma {args.sigma_smooth} cells; dt = median flight time - overpass)")
    if len(stats) >= 5:
        rr = np.array([s["r"] for s in stats])
        for key, label in (("std_air", "spread of the airborne field"), ("mean_air", "mean NO2 level"),
                           ("n", "number of cells"), ("dt_median_min", "time offset")):
            v = np.array([abs(s[key]) if key == "dt_median_min" else s[key] for s in stats])
            print(f"  Spearman(r, {label}) across days = {pearson(rankdata(rr), rankdata(v)):+.2f}   (only {len(stats)} days: indicative)")

    with open(args.out_dir / "consistency_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0].keys()))
        w.writeheader()
        w.writerows(stats)
    if tiles_all:
        with open(args.out_dir / "consistency_tiles.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(tiles_all[0].keys()))
            w.writeheader()
            w.writerows(tiles_all)

    # ------------------------------------------------------------------ figure 1: scatter per day
    n = len(pairs)
    nc = min(4, n)
    nr = int(np.ceil(n / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(4.6 * nc, 4.4 * nr), squeeze=False)
    for ax, p, s in zip(axes.ravel(), pairs, stats):
        x, y = p["lr"][p["sel"]], p["air"][p["sel"]]
        lim = [0, max(np.percentile(x, 99.5), np.percentile(y, 99.5))]
        ax.hexbin(x, y, gridsize=35, bins="log", cmap="magma", extent=(lim[0], lim[1], lim[0], lim[1]), mincnt=1)
        ax.plot(lim, lim, "w--", lw=1)
        ax.plot(lim, [s["slope_rma"] * v + s["intercept_rma"] for v in lim], "c-", lw=1)
        ax.set(xlim=lim, ylim=lim, xlabel="S5P (1e15)", ylabel="airborne@S5P grid (1e15)",
               title=f"{s['day']}  r={s['r']:.2f}  slope={s['slope_rma']:.2f}  N={s['n']}")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("S5P vs airborne on the S5P grid (white: 1:1, cyan: RMA fit)")
    fig.tight_layout()
    fig.savefig(args.out_dir / "consistency_scatter_all.png", dpi=130)
    plt.close(fig)

    # ------------------------------------------------------------------ figure 2: summary
    days = [s["day"][4:] for s in stats]
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    xx = np.arange(len(stats))
    ax[0, 0].bar(xx - 0.2, [s["r"] for s in stats], 0.4, label="r (S5P vs airborne@LR)")
    ax[0, 0].bar(xx + 0.2, [s["r_smooth"] for s in stats], 0.4, label="r with airborne smoothed to S5P footprint")
    ax[0, 0].set_xticks(xx, days)
    ax[0, 0].set(ylim=(min(0, np.nanmin([s["r"] for s in stats]) - 0.05), 1), title="correlation per day")
    ax[0, 0].legend(fontsize=7)
    for a_, key, lab in ((ax[0, 1], "std_air", "spread of airborne field (std, 1e15)"),
                         (ax[0, 2], "mean_air", "mean airborne NO2 (1e15)")):
        a_.scatter([s[key] for s in stats], [s["r"] for s in stats])
        for s in stats:
            a_.annotate(s["day"][4:], (s[key], s["r"]), fontsize=8, xytext=(3, 3), textcoords="offset points")
        a_.set(xlabel=lab, ylabel="r", title=f"r vs {key}")
    for d, lev in levels.items():
        ax[1, 0].plot([v[0] for v in lev], [v[1] for v in lev], "o-", label=d[4:])
    ax[1, 0].axhline(1, color="k", lw=0.8)
    ax[1, 0].set(xlabel="airborne NO2 level (quintile mean, 1e15)", ylabel="S5P / airborne",
                 title="S5P bias as a function of NO2 level")
    ax[1, 0].legend(fontsize=7, ncol=2)
    ax[1, 1].scatter([abs(s["dt_median_min"]) for s in stats], [s["r"] for s in stats])
    for s in stats:
        ax[1, 1].annotate(s["day"][4:], (abs(s["dt_median_min"]), s["r"]), fontsize=8, xytext=(3, 3),
                          textcoords="offset points")
    ax[1, 1].set(xlabel="|median flight time - overpass| (min)", ylabel="r", title="r vs time offset")
    ax[1, 2].scatter([s["ratio"] for s in stats], [s["r"] for s in stats])
    for s in stats:
        ax[1, 2].annotate(s["day"][4:], (s["ratio"], s["r"]), fontsize=8, xytext=(3, 3), textcoords="offset points")
    ax[1, 2].set(xlabel="mean S5P / mean airborne", ylabel="r", title="r vs bias")
    fig.tight_layout()
    fig.savefig(args.out_dir / "consistency_summary.png", dpi=130)
    plt.close(fig)

    # ------------------------------------------------------------------ figure 3: maps per day
    if not args.no_maps:
        cm = plt.get_cmap("viridis").copy()
        cm.set_bad("0.88")
        for p, s in zip(pairs, stats):
            rr, cc = np.where(p["sel"].any(1))[0], np.where(p["sel"].any(0))[0]
            r0, r1 = max(rr.min() - MARGIN, 0), min(rr.max() + 1 + MARGIN, p["sel"].shape[0])
            c0, c1 = max(cc.min() - MARGIN, 0), min(cc.max() + 1 + MARGIN, p["sel"].shape[1])
            sl = (slice(r0, r1), slice(c0, c1))
            sel = p["sel"][sl]
            s5 = np.where(np.isfinite(p["lr"][sl]), p["lr"][sl], np.nan)
            ai = np.where(sel, p["air"][sl], np.nan)
            vmax = np.nanpercentile(ai, 99)
            diff = np.where(sel, p["lr"][sl] - p["air"][sl], np.nan)
            dm = np.nanpercentile(np.abs(diff), 98)
            tr = np.full(sel.shape, np.nan)
            for t in p["tiles"]:
                a0, b0 = t["i"] - r0, t["j"] - c0
                tr[max(a0, 0):max(a0 + args.tile, 0), max(b0, 0):max(b0 + args.tile, 0)] = t["ratio"]
            fig, ax = plt.subplots(1, 4, figsize=(21, 4.6))
            im0 = ax[0].imshow(s5, vmin=0, vmax=vmax, cmap=cm)
            ax[0].set_title("S5P L3 (1e15)")
            ax[1].imshow(ai, vmin=0, vmax=vmax, cmap=cm)
            ax[1].set_title("airborne @ S5P grid (1e15)")
            plt.colorbar(im0, ax=ax[:2].tolist(), shrink=0.8)
            im2 = ax[2].imshow(diff, vmin=-dm, vmax=dm, cmap="RdBu_r")
            ax[2].set_title("S5P - airborne")
            plt.colorbar(im2, ax=ax[2], shrink=0.8)
            im3 = ax[3].imshow(tr, vmin=0, vmax=2, cmap="RdBu_r")
            ax[3].set_title(f"local S5P / airborne ({args.tile}x{args.tile}-cell tiles)")
            plt.colorbar(im3, ax=ax[3], shrink=0.8)
            for a_ in ax:
                a_.axis("off")
            fig.suptitle(f"{s['day']}: r={s['r']:.2f}, S5P/airborne={s['ratio']:.2f}, N={s['n']}")
            fig.savefig(args.out_dir / f"consistency_maps_{s['day']}.png", dpi=120, bbox_inches="tight")
            plt.close(fig)
    print(f"\nTables and figures in {args.out_dir}")


if __name__ == "__main__":
    main()