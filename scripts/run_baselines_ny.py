"""
run_baselines_ny.py - the baselines on the setup asked by the professor.

    HR (truth) = airborne GCAS NO2 gridded on the S5P L3 grid / k      (output of grid_airborne_ny.py)
    LR (input) = the things to test, for the same day:
        l3             the REAL S5P L3 NO2 (the actual task: 1 km -> k times finer)
        synthetic      block average of the airborne HR (the old protocol, used as a control: it removes
                       the S5P-vs-airborne mismatch, so  l3 - synthetic  = cost of using the real S5P data)
        l3_calibrated  diagnostic only: S5P rescaled by a linear fit to the airborne data (removes the S5P
                       low bias, which the paper finds to be about -19 %); it uses HR statistics, so it is
                       NOT a legitimate input, only a way to see how much of the error is a pure bias

Everything else is the old pipeline: baselines.cubic / joint_bilateral / guided_filter, and the metrics
rmse, mae, consistency_error, gradient_correlation. The factor is the k of the gridding script (4 by default),
because the L3 pixel is 1 km and the HR pixel is 1 km / k.

Differences with run_baselines.py (Madrid), all forced by the new data:
  * The HR map has holes (airborne coverage is a ~1 deg raster, not the whole box). The baselines run on a
    window around the data with the holes filled, but rmse / mae are computed ONLY on HR cells that really
    have an airborne value and sit in a usable LR cell (S5P valid, >= 75 % of the cell covered). The same
    cells are used for every LR source, so the numbers are comparable.
  * The guides (DEM, GHSL, OSM) must live on the HR grid. The ones in datas/NY/guides are about 1 km, so
    they are resampled (bilinear) onto the HR grid and cached as GeoTIFFs in <grid-dir>/guides_k<k>/.
    A guide that is coarser than the HR grid carries NO detail finer than its own resolution, so the guided
    methods cannot do better than cubic because of it. Re-export the guides at scale 1113.2 / k metres
    (278.3 m for k = 4, same region) to give them a chance; this script reads whatever is there.

Run from anywhere (like run_baselines.py):
    python scripts/run_baselines_ny.py
    python scripts/run_baselines_ny.py --days 20180719 --sources l3 synthetic --guides dem
    python scripts/run_baselines_ny.py --no-figs
"""
import argparse
import csv
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # headless backend: required on a server (SSH)
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import baselines, data, metrics

# ----------------------------------------------------------------------------- settings
DATAS = Path("/scratch4/willwu/datas/NY")
GRID_DIR = DATAS / "airbone_grid_k4"              # written by grid_airborne_ny.py (contains pairs_index.csv)
GUIDE_DIR = DATAS / "guides"
OUT_DIR = ROOT / "outputs" / "figures_ny"
MIN_LR_COVERAGE = 0.75                            # an LR cell is usable if >= 75 % of its HR cells have data
MARGIN = 2                                        # LR cells of margin around the usable data
SOURCES = ["l3", "synthetic", "l3_calibrated"]
METHODS = ["cubic", "joint_bilateral", "guided_filter"]


# ----------------------------------------------------------------------------- helpers
def fill_nan(a, max_iter=200):
    """Fill NaN by repeatedly averaging the valid 3x3 neighbours (the baselines cannot handle NaN)."""
    a = np.array(a, dtype="float64", copy=True)
    for _ in range(max_iter):
        hole = ~np.isfinite(a)
        if not hole.any():
            break
        p = np.pad(a, 1, constant_values=np.nan)
        stack = np.stack([p[i:i + a.shape[0], j:j + a.shape[1]] for i in range(3) for j in range(3)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fill = np.nanmean(stack, axis=0)
        a[hole] = fill[hole]
    a[~np.isfinite(a)] = 0.0
    return a


def read_lr(path):
    """GEE L3 GeoTIFF -> array with NaN for no data (pipeline's own reader: nodata and exact 0 become NaN)."""
    return data.load_tif(path)


def block_mean(a, k):
    """NaN-aware mean and valid fraction of the k x k HR cells in every LR cell."""
    h, w = a.shape
    valid = np.isfinite(a)
    shape = (h // k, k, w // k, k)
    cnt = valid.reshape(shape).sum((1, 3))
    s = np.where(valid, a, 0.0).reshape(shape).sum((1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, s / cnt, np.nan), cnt / k ** 2


def up(a, k):
    """Nearest-neighbour upsampling of an LR array to the HR grid."""
    return np.repeat(np.repeat(a, k, axis=0), k, axis=1)


def hr_guide_file(path, hr_transform, hr_shape, crs, k, cache_dir):
    """Resample a guide GeoTIFF onto the full HR grid (bilinear) and cache it; returns the cached path."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{path.stem}_k{k}.tif"
    if out.exists() and out.stat().st_mtime >= path.stat().st_mtime:
        return out
    with rasterio.open(path) as src:
        if src.crs == crs:
            ratio = abs(src.res[0]) / abs(hr_transform.a)
            if ratio > 1.5:
                print(f"  !! guide {path.name}: pixel {abs(src.res[0]):.5f} deg is {ratio:.1f}x coarser than the HR grid "
                      f"({abs(hr_transform.a):.5f} deg): it carries no detail finer than that. "
                      f"Re-export it at scale {1113.2 / k:.1f} m for a fair test.")
        dst = np.full(hr_shape, np.nan, dtype="float32")
        reproject(source=rasterio.band(src, 1), destination=dst, dst_transform=hr_transform, dst_crs=crs,
                  dst_nodata=np.nan, resampling=Resampling.bilinear)
    dst = fill_nan(dst).astype("float32")
    with rasterio.open(out, "w", driver="GTiff", height=hr_shape[0], width=hr_shape[1], count=1, dtype="float32",
                       crs=crs, transform=hr_transform, compress="deflate") as d:
        d.write(dst, 1)
    return out


def masked_metric(fn, name, pred, hr, mask):
    """rmse / mae on the valid cells only. Uses metrics.<name>; falls back to numpy if it rejects 1-D arrays."""
    p, h = pred[mask], hr[mask]
    try:
        return float(fn(p, h))
    except Exception:
        return float(np.sqrt(np.mean((p - h) ** 2)) if name == "rmse" else np.mean(np.abs(p - h)))


def evaluate(pred, lr, g, hr, mask, k):
    return dict(
        rmse=masked_metric(metrics.rmse, "rmse", pred, hr, mask),
        mae=masked_metric(metrics.mae, "mae", pred, hr, mask),
        consistency=float(metrics.consistency_error(pred, lr, k)),     # needs no HR: pred vs lr only
        gradcorr=float(metrics.gradient_correlation(pred, g)),
    )


# ----------------------------------------------------------------------------- one day
def run_day(row, guide_paths, guide_cache, args, results):
    day = row["day"]
    with rasterio.open(row["hr_file"]) as s:
        hr_full, tr_hr, crs, k = s.read(1).astype("float64"), s.transform, s.crs, int(s.tags()["k"])
        hr_shape = s.shape
    lr_full = read_lr(row["lr_file"])
    air_lr, frac = block_mean(hr_full, k)
    sel = np.isfinite(lr_full) & (frac >= MIN_LR_COVERAGE)
    print(f"\n=== {day}  ({Path(row['lr_file']).name}, k = {k}) : {sel.sum()} usable LR cells")
    if sel.sum() < 20:
        print("  too few usable LR cells, skipped")
        return

    # window (in LR cells) around the usable data; HR window = k times larger, so the factor stays exact
    rr, cc = np.where(sel.any(1))[0], np.where(sel.any(0))[0]
    r0, r1 = max(rr.min() - MARGIN, 0), min(rr.max() + 1 + MARGIN, lr_full.shape[0])
    c0, c1 = max(cc.min() - MARGIN, 0), min(cc.max() + 1 + MARGIN, lr_full.shape[1])
    hr_w = hr_full[r0 * k:r1 * k, c0 * k:c1 * k]
    lr_w = lr_full[r0:r1, c0:c1]
    sel_w = sel[r0:r1, c0:c1]
    eval_mask = np.isfinite(hr_w) & up(sel_w, k).astype(bool)           # same cells for every LR source
    hr_fill = fill_nan(hr_w)
    lr_l3 = fill_nan(lr_w)
    print(f"  window {hr_w.shape[0]} x {hr_w.shape[1]} HR cells, {eval_mask.sum()} cells used for rmse / mae")

    # LR sources ---------------------------------------------------------------
    x, y = lr_w[sel_w], block_mean(hr_w, k)[0][sel_w]
    lr_sources = {"l3": lr_l3}
    if "l3_calibrated" in args.sources and x.size > 3:
        a, b = np.polyfit(x, y, 1)                                      # airborne@LR ~ a * S5P + b
        lr_sources["l3_calibrated"] = a * lr_l3 + b
        print(f"  l3_calibrated: airborne@LR = {a:.2f} * S5P {b:+.2e} (mol/m2)")

    figs = defaultdict(dict)
    for guide_name in args.guides:
        if guide_name not in guide_cache:
            f = hr_guide_file(guide_paths[guide_name], tr_hr, hr_shape, crs, k, args.grid_dir / f"guides_k{k}")
            guide_cache[guide_name] = data.load_guide(f, normalize=False)
        guide_w = guide_cache[guide_name][r0 * k:r1 * k, c0 * k:c1 * k]

        # the pipeline's own function builds the synthetic LR and the (normalised) guide g
        lr_syn, hr_c, g = data.make_synthetic_case(hr_fill, guide_w, k)
        if hr_c.shape != hr_fill.shape:
            raise RuntimeError(f"make_synthetic_case changed the HR shape {hr_fill.shape} -> {hr_c.shape}")
        sources = dict(lr_sources, synthetic=lr_syn)

        print(f"{'source':<14}{'guide':<6}{'x':>3} {'method':<17}{'RMSE':>11}{'MAE':>11}{'consist.':>11}{'gradcorr':>10}")
        for src_name in args.sources:
            if src_name not in sources:
                continue
            lr = sources[src_name]
            preds = {
                "cubic": baselines.cubic(lr, k),
                "joint_bilateral": baselines.joint_bilateral(lr, g, k),
                "guided_filter": baselines.guided_filter(lr, g, k),
            }
            for method, pred in preds.items():
                m = evaluate(pred, lr, g, hr_w, eval_mask, k)
                print(f"{src_name:<14}{guide_name:<6}{k:>3} {method:<17}{m['rmse']:>11.2e}{m['mae']:>11.2e}"
                      f"{m['consistency']:>11.2e}{m['gradcorr']:>10.2f}")
                results.append(dict(day=day, guide=guide_name, source=src_name, method=method, k=k,
                                    n_cells=int(eval_mask.sum()), **m))
            figs[guide_name][src_name] = (lr, preds)

        if not args.no_figs:
            save_figure(day, guide_name, k, hr_w, figs[guide_name])


def save_figure(day, guide_name, k, hr_w, per_source):
    """rows = LR sources, columns = truth | lr | the three methods. NaN (no airborne data) is grey."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    valid = np.isfinite(hr_w)
    vmax = max(float(np.nanpercentile(hr_w, 99)), 1e-9)
    cm = plt.get_cmap("viridis").copy()
    cm.set_bad("0.88")
    rows = list(per_source.items())
    fig, axes = plt.subplots(len(rows), 5, figsize=(20, 3.5 * len(rows)), squeeze=False)
    for i, (src_name, (lr, preds)) in enumerate(rows):
        panels = {"truth: airborne (hr)": hr_w, f"lr: {src_name} (x{k})": np.where(valid, up(lr, k), np.nan)}
        panels.update({name: np.where(valid, p, np.nan) for name, p in preds.items()})   # like-for-like with the truth
        for ax, (title, img) in zip(axes[i], panels.items()):
            im = ax.imshow(img, vmin=0, vmax=vmax, cmap=cm)
            ax.set_title(title, fontsize=10)
            ax.axis("off")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label="NO2 (mol/m2)")
    fig.suptitle(f"{day} - guide: {guide_name} - factor {k}")
    out = OUT_DIR / f"baselines_{day}_{guide_name}_x{k}.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Baselines with HR = airborne GCAS, LR = S5P L3 (and controls).")
    ap.add_argument("--grid-dir", type=Path, default=GRID_DIR, help="folder written by grid_airborne_ny.py")
    ap.add_argument("--guide-dir", type=Path, default=GUIDE_DIR, help="folder with the dem / ghsl / osm guide GeoTIFFs")
    ap.add_argument("--days", nargs="+", default=None, help="e.g. 20180719 20180806 (default: all)")
    ap.add_argument("--sources", nargs="+", default=["l3", "synthetic"], choices=SOURCES,
                    help="LR inputs to test (default: l3 synthetic)")
    ap.add_argument("--guides", nargs="+", default=["dem", "ghsl", "osm"], choices=["dem", "ghsl", "osm"])
    ap.add_argument("--no-figs", action="store_true")
    args = ap.parse_args()

    guide_paths = {name: sorted(args.guide_dir.glob(f"*{name}*.tif"))[0] for name in args.guides}   # first match, as before
    with open(args.grid_dir / "pairs_index.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["selected"] == "1"]
    if args.days:
        rows = [r for r in rows if r["day"] in args.days]
    if not rows:
        raise SystemExit("No selected day in pairs_index.csv (run grid_airborne_ny.py first)")

    results, guide_cache = [], {}
    for row in rows:
        run_day(row, guide_paths, guide_cache, args, results)

    # ------------------------------------------------------------------ summary over the days
    if results:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        with open(OUT_DIR / "results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            w.writeheader()
            w.writerows(results)
        agg = defaultdict(list)
        for r in results:
            agg[(r["source"], r["guide"], r["method"])].append((r["rmse"], r["mae"]))
        print("\n=== MEAN OVER DAYS (rmse / mae in mol/m2) " + "=" * 40)
        print(f"{'source':<14}{'guide':<6} {'method':<17}{'days':>5}{'RMSE':>11}{'MAE':>11}")
        for (s, g, m), v in sorted(agg.items()):
            v = np.array(v)
            print(f"{s:<14}{g:<6} {m:<17}{len(v):>5}{v[:, 0].mean():>11.2e}{v[:, 1].mean():>11.2e}")
        print(f"\nPer-day numbers: {OUT_DIR / 'results.csv'}")
        if not args.no_figs:
            print(f"Figures saved in {OUT_DIR}")


if __name__ == "__main__":
    main()