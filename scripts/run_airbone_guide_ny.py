"""
run_airborne_guide_ny.py - the professor's setup: INPUT = S5P L3 at its original resolution (no downsampling),
GUIDE = airborne GCAS NO2 (gridded at S5P/k), output = S5P super-resolved to the airborne grid.

Methods (unchanged pipeline functions): cubic (no guide), joint_bilateral, guided_filter.

Two evaluation modes (the airborne is both the guide and the only fine-resolution reference, so same-day
RMSE is OPTIMISTIC / circular - it is reported but must not be the headline number):
  sameday : guide = airborne of the same day.          -> structure is partly "copied" from the reference
  holdout : guide = airborne of ANOTHER flight day     -> honest test: does an airborne map from another day
            (same region) help to super-resolve this day's S5P, judged against this day's airborne?

Metrics (all on cells where the target day's airborne has data, restricted to usable S5P cells):
  rmse_rel     RMSE / mean(airborne)                  (relative, comparable between days)
  nobias_rel   same after removing the mean offset    (isolates structure from the S5P low bias, ~-19 % in the paper)
  r_hr         Pearson r between output and airborne  (spatial structure at the fine scale)
  consist_rel  mean |block-mean(output) - S5P| / mean(S5P) on usable cells (should stay ~0: S5P is the input)
  gradcorr     metrics.gradient_correlation(output, guide)
  gain_*       relative improvement vs cubic on exactly the same cells (positive = better than no guide)

Run (after grid_airborne_ny.py):
    python scripts/run_airborne_guide_ny.py
    python scripts/run_airborne_guide_ny.py --days 20180719 20180829 --sigma 3
"""
import argparse
import csv
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import baselines, data, metrics

DATAS = Path("/scratch4/willwu/datas/NY")
GRID_DIR = DATAS / "airbone_grid_k4"
OUT_DIR = ROOT / "outputs" / "figures_ny_airguide"
MIN_LR_COVERAGE = 0.75
MARGIN = 2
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
    return np.repeat(np.repeat(a, k, axis=0), k, axis=1)


def make_guide(raw, sigma):
    """Airborne window (NaN = no data) -> guide in [0, 1] without NaN.
    1) Gaussian smoothing that ignores gaps (normalised convolution) to damp the retrieval noise (~0.8e15 molec/cm2),
    2) gaps filled from neighbours, 3) min-max scaling on the 2-98 % range of the real data (like load_guide)."""
    valid = np.isfinite(raw)
    if sigma > 0:
        w = gaussian_filter(valid.astype("float64"), sigma)
        s = gaussian_filter(np.where(valid, raw, 0.0), sigma)
        with np.errstate(invalid="ignore", divide="ignore"):
            sm = np.where(w > 0.05, s / w, np.nan)
    else:
        sm = raw.copy()
    lo, hi = np.nanpercentile(sm[valid], [2, 98])
    g = np.clip(fill_nan(sm), lo, hi)
    return (g - lo) / max(hi - lo, 1e-12)


def score(pred, lr_l3, g, hr, mask, sel_w, k):
    p, h = pred[mask], hr[mask]
    err = p - h
    mh = float(np.mean(h))
    pb, _ = block_mean(pred, k)
    consist = float(np.mean(np.abs(pb[sel_w] - lr_l3[sel_w])) / np.mean(lr_l3[sel_w]))
    try:
        gc = float(metrics.gradient_correlation(pred, g))
    except Exception:
        gc = float("nan")
    return dict(rmse=float(np.sqrt(np.mean(err ** 2))), rmse_rel=float(np.sqrt(np.mean(err ** 2)) / mh),
                nobias_rel=float(np.std(err) / mh), r_hr=float(np.corrcoef(p, h)[0, 1]),
                consist_rel=consist, gradcorr=gc, n_cells=int(mask.sum()))


# ----------------------------------------------------------------------------- data
def load_day(row):
    with rasterio.open(row["hr_file"]) as s:
        hr, k = s.read(1).astype("float64"), int(s.tags()["k"])
    lr = data.load_tif(row["lr_file"])                       # NaN where no data
    _, frac = block_mean(hr, k)
    sel = np.isfinite(lr) & (frac >= MIN_LR_COVERAGE)
    rr, cc = np.where(sel.any(1))[0], np.where(sel.any(0))[0]
    if sel.sum() == 0:
        return dict(day=row["day"], k=k, hr=hr, lr=lr, sel=sel, n_sel=0, win=None)
    r0, r1 = max(rr.min() - MARGIN, 0), min(rr.max() + 1 + MARGIN, lr.shape[0])
    c0, c1 = max(cc.min() - MARGIN, 0), min(cc.max() + 1 + MARGIN, lr.shape[1])
    return dict(day=row["day"], k=k, hr=hr, lr=lr, sel=sel, n_sel=int(sel.sum()), win=(r0, r1, c0, c1))


def window(d, win):
    r0, r1, c0, c1 = win
    k = d["k"]
    return d["hr"][r0 * k:r1 * k, c0 * k:c1 * k], d["lr"][r0:r1, c0:c1], d["sel"][r0:r1, c0:c1]


# ----------------------------------------------------------------------------- figure
def save_figure(out_dir, name, title, k, lr_l3, g, hr_w, preds, mask):
    out_dir.mkdir(parents=True, exist_ok=True)
    valid = np.isfinite(hr_w)
    vmax = max(float(np.nanpercentile(hr_w, 99)), 1e-9)
    cm = plt.get_cmap("viridis").copy()
    cm.set_bad("0.88")
    panels = [("input: S5P L3 (not downsampled)", np.where(valid, up(lr_l3, k), np.nan), vmax),
              ("guide: airborne (smoothed, 0-1)", g, 1.0),
              ("reference: airborne (truth)", np.where(valid, hr_w, np.nan), vmax)]
    panels += [(m, np.where(mask, p, np.nan), vmax) for m, p in preds.items()]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    for ax, (t, img, vm) in zip(axes.ravel(), panels):
        im = ax.imshow(img, vmin=0, vmax=vm, cmap=cm)
        ax.set_title(t, fontsize=10)
        ax.axis("off")
        if vm == vmax:
            last = im
    fig.colorbar(last, ax=axes.ravel().tolist(), shrink=0.7, label="NO2 (mol/m2)")
    fig.suptitle(title)
    fig.savefig(out_dir / name, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid-dir", type=Path, default=GRID_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--days", nargs="+", default=None, help="target days (default: all usable)")
    ap.add_argument("--min-usable", type=int, default=200, help="min usable LR cells for a day (drops 20180816 = 95)")
    ap.add_argument("--sigma", type=float, default=2.0, help="guide smoothing in HR cells (0 = none); 2 ~ 0.5 km")
    ap.add_argument("--min-overlap", type=int, default=300, help="min HR cells where the other day's airborne overlaps")
    ap.add_argument("--no-figs", action="store_true")
    args = ap.parse_args()

    with open(args.grid_dir / "pairs_index.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["selected"] == "1"]
    days = {}
    for r in rows:
        d = load_day(r)
        if d["n_sel"] >= args.min_usable:
            days[d["day"]] = d
    targets = [x for x in days if args.days is None or x in args.days]
    if not targets:
        raise SystemExit("No usable day (run grid_airborne_ny.py first, or lower --min-usable)")
    print(f"days used as guides: {sorted(days)}\ntargets: {targets}\n")

    results = []
    for day in targets:
        d = days[day]
        k = d["k"]
        hr_w, lr_w, sel_w = window(d, d["win"])
        mask = np.isfinite(hr_w) & up(sel_w, k).astype(bool)
        lr_l3 = fill_nan(lr_w)
        print(f"=== target {day}: {d['n_sel']} usable LR cells, window {hr_w.shape[0]} x {hr_w.shape[1]} HR, "
              f"{mask.sum()} eval cells")
        cub = baselines.cubic(lr_l3, k)

        def run(mode, guide_day, g, m, tag):
            preds = {"cubic": cub,
                     "joint_bilateral": baselines.joint_bilateral(lr_l3, g, k),
                     "guided_filter": baselines.guided_filter(lr_l3, g, k)}
            sc = {name: score(p, lr_l3, g, hr_w, m, sel_w, k) for name, p in preds.items()}
            for name, s in sc.items():
                s["gain_rmse"] = 1 - s["rmse"] / sc["cubic"]["rmse"]
                s["gain_nobias"] = 1 - s["nobias_rel"] / sc["cubic"]["nobias_rel"]
                s["gain_r"] = s["r_hr"] - sc["cubic"]["r_hr"]
                results.append(dict(mode=mode, day=day, guide_day=guide_day, method=name, **s))
            print(f"  [{mode:<7}] guide {guide_day}  cells {int(m.sum()):>6} | "
                  + " | ".join(f"{n[:5]} rmse_rel {s['rmse_rel']:.3f} nobias {s['nobias_rel']:.3f} r {s['r_hr']:.2f}"
                               for n, s in sc.items()))
            if not args.no_figs:
                save_figure(args.out_dir, f"airguide_{day}_{tag}.png",
                            f"target {day} - guide {guide_day} ({mode}) - sigma {args.sigma}", k, lr_l3, g, hr_w,
                            preds, m)

        # same-day guide (circular, optimistic)
        run("sameday", day, make_guide(hr_w, args.sigma), mask, "sameday")

        # hold-out guides: airborne of another day, same window
        best = None
        for gd, d2 in days.items():
            if gd == day or d2["hr"].shape != d["hr"].shape:
                continue
            raw2, _, _ = window(d2, d["win"])
            m2 = mask & np.isfinite(raw2)
            if m2.sum() < args.min_overlap:
                print(f"  [holdout] guide {gd}: only {int(m2.sum())} overlapping cells -> skipped")
                continue
            tag = f"holdout_{gd}" if best is None else None
            run("holdout", gd, make_guide(raw2, args.sigma), m2, tag or f"holdout_{gd}")
            best = best or gd
        if best is None:
            print("  no other day overlaps this window")
        print()

    # ------------------------------------------------------------------ summary
    if not results:
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "results_airguide.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print("=== MEAN OVER (target, guide) pairs " + "=" * 60)
    print("gain = improvement over cubic on the same cells (rmse, rmse without mean bias); dr = change of r")
    print(f"{'mode':<8}{'method':<17}{'pairs':>6}{'rmse_rel':>10}{'nobias':>9}{'r_hr':>7}{'consist':>9}{'gradcorr':>9}"
          f"{'gain_rmse':>10}{'gain_nobias':>12}{'dr':>7}")
    agg = defaultdict(list)
    for r in results:
        agg[(r["mode"], r["method"])].append(r)
    for (mode, method), v in sorted(agg.items(), key=lambda kv: (kv[0][0] != "sameday", METHODS.index(kv[0][1]))):
        mean = lambda key: float(np.nanmean([x[key] for x in v]))
        print(f"{mode:<8}{method:<17}{len(v):>6}{mean('rmse_rel'):>10.3f}{mean('nobias_rel'):>9.3f}{mean('r_hr'):>7.2f}"
              f"{mean('consist_rel'):>9.3f}{mean('gradcorr'):>9.2f}{mean('gain_rmse'):>+10.1%}"
              f"{mean('gain_nobias'):>+12.1%}{mean('gain_r'):>+7.3f}")
    print(f"\nper pair: {args.out_dir / 'results_airguide.csv'}"
          + ("" if args.no_figs else f" | figures in {args.out_dir}"))
    print("Read the holdout rows first: sameday numbers are circular (guide and reference come from the same airborne map).")


if __name__ == "__main__":
    main()