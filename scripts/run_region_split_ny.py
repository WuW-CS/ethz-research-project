"""
run_region_split_ny.py - first result on ONE high-correlation day: train / eval / test REGIONS.

Input  : S5P L3 (original resolution, no downsampling).      Reference/target: airborne GCAS on the S5P/k grid.
Guide  : airborne map (smoothed, 0-1).  'same' = same day (CIRCULAR: guide and reference are the same map in the test
         region, so it is an upper bound), plus honest guides = airborne of OTHER flight days that cover the test region.

Split (spatial, this is what 'train/eval/test regions' means here):
  * the usable S5P cells are cut in blocks of --block x --block cells (8 ~ 9 km);
  * blocks are ranked by mean NO2 and dealt out 3 train : 1 eval : 1 test, so the three splits cover the same NO2 range
    (the field has a strong city-to-suburb gradient; a random or geographic split would not);
  * a guard band of --guard S5P cells (default 1) around every block of another split is excluded from the metrics, to limit the
    leakage between neighbouring regions (NO2 is spatially autocorrelated).

'Training' (everything is fitted on train / selected on eval / reported on test):
  1. linear calibration airborne@LR = a * S5P + b fitted on the TRAIN cells (the day-dependent S5P bias is the largest error)
  2. hyper-parameters of the guided filter (radius, eps) and of the joint bilateral upsampling (sigma_s, sigma_r)
     chosen on the EVAL region (grid search)
  3. the test region is only used for the final numbers.
Variants with '+c' re-impose consistency with the input afterwards (block mean of the output = calibrated S5P).
'oracle' = airborne block-mean (perfect LR) interpolated by cubic: what interpolation alone could reach.

Run:   python scripts/run_region_split_ny.py                    (default day 20180719)
       python scripts/run_region_split_ny.py --day 20180824
"""
import argparse
import csv
import itertools
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from scipy.ndimage import binary_dilation, gaussian_filter, uniform_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import baselines, data

DATAS = Path("/scratch4/willwu/datas/NY")
GRID_DIR = DATAS / "airbone_grid_k4"
OUT_DIR = ROOT / "outputs" / "region_split_ny"
MIN_LR_COVERAGE = 0.75
MARGIN = 2
PATTERN = ["train", "train", "test", "train", "eval"]          # dealt along the NO2 ranking: 60 / 20 / 20 %
GF_GRID = list(itertools.product([2, 4, 8], [1e-4, 1e-3, 1e-2, 1e-1]))            # radius (HR cells), eps
JBU_GRID = list(itertools.product([2, 4, 6], [0.05, 0.1, 0.2, 0.4]))              # sigma_s (HR cells), sigma_r


# ----------------------------------------------------------------------------- helpers
def fill_nan(a, max_iter=200):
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
    """Airborne window (NaN = no data) -> smoothed guide in [0, 1] without NaN (same as run_airborne_guide_ny.py)."""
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


def load_day(row):
    with rasterio.open(row["hr_file"]) as s:
        hr, k = s.read(1).astype("float64"), int(s.tags()["k"])
    lr = data.load_tif(row["lr_file"])
    _, frac = block_mean(hr, k)
    sel = np.isfinite(lr) & (frac >= MIN_LR_COVERAGE)
    if sel.sum() == 0:
        return dict(day=row["day"], k=k, hr=hr, lr=lr, sel=sel, n_sel=0, win=None)
    rr, cc = np.where(sel.any(1))[0], np.where(sel.any(0))[0]
    r0, r1 = max(rr.min() - MARGIN, 0), min(rr.max() + 1 + MARGIN, lr.shape[0])
    c0, c1 = max(cc.min() - MARGIN, 0), min(cc.max() + 1 + MARGIN, lr.shape[1])
    return dict(day=row["day"], k=k, hr=hr, lr=lr, sel=sel, n_sel=int(sel.sum()), win=(r0, r1, c0, c1))


def window(d, win):
    r0, r1, c0, c1 = win
    k = d["k"]
    return d["hr"][r0 * k:r1 * k, c0 * k:c1 * k], d["lr"][r0:r1, c0:c1], d["sel"][r0:r1, c0:c1]


# ----------------------------------------------------------------------------- split
def make_split(sel_w, air_lr, block, guard):
    """Label array at S5P resolution: 0 none, 1 train, 2 eval, 3 test (guard band removed)."""
    H, W = sel_w.shape
    blocks = []
    for i in range(0, H, block):
        for j in range(0, W, block):
            m = sel_w[i:i + block, j:j + block]
            if m.sum() >= max(block * block // 4, 10):
                blocks.append((float(np.nanmean(air_lr[i:i + block, j:j + block][m])), i, j))
    blocks.sort()
    lab = np.zeros((H, W), int)
    names = {"train": 1, "eval": 2, "test": 3}
    for rank, (_, i, j) in enumerate(blocks):
        lab[i:i + block, j:j + block] = names[PATTERN[rank % len(PATTERN)]]
    lab[~sel_w] = 0
    out = lab.copy()
    st = np.ones((2 * guard + 1, 2 * guard + 1), bool)
    for s in (1, 2, 3):
        others = binary_dilation(np.isin(lab, [t for t in (1, 2, 3) if t != s]), structure=st)
        out[(lab == s) & others] = 0
    return out, len(blocks)


# ----------------------------------------------------------------------------- methods
def box(a, r):
    return uniform_filter(a, size=2 * r + 1, mode="reflect")


def guided_upsample(p, I, r, eps):
    mI, mp = box(I, r), box(p, r)
    a = (box(I * p, r) - mI * mp) / (box(I * I, r) - mI * mI + eps)
    b = mp - a * mI
    return box(a, r) * I + box(b, r)


def jbu(p, I, ss, sr):
    r = int(np.ceil(2 * ss))
    P, G = np.pad(p, r, mode="edge"), np.pad(I, r, mode="edge")
    H, W = p.shape
    num, den = np.zeros_like(p), np.zeros_like(p)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            w = np.exp(-(dy * dy + dx * dx) / (2 * ss * ss)) * \
                np.exp(-((G[r + dy:r + dy + H, r + dx:r + dx + W] - I) ** 2) / (2 * sr * sr))
            num += w * P[r + dy:r + dy + H, r + dx:r + dx + W]
            den += w
    return num / den


def add_consistency(pred, lr, k):
    return pred + up(lr - block_mean(pred, k)[0], k)


def candidates(lr_cal, guide, k):
    """name -> {params -> prediction}"""
    base = baselines.cubic(lr_cal, k)
    out = {"cubic": {(): base}}
    out["gf"] = {pr: guided_upsample(base, guide, *pr) for pr in GF_GRID}
    out["jbu"] = {pr: jbu(base, guide, *pr) for pr in JBU_GRID}
    return out


def score(pred, hr, mask, lr_cal, cells, k):
    p, h = pred[mask], hr[mask]
    err = p - h
    mh = float(np.mean(h))
    pb = block_mean(pred, k)[0]
    return dict(rmse=float(np.sqrt(np.mean(err ** 2))), rmse_rel=float(np.sqrt(np.mean(err ** 2)) / mh),
                nobias_rel=float(np.std(err) / mh), r_hr=float(np.corrcoef(p, h)[0, 1]),
                consist_rel=float(np.mean(np.abs(pb[cells] - lr_cal[cells])) / np.mean(lr_cal[cells])),
                n_cells=int(mask.sum()))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid-dir", type=Path, default=GRID_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--day", default="20180719", help="high-correlation day: 20180719 (default) or 20180824, 20180815")
    ap.add_argument("--block", type=int, default=8, help="region block size in S5P cells")
    ap.add_argument("--guard", type=int, default=1, help="guard band in S5P cells")
    ap.add_argument("--sigma", type=float, default=2.0, help="guide smoothing in HR cells")
    ap.add_argument("--min-overlap", type=int, default=300, help="min HR cells of overlap for another day to be used as guide")
    ap.add_argument("--no-figs", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.grid_dir / "pairs_index.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["selected"] == "1"]
    days = {}
    for r in rows:
        d = load_day(r)
        if d["n_sel"] >= 200:
            days[d["day"]] = d
    if args.day not in days:
        raise SystemExit(f"day {args.day} not usable; available: {sorted(days)}")
    d = days[args.day]
    k = d["k"]
    hr_w, lr_w, sel_w = window(d, d["win"])
    air_lr = block_mean(hr_w, k)[0]
    lr_f = fill_nan(lr_w)

    lab, nb = make_split(sel_w, air_lr, args.block, args.guard)
    cells = {s: lab == i for s, i in (("train", 1), ("eval", 2), ("test", 3))}
    print(f"=== {args.day}: {d['n_sel']} usable S5P cells, window {hr_w.shape[0]} x {hr_w.shape[1]} HR, {nb} blocks of "
          f"{args.block}x{args.block} cells")
    for s, c in cells.items():
        print(f"  {s:<6}: {int(c.sum()):>5} S5P cells ({int(c.sum()) / d['n_sel']:.0%}), mean airborne "
              f"{np.nanmean(air_lr[c]) * 6.022e4:.2f}e15, S5P/airborne {np.nanmean(lr_w[c]) / np.nanmean(air_lr[c]):.2f}, "
              f"r(S5P, airborne) {np.corrcoef(lr_w[c], air_lr[c])[0, 1]:.2f}")
    if min(c.sum() for c in cells.values()) < 30:
        print("  !! a split has < 30 cells: lower --block / --guard")

    # 1. calibration on TRAIN
    a_cal, b_cal = np.polyfit(lr_w[cells["train"]], air_lr[cells["train"]], 1)
    lr_cal = a_cal * lr_f + b_cal
    print(f"\ncalibration fitted on train: airborne@LR = {a_cal:.2f} * S5P {b_cal:+.2e} (mol/m2)")

    masks = {s: np.isfinite(hr_w) & up(c, k) for s, c in cells.items()}

    # guides: same day (circular) + other days with enough overlap on eval AND test cells
    guides = {"same(circular)": make_guide(hr_w, args.sigma)}
    support = {"same(circular)": np.ones(hr_w.shape, bool)}
    for gd, d2 in days.items():
        if gd == args.day or d2["hr"].shape != d["hr"].shape:
            continue
        raw2, _, _ = window(d2, d["win"])
        sup = np.isfinite(raw2)
        if all((masks[s] & sup).sum() >= args.min_overlap for s in ("eval", "test")):
            guides[f"other:{gd}"] = make_guide(raw2, args.sigma)
            support[f"other:{gd}"] = sup
        else:
            print(f"  guide {gd}: overlap eval/test < {args.min_overlap} cells -> not used")

    results, best_preds = [], {}
    oracle = baselines.cubic(fill_nan(air_lr), k)
    for gname, g in guides.items():
        m_eval, m_test = masks["eval"] & support[gname], masks["test"] & support[gname]
        c_eval, c_test = cells["eval"], cells["test"]
        cand = candidates(lr_cal, g, k)
        rows_g = []
        for fam, grid in cand.items():
            for use_c in ((False,) if fam == "cubic" else (False, True)):
                name = fam + ("+c" if use_c else "")
                best, best_sc = None, None
                for pr, pred in grid.items():
                    pr_pred = add_consistency(pred, lr_cal, k) if use_c else pred
                    sc = score(pr_pred, hr_w, m_eval, lr_cal, c_eval, k)
                    if best_sc is None or sc["rmse"] < best_sc["rmse"]:
                        best, best_sc, best_pred = pr, sc, pr_pred
                sc_test = score(best_pred, hr_w, m_test, lr_cal, c_test, k)
                rows_g.append((name, best, best_sc, sc_test, best_pred))
        # reference rows on the same cells
        cub_test = [r for r in rows_g if r[0] == "cubic"][0][3]
        cub_eval = [r for r in rows_g if r[0] == "cubic"][0][2]
        orc = score(oracle, hr_w, m_test, lr_cal, c_test, k)
        print(f"\n--- guide: {gname} | eval cells {int(m_eval.sum())}, test cells {int(m_test.sum())} "
              + ("| CIRCULAR upper bound" if gname.startswith("same") else "| honest (other day)"))
        print(f"{'method':<10}{'params (selected on eval)':<26}{'TEST rmse_rel':>14}{'nobias':>8}{'r_hr':>7}{'consist':>9}"
              f"{'gain_rmse':>10}{'gain_nobias':>12}")
        for name, pr, sc_e, sc_t, pred in rows_g:
            gain = 1 - sc_t["rmse"] / cub_test["rmse"]
            gainn = 1 - sc_t["nobias_rel"] / cub_test["nobias_rel"]
            print(f"{name:<10}{str(pr):<26}{sc_t['rmse_rel']:>14.3f}{sc_t['nobias_rel']:>8.3f}{sc_t['r_hr']:>7.3f}"
                  f"{sc_t['consist_rel']:>9.3f}{gain:>+10.1%}{gainn:>+12.1%}")
            results.append(dict(day=args.day, guide=gname, method=name, params=str(pr),
                                **{f"eval_{kk}": v for kk, v in sc_e.items()},
                                **{f"test_{kk}": v for kk, v in sc_t.items()}, gain_rmse=gain, gain_nobias=gainn))
            best_preds[(gname, name)] = (pred, m_test)
        print(f"{'oracle':<10}{'cubic(airborne@LR)':<26}{orc['rmse_rel']:>14.3f}{orc['nobias_rel']:>8.3f}{orc['r_hr']:>7.3f}"
              f"{'-':>9}   (perfect LR input, interpolation only)")
        # S5P without calibration, for the size of the calibration effect
        raw_sc = score(baselines.cubic(lr_f, k), hr_w, m_test, lr_f, c_test, k)
        print(f"{'cubic raw':<10}{'no calibration':<26}{raw_sc['rmse_rel']:>14.3f}{raw_sc['nobias_rel']:>8.3f}"
              f"{raw_sc['r_hr']:>7.3f}")

    with open(args.out_dir / f"results_region_split_{args.day}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    if not args.no_figs:
        # split map
        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        cm = plt.get_cmap("viridis").copy()
        cm.set_bad("0.88")
        im = ax[0].imshow(np.where(sel_w, air_lr * 6.022e4, np.nan), cmap=cm)
        ax[0].set_title("airborne @ S5P grid (1e15 molec/cm2)")
        plt.colorbar(im, ax=ax[0], shrink=0.8)
        show = np.where(lab == 0, np.nan, lab).astype(float)
        im = ax[1].imshow(show, cmap=plt.matplotlib.colors.ListedColormap(["tab:blue", "tab:orange", "tab:red"]),
                          vmin=0.5, vmax=3.5)
        ax[1].set_title("regions: blue = train, orange = eval, red = test (white = guard band / no data)")
        for a_ in ax:
            a_.axis("off")
        fig.suptitle(f"{args.day}: region split")
        fig.savefig(args.out_dir / f"split_map_{args.day}.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        # test predictions with the same-day guide (and the best honest guide if any)
        gl = [g for g in guides if g.startswith("same")] + [g for g in guides if g.startswith("other")][:1]
        for gname in gl:
            names = ["cubic", "gf+c", "jbu+c"]
            m_test = best_preds[(gname, "cubic")][1]
            vmax = max(float(np.nanpercentile(hr_w[m_test], 99)), 1e-9)
            panels = [("input: S5P (calibrated on train)", np.where(m_test, up(lr_cal, k), np.nan)),
                      ("reference: airborne", np.where(m_test, hr_w, np.nan))]
            panels += [(f"{n}", np.where(m_test, best_preds[(gname, n)][0], np.nan)) for n in names]
            fig, ax = plt.subplots(1, 5, figsize=(24, 4.6))
            for a_, (t, img) in zip(ax, panels):
                im = a_.imshow(img, vmin=0, vmax=vmax, cmap=cm)
                a_.set_title(t, fontsize=10)
                a_.axis("off")
            fig.colorbar(im, ax=ax.tolist(), shrink=0.8, label="NO2 (mol/m2)")
            fig.suptitle(f"{args.day} TEST region - guide {gname}")
            fig.savefig(args.out_dir / f"test_{args.day}_{gname.replace(':', '_').replace('(', '_').replace(')', '')}.png",
                        dpi=120, bbox_inches="tight")
            plt.close(fig)
    print(f"\nresults: {args.out_dir / f'results_region_split_{args.day}.csv'}")
    print("Headline = TEST rows with an 'other:<day>' guide (honest); 'same(circular)' is an upper bound only.")


if __name__ == "__main__":
    main()