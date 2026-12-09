"""
compare_geotaso_gcas.py - compare LISTOS GeoTASO and GCAS NO2 (250 m x 250 m) on the same days.

Both instruments are put on a common regular lat/lon grid (mean of the pixel centres that fall in a cell),
then compared cell by cell where BOTH have data. Prints summary stats and saves one figure per (day, period).

Same-day GCAS + GeoTASO files only exist for 20181003 and 20181019 (GeoTASO flew alone in June).

Usage:
    python compare_geotaso_gcas.py
    python compare_geotaso_gcas.py --days 20181019 --period PM --cell 0.005
    python compare_geotaso_gcas.py --a file_GCAS.h5 --b file_GEOTASO.h5      # any two files
"""
import argparse
import glob
import os
import re

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FILL = -9999.0


def list_datasets(h):
    out = []
    h.visititems(lambda n, o: out.append(f"{n} {getattr(o, 'shape', '')}") if isinstance(o, h5py.Dataset) else None)
    return out


def find_ds(h, patterns, exclude=(), required=True):
    """First dataset whose path (upper case) contains ALL the strings of one pattern (patterns tried in order)."""
    names = []
    h.visititems(lambda n, o: names.append(n) if isinstance(o, h5py.Dataset) else None)
    for pat in patterns:
        pat = [pat] if isinstance(pat, str) else pat
        for n in names:
            u = n.upper()
            if all(p in u for p in pat) and not any(e in u for e in exclude):
                return n
    if required:
        raise KeyError(f"no dataset matching {patterns} in {h.filename}. Datasets in the file:\n  "
                       + "\n  ".join(list_datasets(h)))
    return None


class NoVertical(Exception):
    pass


def read_h5(path, column=0, keep_cloudy=False, slant=False):
    """Usable pixels only: lat, lon, t (UTC h), no2 (1e15 molec/cm2). Exact -9999 is fill, negatives are kept."""
    with h5py.File(path, "r") as h:
        n_lat = find_ds(h, [["GEOLOCATION", "/LAT"], "LATITUDE", ["LAT"]], exclude=("CORNER",))
        n_lon = find_ds(h, [["GEOLOCATION", "/LON"], "LONGITUDE", ["LON"]], exclude=("CORNER",))
        n_t = find_ds(h, ["TIME_STAMP", "TIME"], exclude=("CORNER",))
        # NO2 column: GCAS name first, then similar names, then any "NO2"+"VCOL"/"COL" product
        if slant:    # RA files (Oct 2018) only hold slant columns: NOT comparable with the R0 vertical columns
            n_v = find_ds(h, [["NO2_SLCOL"]], exclude=("ERR",))
        else:
            n_v = find_ds(h, ["NO2_VCOLBELOWAIRCRAFT", ["NO2", "VCOL", "BELOW"], ["NO2", "VCOL"]],
                          exclude=("ERR", "SLCOL", "AMF", "UNCERT", "PRECISION"), required=False)
            if n_v is None:
                raise NoVertical(f"{os.path.basename(path)}: no vertical column (only slant column NO2_SLCOL)")
        n_c = find_ds(h, ["CLOUDFLAG", ["CLOUD", "FLAG"]], required=False)
        print(f"    [{os.path.basename(path)[:28]}] lat={n_lat} lon={n_lon} time={n_t} no2={n_v} cloud={n_c}")
        lat = h[n_lat][:].astype(float)
        lon = h[n_lon][:].astype(float)
        t = h[n_t][:].astype(float)
        v = h[n_v][:].astype(float)
        v = v[:, min(column, v.shape[1] - 1)] if v.ndim == 2 else v
        cf = h[n_c][:] if n_c else np.zeros(lat.shape)
    n_total = lat.size
    ok = (np.abs(v - FILL) > 0.5) & np.isfinite(v) & np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat - FILL) > 0.5)
    n_fill = int((~ok).sum())
    n_cloud = int((ok & (cf == 1)).sum())
    if not keep_cloudy:
        ok &= (cf != 1)
    return dict(lat=lat[ok], lon=lon[ok], t=t[ok], no2=v[ok] / 1e15,
                info=dict(n_total=n_total, n_fill=n_fill, n_cloud=n_cloud, n_kept=int(ok.sum())))


def bin_mean(d, lon0, lat0, cell, shape):
    ix = np.floor((d["lon"] - lon0) / cell).astype(int)
    iy = np.floor((d["lat"] - lat0) / cell).astype(int)
    ok = (ix >= 0) & (ix < shape[1]) & (iy >= 0) & (iy < shape[0])
    idx = iy[ok] * shape[1] + ix[ok]
    n = np.bincount(idx, minlength=shape[0] * shape[1]).astype(float)
    out = {}
    for k in ("no2", "t"):
        s = np.bincount(idx, weights=d[k][ok], minlength=shape[0] * shape[1])
        with np.errstate(invalid="ignore", divide="ignore"):
            out[k] = (s / n).reshape(shape)
    out["n"] = n.reshape(shape)
    return out


def rma(x, y):
    """Reduced major axis regression y = a*x + b (as in Judd et al. 2020)."""
    sx, sy = np.std(x), np.std(y)
    r = np.corrcoef(x, y)[0, 1]
    a = np.sign(r) * sy / sx
    return a, np.mean(y) - a * np.mean(x), r


def describe(name, d):
    i = d["info"]
    print(f"  {name:8s}: pixels {i['n_total']} | fill/invalid {i['n_fill']} | cloudy {i['n_cloud']} | kept {i['n_kept']}"
          + (f" | lon {d['lon'].min():.2f}..{d['lon'].max():.2f}, lat {d['lat'].min():.2f}..{d['lat'].max():.2f}"
             f" | UTC {d['t'].min():.2f}..{d['t'].max():.2f} h | median NO2 {np.median(d['no2']):.2f}e15"
             if i["n_kept"] else ""))


def compare(fa, fb, label, args):
    print(f"\n=== {label} " + "=" * 50)
    try:
        A = read_h5(fa, args.column, args.keep_cloudy, args.slant)
        B = read_h5(fb, args.column, args.keep_cloudy, args.slant)
    except NoVertical as e:
        print(f"  skipped: {e}. Use --slant to compare slant columns anyway (different quantity, not usable as HR NO2 map).")
        return
    describe("A (GCAS)", A)
    describe("B (GeoTASO)", B)
    if A["info"]["n_kept"] == 0 or B["info"]["n_kept"] == 0:
        print("  nothing usable -> skipped")
        return
    lon0 = min(A["lon"].min(), B["lon"].min()) - args.cell
    lat0 = min(A["lat"].min(), B["lat"].min()) - args.cell
    lon1 = max(A["lon"].max(), B["lon"].max()) + args.cell
    lat1 = max(A["lat"].max(), B["lat"].max()) + args.cell
    shape = (int(np.ceil((lat1 - lat0) / args.cell)), int(np.ceil((lon1 - lon0) / args.cell)))
    ga, gb = (bin_mean(d, lon0, lat0, args.cell, shape) for d in (A, B))
    both = (ga["n"] >= args.min_pix) & (gb["n"] >= args.min_pix)
    nb = int(both.sum())
    print(f"  common grid {shape[1]}x{shape[0]} cells of {args.cell} deg | cells with both (>= {args.min_pix} px each): {nb}")
    if nb < 20:
        print("  too little spatial overlap -> no stats (the two aircraft did not fly the same area that day)")
        return
    x, y = ga["no2"][both], gb["no2"][both]
    dt = (gb["t"][both] - ga["t"][both]) * 60
    a, b, r = rma(x, y)
    rel = np.nanmedian((y - x) / np.where(np.abs(x) > 0.5, x, np.nan)) * 100
    print(f"  mean A {x.mean():.2f} | mean B {y.mean():.2f} (1e15 molec/cm2) | bias B-A {np.mean(y - x):+.2f} | "
          f"RMSD {np.sqrt(np.mean((y - x) ** 2)):.2f}")
    print(f"  r {r:.3f} | RMA slope {a:.2f} intercept {b:+.2f}e15 | median rel diff (A>0.5e15) {rel:+.1f} %")
    print(f"  time offset B-A in common cells: median {np.median(dt):+.0f} min, "
          f"5-95 % [{np.percentile(dt, 5):+.0f}, {np.percentile(dt, 95):+.0f}] min "
          f"(NO2 changes in minutes, so large offsets alone can explain differences)")

    fig, ax = plt.subplots(2, 3, figsize=(17, 10))
    ext = [lon0, lon0 + shape[1] * args.cell, lat0, lat0 + shape[0] * args.cell]
    vmax = np.nanpercentile(np.r_[x, y], 98)
    for k, (g, name) in enumerate(((ga, "A GCAS"), (gb, "B GeoTASO"))):
        im = ax[0, k].imshow(g["no2"], origin="lower", extent=ext, vmin=0, vmax=vmax, cmap="viridis", aspect="auto")
        ax[0, k].set_title(f"{name}  (1e15 molec/cm2)")
        plt.colorbar(im, ax=ax[0, k])
    diff = np.where(both, gb["no2"] - ga["no2"], np.nan)
    dm = np.nanpercentile(np.abs(diff), 98)
    im = ax[0, 2].imshow(diff, origin="lower", extent=ext, vmin=-dm, vmax=dm, cmap="RdBu_r", aspect="auto")
    ax[0, 2].set_title("B - A where both have data")
    plt.colorbar(im, ax=ax[0, 2])
    ax[1, 0].hexbin(x, y, gridsize=50, bins="log", cmap="magma")
    lim = [min(x.min(), y.min()), max(x.max(), y.max())]
    ax[1, 0].plot(lim, lim, "w--", lw=1, label="1:1")
    ax[1, 0].plot(lim, [a * v + b for v in lim], "c-", lw=1, label=f"RMA y={a:.2f}x{b:+.2f}")
    ax[1, 0].set(xlabel="A GCAS (1e15)", ylabel="B GeoTASO (1e15)", title=f"cells, r={r:.3f}, N={nb}")
    ax[1, 0].legend()
    ax[1, 1].hist(y - x, bins=60, color="tab:blue")
    ax[1, 1].axvline(0, color="k", lw=1)
    ax[1, 1].set(xlabel="B - A (1e15)", title=f"bias {np.mean(y - x):+.2f}, RMSD {np.sqrt(np.mean((y - x) ** 2)):.2f}")
    tdiff = np.where(both, (gb["t"] - ga["t"]) * 60, np.nan)
    tm = max(5, np.nanpercentile(np.abs(tdiff), 98))
    im = ax[1, 2].imshow(tdiff, origin="lower", extent=ext, vmin=-tm, vmax=tm, cmap="PuOr", aspect="auto")
    ax[1, 2].set_title("time offset B - A (min)")
    plt.colorbar(im, ax=ax[1, 2])
    for a_ in (ax[0, 0], ax[0, 1], ax[0, 2], ax[1, 2]):
        a_.set(xlabel="lon", ylabel="lat")
    fig.suptitle(f"GCAS vs GeoTASO - {label}")
    fig.tight_layout()
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"compare_geotaso_gcas_{label.replace(' ', '_')}.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"  figure: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--air-dir", default="/scratch4/willwu/datas/NY/airbone")
    ap.add_argument("--out-dir", default="figures_airborne_compare")
    ap.add_argument("--days", nargs="+", default=None, help="e.g. 20181019 (default: all days with both instruments)")
    ap.add_argument("--period", nargs="+", default=["AM", "PM"], choices=["AM", "PM"])
    ap.add_argument("--cell", type=float, default=0.005, help="comparison cell in degrees (0.005 ~ 420 x 556 m)")
    ap.add_argument("--min-pix", type=int, default=2, help="min pixels of each instrument per cell")
    ap.add_argument("--column", type=int, default=0, choices=[0, 1])
    ap.add_argument("--keep-cloudy", action="store_true")
    ap.add_argument("--slant", action="store_true", help="compare NO2_SLCOL (slant column) instead of the vertical column")
    ap.add_argument("--a", default=None, help="compare two explicit files instead (A = reference, B = other)")
    ap.add_argument("--b", default=None)
    args = ap.parse_args()

    if args.a and args.b:
        compare(args.a, args.b, "custom", args)
        return

    pat = re.compile(r"LISTOS-(GCAS|GEOTASO)-NO2_.*_(\d{8})_R\w+_(AM|PM)_250MX250M\.h5$")
    found = {}
    for f in glob.glob(os.path.join(args.air_dir, "LISTOS-*-NO2_*_250MX250M.h5")):
        m = pat.search(os.path.basename(f))
        if m:
            found.setdefault((m.group(2), m.group(3)), {})[m.group(1)] = f
    keys = sorted(k for k, v in found.items() if len(v) == 2 and k[1] in args.period
                  and (args.days is None or k[0] in args.days))
    print("days with both GCAS and GeoTASO:", [f"{d}_{p}" for d, p in keys] or "none")
    for day, per in keys:
        compare(found[(day, per)]["GCAS"], found[(day, per)]["GEOTASO"], f"{day} {per}", args)


if __name__ == "__main__":
    main()