"""
Detector 5 resolution per run (one run per voltage), with the track uncertainty removed in quadrature.

For every run:
  1. good events: good clusters (GOOD_MULT_RANGE strips) on both planes of all 4 trackers
     (detector 5 not required), track finding, good tracks (tracking.TRACK_MAX_RMS), alignment;
  2. detector-5 hits that follow the tracks (detector5.track_guided_hits, TRACK_WINDOW, after the
     run's detector-5 shift), the same hits as det5_residuals.png of main.py;
  3. residual = measured - predicted in x and y, double-Gaussian fit -> sigma_residual (core);
  4. tracker resolution from the exclusive residuals -> track uncertainty at detector 5, sigma_track;
  5. sigma_det5 = sqrt(sigma_residual^2 - sigma_track^2).
Error on sigma_det5 (plot): the error of sigma_residual from a bootstrap of the residual fit
(N_BOOTSTRAP resamplings; it also covers how unstable the core/tail split of a double Gaussian is
with a few hundred hits) and the error of sigma_track (propagated from the fit errors of the
tracker residual widths), both propagated through the quadrature subtraction. The csv also has the
error from the fit covariance alone (error_*_fit), which is what the residual plots show.

Runs are found and named exactly as in efficiency.py, e.g.
    data_cylloc_trackloc_490V_0_dataTree01.root ... data_cylloc_trackloc_490V_4_dataTree01.root -> 490V

Usage:
    python resolution.py                    # every run in RootFiles/ (and its subfolders)
    python resolution.py RootFiles/490V RootFiles/495V ...
Options:
    --singles          also allow single-strip detector-5 clusters (1-10 strips)
    --window X Y       detector-5 matching window in mm (default detector5.TRACK_WINDOW)
    --names A B ...    run names, in the order the runs are listed

Outputs: a table printed to the terminal, plots/resolution.csv, plots/resolution_x.png,
plots/resolution_y.png (resolution vs voltage) and plots/resolution_residuals_<run>.png
(the residual fits of every run).
"""
import os
import re
import sys
import numpy as np
import uproot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from shared import *
import tracking as T
import detector5 as D5
from shifting import align_trackers, fit_residual_peak
from efficiency import tracker_good_events, find_runs, run_voltage
from plotting import save_png

PLOT_DIR = "plots"
N_BOOTSTRAP = 200
SEED = 1


def collect_runs(args, names=None):
    """Folders/globs -> {run name: files}, named and sorted by voltage when every run has one."""
    pairs = [item for r in args for item in find_runs(r).items()]
    counts = {}
    for name, _ in pairs:
        counts[name] = counts.get(name, 0) + 1
    found = {}
    for name, files in pairs:          # same run name from different folders: use the folder name
        if counts[name] > 1:
            folder = os.path.basename(os.path.dirname(os.path.abspath(files[0])))
            name = folder if "/" not in name else f"{folder}/{name.split('/', 1)[1]}"
        while name in found:
            name += "_"
        found[name] = files
    if names is not None and len(names) == len(found):
        return dict(zip(names, found.values()))
    volts = {name: run_voltage(name) for name in found}
    if found and all(v is not None for v in volts.values()) and len(set(volts.values())) == len(volts):
        found = {f"{volts[n]:g}V": found[n] for n in sorted(found, key=lambda n: volts[n])}
    return found


def bootstrap_sigma(res, n=N_BOOTSTRAP, seed=SEED):
    """Spread of the core sigma when the residuals are resampled with replacement."""
    rng = np.random.default_rng(seed)
    base = fit_residual_peak(res)
    rng_hist = (base["edges"][0], base["edges"][-1])
    s = []
    for _ in range(n):
        f = fit_residual_peak(rng.choice(res, len(res)), len(base["counts"]), rng_hist)
        if f["model"] == "double Gaussian":
            s.append(f["sigma_core"])
    return float(np.std(s)) if len(s) > 10 else float("nan")


def resolution_of_run(files, window, name="run"):
    n_events = n_tracker_good = 0
    candidates, det5_results, det5_cl = [], [], []
    for fp in files:
        with uproot.open(fp) as f:
            df = f["THit"].arrays(branches, library="ak")
        good = tracker_good_events(df)
        candidates.append(T.tracker_candidates(df, good))
        d5 = D5.analyze(df)
        D5.attach_rows(d5, good, n_tracker_good)
        det5_results.append(d5)
        det5_cl.append(D5.track_clusters(df, good, n_tracker_good))
        n_events += len(df)
        n_tracker_good += len(good)
        print(f"    {os.path.basename(fp)}: {len(df)} events, {len(good)} with good clusters on all 4 trackers")

    track_pos, chi2, _ = T.find_tracks_and_align(T.concat_candidates(candidates), verbose=False)
    good_tracks = T.good_track_mask(chi2)
    positions = track_pos[good_tracks]
    out = dict(events=n_events, tracker_good=n_tracker_good, tracks=int(good_tracks.sum()), hits=0)
    if len(positions) < 20:
        print("    not enough good tracks")
        return out
    shifts, _ = align_trackers(positions, verbose=False)

    sigma_trk, sigma_excl, sigma_err = D5.tracker_resolution(positions, shifts)
    sigma_track = D5.track_resolution(sigma_trk, sigma_err=sigma_err)
    D5.print_resolution_summary(sigma_trk, sigma_excl, sigma_track, sigma_err)

    d5 = D5.combine(det5_results)
    clusters = D5.concat_clusters(det5_cl)
    cal = D5.calibration(D5.match_tracks(d5, track_pos, good_tracks, shifts))
    if cal is None:
        cal = D5.estimate_shift(clusters, track_pos, good_tracks, shifts)
    if cal is None:
        print("    detector 5 could not be matched to the tracks: no resolution for this run")
        return out
    for _ in range(2):
        matched = D5.track_guided_hits(clusters, track_pos, good_tracks, shifts, cal, window)
        cal = D5.calibration(matched, fallback=cal)
    matched = D5.track_guided_hits(clusters, track_pos, good_tracks, shifts, cal, window)

    os.makedirs(PLOT_DIR, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    fits = D5.save_residuals_png(matched, cal, os.path.join(PLOT_DIR, f"resolution_residuals_{safe}.png"),
                                 sigma_track)
    res = D5.hit_residuals(matched, cal)
    out["hits"] = len(res["x"])
    for c in ("x", "y"):
        if c not in fits:
            continue
        r = fits[c]
        s_res, s_trk, s_det = r["sigma_residual"], r["sigma_track"], r["sigma_det5"]
        e_boot = bootstrap_sigma(res[c])
        e_det = D5.detector5_resolution_err(s_res, s_trk, e_boot, r["error_track"])
        out.update({f"sigma_residual_{c}": s_res, f"error_residual_fit_{c}": r["error_residual"],
                    f"error_residual_{c}": e_boot, f"sigma_track_{c}": s_trk, f"error_track_{c}": r["error_track"],
                    f"sigma_det5_{c}": s_det, f"error_det5_fit_{c}": r["error_det5"], f"error_det5_{c}": e_det,
                    f"shift_{c}": cal[c][1]})
    return out


def save_resolution_png(rows, c, path, title):
    um = lambda k: np.array([r.get(k, np.nan) for r in rows], dtype=float) * 1000
    det, err = um(f"sigma_det5_{c}"), um(f"error_det5_{c}")
    volts = [r["voltage"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    if all(v is not None for v in volts):
        x = np.array(volts, dtype=float)
        pad = max(2.0, 0.08 * (x.max() - x.min()))
        ax.set_xlim(x.min() - pad, x.max() + pad)
        ax.set_xticks(x)
        ax.set_xlabel("voltage [V]")
    else:
        x = np.arange(len(rows), dtype=float)
        ax.set_xticks(x)
        ax.set_xticklabels([r["run"] for r in rows])
        ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.errorbar(x, det, yerr=err, fmt="o", color="#2a6fdb", ms=6, capsize=4, elinewidth=1.5,
                label="detector 5 resolution  √(σ$_{residual}^2$ − σ$_{track}^2$)")
    for xi, d, e, r in zip(x, det, err, rows):
        if np.isfinite(d):
            ax.annotate(f"{d:.0f} ± {e:.0f} µm\n{r['hits']} hits", (xi, d + (e if np.isfinite(e) else 0)),
                        xytext=(0, 6), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    top = np.nanmax(det + np.nan_to_num(err)) if np.isfinite(det).any() else 500
    ax.set_ylim(0, top * 1.3)
    ax.set_ylabel(f"σ in {c} [µm]")
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_png(fig, path)


def main():
    args = sys.argv[1:]
    window = D5.TRACK_WINDOW
    names, runs = None, []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--singles":
            D5.TRACK_MIN_MULT = 1
        elif a == "--window":
            window = (float(args[i + 1]), float(args[i + 2])); i += 2
        elif a == "--names":
            names = []
            while i + 1 < len(args) and not args[i + 1].startswith("--"):
                names.append(args[i + 1]); i += 1
        else:
            runs.append(a)
        i += 1
    found = collect_runs(runs or ["RootFiles"], names)

    print(f"detector 5 clusters: {D5.TRACK_MIN_MULT}-{D5.R.GOOD_MULT_MAX:.0f} strips, "
          f"window x {window[0]} mm, y {window[1]} mm")
    print(f"{len(found)} run(s) found")
    rows = []
    for name, files in found.items():
        print(f"\nrun {name}: {len(files)} file(s)")
        if not files:
            continue
        rows.append(dict(run=name, voltage=run_voltage(name), files=len(files),
                         **resolution_of_run(files, window, name)))
    if not rows:
        return
    if all(r["voltage"] is not None for r in rows):
        rows.sort(key=lambda r: r["voltage"])

    f = lambda r, k: f"{r.get(k, np.nan) * 1000:.0f}"
    print(f"\n{'run':<12}{'tracks':>8}{'hits':>6}   {'x: residual  track  det 5':>28}   {'y: residual  track  det 5':>28}")
    for r in rows:
        print(f"{r['run']:<12}{r['tracks']:>8}{r['hits']:>6}"
              + "".join(f"   {f(r, f'sigma_residual_{c}'):>14}{f(r, f'sigma_track_{c}'):>7}"
                        f"{f(r, f'sigma_det5_{c}'):>5} ± {f(r, f'error_det5_{c}'):<3}" for c in ("x", "y")))
    print("(µm)")

    os.makedirs(PLOT_DIR, exist_ok=True)
    keys = ["run", "voltage", "files", "events", "tracker_good", "tracks", "hits"] + [
        f"{k}_{c}" for c in ("x", "y") for k in ("sigma_residual", "error_residual", "error_residual_fit",
                                                 "sigma_track", "error_track", "sigma_det5", "error_det5",
                                                 "error_det5_fit", "shift")]
    with open(os.path.join(PLOT_DIR, "resolution.csv"), "w") as fh:
        fh.write(",".join(keys) + "\n")   # sigmas and shifts in mm
        for r in rows:
            fh.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
    print(f"Saved {os.path.join(PLOT_DIR, 'resolution.csv')}")

    for c in ("x", "y"):
        lab = "x" if c == "x" else "y'"
        save_resolution_png(rows, c, os.path.join(PLOT_DIR, f"resolution_{c}.png"),
                            f"Detector 5 resolution in {lab} ({D5.TRACK_MIN_MULT}-{D5.R.GOOD_MULT_MAX:.0f} strip clusters)")


if __name__ == "__main__":
    main()
