"""
Detector 5 efficiency per run.

    efficiency = N(events with good clusters on all 4 trackers, a good track, AND a detector-5 hit
                   made of good clusters that follows the track)
               / N(events with good clusters on all 4 trackers and a good track)

Denominator: good clusters (GOOD_MULT_RANGE strips) on both planes of trackers 0-3 and a good
straight-line track (tracking.TRACK_MAX_RMS). Detector 5 is NOT required, unlike the good-event
filter of the main analysis.
Numerator: the track-guided detector-5 hit (detector5.track_guided_hits) is a good hit: within
HIT_NSIGMA (5) sigma of the track's predicted position, where sigma is the detector-5 resolution
measured in the same run (core of the residual with the track uncertainty removed in quadrature,
as in resolution.py), separately in x and y: (dx / 5 sigma_x)^2 + (dy / 5 sigma_y)^2 <= 1, after the
run's detector-5 shift. The shift and the resolution are found first with the wider
detector5.TRACK_WINDOW. --radius R replaces the 5 sigma cut by a fixed radius R (mm).
Beam box (off by default, --box to turn it on): events outside the beam are discarded as noise. For each tracker, the mean and sigma of
the x and y of the hits on the good tracks give a box mean +- BEAM_NSIGMA * sigma (sigma recomputed
from the hits inside the box until it settles, so noise far away does not inflate it). An event is
kept only if its hit on every tracker is inside that tracker's box, in x and in y.

A run is the set of files that differ only in their index, e.g.
    data_cylloc_trackloc_490V_0_dataTree01.root ... data_cylloc_trackloc_490V_4_dataTree01.root
Files are grouped into runs automatically, so each run gives one efficiency. When the run name
contains a voltage (e.g. 490V), the runs are named and sorted by it and the plot shows the
efficiency against voltage.

Usage:
    python efficiency.py                         # every run found in RootFiles/ (and its subfolders),
                                                 # e.g. 490V, 495V, 500V, 510V, 515V -> one point each
    python efficiency.py RootFiles/510V RootFiles/520V
                                                 # every run found in these folders (or quoted globs)
Options:
    --singles          also allow single-strip detector-5 clusters (1-10 strips)
    --hit-nsigma N     good hit within N sigma of the prediction, sigma = run's resolution (default 5)
    --radius R         use a fixed good-hit radius in mm instead of N sigma
    --window X Y       window in mm used to find the detector-5 shift (default detector5.TRACK_WINDOW)
    --names A B ...    run names for the table and plot, in the order the runs are listed
                       (default: the folder name, or the file name without its index)
    --box              apply the beam box (off by default)
    --nsigma N         beam box half-width in sigmas (default 5; implies --box)

Outputs: a table printed to the terminal, plots/efficiency.csv, plots/efficiency.png (efficiency
vs voltage, or one bar per run when the names carry no voltage) and
plots/beam_box_<run>.png (with --box: the beam on each tracker with its box)
"""
import os
import re
import sys
import glob
import numpy as np
import uproot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from shared import *
import data_processing as DP
import tracking as T
import detector5 as D5
from shifting import align_trackers
from plotting import save_png

PLOT_DIR = "plots"
HIT_NSIGMA = 5.0              # a detector-5 hit is good if within HIT_NSIGMA * resolution of the prediction
GOOD_HIT_RADIUS = None        # mm: fixed radius instead (--radius); None = use HIT_NSIGMA * resolution
FALLBACK_RADIUS = 0.5         # mm, used only if the run's resolution cannot be measured
BEAM_NSIGMA = 5.0             # beam box: mean +- BEAM_NSIGMA * sigma on every tracker, in x and y
USE_BEAM_BOX = False          # off by default: it barely changes the efficiency (use --box to turn it on)


def tracker_good_events(df):
    """Good clusters on both planes of all 4 trackers; detector 5 not required."""
    saved = DP.relevant_detectors
    DP.relevant_detectors = set(trackers)
    try:
        mask = DP.good_event_mask(df["strip"], df["detID"], df["planeID"])
    finally:
        DP.relevant_detectors = saved
    return np.flatnonzero(mask)


# <prefix>_<index>_dataTree<NN>...root (anything after dataTree<NN> is ignored); otherwise the last
# _<number>_ in the name is taken as the index
RUN_PATTERNS = [re.compile(r"^(?P<prefix>.*)_(?P<index>\d+)_(?P<suffix>dataTree\d*)"),
                re.compile(r"^(?P<prefix>.*)_(?P<index>\d+)_(?P<suffix>.*)\.root$")]


def _run_match(base):
    for pat in RUN_PATTERNS:
        m = pat.match(base)
        if m:
            return m
    return None


def find_runs(arg):
    """
    A folder (searched recursively) or a glob -> {run name: sorted files}. Files that differ only
    in their index (<prefix>_<index>_<suffix>.root) form one run.
    """
    if os.path.isdir(arg):
        files = glob.glob(os.path.join(arg, "**", "*.root"), recursive=True)
    else:
        files = glob.glob(arg)
    groups = {}
    for fp in files:
        folder, base = os.path.split(fp)
        m = _run_match(base)
        key = (folder, f"{m['prefix']}_{m['suffix']}" if m else os.path.splitext(base)[0])
        groups.setdefault(key, []).append(fp)
    runs = {}
    folders = {k[0] for k in groups}
    for (folder, stem), fps in sorted(groups.items()):
        name = os.path.basename(os.path.normpath(folder)) if len(folders) > 1 else stem
        if name in runs or sum(1 for k in groups if k[0] == folder) > 1:
            name = f"{os.path.basename(os.path.normpath(folder))}/{stem}"
        runs[name] = sorted(fps, key=lambda f: int(m["index"]) if (m := _run_match(os.path.basename(f))) else 0)
    return runs


def beam_box(pos, nsigma=None, n_iter=10):
    """
    pos: (n, 4, 2) aligned tracker positions [y, x] of the good tracks.
    Returns mean and sigma, each (4, 2): per tracker and axis, recomputed from the hits inside
    mean +- nsigma * sigma until stable.
    """
    nsigma = BEAM_NSIGMA if nsigma is None else nsigma
    mean = np.zeros(pos.shape[1:]); sigma = np.zeros(pos.shape[1:])
    for t in range(pos.shape[1]):
        for p in range(pos.shape[2]):
            v = pos[:, t, p]
            m, s = v.mean(), v.std()
            for _ in range(n_iter):
                inside = np.abs(v - m) < nsigma * s
                m_new, s_new = v[inside].mean(), v[inside].std()
                if np.isclose(m_new, m) and np.isclose(s_new, s):
                    break
                m, s = m_new, s_new
            mean[t, p], sigma[t, p] = m, s
    return mean, sigma


def in_beam_box(pos, mean, sigma, nsigma=None):
    """True for events whose hit on every tracker is inside the box, in x and in y."""
    nsigma = BEAM_NSIGMA if nsigma is None else nsigma
    return np.all(np.abs(pos - mean[None]) < nsigma * sigma[None], axis=(1, 2))


def save_beam_box_png(pos, keep, mean, sigma, nsigma, path, title):
    names = ("y", "x")
    fig, axes = plt.subplots(1, pos.shape[1], figsize=(4.2 * pos.shape[1], 4.4))
    for t, ax in enumerate(axes):
        x, y = pos[:, t, 1], pos[:, t, 0]
        ax.scatter(x[~keep], y[~keep], s=2, c="#c44", alpha=0.5, label=f"outside ({(~keep).sum()})")
        ax.scatter(x[keep], y[keep], s=2, c="#2a6fdb", alpha=0.3, label=f"kept ({keep.sum()})")
        bx = mean[t, 1] + nsigma * sigma[t, 1] * np.array([-1, 1, 1, -1, -1])
        by = mean[t, 0] + nsigma * sigma[t, 0] * np.array([-1, -1, 1, 1, -1])
        ax.plot(bx, by, "k-", lw=1.2, label=f"mean ± {nsigma:g}σ")
        ax.plot(mean[t, 1], mean[t, 0], "k+", ms=10)
        ax.set_title(f"Tracker {t}\nx {mean[t,1]:+.1f} ± {sigma[t,1]:.1f}, y {mean[t,0]:+.1f} ± {sigma[t,0]:.1f} mm", fontsize=9)
        ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
        ax.set_xlim(-52, 52); ax.set_ylim(-52, 52); ax.set_aspect("equal")
        ax.legend(fontsize=7, loc="upper right", markerscale=4)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    save_png(fig, path, verbose=False)


VOLTAGE_PATTERN = re.compile(r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)\s*V(?![A-Za-z])")


def run_voltage(name):
    """Voltage in a run name such as data_cylloc_trackloc_490V_dataTree01 -> 490.0, else None."""
    m = VOLTAGE_PATTERN.findall(name.replace("_", " "))
    return float(m[-1]) if m else None


def n_matched(matched):
    return sum(len(d["x"]) for d in matched.values())


def good_hits(clusters, track_pos, good_tracks, shifts, cal, radius):
    """
    Track-guided detector-5 hits inside the ellipse (dx / rx)^2 + (dy / ry)^2 <= 1 around the
    prediction, after the shift; radius = (rx, ry) in mm (a circle when rx = ry).
    Returns the number of good hits.
    """
    rx, ry = radius
    m = D5.track_guided_hits(clusters, track_pos, good_tracks, shifts, cal, (rx, ry))
    n = 0
    for d in m.values():
        if len(d["x"]):
            dx = d["x"] + cal["x"][1] - d["px"]
            dy = d["y"] + cal["y"][1] - d["py"]
            n += int(np.sum((dx / rx) ** 2 + (dy / ry) ** 2 <= 1.0))
    return n


def hit_radius(resolution):
    """(rx, ry) of the good-hit cut: fixed --radius, else HIT_NSIGMA * the run's resolution."""
    if GOOD_HIT_RADIUS is not None:
        return GOOD_HIT_RADIUS, GOOD_HIT_RADIUS
    r = []
    for c in ("x", "y"):
        s = resolution.get(c, {}).get("sigma_det5", np.nan)
        if not np.isfinite(s):
            s = resolution.get(c, {}).get("sigma_residual", np.nan)
        r.append(HIT_NSIGMA * s if np.isfinite(s) else np.nan)
    if not all(np.isfinite(r)):
        print(f"    resolution could not be measured: fixed {FALLBACK_RADIUS} mm radius used")
        return FALLBACK_RADIUS, FALLBACK_RADIUS
    return tuple(r)


def efficiency_of_run(files, window, name="run"):
    n_events = 0
    n_tracker_good = 0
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

    cand = T.concat_candidates(candidates)
    track_pos, chi2, _ = T.find_tracks_and_align(cand, verbose=False)
    good_tracks = T.good_track_mask(chi2)
    shifts, _ = align_trackers(track_pos[good_tracks], verbose=False)
    n_all_tracks = int(good_tracks.sum())

    # beam box: drop tracks outside mean +- BEAM_NSIGMA sigma on any tracker
    box = {}
    if USE_BEAM_BOX and n_all_tracks > 10:
        rows = np.flatnonzero(good_tracks)
        aligned = track_pos[rows] + shifts[None]
        mean, sigma = beam_box(aligned)
        keep = in_beam_box(aligned, mean, sigma)
        os.makedirs(PLOT_DIR, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        save_beam_box_png(aligned, keep, mean, sigma, BEAM_NSIGMA, os.path.join(PLOT_DIR, f"beam_box_{safe}.png"),
                          f"Beam box, run {name}: good tracks, mean ± {BEAM_NSIGMA:g}σ on every tracker")
        good_tracks = good_tracks.copy()
        good_tracks[rows[~keep]] = False
        box = dict(box_x=float(np.mean(sigma[:, 1])), box_y=float(np.mean(sigma[:, 0])))
        print(f"    beam box (mean ± {BEAM_NSIGMA:g}σ): kept {keep.sum()} of {n_all_tracks} good tracks; "
              + ", ".join(f"T{t} x {mean[t,1]:+.1f}±{sigma[t,1]:.1f} y {mean[t,0]:+.1f}±{sigma[t,0]:.1f}"
                          for t in range(mean.shape[0])) + " mm")
    n_tracks = int(good_tracks.sum())

    out = dict(events=n_events, tracker_good=n_tracker_good, all_tracks=n_all_tracks, tracks=n_tracks,
               matched=0, shift_x=np.nan, shift_y=np.nan, sigma_det5_x=np.nan, sigma_det5_y=np.nan,
               radius_x=np.nan, radius_y=np.nan)
    if n_tracks == 0:
        return out

    d5 = D5.combine(det5_results)
    clusters = D5.concat_clusters(det5_cl)
    cal = D5.calibration(D5.match_tracks(d5, track_pos, good_tracks, shifts))
    if cal is None:
        cal = D5.estimate_shift(clusters, track_pos, good_tracks, shifts)
    if cal is None:
        print("    detector 5 could not be matched to the tracks: efficiency 0 for this run")
        return out
    for _ in range(2):
        matched = D5.track_guided_hits(clusters, track_pos, good_tracks, shifts, cal, window)
        cal = D5.calibration(matched, fallback=cal)
    matched = D5.track_guided_hits(clusters, track_pos, good_tracks, shifts, cal, window)

    # the run's detector-5 resolution (as in resolution.py) sets the good-hit radius
    positions = track_pos[good_tracks]
    sigma_trk, _, sigma_err = D5.tracker_resolution(positions, shifts)
    sigma_track = D5.track_resolution(sigma_trk, sigma_err=sigma_err)
    reso = D5.resolution_summary(matched, cal, sigma_track)
    radius = hit_radius(reso)
    for c in ("x", "y"):
        if c in reso:
            out[f"sigma_det5_{c}"] = reso[c]["sigma_det5"]
    print(f"    resolution: x {out['sigma_det5_x']*1000:.0f} µm, y {out['sigma_det5_y']*1000:.0f} µm -> good hit within "
          f"x {radius[0]:.2f} mm, y {radius[1]:.2f} mm of the prediction")
    n_good_hits = good_hits(clusters, track_pos, good_tracks, shifts, cal, radius)

    out.update(matched=n_good_hits, shift_x=cal["x"][1], shift_y=cal["y"][1],
               radius_x=radius[0], radius_y=radius[1])
    return out


def cut_text():
    if GOOD_HIT_RADIUS is not None:
        return f"{GOOD_HIT_RADIUS * 1000:.0f} µm"
    return f"{HIT_NSIGMA:g}σ (σ = detector-5 resolution of the run)"


def binomial_error(k, n):
    if n == 0:
        return np.nan
    p = k / n
    return np.sqrt(max(p * (1 - p), 1.0 / n) / n)


def main():
    args = sys.argv[1:]
    window = D5.TRACK_WINDOW
    names = None
    runs = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--singles":
            D5.TRACK_MIN_MULT = 1
        elif a == "--radius":
            global GOOD_HIT_RADIUS
            GOOD_HIT_RADIUS = float(args[i + 1]); i += 1
        elif a == "--hit-nsigma":
            global HIT_NSIGMA
            HIT_NSIGMA = float(args[i + 1]); i += 1
        elif a == "--window":
            window = (float(args[i + 1]), float(args[i + 2])); i += 2
        elif a == "--nsigma":
            global BEAM_NSIGMA, USE_BEAM_BOX
            BEAM_NSIGMA = float(args[i + 1]); i += 1
            USE_BEAM_BOX = True
        elif a == "--box":
            USE_BEAM_BOX = True
        elif a == "--names":
            names = []
            while i + 1 < len(args) and not args[i + 1].startswith("--"):
                names.append(args[i + 1]); i += 1
        else:
            runs.append(a)
        i += 1
    if not runs:
        runs = ["RootFiles"]
    pairs = [item for r in runs for item in find_runs(r).items()]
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
        found = dict(zip(names, found.values()))
    else:                              # name and sort runs by their voltage when every run has one
        volts = {name: run_voltage(name) for name in found}
        if found and all(v is not None for v in volts.values()) and len(set(volts.values())) == len(volts):
            found = {f"{volts[n]:g}V": found[n] for n in sorted(found, key=lambda n: volts[n])}

    print(f"detector 5 clusters: {D5.TRACK_MIN_MULT}-{D5.R.GOOD_MULT_MAX:.0f} strips; good hit: within {cut_text()} "
          f"of the prediction (shift and resolution found with a {window[0]} x {window[1]} mm window)")
    print(("beam box: mean ± %gσ on every tracker" % BEAM_NSIGMA) if USE_BEAM_BOX else "beam box: off")
    print(f"{len(found)} run(s) found")
    rows = []
    for name, files in found.items():
        print(f"\nrun {name}: {len(files)} file(s)")
        if not files:
            print("    no files found")
            continue
        res = efficiency_of_run(files, window, name)
        n, k = res["tracks"], res["matched"]
        eff = k / n if n else np.nan
        rows.append(dict(run=name, voltage=run_voltage(name), files=len(files), **res, efficiency=eff,
                         error=binomial_error(k, n)))

    if not rows:
        return
    if all(r["voltage"] is not None for r in rows):
        rows.sort(key=lambda r: r["voltage"])
    print(f"\n{'run':<28}{'files':>6}{'events':>9}{'4 trackers':>12}{'good tracks':>13}{'in beam box':>13}"
          f"{'σx/σy [µm]':>13}{'cut x/y [mm]':>14}{'good hits':>11}{'efficiency':>18}")
    for r in rows:
        print(f"{r['run']:<28}{r['files']:>6}{r['events']:>9}{r['tracker_good']:>12}{r['all_tracks']:>13}{r['tracks']:>13}"
              f"{r['sigma_det5_x']*1000:>7.0f}/{r['sigma_det5_y']*1000:<5.0f}{r['radius_x']:>8.2f}/{r['radius_y']:<5.2f}"
              f"{r['matched']:>11}{r['efficiency']:>11.1%} ± {r['error']:.1%}")

    os.makedirs(PLOT_DIR, exist_ok=True)
    keys = ["run", "voltage", "files", "events", "tracker_good", "all_tracks", "tracks", "sigma_det5_x", "sigma_det5_y",
            "radius_x", "radius_y", "matched", "efficiency", "error", "shift_x", "shift_y"]
    with open(os.path.join(PLOT_DIR, "efficiency.csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    print(f"\nSaved {os.path.join(PLOT_DIR, 'efficiency.csv')}")

    eff = np.array([r["efficiency"] for r in rows]) * 100
    err = np.array([r["error"] for r in rows]) * 100
    volts = [r["voltage"] for r in rows]
    title = (f"Detector 5 efficiency (hit within {cut_text()} of the track, "
             f"{D5.TRACK_MIN_MULT}-{D5.R.GOOD_MULT_MAX:.0f} strip clusters"
             + (f", beam box ±{BEAM_NSIGMA:g}σ" if USE_BEAM_BOX else "") + ")")
    if all(v is not None for v in volts):
        v = np.array(volts, dtype=float)
        o = np.argsort(v)
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        ax.errorbar(v[o], eff[o], yerr=err[o], fmt="o", color="#2a6fdb", ms=6, capsize=4, elinewidth=1.5,
                    label="efficiency")
        for i in o:
            ax.annotate(f"{eff[i]:.1f}%\n{rows[i]['matched']}/{rows[i]['tracks']}\ncut {rows[i]['radius_x']:.1f}×{rows[i]['radius_y']:.1f} mm",
                        (v[i], eff[i] + err[i]),
                        xytext=(0, 6), textcoords="offset points", ha="center", va="bottom", fontsize=8)
        pad = max(2.0, 0.08 * (v.max() - v.min()))
        ax.set_xlim(v.min() - pad, v.max() + pad)
        ax.set_xticks(v[o])
        ax.set_xlabel("voltage [V]")
    else:
        fig, ax = plt.subplots(figsize=(max(5, 1.3 * len(rows) + 2), 4.5))
        x = np.arange(len(rows))
        ax.bar(x, eff, width=0.6, color="#2a6fdb", yerr=err, capsize=4, label="efficiency")
        for xi, r in zip(x, rows):
            ax.text(xi, r["efficiency"] * 100 + r["error"] * 100 + 1,
                    f"{r['efficiency']:.1%}\n{r['matched']}/{r['tracks']}\ncut {r['radius_x']:.1f}×{r['radius_y']:.1f} mm",
                    ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([r["run"] for r in rows])
    ax.set_ylabel("detector 5 efficiency [%]")
    top = np.nanmax(eff + err) if len(eff) else 1
    ax.set_ylim(0, max(5, min(110, top * 1.35 + 2)))
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_png(fig, os.path.join(PLOT_DIR, "efficiency.png"))


if __name__ == "__main__":
    main()
