"""
Supplemental plots, per run (runs found and named as in efficiency.py / resolution.py):

1. Detector-5 residuals for four cluster-size selections, one plot per selection, drawn exactly
   like the pipeline residual plot (det5_residuals.png): histogram, double-Gaussian fit with the
   parameter errors, and the detector-5 resolution sqrt(sigma_core^2 - sigma_track^2).
       1 strip       both clusters of the hit are single strips
       1-10 strips   both clusters have 1 to 10 strips
       2-10 strips   both clusters have 2 to 10 strips (the selection of the main pipeline)
       all sizes     no limit on the cluster size
   All selections use the same tracks, the same detector-5 shift (found with the 2-10 strip
   clusters, as in the pipeline) and the same matching window (detector5.TRACK_WINDOW).

2. Strip occupancy of every detector over ALL events of the run, no cuts (every hit counts; no
   ADC threshold, cluster or good-event selection), normalised to hits per event: trackers 0-3 per
   plane, detector 5 per APV in mapped strips (position along the edge, coloured by plane) and per
   plane (mapped strip along the edge).

3. Beam reconstruction on the events used for the residuals: one column per cluster-size
   selection, one row per detector in beam order 0, 1, 5, 2, 3 (trackers: aligned hit; detector 5:
   measured hit after the shift, in the tracker frame).

Usage:
    python supplemental.py                  # every run in RootFiles/ (and its subfolders)
    python supplemental.py RootFiles/490V RootFiles/495V ...
Options:
    --window X Y       detector-5 matching window in mm (default detector5.TRACK_WINDOW)
    --names A B ...    run names, in the order the runs are listed

Outputs in plots/supplemental_<run>/:
    det5_residuals_1_strip.png, det5_residuals_1-10_strips.png, det5_residuals_2-10_strips.png,
    det5_residuals_all_sizes.png
    occupancy_trackers.png, occupancy_det5_apv_mapped.png, occupancy_det5_planes.png
    beam_reconstruction.png
"""
import os
import re
import sys
import numpy as np
import awkward as ak
import uproot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from shared import *
import tracking as T
import detector5 as D5
import det5_reconstruction as R5
from shifting import align_trackers
from reconstruction import TRACKER_IDS, N_STRIPS, STRIP_PITCH, X_PLANE, Y_PLANE
from efficiency import tracker_good_events, run_voltage
from resolution import collect_runs
from plotting import save_png

PLOT_DIR = "plots"
SELECTIONS = [                       # (label, min strips, max strips) for BOTH clusters of a hit
    ("1 strip", 1, 1),
    ("1-10 strips", 1, 10),
    ("2-10 strips", 2, 10),
    ("all sizes", 1, np.inf),
]
COLORS = ["#E69F00", "#009E73", "#0072B2", "#CC79A7"]     # Okabe-Ito: orange, green, blue, purple
PLANE_COLORS = {"ur": "#D55E00", "dr": "#0072B2", "ul": "#E69F00", "dl": "#009E73"}
BEAM_ORDER = [0, 1, 5, 2, 3]         # detectors from upstream to downstream (detector 5 between 1 and 2)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def det5_all_clusters(df, good_events, row_offset):
    """All detector-5 clusters (any size) of the tracker good events, with the row of their event."""
    ev = np.asarray(good_events, dtype=np.int64)
    c = R5.make_clusters(R5.det5_strips(df[ev]))
    keep = c["charge"] > 0
    return dict(row=c["e"][keep] + row_offset, p=c["p"][keep], cen=c["centroid"][keep],
                q=c["charge"][keep], mult=c["mult"][keep])


def select_clusters(clusters, lo, hi):
    keep = (clusters["mult"] >= lo) & (clusters["mult"] <= hi)
    return {k: v[keep] for k, v in clusters.items()}


class Occupancy:
    """Hits per strip, summed over the events of a run."""

    def __init__(self):
        self.n_events = 0
        self.tracker = np.zeros((len(TRACKER_IDS), 2, N_STRIPS))
        self.apv = {a: np.zeros(128) for a in R5.APV_IDS}
        self.apv_mapped = {a: np.zeros((len(R5.PLANES), R5.N_GLOBAL)) for a in R5.APV_IDS}
        self.plane = np.zeros((len(R5.PLANES), R5.N_GLOBAL))

    def add(self, df):
        self.n_events += len(df)
        det = ak.to_numpy(ak.flatten(df["detID"])).astype(np.int64)
        plane = ak.to_numpy(ak.flatten(df["planeID"])).astype(np.int64)
        strip = ak.to_numpy(ak.flatten(df["strip"])).astype(np.int64)
        for i, t in enumerate(TRACKER_IDS):
            for p in (0, 1):
                s = strip[(det == t) & (plane == p) & (strip >= 0) & (strip < N_STRIPS)]
                self.tracker[i, p] += np.bincount(s, minlength=N_STRIPS)[:N_STRIPS]
        s5 = R5.det5_strips(df)
        for a in R5.APV_IDS:
            m = s5["apv"] == a
            self.apv[a] += np.bincount(s5["raw"][m], minlength=128)[:128]
            for p in range(len(R5.PLANES)):
                self.apv_mapped[a][p] += np.bincount(s5["g"][m & (s5["p"] == p)], minlength=R5.N_GLOBAL)[:R5.N_GLOBAL]
        for p in range(len(R5.PLANES)):
            self.plane[p] += np.bincount(s5["g"][s5["p"] == p], minlength=R5.N_GLOBAL)[:R5.N_GLOBAL]


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _occ_axis(ax, occ, n_events, title, xlabel, color):
    f = occ / max(n_events, 1)
    ax.stairs(f, np.arange(len(f) + 1) - 0.5, color=color, lw=1, fill=True, alpha=0.6)
    ax.set_xlim(-1, len(f))
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel("hits per event", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25)
    dead = int(np.sum(occ == 0))
    hot = int(np.sum(f > 5 * np.median(f[f > 0]))) if np.any(f > 0) else 0
    ax.text(0.98, 0.95, f"empty {dead}\n> 5× median {hot}", transform=ax.transAxes, ha="right", va="top",
            fontsize=7, color="#333", bbox=dict(boxstyle="round", fc="white", alpha=0.8))


def save_occupancy_pngs(occ, folder, run):
    n = occ.n_events
    fig, axes = plt.subplots(2, len(TRACKER_IDS), figsize=(16, 6.5))
    for i, t in enumerate(TRACKER_IDS):
        for row, (p, name) in enumerate(((X_PLANE, "x"), (Y_PLANE, "y"))):
            _occ_axis(axes[row, i], occ.tracker[i, p], n, f"Tracker {t} {name} (plane {p})", "strip", "#0072B2")
    fig.suptitle(f"Strip occupancy, trackers, run {run} ({n} events, no cuts)", fontsize=11)
    fig.tight_layout()
    save_png(fig, os.path.join(folder, "occupancy_trackers.png"))

    fig, axes = plt.subplots(2, 3, figsize=(15, 6.5))
    for k, a in enumerate(R5.APV_IDS):
        ax = axes.flat[k]
        g_lut, p_lut = R5.GLOB_LUT[a], R5.PLANE_LUT[a]
        lo, hi = g_lut[g_lut >= 0].min(), g_lut[g_lut >= 0].max()
        edges = np.arange(lo, hi + 2) - 0.5
        for p in np.unique(p_lut[g_lut >= 0]):
            f = occ.apv_mapped[a][p][lo:hi + 1] / max(n, 1)
            name = R5.PLANES[p]
            own = g_lut[(g_lut >= 0) & (p_lut == p)]          # positions of this plane's strips
            ax.stairs(f, edges, color=PLANE_COLORS[name], fill=True, alpha=0.6,
                      label=f"plane {name} ({int((occ.apv_mapped[a][p][own] == 0).sum())} empty of {len(own)} strips)")
        side = "left" if a < 12 else "right"
        flip = ", flipped" if a in R5.LEFT_FLIP_APVS + R5.RIGHT_FLIP_APVS else ""
        ax.set_xlim(lo - 1, hi + 1)
        ax.set_title(f"Detector 5 APV {a} ({side} edge{flip})", fontsize=9)
        ax.set_xlabel("mapped strip along the edge (0 = bottom)", fontsize=8)
        ax.set_ylabel("hits per event", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    fig.suptitle(f"Strip occupancy, detector 5 per APV (mapped strips), run {run} ({n} events, no cuts)", fontsize=11)
    fig.tight_layout()
    save_png(fig, os.path.join(folder, "occupancy_det5_apv_mapped.png"))

    fig, axes = plt.subplots(2, 2, figsize=(14, 7))
    for p, ax in enumerate(axes.flat):
        _occ_axis(ax, occ.plane[p], n, f"Detector 5 plane {R5.PLANES[p]}", "mapped strip along the edge (0 = bottom)",
                  "#009E73")
        for b in (128, 256):
            ax.axvline(b - 0.5, color="grey", lw=0.6, ls=":")
    fig.suptitle(f"Strip occupancy, detector 5 per plane (mapped strip), run {run} ({n} events, no cuts)", fontsize=11)
    fig.tight_layout()
    save_png(fig, os.path.join(folder, "occupancy_det5_planes.png"))


def save_beam_png(track_pos, shifts, beams, cal, path, run):
    """
    beams: [(label, matched)]. One column per cluster-size selection, one row per detector in beam
    order (BEAM_ORDER: 0, 1, 5, 2, 3). Trackers: aligned hits; detector 5: measured hit + shift.
    """
    H = N_STRIPS * STRIP_PITCH / 2
    ncol, nrow = len(beams), len(BEAM_ORDER)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 3.2 * nrow), squeeze=False)
    for col, (label, matched) in enumerate(beams):
        use = [d for d in matched.values() if len(d["x"])]
        rows = np.concatenate([d["row"] for d in use]) if use else np.array([], dtype=np.int64)
        pos = track_pos[rows] + shifts[None] if len(rows) else np.empty((0, len(TRACKER_IDS), 2))
        for r, det in enumerate(BEAM_ORDER):
            ax = axes[r, col]
            if det == R5.DET5_ID:
                if use:
                    x = np.concatenate([d["x"] for d in use]) + cal["x"][1]
                    y = np.concatenate([d["y"] for d in use]) + cal["y"][1]
                    ax.scatter(x, y, s=4, color=COLORS[col], alpha=0.6, lw=0)
                name = "Detector 5 (shifted)"
            else:
                i = int(np.flatnonzero(TRACKER_IDS == det)[0])
                ax.scatter(pos[:, i, X_PLANE], pos[:, i, Y_PLANE], s=4, color=COLORS[col], alpha=0.6, lw=0)
                name = f"Tracker {det}"
            ax.set_title(f"{name}\n{label} ({len(rows)} events)", fontsize=8)
            ax.set_xlim(-H, H); ax.set_ylim(-H, H); ax.set_aspect("equal")
            ax.set_xlabel("x [mm]", fontsize=7); ax.set_ylabel("y [mm]", fontsize=7)
            ax.tick_params(labelsize=6)
            ax.grid(alpha=0.25)
    fig.suptitle(f"Beam reconstruction on the events used for the detector-5 residuals, run {run}\n"
                 "rows: detectors in beam order 0, 1, 5, 2, 3; columns: detector-5 cluster-size selection", fontsize=10)
    fig.tight_layout()
    save_png(fig, path)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def supplemental_of_run(files, window, name):
    folder = os.path.join(PLOT_DIR, "supplemental_" + re.sub(r"[^A-Za-z0-9_.-]+", "_", name))
    occ = Occupancy()
    n_good = 0
    candidates, det5_results, clusters = [], [], []
    for fp in files:
        with uproot.open(fp) as f:
            df = f["THit"].arrays(branches, library="ak")
        occ.add(df)
        good = tracker_good_events(df)
        candidates.append(T.tracker_candidates(df, good))
        d5 = D5.analyze(df)
        D5.attach_rows(d5, good, n_good)
        det5_results.append(d5)
        clusters.append(det5_all_clusters(df, good, n_good))
        n_good += len(good)
        print(f"    {os.path.basename(fp)}: {len(df)} events, {len(good)} with good clusters on all 4 trackers")
    save_occupancy_pngs(occ, folder, name)

    track_pos, chi2, _ = T.find_tracks_and_align(T.concat_candidates(candidates), verbose=False)
    good_tracks = T.good_track_mask(chi2)
    positions = track_pos[good_tracks]
    if len(positions) < 20:
        print("    not enough good tracks")
        return
    shifts, _ = align_trackers(positions, verbose=False)
    sigma_trk, _, sigma_err = D5.tracker_resolution(positions, shifts)
    sigma_track = D5.track_resolution(sigma_trk, sigma_err=sigma_err)

    # detector-5 shift from the pipeline selection (2-10 strips), used for every selection
    allc = D5.concat_clusters(clusters)
    ref = select_clusters(allc, 2, 10)
    cal = D5.calibration(D5.match_tracks(D5.combine(det5_results), track_pos, good_tracks, shifts))
    if cal is None:
        cal = D5.estimate_shift(ref, track_pos, good_tracks, shifts)
    if cal is None:
        print("    detector 5 could not be matched to the tracks: residuals and beam plots skipped")
        return
    for _ in range(2):
        cal = D5.calibration(D5.track_guided_hits(ref, track_pos, good_tracks, shifts, cal, window), fallback=cal)
    print(f"    detector 5 shift (2-10 strips): x {cal['x'][1]:+.2f} mm, y {cal['y'][1]:+.2f} mm")

    beams = []
    for label, lo, hi in SELECTIONS:
        m = D5.track_guided_hits(select_clusters(allc, lo, hi), track_pos, good_tracks, shifts, cal, window)
        beams.append((label, m))
        n_hits = sum(len(d["x"]) for d in m.values())
        print(f"    {label}: {n_hits} hits")
        if n_hits < 10:
            print("      not enough hits for a residual plot")
            continue
        D5.save_residuals_png(m, cal, os.path.join(folder, f"det5_residuals_{label.replace(' ', '_')}.png"), sigma_track,
                              title=f"Detector 5 residuals, {label} clusters (both clusters of the hit), run {name}: "
                                    f"{n_hits} track-guided hits, shift from 2-10 strip clusters")
    save_beam_png(track_pos, shifts, beams, cal, os.path.join(folder, "beam_reconstruction.png"), name)


def main():
    args = sys.argv[1:]
    window = D5.TRACK_WINDOW
    names, runs = None, []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--window":
            window = (float(args[i + 1]), float(args[i + 2])); i += 2
        elif a == "--names":
            names = []
            while i + 1 < len(args) and not args[i + 1].startswith("--"):
                names.append(args[i + 1]); i += 1
        else:
            runs.append(a)
        i += 1
    found = collect_runs(runs or ["RootFiles"], names)
    print(f"{len(found)} run(s) found")
    for name, files in found.items():
        print(f"\nrun {name}: {len(files)} file(s)")
        if files:
            supplemental_of_run(files, window, name)


if __name__ == "__main__":
    main()
