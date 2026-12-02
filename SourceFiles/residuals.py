"""
Detector 5 residuals from a straight-line track through trackers 0-3.

For every event with a hit in all four trackers AND an accepted detector 5 hit:
  1. take each tracker's x and y (cluster centroid in mm),
  2. fit straight lines x(z) and y(z) through the four trackers (detector 5 is NOT in the fit),
  3. evaluate the lines at Z_DET5 -> predicted position on detector 5,
  4. residual = measured detector 5 position - predicted position.

usage:
    python3 residuals.py <data.root> <det5_thresholds.csv> [tracker_thresholds.csv]

tracker_thresholds.csv: from  make_threshold_csv.py <pedestal.root> tracker_threshold.csv --det 0 1 2 3
Without it, trackers use the flat TRACKER_PEAK_THRESHOLD.

Outputs: det5_residuals.csv and residuals.png in the current folder.
Detector 5 hits come from clustering.py (same cuts, origin at the detector centre).
"""
import csv
import sys
from collections import Counter

import uproot
import numpy as np
import matplotlib.pyplot as plt

import test as C

# ---------------- geometry ----------------
TRACKER_IDS = (0, 1, 2, 3)
TRACKER_Z = {0: 0.0, 1: 26.6, 2: 85.6, 3: 112.2}
Z_DET5 = 72.1                      # same units as TRACKER_Z; the prediction only depends on ratios

STRIPS_PER_PLANE = 128
TRACKER_PITCH_MM = 0.8
TRACKER_X_PLANE = 1                # planeID that measures x (planeID 0 measures y)

# Detector 5 axes relative to the trackers.  On jan26.root the measured detector 5 position
# is anti-correlated with the track prediction on both axes (slope ~ -0.8), i.e. detector 5 is
# rotated 180 deg with respect to the trackers.  Flipping both axes shrinks the core residual
# width from 20.6 to 2.9 mm (x) and 4.4 to 2.2 mm (y).
DET5_FLIP_X = True
DET5_FLIP_Y = True

CORE_WINDOW_MM = 20.0              # residuals within this distance of the median count as the core;
                                   # the rest are hits unrelated to the track

# ---------------- tracker clustering ----------------
TRACKER_PEAK_THRESHOLD = 100       # ADC, flat; used when no tracker threshold table is given
                                   # (or for strips missing from it)
TRACKER_MIN_CLUSTER_SIZE = 2       # adjacent strips above threshold (strip numbers differing by 1)

# ---------------- track quality / alignment ----------------
ALIGN_TRACKERS = True              # remove each tracker's offset from the track fits (see align())
ALIGN_ITERATIONS = 10
MAX_TRACK_RMS_MM = 1.0             # drop tracks whose 4 tracker points are not on a line (after alignment)

OUT_CSV = "det5_residuals.csv"
OUT_PNG = "residuals.png"


def tracker_cluster(peaks, strips, det_ids, plane_ids, det, plane, thresholds):
    """Highest-charge cluster in one tracker plane -> centroid in mm (0 at the plane centre),
    or None.

    thresholds: {det: {strip: threshold}} from the pedestal run, or None.  With thresholds,
    a strip belongs to a cluster only if its peak ADC is above its own threshold; without them,
    all recorded strips can join and the highest strip must pass TRACKER_PEAK_THRESHOLD.
    """
    m = (det_ids == det) & (plane_ids == plane)
    st, pk = strips[m], peaks[m].astype(float)

    if thresholds is not None:
        table = thresholds.get(det, {})
        above = np.array([p > table.get(int(s), TRACKER_PEAK_THRESHOLD) for s, p in zip(st, pk)],
                         dtype=bool)
        st, pk = st[above], pk[above]

    order = np.argsort(st)
    st, pk = st[order], pk[order]

    best = None
    start = 0
    for k in range(1, len(st) + 1):
        if k == len(st) or st[k] - st[k - 1] != 1:
            s, q = st[start:k], pk[start:k]
            if len(s) >= TRACKER_MIN_CLUSTER_SIZE and (thresholds is not None
                                                       or q.max() > TRACKER_PEAK_THRESHOLD):
                charge = q.sum()
                if best is None or charge > best[1]:
                    best = (np.dot(s, q) / charge, charge)
            start = k
    if best is None:
        return None

    local = best[0] % STRIPS_PER_PLANE                 # strip index inside the plane, 0..127
    return (local - (STRIPS_PER_PLANE - 1) / 2) * TRACKER_PITCH_MM


def fit_line(z, u):
    """Least-squares straight line u = a + b z. Returns (a, b)."""
    b, a = np.polyfit(z, u, 1)
    return a, b


def track_residuals(z, u):
    a, b = fit_line(z, u)
    return u - (a + b * z)


def align(points, z):
    """Per-tracker offsets that make the tracks straight on average.

    points: (n_tracks, 4) positions of one coordinate.  Iteratively subtracts each tracker's
    mean fit residual.  An offset that grows linearly with z looks exactly like a track angle,
    so that part cannot be measured: the offsets are kept free of any constant + linear-in-z
    component (i.e. trackers 0 and 3 effectively define the reference frame).
    """
    offsets = np.zeros(len(z))
    basis = np.column_stack((np.ones_like(z), z))
    for _ in range(ALIGN_ITERATIONS):
        res = np.array([track_residuals(z, p - offsets) for p in points])
        offsets += res.mean(axis=0)
        offsets -= basis @ np.linalg.lstsq(basis, offsets, rcond=None)[0]
    return offsets


def collect(df, thresholds, tracker_thresholds):
    """Events with a cluster in both planes of every tracker; the detector 5 hit is None if there is none."""
    adc_branches = [f"adc{i}" for i in range(15)]
    counts = Counter()
    events = []
    for i in range(len(df["evtID"])):
        det_ids, plane_ids, strips = df["detID"][i], df["planeID"][i], df["strip"][i]
        samples = np.stack([df[b][i] for b in adc_branches])
        peaks = samples.max(axis=0)

        tracker_xy = []
        for det in TRACKER_IDS:
            x = tracker_cluster(peaks, strips, det_ids, plane_ids, det, TRACKER_X_PLANE, tracker_thresholds)
            y = tracker_cluster(peaks, strips, det_ids, plane_ids, det, 1 - TRACKER_X_PLANE, tracker_thresholds)
            if x is None or y is None:
                break
            tracker_xy.append((x, y))
        if len(tracker_xy) != len(TRACKER_IDS):
            continue
        counts["hit in all trackers"] += 1
        tracker_xy = np.array(tracker_xy)

        valid = C.collect_valid_strips(peaks, samples.argmax(axis=0), strips, det_ids, thresholds)
        hit = None
        if len(valid) >= 2:
            pair = C.select_pair(valid, C.make_clusters(valid), Counter())
            if pair is not None:
                h = C.intersect(*pair)
                if 0 <= h[0] < C.DETECTOR_SIZE_MM and 0 <= h[1] < C.DETECTOR_SIZE_MM:
                    hit = h - C.HALF_MM
                    hit = hit * np.array([-1.0 if DET5_FLIP_X else 1.0, -1.0 if DET5_FLIP_Y else 1.0])
                    counts["+ accepted detector 5 hit"] += 1

        events.append((int(df["evtID"][i]), tracker_xy, hit))
    return events, counts


def main():
    if len(sys.argv) not in (3, 4):
        print("usage: python3 residuals.py <data.root> <det5_thresholds.csv> [tracker_thresholds.csv]")
        return

    thresholds = C.load_thresholds(sys.argv[2])
    if len(sys.argv) == 4:
        tracker_thresholds = {d: C.load_thresholds(sys.argv[3], det=d) for d in TRACKER_IDS}
        for d in TRACKER_IDS:
            print(f"tracker {d}: {len(tracker_thresholds[d])} strip thresholds from {sys.argv[3]}")
            if not tracker_thresholds[d]:
                print(f"  WARNING: no rows for detID {d}, using the flat {TRACKER_PEAK_THRESHOLD} ADC")
    else:
        tracker_thresholds = None
        print(f"no tracker threshold table: flat {TRACKER_PEAK_THRESHOLD} ADC for the trackers")
    tree = uproot.open(sys.argv[1])["THit"]
    df = tree.arrays(["evtID", "strip", "detID", "planeID"] + [f"adc{i}" for i in range(15)],
                     library="np")

    events, counts = collect(df, thresholds, tracker_thresholds)
    for k, v in counts.items():
        print(f"{k:28s} {v:6d}")
    if not events:
        print("no events")
        return

    z = np.array([TRACKER_Z[d] for d in TRACKER_IDS])
    all_tx = np.array([e[1][:, 0] for e in events])      # (n, 4) tracker x, every tracker event
    all_ty = np.array([e[1][:, 1] for e in events])

    # alignment uses every event with all trackers, not only the ones with a detector 5 hit
    off_x = align(all_tx, z) if ALIGN_TRACKERS else np.zeros(len(z))
    off_y = align(all_ty, z) if ALIGN_TRACKERS else np.zeros(len(z))
    print(f"\ntracker offsets removed [mm] (from {len(events)} tracks):")
    for d, ox, oy in zip(TRACKER_IDS, off_x, off_y):
        print(f"  tracker {d}: x {ox:+.3f}  y {oy:+.3f}")

    track_rms = np.array([np.sqrt(np.mean(np.concatenate((track_residuals(z, x - off_x),
                                                           track_residuals(z, y - off_y))) ** 2))
                          for x, y in zip(all_tx, all_ty)])
    print(f"tracker fit RMS (all tracks): median {np.median(track_rms):.3f} mm, "
          f"{np.mean(track_rms <= MAX_TRACK_RMS_MM):.0%} below {MAX_TRACK_RMS_MM} mm")

    rows = []
    with_det5 = [(e, x - off_x, y - off_y, q) for e, x, y, q in zip(events, all_tx, all_ty, track_rms)
                 if e[2] is not None]
    for (evt, _, meas), xs, ys, rms in with_det5:
        if rms > MAX_TRACK_RMS_MM:
            continue
        ax, bx = fit_line(z, xs)
        ay, by = fit_line(z, ys)
        px, py = ax + bx * Z_DET5, ay + by * Z_DET5
        rows.append((evt, meas[0], meas[1], px, py, meas[0] - px, meas[1] - py, bx, by, rms))

    print(f"\ndetector 5 events with a good track (RMS <= {MAX_TRACK_RMS_MM} mm): {len(rows)} of {len(with_det5)}")
    if not rows:
        return
    r = np.array(rows)
    dx, dy = r[:, 5], r[:, 6]
    core = (np.abs(dx - np.median(dx)) < CORE_WINDOW_MM) & (np.abs(dy - np.median(dy)) < CORE_WINDOW_MM)
    print(f"core (within {CORE_WINDOW_MM:.0f} mm of the median on both axes): {core.sum()} events, "
          f"{(~core).sum()} outliers")
    for res, label, k in ((dx, "x", 1), (dy, "y", 2)):
        slope, _ = np.polyfit(r[core, 2 + k], r[core, k], 1) if core.sum() > 2 else (np.nan, 0)
        print(f"  residual {label}: mean {res[core].mean():+.2f} mm  sigma {res[core].std():.2f} mm   "
              f"measured-vs-predicted slope {slope:.3f}")
    print("  (the mean residual is detector 5's offset from the tracker frame)")

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["evtID", "x_meas_mm", "y_meas_mm", "x_pred_mm", "y_pred_mm",
                    "dx_mm", "dy_mm", "slope_x", "slope_y", "track_rms_mm"])
        for row in rows:
            w.writerow([row[0]] + [f"{v:.4f}" for v in row[1:]])
    print(f"-> {OUT_CSV}")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for col, (res, label) in enumerate(((dx, "x"), (dy, "y"))):
        centre = np.median(res)
        ax = axes[0, col]
        ax.hist(res[core], bins=np.arange(centre - CORE_WINDOW_MM, centre + CORE_WINDOW_MM + 1, 1.0),
                histtype="step", color=f"C{col}")
        ax.set_xlabel(f"residual {label} (measured - predicted) [mm]")
        ax.set_ylabel("events")
        ax.set_title(f"Detector {C.DET_ID} residual in {label}")

        ax = axes[1, col]
        ax.scatter(r[core, 3 + col], r[core, 1 + col], s=12, color=f"C{col}")
        ax.set_xlabel(f"predicted {label} at z = {Z_DET5} [mm]")
        ax.set_ylabel(f"measured {label} [mm]")
        ax.set_title(f"Measured vs predicted {label}")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=120)
    plt.show()


if __name__ == "__main__":
    main()
