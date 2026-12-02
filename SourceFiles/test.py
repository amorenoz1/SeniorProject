"""
Detector 5 hit reconstruction from two crossing strip clusters.

usage:
    python3 clustering.py <data.root> [thresholds.csv]

thresholds.csv is produced by make_threshold_csv.py from the pedestal run
(columns: strip, n_events, mean, sigma, threshold).  If it is not given, a flat
FALLBACK_THRESHOLD is used for every strip (only meant for quick tests).
"""
import csv
import sys
from collections import Counter

import uproot
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.stats import landau

DET_ID = 5

# ---------------- clustering / selection settings ----------------
ADJACENT_STEP = 2          # the two strip directions are interleaved, so the next strip of
                           # the SAME plane is 2 positions away along the edge
MIN_CLUSTER_SIZE = 2
MAX_CLUSTER_SIZE = 10
MAX_ACTIVE_PLANES = 3      # reject events with above-threshold strips in all 4 planes
MIN_SAME_EDGE_SEPARATION = 10   # strip positions; two clusters on the same edge closer than
                                # this are one charge cloud seen by both interleaved planes,
                                # they "cross" at x ~ 0 (set to 0 to disable)
USE_CHARGE_PEAK_CUTS = False   # charge-ratio and cluster-peak cuts on the two clusters
CLUSTER_PEAK_THRESHOLD = 80
CHARGE_RATIO_MIN = 1 / 3
CHARGE_RATIO_MAX = 3
FALLBACK_THRESHOLD = 60    # ADC, used only for strips missing from the threshold CSV

APV_OFFSET = 128

DETECTOR_SIZE_MM = 384 * 0.8
STRIP_PITCH_MM = DETECTOR_SIZE_MM / 384
STRIP_OFFSET_MM = (DETECTOR_SIZE_MM - 383 * STRIP_PITCH_MM) / 2
HALF_MM = DETECTOR_SIZE_MM / 2         # output coordinates have (0, 0) at the detector centre,
                                       # so x and y run from -HALF_MM to +HALF_MM
BIN_MM = 3.0
UP_RIGHT = np.array([1, 1])
UP_LEFT = np.array([-1, 1])
DOWN_RIGHT = np.array([1, -1])
DOWN_LEFT = np.array([-1, -1])

CHARGE_BIN_ADC = 30                # bin width of the cluster charge histogram
CHARGE_FIT_MAX_ADC = 2000          # Landau fit range upper edge
SATURATION_ADC = 1200              # a strip peaking above this is treated as saturated (APV25
                                   # clips around 1250-1600 ADC); clusters containing one have
                                   # a clipped charge and are left out of the Landau fit

# ---------------- tracker coincidence (detectors 0-3) ----------------
TRACKER_IDS = (0, 1, 2, 3)
TRACKER_PEAK_THRESHOLD = 100       # ADC, flat (no pedestal thresholds for the trackers)
TRACKER_MIN_CLUSTER_SIZE = 2       # adjacent strips (strip numbers differing by 1)
COINCIDENCE_CSV = "det5_hits_all_trackers.csv"

PLANE_NAMES = {(0, 1): "up-right (left edge)", (0, -1): "down-right (left edge)",
               (383, 1): "up-left (right edge)", (383, -1): "down-left (right edge)"}


even_func_apv8 = lambda n: n // 2
odd_func_apv8 = lambda n: (abs(n - 128) // 2) + 64
even_func_apv9 = lambda n: n // 2 + 64
odd_func_apv9 = lambda n: (abs(n - 128) // 2)
even_func_apv12 = lambda n: (abs(n - 126) // 2)
odd_func_apv12 = lambda n: ((n - 1) // 2) + 64
even_func_apv13 = lambda n: (abs(n - 126) // 2) + 64
odd_func_apv13 = lambda n: (n - 1) // 2


def strip_to_channel(strip):
    if strip < 64:
        return 127 - 2 * strip
    return 2 * (strip - 64)


def get_apv(strip):
    return strip // 128


FIX_APV1_APV5_MAPPING = True
# On jan26.root the original APV1 (apv9) and APV5 (apv13) functions put the two halves of
# those APVs in the wrong order: up/down pairs split across the halves crossed outside the
# detector 100% of the time, and neighbouring-strip continuity broke at the middle of the APV.
# Using the APV0/2 function for APV1 and the APV4/6 function for APV5 fixes both
# (crossings inside the detector: 45% -> 97%).  Set to False to get the original mapping.


def get_local_mapped(n, apv):
    if FIX_APV1_APV5_MAPPING and apv in (1, 5):
        apv = 0 if apv == 1 else 4
    match apv:
        case 0 | 2:
            return even_func_apv8(n) if n % 2 == 0 else odd_func_apv8(n)
        case 1:
            return even_func_apv9(n) if n % 2 == 0 else odd_func_apv9(n)
        case 4 | 6:
            return even_func_apv12(n) if n % 2 == 0 else odd_func_apv12(n)
        case 5:
            return even_func_apv13(n) if n % 2 == 0 else odd_func_apv13(n)
    return n


def get_global_mapped(strip):
    apv = get_apv(strip)
    n = strip - (apv * APV_OFFSET)
    local_map = get_local_mapped(strip_to_channel(n), apv)
    return local_map + (apv * APV_OFFSET) if apv < 4 else local_map + ((apv - 1) * APV_OFFSET)


def get_x(strip):
    return 0 if get_apv(strip) < 4 else 383


def get_y(strip, global_map):
    return global_map if get_apv(strip) < 4 else global_map - 384


def get_direction(strip, y):
    """Strip direction from the position along the edge.

    The two strip directions alternate strip by strip, so the direction is just the
    parity of the strip position.  Do NOT derive it from the raw APV channel (ch % 4):
    strip_to_channel puts the first 64 strips on odd channels and the last 64 on even
    channels, so ch % 4 flips the up/down assignment between the two halves of every APV.
    Checked on jan26.root: with odd y = up, same-edge up/down pairs are geometrically
    consistent on both edges.
    """
    up = (y % 2 == 1)
    if get_apv(strip) < 4:
        return UP_RIGHT if up else DOWN_RIGHT
    return UP_LEFT if up else DOWN_LEFT


def load_thresholds(path):
    thresholds = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            thresholds[int(row["strip"])] = float(row["threshold"])
    return thresholds


def collect_valid_strips(peaks, peak_tbins, strips, det_ids, thresholds):
    """Strips of DET_ID above their threshold:
    dict(strip, x, y, direction, peak adc, peak time bin)."""
    valid = []
    for k in np.flatnonzero(det_ids == DET_ID):
        strip = int(strips[k])
        if peaks[k] <= thresholds.get(strip, FALLBACK_THRESHOLD):
            continue
        y = get_y(strip, get_global_mapped(strip))
        valid.append(dict(strip=strip, x=get_x(strip), y=y,
                          direction=get_direction(strip, y),
                          adc=float(peaks[k]), tbin=int(peak_tbins[k])))
    return valid


def plane_of(s):
    """(edge, slope) identifies one of the four strip planes."""
    return s["x"], int(s["direction"][0] * s["direction"][1])


def make_clusters(valid):
    """Groups strips of the same plane whose positions are adjacent (ADJACENT_STEP apart).
    Returns all clusters regardless of size; the size cut is applied later."""
    planes = {}
    for s in valid:
        planes.setdefault(plane_of(s), []).append(s)

    clusters = []
    for plane, members in planes.items():
        members.sort(key=lambda s: s["y"])
        groups = [[members[0]]]
        for s in members[1:]:
            if s["y"] - groups[-1][-1]["y"] == ADJACENT_STEP:
                groups[-1].append(s)
            else:
                groups.append([s])

        for g in groups:
            charge = sum(m["adc"] for m in g)
            peak = max(g, key=lambda m: m["adc"])
            clusters.append(dict(
                plane=plane, x=g[0]["x"], direction=g[0]["direction"],
                y=sum(m["adc"] * m["y"] for m in g) / charge,
                charge=charge, size=len(g),
                peak_strip=peak["strip"], peak_adc=peak["adc"], peak_tbin=peak["tbin"],
            ))
    return clusters


def passes_cuts(a, b):
    if not CHARGE_RATIO_MIN < a["charge"] / b["charge"] < CHARGE_RATIO_MAX:
        return False
    if a["peak_adc"] <= CLUSTER_PEAK_THRESHOLD or b["peak_adc"] <= CLUSTER_PEAK_THRESHOLD:
        return False
    return True


def to_mm(x, y):
    """Edge (0 / 383) and strip position along it -> point on the detector in mm."""
    x_mm = 0.0 if x == 0 else DETECTOR_SIZE_MM
    return x_mm, STRIP_OFFSET_MM + y * STRIP_PITCH_MM


def select_pair(valid, clusters, cutflow):
    """Returns (a, b): exactly one good cluster in each of two intersecting planes, else None."""
    if len({plane_of(s) for s in valid}) > MAX_ACTIVE_PLANES:
        cutflow["all planes active"] += 1
        return None

    good = [c for c in clusters if MIN_CLUSTER_SIZE <= c["size"] <= MAX_CLUSTER_SIZE]
    per_plane = Counter(c["plane"] for c in good)

    if any(n > 1 for n in per_plane.values()):
        cutflow["multiple clusters in a plane"] += 1
        return None
    if len(good) != 2:
        cutflow["not exactly 2 good clusters"] += 1
        return None

    a, b = good
    if a["plane"][1] == b["plane"][1]:          # same slope -> parallel, no crossing
        cutflow["clusters are parallel"] += 1
        return None
    if a["x"] == b["x"] and abs(a["y"] - b["y"]) < MIN_SAME_EDGE_SEPARATION:
        cutflow["same-edge clusters too close"] += 1
        return None
    if USE_CHARGE_PEAK_CUTS and not passes_cuts(a, b):
        cutflow["charge / peak cuts"] += 1
        return None
    return a, b


def intersect(a, b):
    (xa, ya), (xb, yb) = to_mm(a["x"], a["y"]), to_mm(b["x"], b["y"])
    D = np.column_stack((a["direction"], -b["direction"])).astype(float)
    s, _ = np.linalg.solve(D, np.array([xb - xa, yb - ya]))
    return np.array([xa, ya]) + s * a["direction"]


def tracker_has_hit(peaks, strips, det_ids, plane_ids, det):
    """True if the tracker has a cluster of >= TRACKER_MIN_CLUSTER_SIZE adjacent strips
    with a strip above TRACKER_PEAK_THRESHOLD in both of its planes (planeID 0 and 1)."""
    for plane in (0, 1):
        m = (det_ids == det) & (plane_ids == plane)
        order = np.argsort(strips[m])
        st, pk = strips[m][order], peaks[m][order]
        found = False
        start = 0
        for k in range(1, len(st) + 1):
            if k == len(st) or st[k] - st[k - 1] != 1:
                if k - start >= TRACKER_MIN_CLUSTER_SIZE and pk[start:k].max() > TRACKER_PEAK_THRESHOLD:
                    found = True
                    break
                start = k
        if not found:
            return False
    return True


def landau_model(x, amplitude, loc, scale):
    return amplitude * landau.pdf(x, loc, scale)


def plot_cluster_charge(charges, saturated):
    """Total charge of every cluster that passes the size cut, with a Landau fit
    to the clusters without a saturated strip."""
    hi = np.percentile(charges, 99.5)
    edges = np.arange(0, hi + CHARGE_BIN_ADC, CHARGE_BIN_ADC)
    centres = 0.5 * (edges[:-1] + edges[1:])
    unsat = charges[~saturated]
    counts, _ = np.histogram(unsat, bins=edges)

    peak = centres[np.argmax(counts)]
    fit = (centres <= CHARGE_FIT_MAX_ADC) & (counts > 0)
    p0 = (counts.max() * CHARGE_BIN_ADC * 4, peak, peak / 4)
    params, cov = curve_fit(landau_model, centres[fit], counts[fit], p0=p0,
                            sigma=np.sqrt(counts[fit]), absolute_sigma=True, maxfev=20000)
    x_fit = np.linspace(centres[fit][0], centres[fit][-1], 1000)
    y_fit = landau_model(x_fit, *params)
    mpv = x_fit[np.argmax(y_fit)]
    width, width_err = abs(params[2]), np.sqrt(cov[2, 2])
    chi2 = np.sum(((counts[fit] - landau_model(centres[fit], *params)) ** 2) / counts[fit])
    ndf = fit.sum() - 3

    print(f"\ncluster charge ({MIN_CLUSTER_SIZE}-{MAX_CLUSTER_SIZE} strips): entries={len(charges)}  "
          f"mean={charges.mean():.1f}  RMS={charges.std():.1f}  "
          f"with a saturated strip={saturated.sum()} ({saturated.mean():.0%})")
    print(f"Landau fit (unsaturated, <= {CHARGE_FIT_MAX_ADC} ADC): MPV={mpv:.1f} ADC  "
          f"width={width:.1f} +- {width_err:.1f}  chi2/ndf={chi2:.1f}/{ndf}")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.hist(charges, bins=edges, histtype="step", color="C0")
    ax.plot(x_fit, y_fit, color="black", lw=1.8)
    ax.set_xlim(0, edges[-1])
    ax.set_xlabel("Cluster total charge (ADC counts)")
    ax.set_ylabel("Counts")
    ax.set_title(f"Detector {DET_ID}: cluster charge ({MIN_CLUSTER_SIZE}-{MAX_CLUSTER_SIZE} strips)")
    fig.tight_layout()
    fig.savefig("cluster_charge.png", dpi=120)


def main():
    if len(sys.argv) not in (2, 3):
        print("usage: python3 clustering.py <data.root> [thresholds.csv]")
        return

    if len(sys.argv) == 3:
        thresholds = load_thresholds(sys.argv[2])
        print(f"loaded {len(thresholds)} strip thresholds from {sys.argv[2]}")
    else:
        thresholds = {}
        print(f"WARNING: no threshold CSV given, using a flat {FALLBACK_THRESHOLD} ADC threshold")

    tree = uproot.open(sys.argv[1])["THit"]
    adc_branches = [f"adc{i}" for i in range(15)]
    df = tree.arrays(["evtID", "strip", "detID", "planeID"] + adc_branches, library="np")
    n_events = len(df["evtID"])

    cutflow = Counter()
    all_sizes, used_sizes = Counter(), Counter()
    good_charges = []
    coincidences = []
    hits = []

    for i in range(n_events):
        det_ids = df["detID"][i]
        if not np.any(det_ids == DET_ID):
            cutflow["no strips in detector"] += 1
            continue

        samples = np.stack([df[b][i] for b in adc_branches])     # (time bin, strip)
        valid = collect_valid_strips(samples.max(axis=0), samples.argmax(axis=0),
                                     df["strip"][i], det_ids, thresholds)
        if len(valid) < 2:
            cutflow["< 2 strips above threshold"] += 1
            continue

        clusters = make_clusters(valid)
        all_sizes.update(c["size"] for c in clusters)
        good_charges.extend((c["charge"], c["peak_adc"] > SATURATION_ADC) for c in clusters
                            if MIN_CLUSTER_SIZE <= c["size"] <= MAX_CLUSTER_SIZE)

        pair = select_pair(valid, clusters, cutflow)
        if pair is None:
            continue

        hit = intersect(*pair)
        if not (0 <= hit[0] < DETECTOR_SIZE_MM and 0 <= hit[1] < DETECTOR_SIZE_MM):
            cutflow["crossing outside detector"] += 1
            continue

        hit = hit - HALF_MM                       # origin at the detector centre
        cutflow["accepted"] += 1
        used_sizes.update(c["size"] for c in pair)
        hits.append(hit)

        all_peaks = samples.max(axis=0)
        if all(tracker_has_hit(all_peaks, df["strip"][i], det_ids, df["planeID"][i], det)
               for det in TRACKER_IDS):
            coincidences.append((int(df["evtID"][i]), hit[0], hit[1]))

    print(f"\nevents: {n_events}")
    for reason, n in cutflow.most_common():
        print(f"  {reason:32s} {n:7d}")

    print("\ncluster size   all clusters   used in hits")
    for size in range(MIN_CLUSTER_SIZE, MAX_CLUSTER_SIZE + 1):
        print(f"  {size:4d}        {all_sizes[size]:9d}      {used_sizes[size]:9d}")

    with open(COINCIDENCE_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["evtID", "x_mm", "y_mm"])
        for evt, x, y in coincidences:
            writer.writerow([evt, f"{x:.3f}", f"{y:.3f}"])
    print(f"\n{len(coincidences)} detector {DET_ID} hits with a hit in all trackers "
          f"{TRACKER_IDS} -> {COINCIDENCE_CSV}")

    if not hits:
        print("no hits found")
        return

    hits = np.array(hits)
    x_mm, y_mm = hits[:, 0], hits[:, 1]
    n_bins = int(round(DETECTOR_SIZE_MM / BIN_MM))
    edges = np.linspace(-HALF_MM, HALF_MM, n_bins + 1)

    counts, _, _ = np.histogram2d(x_mm, y_mm, bins=[edges, edges])
    counts = counts.T                             # rows = y, columns = x
    r, c = np.unravel_index(np.argmax(counts), counts.shape)
    print(f"\nhottest bin: x={edges[c]:.1f}-{edges[c + 1]:.1f} mm  "
          f"y={edges[r]:.1f}-{edges[r + 1]:.1f} mm  n={int(counts[r, c])}")

    fig = plt.figure(figsize=(16, 7))
    grid = fig.add_gridspec(2, 3, width_ratios=[1.3, 1, 1])
    ax_xy = fig.add_subplot(grid[:, 0])
    ax_x = fig.add_subplot(grid[0, 1])
    ax_y = fig.add_subplot(grid[1, 1])
    ax_size = fig.add_subplot(grid[:, 2])

    # 2D hit map
    view = np.where(counts > 0, counts, np.nan)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#1a1a1a")
    image = ax_xy.imshow(view, cmap=cmap, vmin=0, vmax=counts.max(),
                         origin="lower", aspect="equal", interpolation="nearest",
                         extent=[-HALF_MM, HALF_MM, -HALF_MM, HALF_MM])
    fig.colorbar(image, ax=ax_xy, label="Hit count")
    ax_xy.set_xlabel("x [mm]")
    ax_xy.set_ylabel("y [mm]")
    ax_xy.set_title(f"Detector {DET_ID} hit map ({len(hits)} hits)")

    # 1D projections
    ax_x.hist(x_mm, bins=edges, histtype="step", color="C0")
    ax_x.set_xlabel("x [mm]")
    ax_x.set_ylabel("Hits")
    ax_x.set_xlim(-HALF_MM, HALF_MM)

    ax_y.hist(y_mm, bins=edges, histtype="step", color="C1")
    ax_y.set_xlabel("y [mm]")
    ax_y.set_ylabel("Hits")
    ax_y.set_xlim(-HALF_MM, HALF_MM)

    # cluster size: only sizes that pass the MIN/MAX_CLUSTER_SIZE cut
    sizes = np.arange(MIN_CLUSTER_SIZE, MAX_CLUSTER_SIZE + 1)
    width = 0.4
    ax_size.bar(sizes - width / 2, [all_sizes[s] for s in sizes], width, label="all good clusters")
    ax_size.set_xticks(sizes)
    ax_size.set_xlabel("strips per cluster")
    ax_size.set_ylabel("clusters")
    ax_size.set_title(f"Cluster size ({MIN_CLUSTER_SIZE}-{MAX_CLUSTER_SIZE} strips)")
    ax_size.legend()

    fig.tight_layout()
    fig.savefig("hitmap_clusters.png", dpi=120)
    charge_table = np.array(good_charges)
    plot_cluster_charge(charge_table[:, 0], charge_table[:, 1].astype(bool))
    plt.show()


if __name__ == "__main__":
    main()
