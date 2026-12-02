"""
Detector 5 reconstruction (standalone).

Uses every event of the ROOT files, whatever the trackers did. The left edge (APVs 8, 9, 10)
and the right edge (APVs 12, 13, 14) have their own mapping configuration. Hits are made in
four regions: left (ur x dr), right (ul x dl), top (ur x ul) and bottom (dr x dl). No thresholding, no channel masking, no charge-ratio or timing cuts.

Rules:
  * APV: from the apvID branch. 8, 9, 10 -> left edge (index 0, 1, 2); 12, 13, 14 -> right edge
    (index 4, 5, 6). The strip branch is the raw strip 0..127.
  * position along the edge: per-APV mapping functions on the raw strip (flipped first,
    127 - raw strip, for the APVs in LEFT_FLIP_APVS / RIGHT_FLIP_APVS), plus the APV offset
    (global 0..383 per edge, 0.8 mm pitch, strip 0 at the bottom of both edges)
  * direction: parity of the locally mapped strip, set per side (LEFT_EVEN_UP / RIGHT_EVEN_UP).
    Left strips go right, right strips go left.
  * clustering: strips of the same edge and direction, sorted along the edge, join a cluster
    while the step to the previous strip is at most MAX_GAP
  * good cluster: GOOD_MULT_MIN to GOOD_MULT_MAX strips (2 to 10, same as the trackers)
  * hit, per region: the highest-charge good clusters of the region's two planes are
    intersected (left: ur x dr, right: ul x dl, top: ur x ul, bottom: dr x dl); kept if on the board

Usage:
    python det5_reconstruction.py                      # the 5 default files
    python det5_reconstruction.py file1.root file2.root ...

Outputs (in plots/):
    det5_reconstruction.png   hit map, x and y projections, cluster sizes
    det5_hits.txt             one line per hit: file, event index, evtID, x, y, region
"""
import os
import sys
import numpy as np
import awkward as ak
import uproot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plotting import save_png

DEFAULT_FILES = [f"RootFiles/data_cylloc_trackglob_{i}_dataTree01.root" for i in range(5)]
PLOT_DIR = "plots"

DET5_ID = 5
ADC_BRANCHES = [f"adc{i}" for i in range(15)]
APV_IDS = (8, 9, 10, 12, 13, 14)
FIRST_APV_ID = 8
APV_OFFSET = 128

# Per-side configuration. Chosen on file 0 by scanning every flip combination and parity rule:
#   left:  the straightest, narrowest beam line, and clusters continue across APV 8|9 and 9|10
#   right: hits match the tracker tracks (r = +1.00 in x, +0.96 in y), narrowest beam line,
#          and clusters continue across APV 12|13
LEFT_FLIP_APVS = (9,)          # raw strip flipped (127 - raw strip) before the mapping
RIGHT_FLIP_APVS = (13,)
LEFT_EVEN_UP = False           # left edge:  even local strip -> down (DOWN_RIGHT), odd -> up (UP_RIGHT)
RIGHT_EVEN_UP = False          # right edge: even local strip -> down (DOWN_LEFT),  odd -> up (UP_LEFT)

MAX_GAP = 2
GOOD_MULT_MIN, GOOD_MULT_MAX = 2, 10          # good cluster: 2 to 10 strips (same as the trackers)

N_GLOBAL = 384
PITCH = 0.95459                   # mm between strip ends along an edge (Gerber ERD108-C00h: 384 channels per edge)
BOARD = N_GLOBAL * PITCH          # 366.6 mm with the Gerber pitch
HALF = BOARD / 2                  # hits are given in centred coordinates, -HALF .. HALF
BIN_MM = 3.0

# planes: 0 ur (left, up)  1 dr (left, down)  2 ul (right, up)  3 dl (right, down)
PLANES = ("ur", "dr", "ul", "dl")
DIRECTIONS = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=float)
EDGES = {"left": (0, 1), "right": (2, 3)}   # planes read out on each edge (up, down)
# Each point of the board is covered by exactly one +45 deg plane (ur above the main diagonal,
# dl below it) and one -45 deg plane (dr below the anti-diagonal, ul above it), so the board
# splits into four regions, each reconstructed from its own pair of planes:
REGIONS = {"left": (0, 1),       # ur x dr  (both read out on the left edge)
           "right": (2, 3),      # ul x dl  (both read out on the right edge)
           "top": (0, 2),        # ur x ul  (one strip from each edge)
           "bottom": (1, 3)}     # dr x dl  (one strip from each edge)


# ---------------------------------------------------------------------------
# Mapping
# ---------------------------------------------------------------------------

even_func_apv8 = lambda n: n // 2
odd_func_apv8 = lambda n: (abs(n - 128) // 2) + 64
even_func_apv9 = lambda n: n // 2 + 64
odd_func_apv9 = lambda n: (abs(n - 128) // 2)
even_func_apv12 = lambda n: (abs(n - 126) // 2)
odd_func_apv12 = lambda n: ((n - 1) // 2) + 64
even_func_apv13 = lambda n: (abs(n - 126) // 2) + 64
odd_func_apv13 = lambda n: (n - 1) // 2


def get_local_mapped(n, apv):
    """Per-APV mapping functions; apv is the APV index (0, 1, 2, 4, 5, 6)."""
    even = n % 2 == 0
    if apv in (0, 2):
        return even_func_apv8(n) if even else odd_func_apv8(n)
    if apv == 1:
        return even_func_apv9(n) if even else odd_func_apv9(n)
    if apv in (4, 6):
        return even_func_apv12(n) if even else odd_func_apv12(n)
    if apv == 5:
        return even_func_apv13(n) if even else odd_func_apv13(n)
    return n


def get_direction(local, apv):
    """Direction from the parity of the locally mapped strip. Left APVs (index < 4) go right. Returns the plane 0..3."""
    even = local % 2 == 0
    if apv < 4:
        up = even if LEFT_EVEN_UP else not even
        return 0 if up else 1                # UP_RIGHT / DOWN_RIGHT
    up = even if RIGHT_EVEN_UP else not even
    return 2 if up else 3                    # UP_LEFT / DOWN_LEFT


def build_lookup():
    """[apvID, raw strip] -> position along the edge (global 0..383) and plane (0..3); -1 if unused."""
    glob = np.full((16, 128), -1, dtype=np.int64)
    plane = np.full((16, 128), -1, dtype=np.int64)
    for apv_id in APV_IDS:
        a = apv_id - FIRST_APV_ID
        for raw in range(128):
            n = 127 - raw if apv_id in LEFT_FLIP_APVS + RIGHT_FLIP_APVS else raw
            local = get_local_mapped(n, a)
            glob[apv_id, raw] = local + a * APV_OFFSET if a < 4 else local + (a - 4) * APV_OFFSET
            plane[apv_id, raw] = get_direction(local, a)
    return glob, plane


GLOB_LUT, PLANE_LUT = build_lookup()


# ---------------------------------------------------------------------------
# Reconstruction
# ---------------------------------------------------------------------------

def det5_strips(arr):
    """Detector-5 strips of an already loaded awkward array of events (needs strip, detID, apvID, adc0..14)."""
    n_events = len(arr)
    counts = ak.to_numpy(ak.num(arr["strip"]))
    e = np.repeat(np.arange(n_events), counts)
    det = ak.to_numpy(ak.flatten(arr["detID"])).astype(np.int64)
    apv = ak.to_numpy(ak.flatten(arr["apvID"])).astype(np.int64)
    raw = ak.to_numpy(ak.flatten(arr["strip"])).astype(np.int64)
    m = (det == DET5_ID) & (apv >= 0) & (apv < 16) & (raw >= 0) & (raw < 128)
    e, apv, raw = e[m], apv[m], raw[m]
    # peak ADC as float (the ADC branches are int16 and overflow in charge-weighted sums)
    q = np.max(np.stack([ak.to_numpy(ak.flatten(arr[b]))[m] for b in ADC_BRANCHES]), axis=0).astype(float)
    g, p = GLOB_LUT[apv, raw], PLANE_LUT[apv, raw]
    ok = g >= 0
    return dict(e=e[ok], g=g[ok], p=p[ok], q=q[ok], apv=apv[ok], raw=raw[ok], n_events=n_events,
                evtID=ak.to_numpy(arr["evtID"]))


def read_det5(path):
    """Detector-5 strips of every event of a file: event index, position along the edge, plane, peak ADC."""
    with uproot.open(path) as f:
        arr = f["THit"].arrays(["evtID", "strip", "detID", "apvID"] + ADC_BRANCHES, library="ak")
    return det5_strips(arr)


def make_clusters(s):
    """Clusters per (event, plane): sorted along the edge, gap <= MAX_GAP."""
    order = np.lexsort((s["g"], s["p"], s["e"]))
    e, g, p, q = s["e"][order], s["g"][order], s["p"][order], s["q"][order]
    if len(e) == 0:
        return dict(e=e, p=p, mult=e, charge=q, centroid=q)
    new = np.ones(len(e), dtype=bool)
    new[1:] = (e[1:] != e[:-1]) | (p[1:] != p[:-1]) | (g[1:] - g[:-1] > MAX_GAP)
    cid = np.cumsum(new) - 1
    charge = np.bincount(cid, weights=q)
    with np.errstate(invalid="ignore", divide="ignore"):
        centroid = np.bincount(cid, weights=q * g) / charge
    return dict(e=e[new], p=p[new], mult=np.bincount(cid), charge=charge, centroid=centroid)


def best_good_clusters(c, n_events):
    """Highest-charge good cluster on each plane of each event: centroid and charge, (n_events, 4), NaN if none."""
    ok = (c["mult"] >= GOOD_MULT_MIN) & (c["mult"] <= GOOD_MULT_MAX) & (c["charge"] > 0)
    e, p, q, cg = c["e"][ok], c["p"][ok], c["charge"][ok], c["centroid"][ok]
    order = np.lexsort((-q, p, e))
    e, p, q, cg = e[order], p[order], q[order], cg[order]
    first = np.ones(len(e), dtype=bool)
    first[1:] = (e[1:] != e[:-1]) | (p[1:] != p[:-1])
    centroid = np.full((n_events, 4), np.nan)
    charge = np.full((n_events, 4), np.nan)
    centroid[e[first], p[first]] = cg[first]
    charge[e[first], p[first]] = q[first]
    return centroid, charge


def intersect_pair(centroid, charge, a, b):
    """
    Intersect the highest-charge good cluster of plane a with the highest-charge good cluster
    of plane b. Returns the event indices with a hit on the board and their x, y (centred mm).
    """
    n = len(centroid)
    has = np.isfinite(charge[:, a]) & np.isfinite(charge[:, b])
    y0 = (centroid + 0.5) * PITCH - HALF                  # anchor along the edge, centred
    def anchor(k):
        x0 = -HALF if k < 2 else HALF                     # planes 0, 1 on the left edge, 2, 3 on the right
        return np.stack([np.full(n, x0), y0[:, k]], axis=1)
    Pa, Pb = anchor(a), anchor(b)
    da, db = DIRECTIONS[a], DIRECTIONS[b]
    rhs = Pb - Pa
    det = -da[0] * db[1] + db[0] * da[1]
    s = (-rhs[:, 0] * db[1] + db[0] * rhs[:, 1]) / det     # Pa + s da = Pb + t db
    pt = Pa + s[:, None] * da
    board = pt + HALF
    eps = 1e-9
    with np.errstate(invalid="ignore"):
        inside = has & np.all((board >= -eps) & (board < BOARD - eps), axis=1)
    idx = np.flatnonzero(inside)
    return idx, pt[idx, 0], pt[idx, 1]


def reconstruct_file(path):
    s = read_det5(path)
    c = make_clusters(s)
    centroid, charge = best_good_clusters(c, s["n_events"])
    events, xs, ys, sides = [], [], [], []
    counts = {}
    for side, (up, down) in REGIONS.items():
        idx, x, y = intersect_pair(centroid, charge, up, down)
        events.append(idx); xs.append(x); ys.append(y); sides.append(np.full(len(idx), side))
        counts[side] = len(idx)
    sizes = c["mult"][(c["mult"] >= GOOD_MULT_MIN) & (c["mult"] <= GOOD_MULT_MAX)]
    events = np.concatenate(events)
    print(f"{path}: {s['n_events']} events, {len(np.unique(s['e']))} with detector 5 strips, "
          "hits: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    return dict(events=events, evtID=s["evtID"][events], x=np.concatenate(xs), y=np.concatenate(ys),
                side=np.concatenate(sides), sizes=sizes, n_events=s["n_events"], counts=counts)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def save_figure(x, y, sizes, path):
    edges = np.linspace(-HALF, HALF, int(round(BOARD / BIN_MM)) + 1)
    counts, _, _ = np.histogram2d(x, y, bins=[edges, edges])
    counts = counts.T

    fig = plt.figure(figsize=(19, 8))
    grid = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1])
    ax_xy = fig.add_subplot(grid[:, 0])
    ax_x = fig.add_subplot(grid[0, 1])
    ax_y = fig.add_subplot(grid[1, 1])
    ax_c = fig.add_subplot(grid[:, 2])

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#1a1a1a")
    image = ax_xy.imshow(np.where(counts > 0, counts, np.nan), cmap=cmap, vmin=0,
                         vmax=max(counts.max(), 1), origin="lower", aspect="equal",
                         interpolation="nearest", extent=[-HALF, HALF, -HALF, HALF])
    fig.colorbar(image, ax=ax_xy, label="Hit count")
    ax_xy.set_title(f"Detector 5 hit map ({len(x)} hits)")
    ax_xy.set_xlabel("x [mm]")
    ax_xy.set_ylabel("y [mm]")

    ax_x.hist(x, bins=edges, histtype="step", color="C0")
    ax_x.set_xlabel("x [mm]"); ax_x.set_ylabel("Hits"); ax_x.set_xlim(-HALF, HALF)
    ax_y.hist(y, bins=edges, histtype="step", color="C1")
    ax_y.set_xlabel("y [mm]"); ax_y.set_ylabel("Hits"); ax_y.set_xlim(-HALF, HALF)

    sizes = np.asarray(sizes, dtype=np.int64)
    top = int(sizes.max()) if len(sizes) else GOOD_MULT_MIN
    m = np.arange(GOOD_MULT_MIN, top + 1)
    ax_c.bar(m, np.bincount(sizes, minlength=top + 1)[GOOD_MULT_MIN:], width=0.4, label="all clusters")
    ax_c.set_xticks(m if len(m) <= 20 else m[::max(1, len(m) // 20)])
    ax_c.set_yscale("log")
    ax_c.set_xlabel("strips per cluster"); ax_c.set_ylabel("clusters")
    hi = "no limit" if not np.isfinite(GOOD_MULT_MAX) else f"{GOOD_MULT_MAX:.0f}"
    ax_c.set_title(f"Cluster size ({GOOD_MULT_MIN} to {hi} strips)")
    ax_c.legend()

    fig.tight_layout()
    save_png(fig, path)


def main():
    files = sys.argv[1:] if len(sys.argv) > 1 else DEFAULT_FILES
    results = [reconstruct_file(fp) for fp in files]

    x = np.concatenate([r["x"] for r in results])
    y = np.concatenate([r["y"] for r in results])
    sizes = np.concatenate([r["sizes"] for r in results])
    n_events = sum(r["n_events"] for r in results)
    per = {k: sum(r["counts"][k] for r in results) for k in REGIONS}
    print(f"\ntotal: {n_events} events, {len(x)} hits (" + ", ".join(f"{k} {v}" for k, v in per.items()) + ")")

    os.makedirs(PLOT_DIR, exist_ok=True)
    save_figure(x, y, sizes, os.path.join(PLOT_DIR, "det5_reconstruction.png"))

    out = os.path.join(PLOT_DIR, "det5_hits.txt")
    with open(out, "w") as f:
        f.write("# file event evtID x_mm y_mm region\n")
        for fp, r in zip(files, results):
            name = os.path.basename(fp)
            for ev, eid, xi, yi, sd in zip(r["events"], r["evtID"], r["x"], r["y"], r["side"]):
                f.write(f"{name} {ev} {eid} {xi:.3f} {yi:.3f} {sd}\n")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
