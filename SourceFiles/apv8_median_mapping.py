"""
Half-cylinder (detID 5) hit reconstruction with clustering.

usage: python3 test_with_clustering.py <root filepath>

Geometry (as in test.py): every strip starts on the left edge (x = 0) or the right edge
(x = 383) at its edge position y and runs at 45 degrees. A hit is where a strip going up
and a strip going down, read on the same edge, cross. 1 edge position = 36.5 cm / 384.

Per event:
  1. Strips   : detID 5 hits whose largest ADC sample is above STRIP_ADC_MIN.
  2. Clusters : strips on the same edge, in the same readout group and with the same
                direction, sorted by edge position. Parallel strips are 2 positions apart,
                so a new cluster starts at a gap bigger than MAX_GAP (one missing strip
                allowed). Cluster position = charge-weighted mean edge position.
  3. Best     : the highest-charge cluster of every (edge, group, direction).
  4. Hit      : the up and down cluster of one (edge, group) make a hit if they pass the
                cuts in passes_cuts() and cross inside the board.
  5. One hit per event: the candidate with the most charge.
"""
import sys
import numpy as np
import uproot
import matplotlib.pyplot as plt

# ---- detector ---------------------------------------------------------------------------
BOARD = 384                        # edge positions across the board
BOARD_MM = 365.0                   # detector 5 is 36.5 cm x 36.5 cm
MM_PER_UNIT = BOARD_MM / BOARD     # 0.95 mm per edge position
N_TIME_BINS = 15

# decoder strip // 128 -> (APV, edge); slots 3 and 7 are APVs 11 and 15 (not used)
SLOT_TO_APV = {0: 8, 1: 9, 2: 10, 4: 12, 5: 13, 6: 14}
LEFT_APVS = {8, 9, 10}             # left edge, x = 0; the rest are on the right edge, x = 383

# ---- cuts -------------------------------------------------------------------------------
STRIP_ADC_MIN = 80                 # strip ignored if its largest sample is not above this
CLUSTER_PEAK_ADC_MIN = 200         # highest strip of each cluster must exceed this
CHARGE_RATIO_RANGE = (1 / 3, 3)    # charge of the up cluster / charge of the down cluster
MAX_GAP = 2                        # edge positions; parallel strips are 2 apart
NOISY_APVS = {10}                  # hits with both clusters on these APVs are rejected
NEIGHBOUR_CH_MAX = 3               # both clusters on one APV, peak channels this close -> noise
OWN_STRIPS_ONLY_APVS = {9, 13}     # these APVs only cluster and pair with their own strips
USE_TIME_CUTS = False              # True: clusters must peak in PEAK_TBIN_RANGE,
PEAK_TBIN_RANGE = (1, 5)           #       within MAX_TBIN_DIFF time bins of each other
MAX_TBIN_DIFF = 1

# ---- plot ---------------------------------------------------------------------------------
BIN_UNITS = 2                      # heat-map bin = 2 x 2 edge positions = 1.9 mm x 1.9 mm


# ---- mapping --------------------------------------------------------------------------------
def edge_position(apv, ch):
    """Position (0-127) of channel ch along its APV's stretch of the edge.
    APV 8, 9, 10 and 13: the two halves of the APV are swapped. APV 12 and 14: as read."""
    return ch if apv in (12, 14) else (ch + 64) % 128


def direction(apv, ch):
    """(dx, dy) of the strip. Up and down strips of one edge point at each other:
    left edge: even -> down-right, odd -> up-right;  right edge: even -> up-left, odd -> down-left."""
    even = ch % 2 == 0
    if apv in LEFT_APVS:
        return (1, -1) if even else (1, 1)
    return (-1, 1) if even else (-1, -1)


def strip_geometry(strip):
    """Decoder strip number -> APV, channel, start point (x0, y0) and direction."""
    slot, ch = divmod(int(strip), 128)
    apv = SLOT_TO_APV[slot]
    position_on_side = {8: 0, 9: 1, 10: 2, 12: 0, 13: 1, 14: 2}[apv]
    x0 = 0 if apv in LEFT_APVS else BOARD - 1
    y0 = 128 * position_on_side + edge_position(apv, ch)
    return apv, ch, x0, y0, direction(apv, ch)


# ---- strips, clusters, hits -----------------------------------------------------------------
def collect_valid_strips(adcs, strips, det_ids):
    """detID 5 strips of one event above threshold, with their geometry and pulse peak."""
    valid = []
    for h in range(len(det_ids)):
        if det_ids[h] != 5 or strips[h] // 128 not in SLOT_TO_APV:
            continue
        pulse = [adcs[j][h] for j in range(len(adcs))]
        peak_adc = float(max(pulse))
        if peak_adc <= STRIP_ADC_MIN:
            continue
        apv, ch, x0, y0, d = strip_geometry(strips[h])
        valid.append({
            "apv": apv, "ch": ch, "x0": x0, "y0": y0, "direction": d,
            "group": (x0, apv if apv in OWN_STRIPS_ONLY_APVS else "main"),
            "adc": peak_adc, "tbin": int(np.argmax(pulse)),
        })
    return valid


def make_clusters(valid):
    """Neighbouring parallel strips of the same edge and readout group -> one cluster."""
    by_key = {}
    for s in valid:
        by_key.setdefault((s["group"], s["direction"]), []).append(s)

    clusters = []
    for (group, d), members in by_key.items():
        members.sort(key=lambda s: s["y0"])
        start = 0
        for k in range(1, len(members) + 1):
            if k == len(members) or members[k]["y0"] - members[k - 1]["y0"] > MAX_GAP:
                clusters.append(summarise(group, d, members[start:k]))
                start = k
    return clusters


def summarise(group, d, members):
    charge = sum(s["adc"] for s in members)
    highest = max(members, key=lambda s: s["adc"])
    return {
        "group": group, "direction": d, "x0": members[0]["x0"],
        "y0": sum(s["adc"] * s["y0"] for s in members) / charge,   # charge-weighted
        "charge": charge,
        "peak_adc": highest["adc"], "tbin": highest["tbin"],
        "apv": highest["apv"], "ch": highest["ch"],
    }


def passes_cuts(a, b):
    ratio = a["charge"] / b["charge"]
    if not CHARGE_RATIO_RANGE[0] < ratio < CHARGE_RATIO_RANGE[1]:
        return False
    if min(a["peak_adc"], b["peak_adc"]) <= CLUSTER_PEAK_ADC_MIN:
        return False
    if a["apv"] == b["apv"]:                          # common-mode noise on one APV
        if a["apv"] in NOISY_APVS or abs(a["ch"] - b["ch"]) <= NEIGHBOUR_CH_MAX:
            return False
    if USE_TIME_CUTS:
        lo, hi = PEAK_TBIN_RANGE
        if not (lo <= a["tbin"] <= hi and lo <= b["tbin"] <= hi):
            return False
        if abs(a["tbin"] - b["tbin"]) > MAX_TBIN_DIFF:
            return False
    return True


def intersect(a, b):
    """Crossing point of two strip lines (edge units), or None if they are parallel."""
    D = np.array([[a["direction"][0], -b["direction"][0]],
                  [a["direction"][1], -b["direction"][1]]])
    try:
        s, _ = np.linalg.solve(D, np.array([b["x0"] - a["x0"], b["y0"] - a["y0"]]))
    except np.linalg.LinAlgError:
        return None
    return a["x0"] + s * a["direction"][0], a["y0"] + s * a["direction"][1]


def reconstruct_event(valid):
    """At most one hit per event: dict with x, y (edge units), APVs and charge, or None."""
    best = {}
    for c in make_clusters(valid):
        key = (c["group"], c["direction"])
        if key not in best or c["charge"] > best[key]["charge"]:
            best[key] = c

    candidates = []
    for group in {g for g, _ in best}:
        pair = [c for (g, _), c in best.items() if g == group]
        if len(pair) != 2 or not passes_cuts(*pair):
            continue
        point = intersect(*pair)
        if point is None or not (0 <= point[0] < BOARD and 0 <= point[1] < BOARD):
            continue
        candidates.append({"x": point[0], "y": point[1],
                           "apvs": tuple(sorted((pair[0]["apv"], pair[1]["apv"]))),
                           "charge": pair[0]["charge"] + pair[1]["charge"]})
    return max(candidates, key=lambda h: h["charge"]) if candidates else None


def reconstruct_hits(path):
    """All reconstructed hits of the file (at most one per event) and the number of events."""
    adc_branches = [f"adc{i}" for i in range(N_TIME_BINS)]
    df = uproot.open(path)["THit"].arrays(["strip", "detID"] + adc_branches, library="np")
    hits = []
    for i in range(len(df["strip"])):
        valid = collect_valid_strips([df[b][i] for b in adc_branches], df["strip"][i], df["detID"][i])
        hit = reconstruct_event(valid)
        if hit is not None:
            hits.append(hit)
    return hits, len(df["strip"])


def to_mm(units):
    """Edge units -> mm with (0, 0) at the centre of the board."""
    return (np.asarray(units) - (BOARD - 1) / 2) * MM_PER_UNIT


def reconstruct_file(path):
    """x, y in mm of the reconstructed hits (used by reconstruct_trackers.py)."""
    hits, _ = reconstruct_hits(path)
    return to_mm([h["x"] for h in hits]), to_mm([h["y"] for h in hits])


def main():
    if len(sys.argv) != 2:
        print("usage: python3 test_with_clustering.py <root filepath>")
        return

    hits, n_events = reconstruct_hits(sys.argv[1])
    print(f"{n_events} events, {len(hits)} reconstructed hits")
    per_apvs = {}
    for h in hits:
        per_apvs[h["apvs"]] = per_apvs.get(h["apvs"], 0) + 1
    for apvs, n in sorted(per_apvs.items(), key=lambda kv: -kv[1]):
        if n >= 20:
            print(f"  APVs {apvs[0]:2d} + {apvs[1]:2d}: {n} hits")

    edges = np.arange(0, BOARD + 1, BIN_UNITS)
    counts, _, _ = np.histogram2d([h["y"] for h in hits], [h["x"] for h in hits], bins=[edges, edges])
    bin_mm = BIN_UNITS * MM_PER_UNIT
    half = BOARD_MM / 2
    r, c = np.unravel_index(np.argmax(counts), counts.shape)
    print(f"hottest bin: x={-half + (c + 0.5) * bin_mm:.0f} mm, y={-half + (r + 0.5) * bin_mm:.0f} mm, "
          f"{int(counts[r, c])} hits")

    cmap = plt.get_cmap("jet").copy()
    cmap.set_bad("#00007f")                          # empty bins
    plt.imshow(np.where(counts > 0, counts, np.nan), cmap=cmap, vmin=0.5,
               extent=[-half, half, -half, half], origin="lower", aspect="equal",
               interpolation="nearest")
    plt.colorbar(label=f"hits per {bin_mm:.1f} mm x {bin_mm:.1f} mm bin")
    plt.xlabel("x (mm)")
    plt.ylabel("y (mm)")
    cuts = "with timing cuts" if USE_TIME_CUTS else "no timing cuts"
    plt.title(f"Half-cylinder (detID 5), clustered, {cuts}: {len(hits)} hits")
    plt.show()


if __name__ == "__main__":
    main()
