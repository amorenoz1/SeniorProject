import uproot
import numpy as np
import matplotlib.pyplot as plt
import sys

from collections import defaultdict, namedtuple
from itertools import combinations

APV_OFFSET = 128
ACTIVE_SIZE = 384       # active area is ACTIVE_SIZE x ACTIVE_SIZE in strip units

# --- binning ---------------------------------------------------------------
# The strip lines can only cross on a coarse lattice, so small bins leave most
# of them permanently empty (0.5 -> 87 % empty, 1 -> 62 %, 2 -> 12 %).
# At 4 strip units every bin can be reached by 8-11 strip pairs.
BIN_SIZE = 4
N_BINS = ACTIVE_SIZE // BIN_SIZE
# Divide each bin by the number of strip pairs that can cross in it, which
# removes the remaining ~10 % geometric variation between bins.
NORMALIZE_ACCEPTANCE = False
# ---------------------------------------------------------------------------
UP_RIGHT = np.array([1, 1])
UP_LEFT = np.array([-1, 1])
DOWN_RIGHT = np.array([1, -1])
DOWN_LEFT = np.array([-1, -1])

# --- clustering parameters -------------------------------------------------
# Per-strip cut: ADC summed over the time samples. With clustering you can
# usually lower this, because weak edge strips now add to a cluster instead
# of producing their own (noisy) lines.
STRIP_THRESHOLD = 500
# Cut on the total charge of a cluster (sum of its strips' charges).
CLUSTER_THRESHOLD = 2000
# Max y-distance between two consecutive strips in one cluster. Strips with
# the same direction sit at y = 0, 1, 4, 5, 8, 9, ... (pairs, spacing 1 then 3),
# so 3 means "touching neighbours only" and 4 also bridges one dead strip.
CLUSTER_MAX_GAP = 3
MIN_CLUSTER_SIZE = 1
MAX_CLUSTER_SIZE = 20
# ---------------------------------------------------------------------------

Strip = namedtuple("Strip", "strip x y direction charge")
Cluster = namedtuple("Cluster", "x y direction charge size strips")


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
        return 127 - 2 * strip      # strips 0..63 came from odd channels
    return 2 * (strip - 64)         # strips 64..127 came from even channels


def get_apv(strip):
    if strip >= 0 and strip < 128: return 0
    if strip >= 128 and strip < 256: return 1
    if strip >= 256 and strip < 384: return 2
    if strip >= 512 and strip < 640: return 4
    if strip >= 640 and strip < 768: return 5
    if strip >= 768 and strip < 896: return 6
    return 0


def get_global_mapped(strip):
    apv = get_apv(strip)
    n = strip - (apv * APV_OFFSET)
    channel = strip_to_channel(n)
    local_map = get_local_mapped(channel, apv)
    global_map = local_map + (apv * APV_OFFSET) if apv < 4 else local_map + ((apv - 1) * APV_OFFSET)
    return global_map


def get_direction_new(strip):
    apv = get_apv(strip)
    if apv < 4 and strip % 2 == 0:
        if strip % 4 == 0: return UP_RIGHT
        if strip % 4 == 2: return DOWN_RIGHT
    elif apv < 4 and strip % 2 != 0:
        if strip % 4 == 1: return UP_RIGHT
        if strip % 4 == 3: return DOWN_RIGHT
    elif apv >= 4 and strip % 2 == 0:
        if strip % 4 == 0: return UP_LEFT
        if strip % 4 == 2: return DOWN_LEFT
    elif apv >= 4 and strip % 2 != 0:
        if strip % 4 == 1: return UP_LEFT
        if strip % 4 == 3: return DOWN_LEFT

    return DOWN_LEFT


def get_x(strip):
    apv = get_apv(strip)
    if apv < 4: return 0
    else: return 383


def get_y(strip, global_map):
    return global_map if get_apv(strip) < 4 else global_map - 384


def get_local_mapped(n, apv):
    match apv:
        case 0:
            if n % 2 == 0:
                return even_func_apv8(n)
            else:
                return odd_func_apv8(n)
        case 1:
            if n % 2 == 0:
                return even_func_apv9(n)
            else:
                return odd_func_apv9(n)
        case 2:
            if n % 2 == 0:
                return even_func_apv8(n)
            else:
                return odd_func_apv8(n)
        case 4:
            if n % 2 == 0:
                return even_func_apv12(n)
            else:
                return odd_func_apv12(n)
        case 5:
            if n % 2 == 0:
                return even_func_apv13(n)
            else:
                return odd_func_apv13(n)
        case 6:
            if n % 2 == 0:
                return even_func_apv12(n)
            else:
                return odd_func_apv12(n)

    return n


def collect_valid_strips(adcs, strips, det_ids, planes):
    """One pass over the hits of a single event.

    Returns the strips on detector 5 that pass the per-strip cut, with the
    geometry and total charge of each one.
    """
    n_adc = len(adcs)

    valid = []
    for x in range(len(det_ids)):
        if det_ids[x] != 5:
            continue

        column = [adcs[j][x] for j in range(n_adc)]
        charge = np.sum(column)
        if charge < STRIP_THRESHOLD:
            continue

        strip = strips[x]
        global_map = get_global_mapped(strip)
        valid.append(Strip(
            strip=strip,
            x=get_x(strip),
            y=get_y(strip, global_map),
            direction=get_direction_new(strip),
            charge=float(charge),
        ))

    return valid


def make_cluster(members):
    charge = sum(s.charge for s in members)
    # Charge-weighted centroid along the edge. Every member has the same x
    # and direction, so the cluster is just a line shifted to this y.
    y = sum(s.charge * s.y for s in members) / charge
    return Cluster(
        x=members[0].x,
        y=y,
        direction=members[0].direction,
        charge=charge,
        size=len(members),
        strips=[s.strip for s in members],
    )


def build_clusters(strips):
    """Group strips into clusters of neighbouring, parallel strips.

    Only strips on the same edge (x) with the same direction can belong
    together; within such a group they are sorted by y and split wherever
    the gap to the next strip exceeds CLUSTER_MAX_GAP.
    """
    groups = defaultdict(list)
    for s in strips:
        key = (s.x, int(s.direction[0]), int(s.direction[1]))
        groups[key].append(s)

    clusters = []
    for members in groups.values():
        members.sort(key=lambda s: s.y)
        current = [members[0]]
        for s in members[1:]:
            if s.y - current[-1].y <= CLUSTER_MAX_GAP:
                current.append(s)
            else:
                clusters.append(make_cluster(current))
                current = [s]
        clusters.append(make_cluster(current))

    return [
        c for c in clusters
        if c.charge >= CLUSTER_THRESHOLD
        and MIN_CLUSTER_SIZE <= c.size <= MAX_CLUSTER_SIZE
    ]


def intersect(xa, ya, da, xb, yb, db):
    """Crossing point of two strip lines, or None if parallel or outside."""
    det = da[1] * db[0] - da[0] * db[1]
    if det == 0:
        return None     # parallel lines never cross
    px, py = xb - xa, yb - ya
    s = (db[0] * py - db[1] * px) / det
    x, y = xa + s * da[0], ya + s * da[1]
    if not (0 <= x < ACTIVE_SIZE and 0 <= y < ACTIVE_SIZE):
        return None
    return x, y


def fill(counts, x, y):
    counts[int(y // BIN_SIZE), int(x // BIN_SIZE)] += 1


def best_crossing(clusters):
    """One crossing per event from the strongest cluster of each orientation.

    A single cluster is only a line, so a point needs one line of each slope:
    UP_RIGHT / DOWN_LEFT have slope +1, DOWN_RIGHT / UP_LEFT have slope -1.
    The highest-charge cluster of each slope is kept and the rest dropped.
    """
    rising = [c for c in clusters if c.direction[0] * c.direction[1] > 0]
    falling = [c for c in clusters if c.direction[0] * c.direction[1] < 0]
    if not rising or not falling:
        return None

    a = max(rising, key=lambda c: c.charge)
    b = max(falling, key=lambda c: c.charge)
    return intersect(a.x, a.y, a.direction, b.x, b.y, b.direction)


def acceptance_map():
    """How many pairs of single strips can cross in each bin."""
    all_strips = list(range(0, 384)) + list(range(512, 896))
    lines = []
    for strip in all_strips:
        global_map = get_global_mapped(strip)
        lines.append((get_x(strip), get_y(strip, global_map), get_direction_new(strip)))

    acc = np.zeros((N_BINS, N_BINS))
    for a, b in combinations(lines, 2):
        point = intersect(*a, *b)
        if point is not None:
            fill(acc, *point)
    return acc


def main():
    if len(sys.argv) != 2:
        print("usage: python3 test.py <root filepath>")
        return

    root_fp: str = sys.argv[1]
    root_file = uproot.open(root_fp)
    root_tree = root_file["THit"]

    adc_branches = [f"adc{i}" for i in range(15)]
    branches = ["evtID", "strip", "detID", "planeID"] + adc_branches
    df = root_tree.arrays(branches, library="np")

    event_amount = len(df["evtID"])

    counts = np.zeros((N_BINS, N_BINS), dtype=np.int64)
    good_event_count = 0
    cluster_sizes = []

    for i in range(event_amount):
        adcs = [df[adc][i] for adc in adc_branches]
        strips = collect_valid_strips(adcs, df["strip"][i], df["detID"][i], df["planeID"][i])
        if not strips:
            continue

        clusters = build_clusters(strips)
        point = best_crossing(clusters)
        if point is None:
            continue

        good_event_count += 1
        cluster_sizes.extend(c.size for c in clusters)
        fill(counts, *point)

    print(good_event_count)
    if cluster_sizes:
        sizes, n = np.unique(cluster_sizes, return_counts=True)
        print("cluster sizes:", dict(zip(sizes.tolist(), n.tolist())))

    if not counts.any():
        print("no intersections found")
        return

    image = counts.astype(float)
    label = "Counts"
    if NORMALIZE_ACCEPTANCE:
        acc = acceptance_map()
        image = np.divide(image, acc, out=np.zeros_like(image), where=acc > 0)
        label = "Counts / possible strip pairs"

    r, c = np.unravel_index(np.argmax(image), image.shape)
    print(f"hottest bin: y={r * BIN_SIZE}-{(r + 1) * BIN_SIZE}  "
          f"x={c * BIN_SIZE}-{(c + 1) * BIN_SIZE}  counts={counts[r, c]}")

    view = np.where(counts > 0, image, np.nan)
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#1a1a1a')

    vmax = np.percentile(image[counts > 0], 95)
    plt.imshow(view, cmap=cmap, vmin=0, vmax=vmax,
               origin='lower', aspect='equal', interpolation='nearest',
               extent=[0, ACTIVE_SIZE, 0, ACTIVE_SIZE])
    plt.colorbar(label=label, extend='max')
    plt.xlabel("x [strip units]")
    plt.ylabel("y [strip units]")

    plt.show()


if __name__ == "__main__":
    main()
