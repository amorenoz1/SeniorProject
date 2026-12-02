import uproot
import numpy as np
import matplotlib.pyplot as plt
import sys

from reconstruction import pedestal_processing

CLUSTER_PEAK_THRESHOLD = 80      
CHARGE_RATIO_MIN = 1 / 3          
CHARGE_RATIO_MAX = 3
MAX_GAP = 2                       
PAIR_ACROSS_EDGES = True          
USE_TIME_CUTS = True
PEAK_TBIN_MIN = 1
PEAK_TBIN_MAX = 5
MAX_TBIN_DIFF = 1

APV_OFFSET = 128

DETECTOR_SIZE_MM = 384 * 0.8          
STRIP_PITCH_MM = DETECTOR_SIZE_MM / 384
STRIP_OFFSET_MM = (DETECTOR_SIZE_MM - 383 * STRIP_PITCH_MM) / 2
BIN_MM = 3.0                      
UP_RIGHT = np.array([1, 1])
UP_LEFT = np.array([-1, 1])
DOWN_RIGHT = np.array([1, -1])
DOWN_LEFT = np.array([-1, -1])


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


def get_global_mapped(strip):
    apv = get_apv(strip)
    n = strip - (apv * APV_OFFSET)
    channel = strip_to_channel(n)
    local_map = get_local_mapped(channel, apv)
    global_map = local_map + (apv * APV_OFFSET) if apv < 4 else local_map + ((apv - 1) * APV_OFFSET)
    return global_map


def get_direction_new(strip):
    apv = get_apv(strip)
    local_mapped = strip_to_channel(strip - (apv * APV_OFFSET))
    if apv < 4 and local_mapped % 2 == 0:
        if local_mapped % 4 == 2: return UP_RIGHT
        if local_mapped % 4 == 0: return DOWN_RIGHT
    elif apv < 4 and local_mapped % 2 != 0:
        if local_mapped % 4 == 3: return UP_RIGHT
        if local_mapped % 4 == 1: return DOWN_RIGHT
    elif apv >= 4 and local_mapped % 2 == 0:
        if local_mapped % 4 == 2: return UP_LEFT
        if local_mapped % 4 == 0: return DOWN_LEFT
    elif apv >= 4 and local_mapped % 2 != 0:
        if local_mapped % 4 == 3: return UP_LEFT
        if local_mapped % 4 == 1: return DOWN_LEFT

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


def collect_valid_strips(adcs, strips, det_ids, planes, dynamic_threshold):
    """detID 5 strips of one event above threshold: (strip, x, y, direction, peak adc, peak time bin)."""
    n_adc = len(adcs)

    valid = []
    for x in range(len(det_ids)):
        if det_ids[x] != 5 or get_apv(strips[x]) < 0:
            continue

        column = [adcs[j][x] for j in range(n_adc)]

        strip = strips[x]

        peak_adc = max(column)
        if peak_adc <= dynamic_threshold[strip]:
            continue

        global_map = get_global_mapped(strip)
        valid.append((
            strip,
            get_x(strip),
            get_y(strip, global_map),
            get_direction_new(strip),
            peak_adc,
            int(np.argmax(column)),
        ))

    return valid


def make_clusters(valid):
    """Neighbouring parallel strips read on the same edge -> clusters.

    Each cluster: (x, charge-weighted y, direction, charge, peak strip, peak adc, peak time bin)
    """
    groups = {}
    for s in valid:
        key = (s[1], tuple(s[3]))                 # edge, direction
        groups.setdefault(key, []).append(s)

    clusters = []
    for members in groups.values():
        members.sort(key=lambda s: s[2])
        current = [members[0]]
        for s in members[1:] + [None]:
            if s is not None and s[2] - current[-1][2] <= MAX_GAP:
                current.append(s)
                continue
            charge = sum(m[4] for m in current)
            y = sum(m[4] * m[2] for m in current) / charge
            peak = max(current, key=lambda m: m[4])
            clusters.append((current[0][1], y, current[0][3], charge, peak[0], peak[4], peak[5]))
            if s is not None:
                current = [s]

    return clusters


def passes_cuts(a, b):
    _, _, _, charge_a, _, peak_a, tbin_a = a
    _, _, _, charge_b, _, peak_b, tbin_b = b

    if not CHARGE_RATIO_MIN < charge_a / charge_b < CHARGE_RATIO_MAX:
        return False
    if peak_a <= CLUSTER_PEAK_THRESHOLD or peak_b <= CLUSTER_PEAK_THRESHOLD:
        return False

    if USE_TIME_CUTS:
        if not (PEAK_TBIN_MIN <= tbin_a <= PEAK_TBIN_MAX and PEAK_TBIN_MIN <= tbin_b <= PEAK_TBIN_MAX):
            return False
        if abs(tbin_a - tbin_b) > MAX_TBIN_DIFF:
            return False

    return True


def to_mm(x, y):
    """Edge (0 / 383) and strip position along it -> point on the detector in mm."""
    x_mm = 0.0 if x == 0 else DETECTOR_SIZE_MM
    return x_mm, STRIP_OFFSET_MM + y * STRIP_PITCH_MM


def get_hit(clusters):
    """Crossing point in mm of the best up and down cluster (one hit per event), or None."""
    best = {}
    for c in clusters:
        slope = c[2][0] * c[2][1]                 # +1 or -1
        key = slope if PAIR_ACROSS_EDGES else (c[0], slope)
        if key not in best or c[3] > best[key][3]:
            best[key] = c

    if PAIR_ACROSS_EDGES:
        pairs = [(best[1], best[-1])] if len(best) == 2 else []
    else:
        pairs = [(best[(x0, 1)], best[(x0, -1)]) for x0 in (0, 383)
                 if (x0, 1) in best and (x0, -1) in best]

    hits = []
    for a, b in pairs:
        if not passes_cuts(a, b):
            continue

        (xa, ya), direction_a = to_mm(a[0], a[1]), a[2]
        (xb, yb), direction_b = to_mm(b[0], b[1]), b[2]
        D = np.array([
            [direction_a[0], -direction_b[0]],
            [direction_a[1], -direction_b[1]]
        ])
        p = np.array([xb - xa, yb - ya])

        try:
            s_t = np.linalg.solve(D, p)
        except np.linalg.LinAlgError:
            continue

        l1 = np.array([xa, ya]) + s_t[0] * direction_a
        if not (0 <= l1[0] < DETECTOR_SIZE_MM and 0 <= l1[1] < DETECTOR_SIZE_MM):
            continue

        hits.append((l1, a[3] + b[3]))

    if not hits:
        return None
    return max(hits, key=lambda h: h[1])[0]


def main():
    if len(sys.argv) != 2:
        print("usage: python3 test.py <root filepath>")
        return
    dynamic_threshold = pedestal_processing("RootFiles/goodpedsubped.root", 8.0) 
    root_fp: str = sys.argv[1]
    root_file = uproot.open(root_fp)
    root_tree = root_file["THit"]

    adc_branches = [f"adc{i}" for i in range(15)]
    branches = ["evtID", "strip", "detID", "planeID"] + adc_branches
    df = root_tree.arrays(branches, library="np")

    event_amount = len(df["evtID"])

    hits = []
    good_event_count = 0

    for i in range(event_amount):
        adcs = [df[adc][i] for adc in adc_branches]
        valid = collect_valid_strips(adcs, df["strip"][i], df["detID"][i], df["planeID"][i], dynamic_threshold)

        if len(valid) <= 1:
            continue

        good_event_count += 1
        hit = get_hit(make_clusters(valid))
        if hit is not None:
            hits.append(hit)

    print(good_event_count)
    print(f"hits: {len(hits)}")

    if not hits:
        print("no hits found")
        return

    hits = np.array(hits)
    x_mm, y_mm = hits[:, 0], hits[:, 1]
    n_bins = int(round(DETECTOR_SIZE_MM / BIN_MM))
    edges = np.linspace(0, DETECTOR_SIZE_MM, n_bins + 1)

    counts, _, _ = np.histogram2d(x_mm, y_mm, bins=[edges, edges])
    counts = counts.T                             # rows = y, columns = x

    r, c = np.unravel_index(np.argmax(counts), counts.shape)
    print(f"hottest bin: x={edges[c]:.1f}-{edges[c + 1]:.1f} mm  "
          f"y={edges[r]:.1f}-{edges[r + 1]:.1f} mm  n={int(counts[r, c])}")

    fig = plt.figure(figsize=(13, 5.5))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.25, 1])
    ax_xy = fig.add_subplot(grid[:, 0])
    ax_x = fig.add_subplot(grid[0, 1])
    ax_y = fig.add_subplot(grid[1, 1])

    # 2D hit map
    view = np.where(counts > 0, counts, np.nan)
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#1a1a1a')
    vmax = np.percentile(counts[counts > 0], 100)
    image = ax_xy.imshow(view, cmap=cmap, vmin=0, vmax=vmax,
                         origin='lower', aspect='equal', interpolation='nearest',
                         extent=[0, DETECTOR_SIZE_MM, 0, DETECTOR_SIZE_MM])
    fig.colorbar(image, ax=ax_xy, label='Hit count', extend='max')
    ax_xy.set_xlabel('x [mm]')
    ax_xy.set_ylabel('y [mm]')
    ax_xy.set_title('Detector 5 hit map')

    # 1D projections
    ax_x.hist(x_mm, bins=edges, histtype='step', color='C0')
    ax_x.set_xlabel('x [mm]')
    ax_x.set_ylabel('Hits')
    ax_x.set_xlim(0, DETECTOR_SIZE_MM)

    ax_y.hist(y_mm, bins=edges, histtype='step', color='C1')
    ax_y.set_xlabel('y [mm]')
    ax_y.set_ylabel('Hits')
    ax_y.set_xlim(0, DETECTOR_SIZE_MM)

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
