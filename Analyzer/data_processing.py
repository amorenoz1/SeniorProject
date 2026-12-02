import numpy as np
import awkward as ak
import uproot

from shared import *

TRACKER_IDS = np.array(sorted(trackers))
PLANES = (0, 1)


def good_event_mask(strip, det, plane):
    """
    Vectorized event filter over all events at once.

    strip, det, plane: jagged (awkward) arrays, one sub-list of hits per event.
    Returns a boolean numpy array of length n_events.

    An event is good if:
      * every detector in `relevant_detectors` has at least one hit, and
      * for every tracker and both of its planes, there is at least one good
        cluster: GOOD_MULT_RANGE[0] to GOOD_MULT_RANGE[1] adjacent strips.
    """
    counts = ak.to_numpy(ak.num(strip))
    n_events = len(counts)
    evt = np.repeat(np.arange(n_events), counts)
    s = ak.to_numpy(ak.flatten(strip)).astype(np.int64)
    d = ak.to_numpy(ak.flatten(det)).astype(np.int64)
    p = ak.to_numpy(ak.flatten(plane)).astype(np.int64)

    # 1) all relevant detectors present
    good = np.ones(n_events, dtype=bool)
    for det_id in relevant_detectors:
        has = np.zeros(n_events, dtype=bool)
        has[evt[d == det_id]] = True
        good &= has

    # 2) tracker planes: need a good cluster on each (tracker, plane)
    m = np.isin(d, TRACKER_IDS) & np.isin(p, PLANES)
    e, d, p, s = evt[m], d[m], p[m], s[m]

    order = np.lexsort((s, p, d, e))          # sort by event, det, plane, strip
    e, d, p, s = e[order], d[order], p[order], s[order]

    # cluster: a run of adjacent strips in one (event, tracker, plane)
    new = np.ones(len(s), dtype=bool)
    new[1:] = (e[1:] != e[:-1]) | (d[1:] != d[:-1]) | (p[1:] != p[:-1]) | (s[1:] - s[:-1] != 1)
    cid = np.cumsum(new) - 1
    mult = np.bincount(cid) if len(cid) else np.array([], dtype=int)
    lo, hi = GOOD_MULT_RANGE
    ok = (mult >= lo) & (mult <= hi)
    ce, cd, cp = e[new][ok], d[new][ok], p[new][ok]

    has_cluster = np.zeros((n_events, len(TRACKER_IDS) * len(PLANES)), dtype=bool)
    has_cluster[ce, np.searchsorted(TRACKER_IDS, cd) * len(PLANES) + cp] = True

    good &= has_cluster.all(axis=1)
    return good


def data_processing(data_fp):
    with uproot.open(data_fp) as file:
        arr = file["THit"].arrays(branches, library="ak")

    mask = good_event_mask(arr["strip"], arr["detID"], arr["planeID"])

    return np.flatnonzero(mask).tolist(), arr
