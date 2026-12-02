"""
Track finding on the 4 trackers.

Instead of taking the highest-charge cluster on every tracker plane, every
combination of one good cluster per tracker is fitted with a straight line in z
(separately in x and y) and the combination with the smallest chi2 is kept.
Because the best combination depends on the alignment, track finding and the
iterative alignment (shifting.align_trackers) are alternated until the chosen
clusters stop changing.
"""
import numpy as np

from shared import *
from reconstruction import (_tracker_hits, _cluster_ids, TRACKER_IDS, N_STRIPS, STRIP_PITCH,
                            MIN_MULTIPLICITY, MAX_MULTIPLICITY, X_PLANE, Y_PLANE)
from residual import residual_operator
from shifting import align_trackers

MAX_CANDIDATES = 4      # highest-charge good clusters considered per tracker plane
MAX_ROUNDS = 6          # track finding <-> alignment rounds
TRACK_MAX_RMS = 1.0     # mm; keep tracks whose straight-line fit RMS is below this in x and y


def good_track_mask(chi2, max_rms=TRACK_MAX_RMS):
    """Tracks whose fit RMS (sqrt(chi2 / 2): 4 points, 2 parameters) is below max_rms in x and y."""
    with np.errstate(invalid="ignore"):
        return (np.sqrt(chi2 / 2) < max_rms).all(axis=1)


def tracker_candidates(df, good_events, max_candidates=MAX_CANDIDATES):
    """
    Good clusters (GOOD_MULT_RANGE strips) on every tracker plane of the good events,
    at most max_candidates per plane (highest charge first).
    Returns a dict of per-cluster arrays: row (index into good_events), tracker (0..3),
    plane (0 = y, 1 = x), pos (mm, origin at the detector centre), charge; plus n_rows.
    """
    h, n_rows = _tracker_hits(df, good_events, with_charge=True)
    cid, new = _cluster_ids(h)
    if len(cid) == 0:
        return dict(row=np.empty(0, int), tracker=np.empty(0, int), plane=np.empty(0, int),
                    pos=np.empty(0), charge=np.empty(0), n_rows=n_rows)
    mult = np.bincount(cid)
    charge = np.bincount(cid, weights=h["q"])
    with np.errstate(invalid="ignore", divide="ignore"):
        centroid = np.bincount(cid, weights=h["q"] * h["s"]) / charge
    ok = (charge > 0) & (mult >= MIN_MULTIPLICITY) & (mult <= MAX_MULTIPLICITY)
    e, d, p = h["e"][new][ok], h["d"][new][ok], h["p"][new][ok]
    q, c = charge[ok], centroid[ok]

    order = np.lexsort((-q, p, d, e))
    e, d, p, q, c = e[order], d[order], p[order], q[order], c[order]
    start = np.ones(len(e), dtype=bool)
    start[1:] = (e[1:] != e[:-1]) | (d[1:] != d[:-1]) | (p[1:] != p[:-1])
    idx = np.arange(len(e))
    rank = idx - np.maximum.accumulate(np.where(start, idx, 0))
    keep = rank < max_candidates
    return dict(row=e[keep], tracker=np.searchsorted(TRACKER_IDS, d[keep]), plane=p[keep],
                pos=(c[keep] - (N_STRIPS - 1) / 2) * STRIP_PITCH, charge=q[keep], n_rows=n_rows)


def concat_candidates(parts):
    """Join candidate dicts from several files; rows are renumbered consecutively."""
    out, offset = {k: [] for k in ("row", "tracker", "plane", "pos", "charge")}, 0
    for c in parts:
        for k in out:
            out[k].append(c[k] + offset if k == "row" else c[k])
        offset += c["n_rows"]
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["n_rows"] = offset
    return out


def choose_tracks(cand, shifts=None):
    """
    For every row (good event) and plane, try every combination of one candidate
    cluster per tracker and keep the one whose straight-line fit (through all 4
    trackers, after adding shifts) has the smallest chi2 = sum of squared residuals.

    Returns (pos, chi2, choice):
      pos    (n_rows, 4, 2) chosen measured positions in mm (without shifts), NaN if
             a tracker plane has no candidate
      chi2   (n_rows, 2) sum of squared residuals in mm^2 of the chosen combination
      choice (n_rows, 2, 4) index of the chosen candidate in cand (-1 if none)
    """
    n_rows = cand["n_rows"]
    n_t = len(TRACKER_IDS)
    shifts = np.zeros((n_t, 2)) if shifts is None else shifts
    R = residual_operator("inclusive")
    pos_out = np.full((n_rows, n_t, 2), np.nan)
    chi2_out = np.full((n_rows, 2), np.nan)
    choice = np.full((n_rows, 2, n_t), -1, dtype=np.int64)

    key = cand["row"] * 2 + cand["plane"]
    order = np.lexsort((cand["tracker"], key))
    key_s, trk_s = key[order], cand["tracker"][order]
    bounds = np.flatnonzero(np.diff(key_s)) + 1
    for grp in np.split(np.arange(len(order)), bounds):
        if len(grp) == 0:
            continue
        idx = order[grp]
        trk = trk_s[grp]
        row, plane = divmod(int(key_s[grp[0]]), 2)
        per_t = [idx[trk == t] for t in range(n_t)]
        if any(len(x) == 0 for x in per_t):
            continue
        combos = np.array(np.meshgrid(*per_t, indexing="ij")).reshape(n_t, -1).T   # (C, 4) cand indices
        x = cand["pos"][combos] + shifts[None, :, plane]
        chi2 = ((x @ R.T) ** 2).sum(axis=1)
        b = np.argmin(chi2)
        choice[row, plane] = combos[b]
        pos_out[row, :, plane] = cand["pos"][combos[b]]
        chi2_out[row, plane] = chi2[b]
    return pos_out, chi2_out, choice


def find_tracks_and_align(cand, max_rounds=MAX_ROUNDS, verbose=True):
    """
    Alternate track finding and alignment until the chosen clusters stop changing.
    Returns (pos, chi2, shifts): pos (n_rows, 4, 2) measured positions of the chosen
    clusters in mm (NaN rows had a plane without candidates), chi2 (n_rows, 2) after
    the final shifts, shifts (4, 2) alignment shifts in mm to add to pos.
    """
    shifts = np.zeros((len(TRACKER_IDS), 2))
    prev = None
    for it in range(max_rounds):
        pos, chi2, choice = choose_tracks(cand, shifts)
        valid = ~np.isnan(pos).any(axis=(1, 2))
        changed = valid.sum() if prev is None else int((choice != prev).any(axis=(1, 2))[valid].sum())
        shifts, _ = align_trackers(pos[valid], verbose=False)
        if verbose:
            res = np.einsum("ij,njp->nip", residual_operator("inclusive"), pos[valid] + shifts[None])
            print(f"  track finding round {it}: {valid.sum()} tracks, {changed} changed, "
                  f"residual RMS x {res[..., X_PLANE].std():.3f} mm, y {res[..., Y_PLANE].std():.3f} mm")
        if prev is not None and changed == 0:
            break
        prev = choice
    pos, chi2, _ = choose_tracks(cand, shifts)
    return pos, chi2, shifts
