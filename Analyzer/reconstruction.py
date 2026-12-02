import numpy as np
import awkward as ak
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plotting import PngPages

from shared import *

TRACKER_IDS = np.array(sorted(trackers))
N_STRIPS = 128                     # strips per tracker plane
STRIP_PITCH = 0.8                  # mm
N_BINS = 128
HALF = N_STRIPS * STRIP_PITCH / 2  # 51.2 mm
EDGES = np.linspace(-HALF, HALF, N_BINS + 1)   # mm, origin in the centre
X_PLANE, Y_PLANE = 1, 0
MIN_MULTIPLICITY, MAX_MULTIPLICITY = GOOD_MULT_RANGE   # good cluster size, from shared.py


def _tracker_hits(df, events=None, with_charge=True):
    """Flatten tracker hits (plane 0/1) and sort them by (event, det, plane, strip)."""
    ev = df if events is None else df[np.asarray(events)]
    counts = ak.to_numpy(ak.num(ev["strip"]))
    hits = {
        "e": np.repeat(np.arange(len(ev)), counts),
        "s": ak.to_numpy(ak.flatten(ev["strip"])).astype(np.int64),
        "d": ak.to_numpy(ak.flatten(ev["detID"])).astype(np.int64),
        "p": ak.to_numpy(ak.flatten(ev["planeID"])).astype(np.int64),
    }
    if with_charge:
        # peak ADC of each hit = max over the time samples
        hits["q"] = np.max(np.stack([ak.to_numpy(ak.flatten(ev[b])) for b in adc_branches]),
                           axis=0).astype(np.float64)

    m = np.isin(hits["d"], TRACKER_IDS) & np.isin(hits["p"], (0, 1))
    hits = {k: v[m] for k, v in hits.items()}
    order = np.lexsort((hits["s"], hits["p"], hits["d"], hits["e"]))
    hits = {k: v[order] for k, v in hits.items()}
    return hits, len(ev)


def _cluster_ids(h):
    """Cluster id per hit: a new cluster starts when (event, det, plane) changes
    or the strip isn't adjacent to the previous one."""
    e, d, p, s = h["e"], h["d"], h["p"], h["s"]
    new = np.ones(len(s), dtype=bool)
    new[1:] = (e[1:] != e[:-1]) | (d[1:] != d[:-1]) | (p[1:] != p[:-1]) | (s[1:] - s[:-1] != 1)
    return np.cumsum(new) - 1, new


def _leading_clusters(df, events=None, min_multiplicity=MIN_MULTIPLICITY, max_multiplicity=MAX_MULTIPLICITY):
    """
    For every event, every tracker and both planes, find the good cluster
    (min_multiplicity <= multiplicity <= max_multiplicity) with the highest total charge.
    Returns (centroid, charge), each of shape (n_events, n_trackers, 2), where
    [..., 0] is plane 0 (y) and [..., 1] is plane 1 (x). Centroid is in strip
    units, charge in ADC. NaN where that tracker plane has no good cluster.
    """
    h, n_events = _tracker_hits(df, events, with_charge=True)
    cid, new = _cluster_ids(h)

    multiplicity = np.bincount(cid)
    charge = np.bincount(cid, weights=h["q"])
    weighted = np.bincount(cid, weights=h["q"] * h["s"])
    with np.errstate(invalid="ignore", divide="ignore"):
        centroid = weighted / charge
    ce, cd, cp = h["e"][new], h["d"][new], h["p"][new]

    ok = (charge > 0) & (multiplicity >= min_multiplicity) & (multiplicity <= max_multiplicity)
    ce, cd, cp, charge, centroid = ce[ok], cd[ok], cp[ok], charge[ok], centroid[ok]

    # pick the highest-charge cluster in each (event, det, plane)
    order = np.lexsort((-charge, cp, cd, ce))
    ce, cd, cp, charge, centroid = ce[order], cd[order], cp[order], charge[order], centroid[order]
    first = np.ones(len(ce), dtype=bool)
    first[1:] = (ce[1:] != ce[:-1]) | (cd[1:] != cd[:-1]) | (cp[1:] != cp[:-1])

    idx = (ce[first], np.searchsorted(TRACKER_IDS, cd[first]), cp[first])
    out_centroid = np.full((n_events, len(TRACKER_IDS), 2), np.nan)
    out_charge = np.full((n_events, len(TRACKER_IDS), 2), np.nan)
    out_centroid[idx] = centroid[first]
    out_charge[idx] = charge[first]
    return out_centroid, out_charge


def leading_cluster_centroids(df, events=None, min_multiplicity=MIN_MULTIPLICITY):
    """Centroid (strip units) of the highest-charge good cluster, shape (n_events, n_trackers, 2)."""
    return _leading_clusters(df, events, min_multiplicity)[0]


def leading_cluster_charges(df, events=None, min_multiplicity=MIN_MULTIPLICITY):
    """
    Peak cluster charge: total charge (ADC) of the highest-charge good cluster
    on each tracker plane, shape (n_events, n_trackers, 2). [..., 0] = y, [..., 1] = x.
    """
    return _leading_clusters(df, events, min_multiplicity)[1]


def cluster_multiplicities(df, tracker, events=None):
    """
    Cluster every event on one tracker (both planes) and count the clusters
    by multiplicity. Returns an array where counts[m] = number of clusters
    with multiplicity m (index 0 is always 0). Fixed length N_STRIPS + 1, so
    results from different files can simply be added.
    """
    h, _ = _tracker_hits(df, events, with_charge=False)   # multiplicity needs strips only
    keep = h["d"] == tracker
    h = {k: v[keep] for k, v in h.items()}
    cid, _ = _cluster_ids(h)
    multiplicity = np.bincount(cid) if len(cid) else np.array([], dtype=int)
    return np.bincount(multiplicity, minlength=N_STRIPS + 1)[: N_STRIPS + 1]


def good_cluster_multiplicities(df, tracker, events=None, mult_range=GOOD_MULT_RANGE):
    """
    Same as cluster_multiplicities, but only keeps good clusters whose
    multiplicity is inside mult_range = (lo, hi), inclusive. Counts outside
    the range are set to 0. Same fixed-length output, so files can be added.
    """
    lo, hi = mult_range
    counts = cluster_multiplicities(df, tracker, events)
    m = np.arange(len(counts))
    counts[(m < lo) | (m > hi)] = 0
    return counts


def save_multiplicity_png(counts_by_tracker, path="plots/cluster_multiplicity.png",
                          log=False, m_range=None, title="cluster multiplicity", label="Tracker"):
    """
    counts_by_tracker: {tracker_id: counts array}. One PNG per tracker (<path>_<label><id>.png).
    m_range: (lo, hi) x-axis range; default is 1 up to the largest multiplicity seen.
    """
    with PngPages(path) as pages:
        for t, counts in counts_by_tracker.items():
            if m_range is None:
                nz = np.nonzero(counts)[0]
                lo, hi = 1, (nz.max() if len(nz) else 1)
            else:
                lo, hi = m_range
            m = np.arange(lo, hi + 1)
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.bar(m, counts[lo:hi + 1], width=0.8)
            ax.set_title(f"{label} {t} {title}  (clusters: {int(counts.sum())})")
            ax.set_xlabel("Multiplicity [strips]")
            ax.set_ylabel("Count")
            if log:
                ax.set_yscale("log")
            ax.set_xticks(m if len(m) <= 20 else np.arange(lo, hi + 1, max(2, len(m) // 15)))
            pages.savefig(fig, f"{label.split()[-1].lower()}_{t}")
            plt.close(fig)


def tracker_reconstruction(df, events=None):
    """
    Returns a (n_trackers, 128, 128) array of 2D histograms, one per tracker,
    filled with the (x, y) position of the leading good-cluster centroid.
    Each tracker is filled independently: an event counts for a tracker if that
    tracker has a good cluster on both planes, regardless of the other detectors.
    hist[t, i, j] -> x bin i, y bin j. Coordinates are in mm with the
    origin at the centre of the detector.
    """
    pos = (leading_cluster_centroids(df, events) - (N_STRIPS - 1) / 2) * STRIP_PITCH
    hists = np.zeros((len(TRACKER_IDS), N_BINS, N_BINS))
    for t in range(len(TRACKER_IDS)):
        x, y = pos[:, t, X_PLANE], pos[:, t, Y_PLANE]
        valid = ~np.isnan(x) & ~np.isnan(y)
        hists[t], _, _ = np.histogram2d(x[valid], y[valid], bins=[EDGES, EDGES])
    return hists


def save_histograms_png(hists, path="plots/tracker_reconstruction.png"):
    """One PNG per tracker."""
    with PngPages(path) as pages:
        for t, h in zip(TRACKER_IDS, hists):
            fig, ax = plt.subplots(figsize=(7, 6))
            masked = np.ma.masked_equal(h.T, 0)          # empty bins left white
            mesh = ax.pcolormesh(EDGES, EDGES, masked, cmap="viridis")
            fig.colorbar(mesh, ax=ax, label="Events")
            ax.set_title(f"Tracker {t}  (entries: {int(h.sum())})")
            ax.set_xlabel("x [mm]  (plane 1)")
            ax.set_ylabel("y [mm]  (plane 0)")
            ax.set_aspect("equal")
            pages.savefig(fig, f"tracker_{t}")
            plt.close(fig)


# ---------------------------------------------------------------------------
# Cluster charge
# ---------------------------------------------------------------------------

def cluster_charges(df, tracker, events=None, min_multiplicity=1):
    """
    Cluster every event on one tracker (both planes) and return the total
    ADC charge of each cluster (sum of the strips' peak ADCs) as a 1D array.
    min_multiplicity=1 keeps all clusters; use 2 for good clusters only.
    Arrays from different files can be joined with np.concatenate.
    """
    h, _ = _tracker_hits(df, events, with_charge=True)
    keep = h["d"] == tracker
    h = {k: v[keep] for k, v in h.items()}
    if len(h["s"]) == 0:
        return np.array([])
    cid, _ = _cluster_ids(h)
    charge = np.bincount(cid, weights=h["q"])
    multiplicity = np.bincount(cid)
    return charge[multiplicity >= min_multiplicity]


def _landau_dist():
    """scipy.stats.landau (scipy >= 1.15), else the Moyal approximation."""
    from scipy import stats
    if hasattr(stats, "landau"):
        return stats.landau, "Landau"
    print("scipy < 1.15 has no Landau distribution, using the Moyal approximation instead")
    return stats.moyal, "Moyal (Landau approx.)"


def fit_landau(centers, counts, fit_range):
    """
    Fit A * landau.pdf(x, loc, scale) to a histogram inside fit_range.
    Returns (A, loc, scale, mpv, name, model, chi2, ndf) or None if the fit fails; chi2 is computed
    over the fitted bins with error sqrt(N), ndf = bins - 3.
    """
    from scipy.optimize import curve_fit
    dist, name = _landau_dist()

    sel = (centers >= fit_range[0]) & (centers <= fit_range[1]) & (counts > 0)
    if sel.sum() < 5:
        return None
    x, y = centers[sel], counts[sel]

    peak_x = x[np.argmax(y)]
    scale0 = max(np.std(x) / 4, 1e-3)
    mode_std = _std_mode(dist)
    loc0 = peak_x - mode_std * scale0
    A0 = y.max() / dist.pdf(mode_std)
    model = lambda xx, A, loc, scale: A * dist.pdf(xx, loc, abs(scale))
    try:
        (A, loc, scale), _ = curve_fit(model, x, y, p0=[A0 * scale0, loc0, scale0],
                                       sigma=np.sqrt(y), maxfev=20000)
    except RuntimeError:
        return None
    scale = abs(scale)
    mpv = loc + _std_mode(dist) * scale
    chi2 = float(np.sum((y - model(x, A, loc, scale)) ** 2 / y))
    ndf = int(max(len(x) - 3, 1))
    return A, loc, scale, mpv, name, model, chi2, ndf


def _std_mode(dist):
    """Position of the peak of the standard (loc=0, scale=1) distribution."""
    from scipy.optimize import minimize_scalar
    return minimize_scalar(lambda t: -dist.pdf(t), bounds=(-3, 3), method="bounded").x


def _plot_charge_hist(ax, q, n_bins=200, max_charge=None, fit_range=None):
    """Histogram of cluster charges on ax with a Landau fit. Returns the fit or None."""
    q = np.asarray(q)
    q = q[~np.isnan(q)]
    if len(q) == 0:
        ax.text(0.5, 0.5, "no clusters", ha="center", transform=ax.transAxes)
        return None
    hi = max_charge if max_charge is not None else np.percentile(q, 99.5)
    counts, edges = np.histogram(q, bins=n_bins, range=(0, hi))
    centers = 0.5 * (edges[1:] + edges[:-1])
    ax.stairs(counts, edges, fill=True, alpha=0.6, label="clusters")

    fr = fit_range
    if fr is None:
        # skip the first bins so a noise spike at ~0 doesn't set the peak
        start = max(1, n_bins // 50)
        peak = centers[start + np.argmax(counts[start:])]
        fr = (0.5 * peak, hi)

    text = f"clusters {len(q)}\nmean {q.mean():.0f} ADC"
    fit = fit_landau(centers, counts, fr)
    if fit is not None:
        A, loc, scale, mpv, name, model, chi2, ndf = fit
        xs = np.linspace(fr[0], fr[1], 500)
        ax.plot(xs, model(xs, A, loc, scale), "r-", lw=1.5, label=f"{name} fit")
        text += f"\nMPV {mpv:.0f} ADC\nwidth {scale:.0f} ADC\nχ²/ndf {chi2:.0f} / {ndf} = {chi2 / ndf:.2f}"
    ax.text(0.97, 0.80, text, transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", alpha=0.8))
    ax.legend(loc="upper right")
    return fit


def save_charge_png(charges, path="plots/cluster_charge.png", n_bins=200,
                    max_charge=None, fit_range=None, title="peak cluster charge"):
    """
    charges: (n_events, n_trackers, 2) array from leading_cluster_charges.
    One PNG per tracker with the x and y peak cluster charge side by side,
    each with a Landau fit.
    max_charge: upper edge of the histograms; default is the 99.5th percentile.
    fit_range: (lo, hi) in ADC for the fit; default is from half the peak
               position to the upper edge.
    """
    with PngPages(path) as pages:
        for t_idx, t in enumerate(TRACKER_IDS):
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
            for ax, plane, name in ((axes[0], X_PLANE, "x"), (axes[1], Y_PLANE, "y")):
                _plot_charge_hist(ax, charges[:, t_idx, plane], n_bins, max_charge, fit_range)
                ax.set_title(f"Tracker {t} {name} ({title})")
                ax.set_xlabel(f"{name} cluster charge [ADC]")
                ax.set_ylabel("Count")
            fig.tight_layout()
            pages.savefig(fig, f"tracker_{t}")
            plt.close(fig)


def save_charge_correlation_png(charges, path="plots/cluster_charge_correlation.png",
                                n_bins=100, max_charge=None, log=True):
    """
    charges: (n_events, n_trackers, 2) array from leading_cluster_charges.
    One PNG per tracker: 2D histogram of x vs y peak cluster charge in the
    same event, with the Pearson correlation coefficient and an x = y line.
    """
    from matplotlib.colors import LogNorm
    with PngPages(path) as pages:
        for t_idx, t in enumerate(TRACKER_IDS):
            qx, qy = charges[:, t_idx, X_PLANE], charges[:, t_idx, Y_PLANE]
            valid = ~np.isnan(qx) & ~np.isnan(qy)
            qx, qy = qx[valid], qy[valid]

            fig, ax = plt.subplots(figsize=(7, 6))
            if len(qx) < 2:
                ax.text(0.5, 0.5, "not enough events", ha="center", transform=ax.transAxes)
            else:
                hi = max_charge if max_charge is not None else np.percentile(np.concatenate([qx, qy]), 99.5)
                h, xe, ye = np.histogram2d(qx, qy, bins=n_bins, range=[[0, hi], [0, hi]])
                masked = np.ma.masked_equal(h.T, 0)
                mesh = ax.pcolormesh(xe, ye, masked, cmap="viridis",
                                     norm=LogNorm() if log and h.max() > 0 else None)
                fig.colorbar(mesh, ax=ax, label="Events")
                ax.plot([0, hi], [0, hi], "r--", lw=1, label="x = y")
                r = np.corrcoef(qx, qy)[0, 1]
                ax.text(0.03, 0.97, f"events {len(qx)}\nPearson r = {r:.3f}", transform=ax.transAxes,
                        ha="left", va="top", fontsize=9, bbox=dict(boxstyle="round", fc="white", alpha=0.8))
                ax.legend(loc="lower right")
                ax.set_aspect("equal")
            ax.set_title(f"Tracker {t} peak cluster charge correlation")
            ax.set_xlabel("x cluster charge [ADC]  (plane 1)")
            ax.set_ylabel("y cluster charge [ADC]  (plane 0)")
            pages.savefig(fig, f"tracker_{t}")
            plt.close(fig)
