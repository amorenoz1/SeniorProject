import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plotting import PngPages

from shared import *
from reconstruction import leading_cluster_centroids, TRACKER_IDS, N_STRIPS, STRIP_PITCH, X_PLANE, Y_PLANE

# z position of each tracker, in the same order as TRACKER_IDS (0, 1, 2, 3)
TRACKER_Z = np.array([0.0, 26.6, 85.6, 112.2])     # cm
PLANE_NAMES = {X_PLANE: "x", Y_PLANE: "y"}


def _exclusive_weights(z):
    """
    For each tracker i, the weights w[i, j] such that the straight-line
    least-squares fit through the other trackers, evaluated at z[i], is
    sum_j w[i, j] * pos[j]. w[i, i] = 0. Depends only on z, so it's computed once.
    """
    n = len(z)
    w = np.zeros((n, n))
    for i in range(n):
        others = [j for j in range(n) if j != i]
        A = np.column_stack([np.ones(len(others)), z[others]])   # pos = a + b*z
        w[i, others] = np.array([1.0, z[i]]) @ np.linalg.pinv(A)
    return w


def _inclusive_weights(z):
    """
    Hat matrix of the straight-line least-squares fit through all trackers:
    fit value at z[i] = sum_j h[i, j] * pos[j].
    """
    A = np.column_stack([np.ones(len(z)), z])
    return A @ np.linalg.pinv(A)


def residual_operator(kind="exclusive", z=TRACKER_Z):
    """
    Matrix R with residuals = R @ positions (per event, per plane).
    kind = "exclusive": fit through the other 3 trackers.
    kind = "inclusive": fit through all 4 trackers.
    """
    if kind == "exclusive":
        return np.eye(len(z)) - _exclusive_weights(z)
    if kind == "inclusive":
        return np.eye(len(z)) - _inclusive_weights(z)
    raise ValueError(f"unknown residual kind {kind!r}")


def tracker_positions(good_events, df):
    """
    Measured hit position on every tracker for every good event: the centroid
    of the highest-charge good cluster, in mm with the origin at the detector
    centre (same as the tracker reconstruction).

    Returns shape (n_events, n_trackers, 2), [..., 0] = y (plane 0),
    [..., 1] = x (plane 1). Events where any tracker plane has no good cluster
    are dropped.
    """
    if len(good_events) == 0:
        return np.empty((0, len(TRACKER_IDS), 2))
    pos = (leading_cluster_centroids(df, good_events) - (N_STRIPS - 1) / 2) * STRIP_PITCH
    return pos[~np.isnan(pos).any(axis=(1, 2))]


def residuals_from_positions(pos, kind="exclusive", shifts=None):
    """
    Residuals (measured - fit) in mm, shape (n_events, n_trackers, 2).
    shifts: optional (n_trackers, 2) array in mm added to every tracker's positions.
    """
    if shifts is not None:
        pos = pos + shifts[None, :, :]
    return np.einsum("ij,njp->nip", residual_operator(kind), pos)


def exclusive_residuals(good_events, df):
    """
    For every good event and every tracker, fit a straight line through the
    other 3 trackers (separately in x and y), predict the hit position at this
    tracker's z, and return measured - predicted, in mm.
    Shape (n_events, n_trackers, 2), [..., 0] = y (plane 0), [..., 1] = x (plane 1).
    """
    return residuals_from_positions(tracker_positions(good_events, df), "exclusive")


def save_residuals_png(residuals, path="plots/residuals.png", res_range=None, n_bins=None):
    """
    One PNG per tracker with the x and y exclusive residual histograms side by side, each with
    a double-Gaussian fit. res_range: half-width in mm around the median; default covers ~99%.
    """
    from shifting import fit_residual_peak, draw_residual_fit
    with PngPages(path) as pages:
        for t_idx, t in enumerate(TRACKER_IDS):
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
            for ax, plane in zip(axes, (X_PLANE, Y_PLANE)):
                r = residuals[:, t_idx, plane]
                centre = np.median(r) if len(r) else 0.0
                half = res_range if res_range is not None else (np.percentile(np.abs(r - centre), 99) if len(r) else 1.0)
                half = max(half, 1e-3)
                f = fit_residual_peak(r, n_bins, (centre - half, centre + half))
                ax.stairs(f["counts"], f["edges"], fill=True, alpha=0.6, label="residuals")
                text = (f"entries {len(r)}\nmean {r.mean():.3f} mm\nRMS {r.std():.3f} mm\n" + draw_residual_fit(ax, f)
                        if len(r) else "no entries")
                ax.text(0.97, 0.95, text, transform=ax.transAxes, ha="right", va="top", fontsize=8,
                        bbox=dict(boxstyle="round", fc="white", alpha=0.8))
                ax.legend(loc="upper left", fontsize=7)

                name = PLANE_NAMES[plane]
                ax.set_title(f"Tracker {t} ({name}, z = {TRACKER_Z[t_idx]})")
                ax.set_xlabel(f"{name}$_{{measured}}$ − {name}$_{{fit}}$ [mm]")
                ax.set_ylabel("Events")
            fig.suptitle("Exclusive residuals (line fit through the other 3 trackers)")
            fig.tight_layout()
            pages.savefig(fig, f"tracker_{t}")
            plt.close(fig)


def print_residual_summary(residuals):
    print(f"{'tracker':>7} {'plane':>5} {'mean [mm]':>10} {'RMS [mm]':>9}")
    for t_idx, t in enumerate(TRACKER_IDS):
        for plane in (X_PLANE, Y_PLANE):
            r = residuals[:, t_idx, plane]
            print(f"{t:>7} {PLANE_NAMES[plane]:>5} {r.mean():>10.3f} {r.std():>9.3f}")
