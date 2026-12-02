"""
Iterative tracker alignment.

Each iteration:
  1. fit a straight line to every event in XZ and YZ, using the current
     tracker positions (measured + accumulated shift),
  2. histogram the residuals of every tracker in x and y,
  3. fit each histogram with a double Gaussian to get its mean,
  4. shift every tracker's x and y by -STEP * mean (10% by default),
until all means are below TOLERANCE or MAX_ITER is reached.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plotting import PngPages

from residual import residuals_from_positions, TRACKER_Z, PLANE_NAMES
from reconstruction import TRACKER_IDS, X_PLANE, Y_PLANE

STEP = 0.10          # fraction of the mean residual applied as a shift each iteration
MAX_ITER = 200
TOLERANCE = 1e-3     # mm; stop once every |mean residual| is below this (1 µm)
RESIDUAL_KIND = "inclusive"   # line fit through all 4 trackers, as in the procedure
N_BINS = 100


# ---------------------------------------------------------------------------
# Double Gaussian fit
# ---------------------------------------------------------------------------

def _double_gauss(x, a1, mu, s1, a2, s2):
    return (a1 * np.exp(-0.5 * ((x - mu) / s1) ** 2)
            + a2 * np.exp(-0.5 * ((x - mu) / s2) ** 2))


def _double_gauss_jac(x, a1, mu, s1, a2, s2):
    """Analytic derivatives, so the fit doesn't need finite differences."""
    u1, u2 = (x - mu) / s1, (x - mu) / s2
    g1, g2 = np.exp(-0.5 * u1 ** 2), np.exp(-0.5 * u2 ** 2)
    return np.column_stack([
        g1,
        a1 * g1 * u1 / s1 + a2 * g2 * u2 / s2,
        a1 * g1 * u1 ** 2 / s1,
        g2,
        a2 * g2 * u2 ** 2 / s2,
    ])


def _hist_range(r, n_sigma=6.0):
    """Range centred on the median, ±n_sigma robust sigmas (from the MAD)."""
    med = np.median(r)
    sigma = 1.4826 * np.median(np.abs(r - med))
    sigma = max(sigma, 1e-3)
    return med - n_sigma * sigma, med + n_sigma * sigma


def fit_double_gaussian(r, n_bins=N_BINS, hist_range=None, p0=None):
    """
    Histogram residuals r and fit a double Gaussian with a shared mean
    (narrow core + wide tails). Returns a dict with the histogram, the fit
    parameters and 'mean'. Falls back to the median if the fit fails.
    p0: optional starting parameters (a1, mu, s1, a2, s2), e.g. the previous iteration's fit.
    """
    r = np.asarray(r)
    lo, hi = hist_range if hist_range is not None else _hist_range(r)
    counts, edges = np.histogram(r, bins=n_bins, range=(lo, hi))
    centers = 0.5 * (edges[1:] + edges[:-1])
    out = {"counts": counts, "edges": edges, "mean": float(np.median(r)), "params": None}

    if counts.sum() < 20:
        return out
    from scipy.optimize import curve_fit
    mu0 = np.average(centers, weights=counts)
    sd0 = np.sqrt(np.average((centers - mu0) ** 2, weights=counts))
    if p0 is None or not (lo < p0[1] < hi):
        p0 = [0.8 * counts.max(), mu0, 0.5 * sd0, 0.2 * counts.max(), 2 * sd0]
    try:
        params, _ = curve_fit(_double_gauss, centers, counts, p0=p0, jac=_double_gauss_jac,
                              sigma=np.sqrt(np.maximum(counts, 1)), maxfev=2000)
    except (RuntimeError, ValueError):
        return out
    a1, mu, s1, a2, s2 = params
    s1, s2 = abs(s1), abs(s2)
    # reject unphysical fits (mean outside the histogram, negative amplitudes)
    if not (lo < mu < hi) or a1 < 0 or a2 < 0:
        return out
    # report the narrower Gaussian as the core
    if s2 < s1:
        a1, s1, a2, s2 = a2, s2, a1, s1
    out["params"] = (a1, mu, s1, a2, s2)
    out["mean"] = float(mu)
    return out


def _gauss1(x, a, mu, s):
    return a * np.exp(-0.5 * ((x - mu) / s) ** 2)


def _chi2(counts, model, n_par):
    """Pearson-style chi2 over bins with entries (error sqrt(N)), and its degrees of freedom."""
    m = counts > 0
    chi2 = float(np.sum((counts[m] - model[m]) ** 2 / counts[m]))
    return chi2, int(max(m.sum() - n_par, 1))


def fit_residual_peak(r, n_bins=None, hist_range=None):
    """
    Double-Gaussian fit for residual plots: shared mean, narrow core + wide tail, amplitudes kept
    positive. Bin count follows the number of entries unless n_bins is given. Falls back to a
    single Gaussian if the double fit fails. Returns dict(counts, edges, model, params, mean,
    sigma_core, sigma_tail, core_fraction) plus the fit uncertainties mean_err, sigma_core_err,
    sigma_tail_err (from the fit covariance) and chi2, ndf (bins with entries, Poisson errors).
    """
    from scipy.optimize import curve_fit
    r = np.asarray(r)
    r = r[np.isfinite(r)]
    lo, hi = hist_range if hist_range is not None else _hist_range(r)
    if n_bins is None:
        n_bins = int(np.clip(2 * np.sqrt(len(r)), 15, 100))
    counts, edges = np.histogram(r, bins=n_bins, range=(lo, hi))
    c = 0.5 * (edges[1:] + edges[:-1])
    med = float(np.median(r)) if len(r) else 0.0
    rs = max(1.4826 * np.median(np.abs(r - med)), (hi - lo) / 200) if len(r) else 1.0
    out = dict(counts=counts, edges=edges, model="median", params=None, mean=med, sigma_core=rs,
               sigma_tail=np.nan, core_fraction=np.nan, mean_err=np.nan, sigma_core_err=np.nan,
               sigma_tail_err=np.nan, chi2=np.nan, ndf=0)
    if counts.sum() < 10:
        return out
    w = np.sqrt(np.maximum(counts, 1))
    bw = edges[1] - edges[0]
    try:
        p0 = [0.8 * counts.max(), med, 0.8 * rs, 0.15 * counts.max(), 3 * rs]
        bounds = ([0, lo, bw / 4, 0, bw / 4], [np.inf, hi, hi - lo, np.inf, 5 * (hi - lo)])
        p, cov = curve_fit(_double_gauss, c, counts, p0=p0, bounds=bounds, sigma=w,
                           absolute_sigma=True, max_nfev=10000)
        err = np.sqrt(np.clip(np.diag(cov), 0, None))
        a1, mu, s1, a2, s2 = p
        e_s1, e_s2 = err[2], err[4]
        if s2 < s1:
            a1, s1, a2, s2 = a2, s2, a1, s1
            e_s1, e_s2 = e_s2, e_s1
        if a1 > 0:
            frac = a1 * s1 / (a1 * s1 + a2 * s2)
            chi2, ndf = _chi2(counts, _double_gauss(c, *p), 5)
            out.update(model="double Gaussian", params=(a1, mu, s1, a2, s2), mean=float(mu),
                       sigma_core=float(s1), sigma_tail=float(s2), core_fraction=float(frac),
                       mean_err=float(err[1]), sigma_core_err=float(e_s1), sigma_tail_err=float(e_s2),
                       chi2=chi2, ndf=ndf)
            return out
    except (RuntimeError, ValueError):
        pass
    try:
        p, cov = curve_fit(_gauss1, c, counts, p0=[counts.max(), med, rs], sigma=w,
                           absolute_sigma=True, maxfev=5000)
        err = np.sqrt(np.clip(np.diag(cov), 0, None))
        chi2, ndf = _chi2(counts, _gauss1(c, *p), 3)
        out.update(model="Gaussian", params=tuple(p), mean=float(p[1]), sigma_core=float(abs(p[2])),
                   mean_err=float(err[1]), sigma_core_err=float(err[2]), chi2=chi2, ndf=ndf)
    except (RuntimeError, ValueError):
        pass
    return out


def draw_residual_fit(ax, f, unit="mm"):
    """Draw the fit from fit_residual_peak on ax and return a text summary."""
    xs = np.linspace(f["edges"][0], f["edges"][-1], 400)
    if f["model"] == "double Gaussian":
        a1, mu, s1, a2, s2 = f["params"]
        ax.plot(xs, _double_gauss(xs, *f["params"]), "r-", lw=1.4, label="double Gaussian")
        ax.plot(xs, _gauss1(xs, a1, mu, s1), "r--", lw=0.8, label="core")
        ax.plot(xs, _gauss1(xs, a2, mu, s2), "r:", lw=0.8, label="tail")
        return (f"fit μ {mu:+.3f} ± {f['mean_err']:.3f} {unit}\n"
                f"σ core {s1:.3f} ± {f['sigma_core_err']:.3f} {unit}\n"
                f"σ tail {s2:.3f} ± {f['sigma_tail_err']:.3f} {unit}\n"
                f"core fraction {f['core_fraction']:.0%}\nχ²/ndf {f['chi2']:.1f} / {f['ndf']}")
    if f["model"] == "Gaussian":
        ax.plot(xs, _gauss1(xs, *f["params"]), "r-", lw=1.4, label="Gaussian (double failed)")
        return (f"fit μ {f['mean']:+.3f} ± {f['mean_err']:.3f} {unit}\n"
                f"σ {f['sigma_core']:.3f} ± {f['sigma_core_err']:.3f} {unit}\n"
                f"χ²/ndf {f['chi2']:.1f} / {f['ndf']}\n(double Gaussian failed)")
    return "(no fit: median used)"


def residual_means(residuals, prev_params=None):
    """
    Double-Gaussian mean of every tracker/plane residual histogram, shape (n_trackers, 2).
    prev_params: optional dict {(t, p): params} from the previous iteration, used as
    starting values so each fit converges in a few steps. Returns (means, params).
    """
    means = np.zeros(residuals.shape[1:])
    params = {}
    for t in range(residuals.shape[1]):
        for p in range(residuals.shape[2]):
            p0 = None if prev_params is None else prev_params.get((t, p))
            fit = fit_double_gaussian(residuals[:, t, p], p0=p0)
            means[t, p] = fit["mean"]
            params[(t, p)] = fit["params"]
    return means, params


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------

def align_trackers(positions, step=STEP, max_iter=MAX_ITER, tol=TOLERANCE, kind=RESIDUAL_KIND,
                   verbose=True):
    """
    positions: (n_events, n_trackers, 2) measured hit positions in mm
               (from residual.tracker_positions, good events only).
    Returns (shifts, history):
      shifts  (n_trackers, 2) mm, to be ADDED to measured positions; [..., 0] = y, [..., 1] = x
      history dict with 'means' and 'shifts', each (n_iterations + 1, n_trackers, 2)
    """
    shifts = np.zeros(positions.shape[1:])
    hist_means, hist_shifts = [], []
    params = None

    for it in range(max_iter + 1):
        res = residuals_from_positions(positions, kind, shifts)
        means, params = residual_means(res, params)
        hist_means.append(means.copy())
        hist_shifts.append(shifts.copy())

        worst = np.abs(means).max()
        if verbose and (it % 10 == 0 or worst < tol):
            print(f"iteration {it:3d}: max |mean residual| = {worst * 1000:.2f} µm")
        if worst < tol or it == max_iter:
            break
        shifts -= step * means

    history = {"means": np.array(hist_means), "shifts": np.array(hist_shifts)}
    if verbose:
        print_shifts(shifts)
    return shifts, history


def print_shifts(shifts):
    print(f"{'tracker':>7} {'z':>7} {'x shift [mm]':>13} {'y shift [mm]':>13}")
    for t_idx, t in enumerate(TRACKER_IDS):
        print(f"{t:>7} {TRACKER_Z[t_idx]:>7.1f} {shifts[t_idx, X_PLANE]:>13.4f} {shifts[t_idx, Y_PLANE]:>13.4f}")


def save_shifts(shifts, path="plots/alignment_shifts.txt"):
    with open(path, "w") as f:
        f.write("# tracker  z  x_shift_mm  y_shift_mm   (add to measured positions)\n")
        for t_idx, t in enumerate(TRACKER_IDS):
            f.write(f"{t} {TRACKER_Z[t_idx]} {shifts[t_idx, X_PLANE]:.6f} {shifts[t_idx, Y_PLANE]:.6f}\n")
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def save_shifted_residuals_png(positions, shifts, path="plots/shifted_residuals.png",
                               kind=RESIDUAL_KIND, n_bins=N_BINS):
    """
    One PNG per tracker: x and y residuals after applying the alignment shifts (filled, with a
    double-Gaussian fit), with the residuals before alignment drawn as a grey outline.
    """
    before = residuals_from_positions(positions, kind)
    after = residuals_from_positions(positions, kind, shifts)
    with PngPages(path) as pages:
        for t_idx, t in enumerate(TRACKER_IDS):
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
            for ax, plane in zip(axes, (X_PLANE, Y_PLANE)):
                rb, ra = before[:, t_idx, plane], after[:, t_idx, plane]
                lo_b, hi_b = _hist_range(rb)
                lo_a, hi_a = _hist_range(ra)
                rng = (min(lo_a, lo_b), max(hi_a, hi_b))
                fa = fit_residual_peak(ra, n_bins, rng)
                cb, _ = np.histogram(rb, bins=fa["edges"])
                ax.stairs(cb, fa["edges"], color="grey", lw=1.2, label="before")
                ax.stairs(fa["counts"], fa["edges"], fill=True, alpha=0.6, label="after shift")
                text = (f"entries {len(ra)}\nshift {shifts[t_idx, plane] * 1000:+.1f} µm\n"
                        f"mean before {np.median(rb) * 1000:+.1f} µm\n" + draw_residual_fit(ax, fa))
                ax.text(0.03, 0.95, text, transform=ax.transAxes, ha="left", va="top", fontsize=8,
                        bbox=dict(boxstyle="round", fc="white", alpha=0.8))
                ax.legend(loc="upper right", fontsize=7)

                name = PLANE_NAMES[plane]
                ax.set_title(f"Tracker {t} ({name}, z = {TRACKER_Z[t_idx]})")
                ax.set_xlabel(f"{name}$_{{measured}}$ − {name}$_{{fit}}$ [mm]")
                ax.set_ylabel("Events")
            fig.suptitle(f"{kind.capitalize()} residuals after alignment")
            fig.tight_layout()
            pages.savefig(fig, f"tracker_{t}")
            plt.close(fig)


def save_convergence_png(history, path="plots/alignment_convergence.png"):
    """Mean residual and accumulated shift of every tracker vs iteration."""
    with PngPages(path) as pages:
        for key, ylabel, title in (("means", "mean residual [µm]", "Mean residual vs iteration"),
                                   ("shifts", "accumulated shift [µm]", "Tracker shift vs iteration")):
            data = history[key] * 1000
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=False)
            for ax, plane in zip(axes, (X_PLANE, Y_PLANE)):
                for t_idx, t in enumerate(TRACKER_IDS):
                    ax.plot(data[:, t_idx, plane], label=f"tracker {t}")
                ax.axhline(0, color="k", lw=0.5)
                ax.set_title(f"{title} ({PLANE_NAMES[plane]})")
                ax.set_xlabel("iteration")
                ax.set_ylabel(ylabel)
                ax.legend(fontsize=8)
            fig.tight_layout()
            pages.savefig(fig, key)
            plt.close(fig)
