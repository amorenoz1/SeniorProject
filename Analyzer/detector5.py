"""
Detector 5 analysis on top of det5_reconstruction.py (which holds the configuration:
mapping, flips, direction, clustering and the per-side hit reconstruction).

Four regions, each from its own pair of planes (the left edge, APVs 8-10, reads ur and dr;
the right edge, APVs 12-14, reads ul and dl):
    left: ur x dr     right: ul x dl     top: ur x ul     bottom: dr x dl

Plots:
    reconstruction png + hit maps     all events with a detector-5 hit
    multiplicities                    all detector-5 clusters, per plane
    charges (Landau) + correlations   the two clusters that make each hit, per plane / per region
    track comparison                  hits in events with a good tracker track: does detector 5
                                      see the particle where the track crosses it? per region
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plotting import PngPages, save_png
from matplotlib.colors import LogNorm

import det5_reconstruction as R
from reconstruction import _plot_charge_hist, N_STRIPS, X_PLANE, Y_PLANE
from residual import TRACKER_Z
from shifting import fit_double_gaussian, _double_gauss, _hist_range, fit_residual_peak, draw_residual_fit

DET5_Z = 41.1               # cm: z of detector 5 (26.6 + 14.5 from tracker 1; tracker z in cm, positions in mm)
REGIONS = R.REGIONS                  # {"left": (0, 1), "right": (2, 3), "top": (0, 2), "bottom": (1, 3)}
PLANES = R.PLANES                    # ur, dr, ul, dl


# ---------------------------------------------------------------------------
# Per-file analysis
# ---------------------------------------------------------------------------

def analyze(df):
    """
    Detector 5 for every event of an awkward array (as returned by data_processing).
    Returns per region: event index, hit x, y (centred mm), charge of the two clusters
    (q_a, q_b for the region's planes a, b); plus cluster multiplicity counts per plane.
    """
    s = R.det5_strips(df)
    c = R.make_clusters(s)
    centroid, charge = R.best_good_clusters(c, s["n_events"])
    out = {"n_events": s["n_events"], "evtID": s["evtID"]}
    for region, (a, b) in REGIONS.items():
        idx, x, y = R.intersect_pair(centroid, charge, a, b)
        out[region] = dict(event=idx, x=x, y=y, q_a=charge[idx, a], q_b=charge[idx, b])
    mult = np.zeros((4, N_STRIPS + 1), dtype=np.int64)
    for p in range(4):
        m = c["mult"][c["p"] == p]
        mult[p] = np.bincount(np.minimum(m, N_STRIPS), minlength=N_STRIPS + 1)
    out["multiplicity"] = mult
    out["sizes"] = c["mult"][(c["mult"] >= R.GOOD_MULT_MIN) & (c["mult"] <= R.GOOD_MULT_MAX)]
    return out


def attach_rows(result, good_events, row_offset):
    """
    For each hit, the row of its event among all good events of all files (-1 if the event
    is not a tracker good event). Used to match hits to tracks after track finding.
    """
    good_events = np.asarray(good_events)
    for side in REGIONS:
        ev = result[side]["event"]
        pos = np.searchsorted(good_events, ev)
        found = (pos < len(good_events)) & (good_events[np.minimum(pos, len(good_events) - 1)] == ev)
        result[side]["row"] = np.where(found, pos + row_offset, -1)
    return result


def combine(results):
    """Join the per-file results: one dict of arrays per side, plus summed multiplicities and sizes."""
    out = {}
    for side in REGIONS:
        out[side] = {k: np.concatenate([r[side][k] for r in results]) for k in results[0][side]}
    out["multiplicity"] = sum(r["multiplicity"] for r in results)
    out["sizes"] = np.concatenate([r["sizes"] for r in results])
    return out


# ---------------------------------------------------------------------------
# Tracks
# ---------------------------------------------------------------------------

CYL_RADIUS = 130.0          # mm, the half cylinder curves along y
Z_OFF_SIGN = +1             # the surface curves in the +z direction (downstream): z = DET5_Z + z_off
MIN_CORRELATION = 0.8       # a region is compared with the tracks only if |r| is above this in x and in y


def curved_y(y_arc, r=CYL_RADIUS):
    """
    Half cylinder curving along y. The measured y is a distance along the curved surface:
        y' = r sin(y / r)                 projected y (mm)
        z_off = r - sqrt(r^2 - y'^2)      how far the surface is from the ZZ plane at that y (mm)
    """
    y_proj = r * np.sin(y_arc / r)
    z_off = r - np.sqrt(np.maximum(r ** 2 - y_proj ** 2, 0.0))
    return y_proj, z_off


def track_prediction(tracker_pos, shifts, z=DET5_Z):
    """
    Straight line through the 4 aligned trackers, evaluated at z (a number or one z per track).
    tracker_pos (n, 4, 2) [y, x] -> (n, 2) [y, x].
    """
    A = np.column_stack([np.ones(len(TRACKER_Z)), TRACKER_Z])
    coef = np.einsum("kj,njp->nkp", np.linalg.pinv(A), tracker_pos + shifts[None])   # (n, [offset, slope], plane)
    z = np.broadcast_to(np.asarray(z, dtype=float), (len(coef),))
    return coef[:, 0, :] + coef[:, 1, :] * z[:, None]


def match_tracks(det5, track_pos, good_tracks, shifts):
    """
    Per region, the hits whose event has a good tracker track, with the half-cylinder geometry:
    detector-5 y becomes y' = r sin(y/r) and the hit sits at z = DET5_Z + z_off (curving towards +z;
    z_off converted from mm to cm, the unit of the z positions), where the track is evaluated. Only events that follow the track in BOTH x and y are kept (3-sigma around the
    fitted trend in each), so x and y use the same events; a region is kept only if it correlates
    with the tracks (|r| > MIN_CORRELATION in x and in y).
    Returns {region: dict(x, y, z, px, py, n_all, r_x, r_y, used)}.
    """
    out = {}
    for side in REGIONS:
        d = det5[side]
        ok = (d["row"] >= 0)
        ok[ok] = good_tracks[d["row"][ok]]
        y_proj, z_off = curved_y(d["y"][ok])
        z = DET5_Z + Z_OFF_SIGN * z_off / 10.0          # z in cm, z_off in mm
        pred = track_prediction(track_pos[d["row"][ok]], shifts, z)
        x, y, px, py = d["x"][ok], y_proj, pred[:, X_PLANE], pred[:, Y_PLANE]
        n_all = len(x)
        _, _, r_x, _, mx = robust_line(px, x)
        _, _, r_y, _, my = robust_line(py, y)
        used = n_all >= 5 and abs(r_x) > MIN_CORRELATION and abs(r_y) > MIN_CORRELATION
        keep = (mx & my) if used else np.zeros(n_all, bool)
        out[side] = dict(x=x[keep], y=y[keep], z=z[keep], px=px[keep], py=py[keep],
                         n_all=n_all, r_x=r_x, r_y=r_y, used=used)
    return out


def robust_line(a, b, n_iter=3):
    """Line fit b = slope * a + offset with 3-sigma outlier removal. Returns slope, offset, r, scatter, mask."""
    m = np.ones(len(a), bool)
    if len(a) < 5:
        return np.nan, np.nan, np.nan, np.nan, m
    for _ in range(n_iter):
        sl, ic = np.polyfit(a[m], b[m], 1)
        res = b - (sl * a + ic)
        s = 1.4826 * np.median(np.abs(res[m]))
        m = np.abs(res) < 3 * max(s, 1e-6)
    sl, ic = np.polyfit(a[m], b[m], 1)
    res = b - (sl * a + ic)
    return sl, ic, np.corrcoef(a[m], b[m])[0, 1], np.std(res[m]), m


def save_reconstruction_png(det5, path):
    x = np.concatenate([det5[s]["x"] for s in REGIONS])
    y = np.concatenate([det5[s]["y"] for s in REGIONS])
    R.save_figure(x, y, det5["sizes"], path)


def save_hitmap_png(det5, path, bin_mm=3.0):
    """Hit maps (centred mm): all hits, each region, and hits in events with / without a tracker good event."""
    H = R.HALF
    edges = np.linspace(-H, H, int(round(R.BOARD / bin_mm)) + 1)
    cat = lambda key, sel=None: np.concatenate([det5[s][key] if sel is None else det5[s][key][sel(s)]
                                                for s in REGIONS])
    tracked = lambda s: det5[s]["row"] >= 0
    untracked = lambda s: det5[s]["row"] < 0
    maps = [("all", "all hits", cat("x"), cat("y"))]
    maps += [(r, f"{r} region ({PLANES[a]} x {PLANES[b]})", det5[r]["x"], det5[r]["y"]) for r, (a, b) in REGIONS.items()]
    maps += [("tracker_good", "tracker good events", cat("x", tracked), cat("y", tracked)),
              ("no_tracker_good", "no tracker good event", cat("x", untracked), cat("y", untracked))]
    with PngPages(path) as pages:
        for tag, name, xs, ys in maps:
            h, _, _ = np.histogram2d(xs, ys, bins=[edges, edges])
            fig, ax = plt.subplots(figsize=(7, 6))
            mesh = ax.pcolormesh(edges, edges, np.ma.masked_equal(h.T, 0), cmap="viridis")
            fig.colorbar(mesh, ax=ax, label="Hits")
            ax.plot([-H, H], [-H, H], color="grey", lw=0.5, ls=":")      # region boundaries
            ax.plot([-H, H], [H, -H], color="grey", lw=0.5, ls=":")
            ax.set_title(f"Detector 5 hits, {name}  ({int(h.sum())})")
            ax.set_xlabel("x [mm]")
            ax.set_ylabel("y [mm]")
            ax.set_aspect("equal")
            pages.savefig(fig, tag)
            plt.close(fig)


def multiplicity_dicts(det5):
    """(all clusters, good clusters) as {plane name: counts} for save_multiplicity_png."""
    allc = {p: det5["multiplicity"][i] for i, p in enumerate(PLANES)}
    m = np.arange(N_STRIPS + 1)
    good = {p: np.where((m >= R.GOOD_MULT_MIN) & (m <= R.GOOD_MULT_MAX), c, 0) for p, c in allc.items()}
    return allc, good


def save_charge_png(det5, path):
    """Charge of the clusters that make the hits (any region), one panel per plane, Landau fits."""
    q = {p: [] for p in PLANES}
    for region, (a, b) in REGIONS.items():
        q[PLANES[a]].append(det5[region]["q_a"])
        q[PLANES[b]].append(det5[region]["q_b"])
    with PngPages(path) as pages:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
        for ax, p in zip(axes.flat, PLANES):
            _plot_charge_hist(ax, np.concatenate(q[p]))
            ax.set_title(f"Detector 5 plane {p}: cluster charge in hits")
            ax.set_xlabel("cluster charge [ADC]")
            ax.set_ylabel("Count")
        fig.tight_layout()
        pages.savefig(fig)
        plt.close(fig)


def save_charge_correlation_png(det5, path, n_bins=100):
    """Charge of the two clusters of each hit, one PNG per region."""
    with PngPages(path) as pages:
        for side, (up, down) in REGIONS.items():
            qa, qb = det5[side]["q_a"], det5[side]["q_b"]
            fig, ax = plt.subplots(figsize=(7, 6))
            if len(qa) < 2:
                ax.text(0.5, 0.5, "not enough hits", ha="center", transform=ax.transAxes)
            else:
                hi = np.percentile(np.concatenate([qa, qb]), 99.5)
                h, xe, ye = np.histogram2d(qa, qb, bins=n_bins, range=[[0, hi], [0, hi]])
                mesh = ax.pcolormesh(xe, ye, np.ma.masked_equal(h.T, 0), cmap="viridis", norm=LogNorm())
                fig.colorbar(mesh, ax=ax, label="Hits")
                ax.plot([0, hi], [0, hi], "r--", lw=1, label="equal charge")
                r = np.corrcoef(qa, qb)[0, 1]
                ax.text(0.03, 0.97, f"hits {len(qa)}\nPearson r = {r:.3f}", transform=ax.transAxes,
                        ha="left", va="top", fontsize=9, bbox=dict(boxstyle="round", fc="white", alpha=0.8))
                ax.legend(loc="lower right")
                ax.set_aspect("equal")
            ax.set_title(f"Detector 5 {side} region: charge correlation")
            ax.set_xlabel(f"{PLANES[up]} cluster charge [ADC]")
            ax.set_ylabel(f"{PLANES[down]} cluster charge [ADC]")
            pages.savefig(fig, side)
            plt.close(fig)


# ---------------------------------------------------------------------------
# Track-guided detector-5 hits (single strips included) and calibration
# ---------------------------------------------------------------------------

TRACK_WINDOW = (6.0, 3.0)   # mm (x, y): a detector-5 hit is matched to the track if within this after the shift.
                            # Wider in x because, with a shift only, the x residual is about +-4 mm wide.
TRACK_MIN_MULT = 2          # clusters of 2 strips and up (up to GOOD_MULT_MAX); single strips are not used


def track_clusters(df, good_events, row_offset):
    """
    All detector-5 clusters (TRACK_MIN_MULT to GOOD_MULT_MAX strips) of the tracker good events of
    one file, with the row of their event among the good events of all files.
    """
    ev = np.asarray(good_events, dtype=np.int64)
    s = R.det5_strips(df[ev])
    c = R.make_clusters(s)
    keep = (c["mult"] >= TRACK_MIN_MULT) & (c["mult"] <= R.GOOD_MULT_MAX) & (c["charge"] > 0)
    return dict(row=c["e"][keep] + row_offset, p=c["p"][keep], cen=c["centroid"][keep],
                q=c["charge"][keep], mult=c["mult"][keep])


def concat_clusters(parts):
    return {k: np.concatenate([c[k] for c in parts]) for k in parts[0]}


def calibration(matched, fallback=None):
    """
    Detector-5 alignment per axis from matched hits of all regions together, shift only:
    measured + shift = predicted (shift = median of predicted - measured).
    Returns {"x": (1.0, shift), "y": (1.0, shift)}, or `fallback` when no region has enough
    usable hits (e.g. a run where detector 5 does not follow the tracks).
    """
    use = [d for d in matched.values() if len(d["x"]) >= 5 and d.get("used", True)]
    if not use:
        return fallback
    px = np.concatenate([d["px"] for d in use]); x = np.concatenate([d["x"] for d in use])
    py = np.concatenate([d["py"] for d in use]); y = np.concatenate([d["y"] for d in use])
    out = {}
    for name, a, b in (("x", px, x), ("y", py, y)):
        out[name] = (1.0, float(np.median(a - b)))
    return out


def estimate_shift(clusters, track_pos, good_tracks, shifts, bin_mm=1.0, refine_mm=3.0, min_peak=10):
    """
    Starting shift when no region correlates with the tracks: for every good track, every crossing
    pair of detector-5 clusters gives a candidate offset (predicted - measured). Real matches share
    one offset and pile up; accidental pairs spread out. The peak of the 2D histogram, refined with
    the median of the candidates within refine_mm, is returned as a calibration, or None when the
    peak has fewer than min_peak entries.
    """
    A = np.column_stack([np.ones(len(TRACKER_Z)), TRACKER_Z])
    coef = np.einsum("kj,njp->nkp", np.linalg.pinv(A), track_pos + shifts[None])
    order = np.argsort(clusters["row"], kind="stable")
    rows_sorted = clusters["row"][order]
    dxs, dys = [], []
    for row in np.flatnonzero(good_tracks):
        lo, hi = np.searchsorted(rows_sorted, [row, row + 1])
        if hi == lo:
            continue
        sl = order[lo:hi]
        p, cen = clusters["p"][sl], clusters["cen"][sl]
        for region, (a, b) in REGIONS.items():
            ia, ib = np.flatnonzero(p == a), np.flatnonzero(p == b)
            if len(ia) == 0 or len(ib) == 0:
                continue
            A_, B_ = np.meshgrid(ia, ib, indexing="ij")
            A_, B_ = A_.ravel(), B_.ravel()
            cg = np.full((len(A_), 4), np.nan); q = np.full((len(A_), 4), np.nan)
            cg[:, a], cg[:, b] = cen[A_], cen[B_]; q[:, a] = q[:, b] = 1.0
            idx, x, y_arc = R.intersect_pair(cg, q, a, b)
            if len(idx) == 0:
                continue
            y_proj, z_off = curved_y(y_arc)
            z = DET5_Z + Z_OFF_SIGN * z_off / 10.0
            pr = coef[row, 0, :] + coef[row, 1, :] * z[:, None]
            dxs.append(pr[:, X_PLANE] - x); dys.append(pr[:, Y_PLANE] - y_proj)
    if not dxs:
        return None
    dx, dy = np.concatenate(dxs), np.concatenate(dys)
    span = 2 * R.BOARD
    edges = np.arange(-span, span + bin_mm, bin_mm)
    h, xe, ye = np.histogram2d(dx, dy, bins=[edges, edges])
    i, j = np.unravel_index(np.argmax(h), h.shape)
    if h[i, j] < min_peak:
        return None
    cx, cy = 0.5 * (xe[i] + xe[i + 1]), 0.5 * (ye[j] + ye[j + 1])
    near = (np.abs(dx - cx) < refine_mm) & (np.abs(dy - cy) < refine_mm)
    return {"x": (1.0, float(np.median(dx[near]))), "y": (1.0, float(np.median(dy[near])))}


def apply_calibration(d, cal):
    """Calibrated detector-5 x and y' of a matched dict."""
    return cal["x"][0] * d["x"] + cal["x"][1], cal["y"][0] * d["y"] + cal["y"][1]


def track_guided_hits(clusters, track_pos, good_tracks, shifts, cal, window=TRACK_WINDOW):
    """
    For every good track: try every crossing pair of detector-5 clusters (any region), put the hit
    on the half cylinder (y' = r sin(y/r), z = DET5_Z + z_off), predict the track there, and keep
    the pair whose shifted position is closest to the prediction, if it is within the window
    in x and in y. The track itself is built from the 4 trackers only.
    Returns {region: dict(x, y, z, px, py, mult_a, mult_b, row, used)} with x and y' uncalibrated;
    row is the track's row in track_pos.
    """
    A = np.column_stack([np.ones(len(TRACKER_Z)), TRACKER_Z])
    coef = np.einsum("kj,njp->nkp", np.linalg.pinv(A), track_pos + shifts[None])
    order = np.argsort(clusters["row"], kind="stable")
    rows_sorted = clusters["row"][order]
    found = {r: {k: [] for k in ("x", "y", "z", "px", "py", "mult_a", "mult_b", "row")} for r in REGIONS}
    for row in np.flatnonzero(good_tracks):
        lo, hi = np.searchsorted(rows_sorted, [row, row + 1])
        if hi == lo:
            continue
        sl = order[lo:hi]
        p, cen, mult = clusters["p"][sl], clusters["cen"][sl], clusters["mult"][sl]
        best = None
        for region, (a, b) in REGIONS.items():
            ia, ib = np.flatnonzero(p == a), np.flatnonzero(p == b)
            if len(ia) == 0 or len(ib) == 0:
                continue
            A_, B_ = np.meshgrid(ia, ib, indexing="ij")
            A_, B_ = A_.ravel(), B_.ravel()
            cg = np.full((len(A_), 4), np.nan); q = np.full((len(A_), 4), np.nan)
            cg[:, a], cg[:, b] = cen[A_], cen[B_]; q[:, a] = q[:, b] = 1.0
            idx, x, y_arc = R.intersect_pair(cg, q, a, b)
            if len(idx) == 0:
                continue
            y_proj, z_off = curved_y(y_arc)
            z = DET5_Z + Z_OFF_SIGN * z_off / 10.0
            pr = coef[row, 0, :] + coef[row, 1, :] * z[:, None]
            dx = cal["x"][0] * x + cal["x"][1] - pr[:, X_PLANE]
            dy = cal["y"][0] * y_proj + cal["y"][1] - pr[:, Y_PLANE]
            dist = np.hypot(dx, dy)
            k = np.argmin(dist)
            if abs(dx[k]) < window[0] and abs(dy[k]) < window[1] and (best is None or dist[k] < best[0]):
                best = (dist[k], region, x[k], y_proj[k], z[k], pr[k, X_PLANE], pr[k, Y_PLANE],
                        mult[A_[idx[k]]], mult[B_[idx[k]]], row)
        if best is not None:
            f = found[best[1]]
            for key, val in zip(("x", "y", "z", "px", "py", "mult_a", "mult_b", "row"), best[2:]):
                f[key].append(val)
    out = {}
    for region, f in found.items():
        d = {k: np.asarray(v, dtype=np.int64 if k == "row" else float) for k, v in f.items()}
        d["used"] = len(d["x"]) >= 5
        out[region] = d
    return out


def print_track_summary(matched, cal):
    print(f"Detector 5 against the tracks (track-guided hits, clusters of {TRACK_MIN_MULT}-{R.GOOD_MULT_MAX:.0f} strips, "
          f"window x {TRACK_WINDOW[0]} mm, y {TRACK_WINDOW[1]} mm):")
    print(f"  shift: x {cal['x'][1]:+.2f} mm, y {cal['y'][1]:+.2f} mm")
    for region, d in matched.items():
        n = len(d["x"])
        if n == 0:
            print(f"  {region:<6}: no matched hits")
            continue
        xc, yc = apply_calibration(d, cal)
        singles = np.sum((d["mult_a"] == 1) | (d["mult_b"] == 1))
        print(f"  {region:<6}: {n} matched hits ({singles} use a single-strip cluster) | spread after the shift "
              f"x {np.std(xc - d['px']):.2f} mm, y {np.std(yc - d['py']):.2f} mm")


# ---------------------------------------------------------------------------
# Peak fit for the detector-5 residuals
# ---------------------------------------------------------------------------

def fit_peak(res, hist_range=None):
    """Double-Gaussian fit (single-Gaussian fallback), shared with the tracker residual plots."""
    return fit_residual_peak(res, None, hist_range)


# ---------------------------------------------------------------------------
# Track uncertainty at detector 5 and the quadrature correction
# ---------------------------------------------------------------------------

def tracker_resolution(positions, shifts):
    """
    Intrinsic resolution of every tracker, from the exclusive residuals of the aligned good tracks.
    The exclusive residual of tracker i is its hit minus the line through the other 3, so
        sigma_excl,i^2 = sigma_i^2 + sum_j w_ij^2 sigma_j^2      (w = exclusive fit weights, w_ii = 0)
    With 4 trackers and a 2-parameter line these 4 equations are not independent, so they cannot
    be solved for 4 different sigmas. Each tracker is therefore taken to be about as good as the
    others (sigma_j ~ sigma_i): sigma_i = sigma_excl,i / sqrt(1 + sum_j w_ij^2).
    sigma_excl is the core sigma of the double-Gaussian fit, with its fit uncertainty.
    Returns (sigma, sigma_excl, sigma_err), each (n_trackers, 2) in mm, [..., 0] = y, [..., 1] = x;
    sigma_err is the uncertainty of sigma from the fit.
    """
    from residual import residuals_from_positions, _exclusive_weights
    ex = residuals_from_positions(positions, "exclusive", shifts)
    fits = [[fit_residual_peak(ex[:, t, p]) for p in range(ex.shape[2])] for t in range(ex.shape[1])]
    sig_ex = np.array([[f["sigma_core"] for f in row] for row in fits])
    err_ex = np.array([[f["sigma_core_err"] for f in row] for row in fits])
    w = _exclusive_weights(TRACKER_Z)
    k = np.sqrt(1.0 + (w ** 2).sum(axis=1))[:, None]
    return sig_ex / k, sig_ex, err_ex / k


def prediction_weights(z=DET5_Z):
    """g with prediction(z) = sum_j g_j pos_j for the straight-line fit through the 4 trackers."""
    A = np.column_stack([np.ones(len(TRACKER_Z)), TRACKER_Z])
    return np.array([1.0, z]) @ np.linalg.pinv(A)


def track_resolution(sigma_trackers, z=DET5_Z, sigma_err=None):
    """
    Uncertainty of the track prediction at z (cm): the predicted position is sum_j g_j * pos_j
    (straight line through the 4 trackers), so sigma_track^2 = sum_j g_j^2 sigma_j^2.
    With sigma_err (uncertainty of every sigma_j) the error of sigma_track is propagated:
        d sigma_track = sqrt(sum_j (g_j^2 sigma_j / sigma_track)^2 d sigma_j^2).
    Returns {"x": sigma, "y": sigma, "x_err": err, "y_err": err} in mm.
    """
    g2 = prediction_weights(z)[:, None] ** 2
    s = np.sqrt((g2 * sigma_trackers ** 2).sum(axis=0))
    out = {"y": float(s[Y_PLANE]), "x": float(s[X_PLANE]), "y_err": np.nan, "x_err": np.nan}
    if sigma_err is not None:
        e = np.sqrt(((g2 * sigma_trackers / s) ** 2 * sigma_err ** 2).sum(axis=0))
        out.update(y_err=float(e[Y_PLANE]), x_err=float(e[X_PLANE]))
    return out


def per_event_track_uncertainty(positions, shifts, z=DET5_Z):
    """
    Cross-check of the track uncertainty, track by track: fit the line through the 4 aligned hits,
    estimate the hit error from that track's own scatter, s^2 = sum(residual^2) / (4 - 2), and
    propagate it to the prediction at z: sigma_pred = s * sqrt(sum_j g_j^2).
    Returns (n_tracks, 2) in mm, [..., 0] = y, [..., 1] = x.
    With only 2 degrees of freedom per track s scatters a lot; tracks with one badly measured hit
    (the tails of the residual plots) get a large s, which pulls the mean of the distribution up.
    """
    from residual import residuals_from_positions
    r = residuals_from_positions(positions, "inclusive", shifts)
    s = np.sqrt((r ** 2).sum(axis=1) / (len(TRACKER_Z) - 2))
    return s * np.sqrt((prediction_weights(z) ** 2).sum())


def save_track_uncertainty_png(positions, shifts, sigma_track, path):
    """Histogram of the per-event track uncertainty at detector 5, x and y, with the used value."""
    sp = per_event_track_uncertainty(positions, shifts) * 1000
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (p, name) in zip(axes, ((X_PLANE, "x"), (Y_PLANE, "y"))):
        v = sp[:, p]
        hi = np.percentile(v, 99)
        ax.hist(v, bins=80, range=(0, hi), color="#2a6fdb", alpha=0.7, label=f"tracks ({len(v)})")
        for val, style, lab in ((np.median(v), "k--", "median"), (v.mean(), "k:", "mean"),
                                (sigma_track[name] * 1000, "r-", "used: from tracker resolutions")):
            ax.axvline(val, color=style[0], ls=style[1:], lw=1.5, label=f"{lab} {val:.0f} µm")
        ax.set_xlabel(f"per-track uncertainty of the prediction at detector 5, {name} [µm]")
        ax.set_ylabel("Tracks")
        ax.set_title(f"Track uncertainty at detector 5 (z {DET5_Z} cm), {name}")
        ax.legend(fontsize=8)
    fig.suptitle("Per-track line fits: hit error from the track's own scatter (2 degrees of freedom), "
                 "propagated to detector 5", fontsize=10)
    fig.tight_layout()
    save_png(fig, path)


def detector5_resolution_err(sigma_residual, sigma_track, err_residual, err_track):
    """Uncertainty of sqrt(sigma_residual^2 - sigma_track^2) from the two input uncertainties."""
    sd = detector5_resolution(sigma_residual, sigma_track)
    if not np.isfinite(sd) or sd == 0:
        return float("nan")
    e_r = 0.0 if not np.isfinite(err_residual) else err_residual
    e_t = 0.0 if not np.isfinite(err_track) else err_track
    return float(np.hypot(sigma_residual * e_r, sigma_track * e_t) / sd)


def detector5_resolution(sigma_residual, sigma_track):
    """sigma_det5 = sqrt(sigma_residual^2 - sigma_track^2) (NaN if the track is wider than the residual)."""
    d = sigma_residual ** 2 - sigma_track ** 2
    return float(np.sqrt(d)) if d > 0 else float("nan")


def print_resolution_summary(sigma_trackers, sigma_excl, sigma_track, sigma_err=None):
    print("  tracker resolution (exclusive residual core -> intrinsic, assuming the other trackers are about as good):")
    e = sigma_err if sigma_err is not None else np.full_like(sigma_trackers, np.nan)
    for i, t in enumerate(TRACKER_Z):
        print(f"    tracker {i} (z {t:5.1f} cm): x {sigma_excl[i, X_PLANE]*1000:4.0f} -> {sigma_trackers[i, X_PLANE]*1000:4.0f}"
              f" ± {e[i, X_PLANE]*1000:.1f} µm, y {sigma_excl[i, Y_PLANE]*1000:4.0f} -> {sigma_trackers[i, Y_PLANE]*1000:4.0f}"
              f" ± {e[i, Y_PLANE]*1000:.1f} µm")
    print(f"  track uncertainty at detector 5 (z {DET5_Z} cm): x {sigma_track['x']*1000:.1f} ± {sigma_track.get('x_err', np.nan)*1000:.1f} µm, "
          f"y {sigma_track['y']*1000:.1f} ± {sigma_track.get('y_err', np.nan)*1000:.1f} µm")


# ---------------------------------------------------------------------------
# Track comparison plots
# ---------------------------------------------------------------------------

def save_track_correlation_png(matched, cal, path):
    """
    Does detector 5 see the particle where the tracker track crosses it? One PNG per region with
    matched hits, detector 5 shifted (no scale). Top row: predicted (horizontal) vs measured;
    dashed line = measured equals predicted. Bottom row: measured - predicted; dashed line at 0.
    """
    with PngPages(path) as pages:
        for region, d in matched.items():
            if len(d["x"]) < 5:
                continue
            xc, yc = apply_calibration(d, cal)
            singles = int(np.sum((d["mult_a"] == 1) | (d["mult_b"] == 1)))
            fig, axes = plt.subplots(2, 2, figsize=(12, 9.5), gridspec_kw={"height_ratios": [3, 2]})
            fig.suptitle(f"Detector 5, {region} region: {len(d['x'])} track-guided hits "
                         f"({singles} with a single-strip cluster), the same events in x and y\n"
                         f"detector 5 shifted by x {cal['x'][1]:+.2f} mm, y {cal['y'][1]:+.2f} mm (no scale)", fontsize=10)
            for col, (name, a, b, bc) in enumerate((("x", d["px"], d["x"], xc), ("y", d["py"], d["y"], yc))):
                ax, axr = axes[0, col], axes[1, col]
                b_shift = bc                                         # shifted
                sl, ic = np.polyfit(a, b_shift, 1)
                r = np.corrcoef(a, b_shift)[0, 1]
                lo, hi = min(a.min(), b_shift.min()), max(a.max(), b_shift.max())
                pad = 0.1 * (hi - lo) + 1
                lo, hi = lo - pad, hi + pad
                ax.scatter(a, b_shift, s=6, c="C0", label=f"hits ({len(a)})")
                ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="measured = predicted")
                xs = np.linspace(lo, hi, 10)
                ax.plot(xs, sl * xs + ic, "r-", lw=1, label=f"fitted trend: slope {sl:.2f}")
                ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
                ax.text(0.98, 0.03, f"correlation r = {r:+.2f}", transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=9, bbox=dict(boxstyle="round", fc="white", alpha=0.85))
                ax.legend(fontsize=8, loc="upper left")
                lab = "x" if name == "x" else "y'"
                ax.set_title(f"{name}: measured (shifted) vs predicted")
                ax.set_xlabel(f"predicted by the track at the hit's z: {name} [mm]")
                ax.set_ylabel(f"measured by detector 5: {lab} [mm]")

                diff = bc - a
                axr.scatter(a, diff, s=6, c="C0")
                axr.axhline(0, color="k", ls="--", lw=1.2, label="measured = predicted")
                axr.set_xlim(lo, hi)
                axr.text(0.98, 0.04, f"mean {diff.mean():+.2f} mm, spread {diff.std():.2f} mm",
                         transform=axr.transAxes, ha="right", va="bottom", fontsize=9,
                         bbox=dict(boxstyle="round", fc="white", alpha=0.85))
                axr.legend(fontsize=8, loc="upper left")
                axr.set_title(f"{name}: measured − predicted (shifted)")
                axr.set_xlabel(f"predicted by the track: {name} [mm]")
                axr.set_ylabel(f"measured − predicted [mm]")
            fig.tight_layout(rect=(0, 0, 1, 0.93))
            pages.savefig(fig, region)
            plt.close(fig)


def hit_residuals(matched, cal):
    """Measured (shifted) - predicted of every track-guided hit, all regions: {"x": array, "y": array}."""
    use = [d for d in matched.values() if len(d["x"]) > 0]
    if not use:
        return {"x": np.array([]), "y": np.array([])}
    return {c: np.concatenate([d[c] + cal[c][1] - d["p" + c] for d in use]) for c in ("x", "y")}


def resolution_summary(matched, cal, sigma_track):
    """
    Detector-5 resolution from the track-guided hits: core sigma of the residual (double Gaussian,
    with its fit error) and sigma_det5 = sqrt(sigma_core^2 - sigma_track^2) with the propagated
    error. Returns {axis: dict(sigma_residual, error_residual, sigma_track, error_track, sigma_det5,
    error_det5, n, fit)}; axes with fewer than 10 hits are left out.
    """
    res = hit_residuals(matched, cal)
    out = {}
    for c in ("x", "y"):
        if len(res[c]) < 10:
            continue
        f = fit_peak(res[c])
        st, st_e = sigma_track[c], sigma_track.get(c + "_err", np.nan)
        sd = detector5_resolution(f["sigma_core"], st)
        out[c] = dict(sigma_residual=f["sigma_core"], error_residual=f["sigma_core_err"], sigma_track=st,
                      error_track=st_e, sigma_det5=sd,
                      error_det5=detector5_resolution_err(f["sigma_core"], st, f["sigma_core_err"], st_e),
                      n=len(res[c]), fit=f)
    return out


def save_residuals_png(matched, cal, path, sigma_track=None, title=None):
    """
    Measured - predicted of every track-guided hit, all regions together, detector 5 shifted (no scale).
    sigma_track: optional {"x", "y"} track uncertainty at detector 5 (track_resolution); the
    detector-5 resolution is then sqrt(sigma_core^2 - sigma_track^2) and is printed and returned.
    """
    result = {}
    use = [d for d in matched.values() if len(d["x"]) > 0]
    counts = ", ".join(f"{r} {len(d['x'])}" for r, d in matched.items() if len(d["x"]))
    with PngPages(path) as pages:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
        for ax, name in zip(axes, ("x", "y")):
            meas = np.concatenate([d[name] for d in use])
            pred = np.concatenate([d["p" + name] for d in use])
            if len(meas) < 10:
                ax.text(0.5, 0.5, "not enough hits", ha="center", transform=ax.transAxes)
                continue
            res = meas + cal[name][1] - pred
            f = fit_peak(res)
            ax.stairs(f["counts"], f["edges"], fill=True, alpha=0.6, label="hits")
            text = (f"hits {len(res)}\nshift {cal[name][1]:+.2f} mm\nmean {res.mean():+.2f} mm\n"
                    f"spread {res.std():.2f} mm\n" + draw_residual_fit(ax, f))
            result[name] = dict(sigma_residual=f["sigma_core"], error_residual=f["sigma_core_err"], n=len(res),
                                fit=f)
            if sigma_track is not None:
                st, st_e = sigma_track[name], sigma_track.get(name + "_err", np.nan)
                sd = detector5_resolution(f["sigma_core"], st)
                sd_e = detector5_resolution_err(f["sigma_core"], st, f["sigma_core_err"], st_e)
                result[name].update(sigma_track=st, error_track=st_e, sigma_det5=sd, error_det5=sd_e)
                text += (f"\n\nσ track at det 5 {st * 1000:.1f} ± {st_e * 1000:.1f} µm\n"
                         f"σ det 5 = √(σ core² − σ track²)\n         = {sd * 1000:.0f} ± {sd_e * 1000:.0f} µm")
            ax.text(0.03, 0.95, text, transform=ax.transAxes, ha="left", va="top", fontsize=8,
                    bbox=dict(boxstyle="round", fc="white", alpha=0.8))
            ax.legend(loc="upper right", fontsize=8)
            ax.set_title(f"Detector 5, all regions, {name}")
            ax.set_xlabel(f"measured − predicted: {name if name == 'x' else chr(121) + chr(39)} [mm]")
            ax.set_ylabel("Hits")
        fig.suptitle(title or f"Detector 5 residuals against the aligned tracker tracks, track-guided hits ({counts}), "
                              "shift only", fontsize=10)
        fig.tight_layout()
        pages.savefig(fig)
        plt.close(fig)
    for name, r in result.items():
        if "sigma_det5" in r:
            print(f"  detector 5 {name}: residual core {r['sigma_residual']*1000:.0f} ± {r['error_residual']*1000:.0f} µm, "
                  f"track {r['sigma_track']*1000:.1f} ± {r['error_track']*1000:.1f} µm"
                  f" -> detector 5 resolution {r['sigma_det5']*1000:.0f} ± {r['error_det5']*1000:.0f} µm ({r['n']} hits)")
    return result
