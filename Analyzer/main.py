"""
Tracker and detector 5 analysis.

Trackers: for each file, good events (trackers 0-3 and detector 5 active, good clusters on
both planes of every tracker), tracker reconstruction, cluster multiplicities and charges.
Then track finding (best straight-line cluster combination), residuals and the iterative
alignment.

Detector 5 (configuration in det5_reconstruction.py, left and right side independent): hit
reconstruction on every event in four regions (left, right, top, bottom), multiplicities,
charges, and the comparison with the aligned
tracker tracks. All plots go to plots/.
"""
import os

from data_processing import *
from reconstruction import (tracker_reconstruction, save_histograms_png,
                            cluster_multiplicities, good_cluster_multiplicities,
                            save_multiplicity_png, GOOD_MULT_RANGE,
                            leading_cluster_charges, save_charge_png,
                            save_charge_correlation_png)
from residual import residuals_from_positions, save_residuals_png, print_residual_summary
from shifting import align_trackers, save_shifts, save_shifted_residuals_png, save_convergence_png
import tracking
import detector5 as det5

PLOT_DIR = "plots"


def main():
    data_files = [f"RootFiles/data_cylloc_trackloc_500V_{i}_dataTree01.root" for i in range(5)]

    total_good = 0
    total_events = 0
    hists = None
    multiplicities = {t: 0 for t in sorted(trackers)}
    good_multiplicities = {t: 0 for t in sorted(trackers)}
    candidates = []
    charges = []
    det5_results = []
    det5_cl = []
    n_good_so_far = 0

    for i, fp in enumerate(data_files, start=1):
        good_events, df = data_processing(fp)
        total_good += len(good_events)
        total_events += len(df)
        print(f"processed file {i} good events {len(good_events)} / {len(df)}")

        h = tracker_reconstruction(df)   # all events, per-tracker good clusters
        hists = h if hists is None else hists + h

        candidates.append(tracking.tracker_candidates(df, good_events))
        charges.append(leading_cluster_charges(df, good_events))   # good clusters, good events

        # detector 5: every event; rows link hits in tracker good events to their track
        d5 = det5.analyze(df)
        det5.attach_rows(d5, good_events, n_good_so_far)
        det5_results.append(d5)
        det5_cl.append(det5.track_clusters(df, good_events, n_good_so_far))
        n_good_so_far += len(good_events)
        print("  detector 5 hits: " + ", ".join(f"{r} {len(d5[r]['x'])}" for r in det5.REGIONS))

        for t in multiplicities:
            multiplicities[t] = multiplicities[t] + cluster_multiplicities(df, t)
            good_multiplicities[t] = good_multiplicities[t] + good_cluster_multiplicities(df, t)

    print(f"good event amount: {total_good}/{total_events}")
    os.makedirs(PLOT_DIR, exist_ok=True)
    save_histograms_png(hists, os.path.join(PLOT_DIR, "tracker_reconstruction.png"))
    save_multiplicity_png(multiplicities, os.path.join(PLOT_DIR, "cluster_multiplicity.png"))
    save_multiplicity_png(good_multiplicities, os.path.join(PLOT_DIR, "good_cluster_multiplicity.png"),
                          m_range=GOOD_MULT_RANGE, title="good cluster multiplicity")

    charges = np.concatenate(charges)
    save_charge_png(charges, os.path.join(PLOT_DIR, "cluster_charge.png"))
    save_charge_correlation_png(charges, os.path.join(PLOT_DIR, "cluster_charge_correlation.png"))

    # track finding: best straight-line cluster combination, alternated with alignment
    print("\nTrack finding:")
    cand = tracking.concat_candidates(candidates)
    track_pos, chi2, _ = tracking.find_tracks_and_align(cand)
    good_tracks = tracking.good_track_mask(chi2)
    print(f"  tracks with fit RMS < {tracking.TRACK_MAX_RMS} mm in x and y: {good_tracks.sum()} / {len(good_tracks)}")
    positions = track_pos[good_tracks]
    residuals = residuals_from_positions(positions, "exclusive")
    print_residual_summary(residuals)
    save_residuals_png(residuals, os.path.join(PLOT_DIR, "residuals.png"))

    # iterative alignment
    shifts, history = align_trackers(positions)
    save_shifts(shifts, os.path.join(PLOT_DIR, "alignment_shifts.txt"))
    save_shifted_residuals_png(positions, shifts, os.path.join(PLOT_DIR, "shifted_residuals.png"))
    save_convergence_png(history, os.path.join(PLOT_DIR, "alignment_convergence.png"))

    # ---------------- detector 5 ----------------
    print("\nDetector 5:")
    d5 = det5.combine(det5_results)
    print("  hits: " + ", ".join(f"{r} {len(d5[r]['x'])}" for r in det5.REGIONS))
    det5.save_reconstruction_png(d5, os.path.join(PLOT_DIR, "det5_reconstruction.png"))
    det5.save_hitmap_png(d5, os.path.join(PLOT_DIR, "det5_hitmap.png"))
    allc, goodc = det5.multiplicity_dicts(d5)
    save_multiplicity_png(allc, os.path.join(PLOT_DIR, "det5_cluster_multiplicity.png"), label="Detector 5 plane")
    save_multiplicity_png(goodc, os.path.join(PLOT_DIR, "det5_good_cluster_multiplicity.png"),
                          m_range=(int(det5.R.GOOD_MULT_MIN), int(det5.R.GOOD_MULT_MAX)),
                          title="good cluster multiplicity", label="Detector 5 plane")
    det5.save_charge_png(d5, os.path.join(PLOT_DIR, "det5_cluster_charge.png"))
    det5.save_charge_correlation_png(d5, os.path.join(PLOT_DIR, "det5_charge_correlation.png"))

    # track comparison: first shift from the leading 2-10 strip clusters, then every good track
    # picks the detector-5 crossing pair (single strips included) closest to its prediction
    first = det5.match_tracks(d5, track_pos, good_tracks, shifts)
    clusters5 = det5.concat_clusters(det5_cl)
    cal = det5.calibration(first)
    if cal is None:
        print("  no detector 5 region follows the tracks with the leading clusters; "
              "estimating the shift from all cluster pairs")
        cal = det5.estimate_shift(clusters5, track_pos, good_tracks, shifts)
    if cal is None:
        print("  detector 5 could not be matched to the tracks in this run: track comparison skipped")
        return
    print(f"  starting shift: x {cal['x'][1]:+.2f} mm, y {cal['y'][1]:+.2f} mm")
    for _ in range(2):                                   # refine the shift with the track-guided hits
        matched = det5.track_guided_hits(clusters5, track_pos, good_tracks, shifts, cal)
        cal = det5.calibration(matched, fallback=cal)
    matched = det5.track_guided_hits(clusters5, track_pos, good_tracks, shifts, cal)
    det5.print_track_summary(matched, cal)
    det5.save_track_correlation_png(matched, cal, os.path.join(PLOT_DIR, "det5_track_correlation.png"))

    # detector-5 resolution: subtract the track uncertainty at detector 5 in quadrature
    sigma_trk, sigma_excl, sigma_err = det5.tracker_resolution(positions, shifts)
    sigma_track = det5.track_resolution(sigma_trk, sigma_err=sigma_err)
    det5.print_resolution_summary(sigma_trk, sigma_excl, sigma_track, sigma_err)
    det5.save_track_uncertainty_png(positions, shifts, sigma_track, os.path.join(PLOT_DIR, "det5_track_uncertainty.png"))
    det5.save_residuals_png(matched, cal, os.path.join(PLOT_DIR, "det5_residuals.png"), sigma_track)


if __name__ == "__main__":
    main()
