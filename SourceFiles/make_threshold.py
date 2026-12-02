"""
Per-strip dynamic threshold from a pedestal run, written as a CSV table.

    threshold = mean + SIGMA_MULT * sigma     of the peak ADC (max over adc0..adc14)

Same definition as pedestal_processing() in reconstruction.py (sigma is the sample
standard deviation, like statistics.stdev), but the file is read in chunks so large
pedestal files do not have to fit in memory.

usage:
    python3 make_threshold_csv.py <pedestal.root> [output.csv] [--det 5] [--sigma 5.0]
"""
import argparse
import csv

import awkward as ak
import numpy as np
import uproot

N_TIME_BINS = 15
MAX_STRIP = 4096           # upper bound on strip numbers, only sizes the accumulators


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pedestal_root")
    parser.add_argument("output_csv", nargs="?", default="dynamic_threshold.csv")
    parser.add_argument("--det", type=int, default=5)
    parser.add_argument("--sigma", type=float, default=5.0)
    parser.add_argument("--step", default="100 MB", help="chunk size for reading")
    args = parser.parse_args()

    adc_branches = [f"adc{i}" for i in range(N_TIME_BINS)]
    n = np.zeros(MAX_STRIP, dtype=np.int64)
    s1 = np.zeros(MAX_STRIP)
    s2 = np.zeros(MAX_STRIP)

    tree = uproot.open(args.pedestal_root)["THit"]
    n_events = 0
    for chunk in tree.iterate(["strip", "detID"] + adc_branches, step_size=args.step):
        n_events += len(chunk)
        peak = chunk["adc0"]
        for b in adc_branches[1:]:
            peak = np.maximum(peak, chunk[b])

        mask = chunk["detID"] == args.det
        strips = ak.to_numpy(ak.flatten(chunk["strip"][mask])).astype(np.int64)
        peaks = ak.to_numpy(ak.flatten(peak[mask])).astype(np.float64)

        n += np.bincount(strips, minlength=MAX_STRIP)
        s1 += np.bincount(strips, weights=peaks, minlength=MAX_STRIP)
        s2 += np.bincount(strips, weights=peaks ** 2, minlength=MAX_STRIP)
        print(f"\r{n_events} events read", end="", flush=True)
    print()

    written = 0
    with open(args.output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["strip", "n_events", "mean", "sigma", "threshold"])
        for strip in np.flatnonzero(n >= 2):
            mean = s1[strip] / n[strip]
            var = (s2[strip] - n[strip] * mean ** 2) / (n[strip] - 1)
            sigma = np.sqrt(max(var, 0.0))
            writer.writerow([strip, n[strip], f"{mean:.3f}", f"{sigma:.3f}",
                             f"{mean + args.sigma * sigma:.3f}"])
            written += 1

    print(f"detID {args.det}: {written} strips written to {args.output_csv}")
    few = np.flatnonzero((n > 0) & (n < 30))
    if few.size:
        print(f"warning: {few.size} strips have fewer than 30 entries, their sigma is unreliable")


if __name__ == "__main__":
    main()
