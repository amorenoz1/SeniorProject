"""
Good-event selection and event display (trackers and detector 5).

Good events: trackers 0, 1, 2, 3 and detector 5 all have at least one hit, and both
planes of every tracker have a good cluster (GOOD_MULT_RANGE strips). Displayed events:
good events that also have a detector-5 hit in any region (left, right, top, bottom)
(configuration in det5_reconstruction.py).

The script prints a cut flow, saves good_events_<file>.txt and display_events_<file>.txt
(event index and evtID), and draws three PNGs per event in plots/event_display_<file>/:
    trackers         raw strip vs peak ADC on every tracker plane
    detector 5 raw   raw strip vs peak ADC per APV
    detector 5 mapped  mapped strip along each edge, per side and plane, with the clusters
                       used for the hit marked

Usage:
    python event_display.py [root_file] [n_events] [first_event]
    n_events / first_event pick which displayed events are drawn (default 20 from 0);
    the full lists are always saved to the text files.
"""
import os
import sys
import numpy as np
import awkward as ak
import uproot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plotting import PngPages
from matplotlib.patches import Patch

from shared import *
from reconstruction import TRACKER_IDS, X_PLANE, Y_PLANE
from data_processing import good_event_mask
import det5_reconstruction as R

PLANE_COLORS = {"ur": "tab:red", "dr": "tab:blue", "ul": "tab:orange", "dl": "tab:green"}

LABEL_MAX = 20     # write strip numbers on the bars when a panel has at most this many hits


def get_good_events(df):
    """Apply the good-event criteria, print the cut flow, return (indices, evtIDs)."""
    n = len(df)
    active = np.ones(n, dtype=bool)
    for d in sorted(relevant_detectors):
        has = ak.to_numpy(ak.any(df["detID"] == d, axis=1))
        print(f"  detector {d} active: {has.sum():>7} / {n}")
        active &= has
    good = good_event_mask(df["strip"], df["detID"], df["planeID"])
    print(f"  all of {sorted(relevant_detectors)} active:     {active.sum():>7} / {n}  ({active.mean():.1%})")
    print(f"  + good clusters on all trackers: {good.sum():>7} / {n}  ({good.mean():.1%})")
    idx = np.flatnonzero(good)
    return idx, ak.to_numpy(df["evtID"])[idx]


def _event_page(pages, df, event):
    ev = df[event]
    strip = ak.to_numpy(ev["strip"]).astype(int)
    det = ak.to_numpy(ev["detID"]).astype(int)
    plane = ak.to_numpy(ev["planeID"]).astype(int)
    adc = np.stack([ak.to_numpy(ev[b]) for b in adc_branches]).max(axis=0).astype(float)

    fig, axes = plt.subplots(2, len(TRACKER_IDS), figsize=(16, 7))
    for col, t in enumerate(TRACKER_IDS):
        for row, (p, name) in enumerate(((X_PLANE, "x"), (Y_PLANE, "y"))):
            ax = axes[row, col]
            sel = (det == t) & (plane == p)
            s, q = strip[sel], adc[sel]
            ax.bar(s, q, width=0.8)
            if 0 < len(s) <= LABEL_MAX:
                for xi, yi in zip(s, q):
                    ax.text(xi, yi, str(xi), ha="center", va="bottom", fontsize=6, rotation=90)
            ax.margins(y=0.25)
            ax.set_xlim(-1, 128)
            ax.set_title(f"Tracker {t} {name} (plane {p})  hits {sel.sum()}", fontsize=9)
            ax.set_xlabel("raw strip", fontsize=8)
            ax.set_ylabel("peak ADC", fontsize=8)
            ax.tick_params(labelsize=7)
    fig.suptitle(f"Event {event} (evtID {int(ev['evtID'])})", fontsize=12)
    fig.tight_layout()
    pages.savefig(fig, f"{event}_trackers")
    plt.close(fig)


def _bars(ax, x, y, labels, color):
    ax.bar(x, y, width=1.0, color=color)
    if 0 < len(x) <= LABEL_MAX:
        for xi, yi, lab in zip(x, y, labels):
            ax.text(xi, yi, lab, ha="center", va="bottom", fontsize=5, rotation=90)
    ax.margins(y=0.25)


def _det5_raw_page(pages, df, event):
    ev = df[event]
    det = ak.to_numpy(ev["detID"]).astype(int)
    apv = ak.to_numpy(ev["apvID"]).astype(int)
    strip = ak.to_numpy(ev["strip"]).astype(int)
    adc = np.stack([ak.to_numpy(ev[b]) for b in adc_branches]).max(axis=0).astype(float)
    fig, axes = plt.subplots(2, 3, figsize=(16, 7))
    for row, apvs in enumerate(((8, 9, 10), (12, 13, 14))):
        for col, a in enumerate(apvs):
            ax = axes[row, col]
            sel = (det == R.DET5_ID) & (apv == a)
            _bars(ax, strip[sel], adc[sel], [str(v) for v in strip[sel]], "tab:purple")
            ax.set_xlim(-1, 128)
            flip = " (flipped)" if a in R.LEFT_FLIP_APVS + R.RIGHT_FLIP_APVS else ""
            ax.set_title(f"Detector 5 APV {a} ({'left' if row == 0 else 'right'}{flip})  hits {sel.sum()}", fontsize=9)
            ax.set_xlabel("raw strip", fontsize=8)
            ax.set_ylabel("peak ADC", fontsize=8)
            ax.tick_params(labelsize=7)
    fig.suptitle(f"Event {event} (evtID {int(ev['evtID'])}) — detector 5 RAW", fontsize=12)
    fig.tight_layout()
    pages.savefig(fig, f"{event}_det5_raw")
    plt.close(fig)


def _det5_mapped_page(pages, df, event):
    sub = df[[event]]
    s = R.det5_strips(sub)
    c = R.make_clusters(s)
    centroid, charge = R.best_good_clusters(c, 1)
    hits = {region: R.intersect_pair(centroid, charge, a, b) for region, (a, b) in R.REGIONS.items()}
    g, p, q = s["g"], s["p"], s["q"]
    labels = np.array([f"{a}:{r}" for a, r in zip(s["apv"], s["raw"])])

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 4)
    for col, (side, (up, down)) in enumerate(R.EDGES.items()):
        ax = fig.add_subplot(gs[0, col * 2:(col + 1) * 2])
        handles = []
        for pl in (up, down):
            m = p == pl
            name = R.PLANES[pl]
            _bars(ax, g[m], q[m], labels[m], PLANE_COLORS[name])
            handles.append(Patch(color=PLANE_COLORS[name], label=f"{name} ({m.sum()} strips)"))
        ax.set_xlim(-2, R.N_GLOBAL + 1)
        for b in (128, 256):
            ax.axvline(b - 0.5, color="grey", lw=0.5, ls=":")
        ax.set_title(f"{side} edge, mapped (labels = apv:raw strip)", fontsize=10)
        ax.set_xlabel("mapped strip along the edge (0 = bottom)", fontsize=8)
        ax.set_ylabel("peak ADC", fontsize=8)
        ax.legend(handles=handles, fontsize=8, loc="upper right")
        ax.tick_params(labelsize=7)
    for col, pl in enumerate(range(4)):
        ax = fig.add_subplot(gs[1, col])
        m = p == pl
        name = R.PLANES[pl]
        _bars(ax, g[m], q[m], labels[m], PLANE_COLORS[name])
        if m.any():
            ax.set_xlim(g[m].min() - 8, g[m].max() + 8)
        if np.isfinite(centroid[0, pl]):
            ax.axvline(centroid[0, pl], color="k", ls="--", lw=1,
                       label=f"best good cluster\ncentroid {centroid[0, pl]:.1f}, Q {charge[0, pl]:.0f}")
            ax.legend(fontsize=7, loc="upper right")
        ax.set_title(f"plane {name}  strips {m.sum()}", fontsize=10)
        ax.set_xlabel("mapped strip", fontsize=8)
        ax.set_ylabel("peak ADC", fontsize=8)
        ax.tick_params(labelsize=7)
    found = [f"{r} ({R.PLANES[a]} x {R.PLANES[b]}): x = {hits[r][1][0]:.1f}, y = {hits[r][2][0]:.1f} mm"
             for r, (a, b) in R.REGIONS.items() if len(hits[r][0])]
    fig.suptitle(f"Event {event} (evtID {int(df[event]['evtID'])}) — detector 5 MAPPED — "
                 + ("; ".join(found) if found else "no hit"), fontsize=11)
    pages.savefig(fig, f"{event}_det5_mapped")
    plt.close(fig)


def det5_hit_events(df, events):
    """Events (from the given list) with a detector-5 hit in any region."""
    ev = np.asarray(events, dtype=np.int64)
    if len(ev) == 0:
        return ev
    s = R.det5_strips(df[ev])
    c = R.make_clusters(s)
    centroid, charge = R.best_good_clusters(c, len(ev))
    has = np.zeros(len(ev), bool)
    for a, b in R.REGIONS.values():
        idx, _, _ = R.intersect_pair(centroid, charge, a, b)
        has[idx] = True
    return ev[has]


def event_display(df, events, folder="plots/event_display"):
    """Three PNGs per event in folder: event_<n>_trackers, event_<n>_det5_raw, event_<n>_det5_mapped."""
    with PngPages(os.path.join(folder, "event.png")) as pages:
        for event in events:
            _event_page(pages, df, int(event))
            _det5_raw_page(pages, df, int(event))
            _det5_mapped_page(pages, df, int(event))
    print(f"  {len(events)} events drawn in {folder}/")


if __name__ == "__main__":
    fp = sys.argv[1] if len(sys.argv) > 1 else "RootFiles/data_cylloc_trackglob_0_dataTree01.root"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    first = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    name = os.path.splitext(os.path.basename(fp))[0]

    with uproot.open(fp) as f:
        df = f["THit"].arrays(branches, library="ak")
    print(fp)
    good_events, evt_ids = get_good_events(df)

    out_txt = f"good_events_{name}.txt"
    np.savetxt(out_txt, np.column_stack([good_events, evt_ids]), fmt="%d", header="index evtID")
    print(f"  saved {len(good_events)} good events to {out_txt}")

    show = det5_hit_events(df, good_events)
    print(f"  + a detector 5 hit (any region):          {len(show):>5} / {len(df)}")
    out_show = f"display_events_{name}.txt"
    np.savetxt(out_show, np.column_stack([show, ak.to_numpy(df["evtID"])[show]]), fmt="%d", header="index evtID")
    print(f"  saved {len(show)} display events to {out_show}")

    os.makedirs("plots", exist_ok=True)
    event_display(df, show[first:first + n], f"plots/event_display_{name}")
