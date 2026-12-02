import uproot
import numpy as np
import matplotlib.pyplot as plt
import sys

ADC_FILTER = 80                  # a channel is "active" if its largest ADC sample is above this
NOISY_EVENT_MIN_CHANNELS = 10    # event is noisy if at least this many APV 10 channels are active
N_EVENTS_TO_SHOW = 6             # noisiest APV 10 events drawn
NOISY_CHANNEL_FACTOR = 3         # channel is noisy if active this many times more than the APV's median channel
IN_TIME_MIN, IN_TIME_MAX = 1, 5  # signal peaks in these time bins; noise peaks anywhere

N_TIME_BINS = 15
DETECTOR = 5
APVS = {0: 8, 1: 9, 2: 10, 4: 12, 5: 13, 6: 14}   # decoder strip // 128 -> APV
TARGET_APV = 10


def load_hits(root_fp):
    """All detID 5 hits: event number, APV, channel, peak ADC, peak time bin, full pulse."""
    tree = uproot.open(root_fp)["THit"]
    adc_branches = [f"adc{i}" for i in range(N_TIME_BINS)]
    df = tree.arrays(["strip", "detID"] + adc_branches, library="np")

    n_events = len(df["strip"])
    per_event = [len(s) for s in df["strip"]]
    event = np.repeat(np.arange(n_events), per_event)
    strip = np.concatenate(df["strip"]).astype(int)
    det = np.concatenate(df["detID"])
    pulses = np.stack([np.concatenate(df[b]) for b in adc_branches], axis=1)

    keep = (det == DETECTOR) & np.isin(strip // 128, list(APVS))
    event, strip, pulses = event[keep], strip[keep], pulses[keep]
    apv = np.array([APVS[s // 128] for s in strip])
    return {
        "n_events": n_events,
        "event": event,
        "apv": apv,
        "ch": strip % 128,
        "peak_adc": pulses.max(axis=1),
        "peak_tbin": pulses.argmax(axis=1),
        "pulses": pulses,
    }


def activation_recap(hits):
    """Per APV: how often channels pass the ADC filter, summed over all events."""
    active = hits["peak_adc"] > ADC_FILTER
    in_time = (hits["peak_tbin"] >= IN_TIME_MIN) & (hits["peak_tbin"] <= IN_TIME_MAX)
    occupancy = {}

    print(f"Post-filter activations (peak ADC > {ADC_FILTER}) over {hits['n_events']} events")
    print(f"{'APV':>4} {'activations':>12} {'per event':>10} {'events active':>14} "
          f"{'in time':>8} {'median/channel':>15} {'max/channel':>12}")
    for apv in APVS.values():
        sel = active & (hits["apv"] == apv)
        counts = np.bincount(hits["ch"][sel], minlength=128)
        occupancy[apv] = counts
        n_events_active = len(np.unique(hits["event"][sel]))
        print(f"{apv:>4} {sel.sum():>12} {sel.sum() / hits['n_events']:>10.2f} {n_events_active:>14} "
              f"{in_time[sel].mean():>8.2f} {np.median(counts):>15.0f} {counts.max():>12}")
    print()
    return occupancy


def noisy_channels(hits, occupancy, apv=TARGET_APV):
    """Channels of one APV that fire much more often than the APV's typical channel."""
    counts = occupancy[apv]
    limit = NOISY_CHANNEL_FACTOR * max(np.median(counts), 1)
    noisy = np.where(counts > limit)[0]

    active = (hits["peak_adc"] > ADC_FILTER) & (hits["apv"] == apv)
    print(f"APV {apv} noisy channels (active more than {NOISY_CHANNEL_FACTOR} x the median "
          f"channel, i.e. > {limit:.0f} times):")
    print(f"{'ch':>4} {'activations':>12} {'per 1000 ev':>12} {'in time':>8} {'mean peak ADC':>14}")
    for ch in noisy[np.argsort(-counts[noisy])]:
        sel = active & (hits["ch"] == ch)
        in_time = ((hits["peak_tbin"][sel] >= IN_TIME_MIN) & (hits["peak_tbin"][sel] <= IN_TIME_MAX)).mean()
        print(f"{ch:>4} {counts[ch]:>12} {1000 * counts[ch] / hits['n_events']:>12.1f} "
              f"{in_time:>8.2f} {hits['peak_adc'][sel].mean():>14.0f}")
    print(f"-> {len(noisy)} of 128 channels; pure noise peaks in time only about "
          f"{(IN_TIME_MAX - IN_TIME_MIN + 1) / N_TIME_BINS:.2f} of the time\n")
    return noisy


def noisy_events(hits, apv=TARGET_APV):
    """Events where many channels of one APV pass the filter, noisiest first."""
    sel = (hits["peak_adc"] > ADC_FILTER) & (hits["apv"] == apv)
    per_event = np.bincount(hits["event"][sel], minlength=hits["n_events"])
    events = np.where(per_event >= NOISY_EVENT_MIN_CHANNELS)[0]
    events = events[np.argsort(-per_event[events])]
    print(f"APV {apv} noisy events (>= {NOISY_EVENT_MIN_CHANNELS} active channels): {len(events)} "
          f"of {hits['n_events']}")
    for e in events[:N_EVENTS_TO_SHOW]:
        print(f"  event {e}: {per_event[e]} active channels")
    print()
    return events, per_event


def draw(hits, occupancy, noisy, events, per_event):
    # aggregate activations per APV
    fig, axes = plt.subplots(2, 3, figsize=(16, 7), sharex=True)
    for ax, apv in zip(axes.flat, APVS.values()):
        colors = ["tab:red" if (apv == TARGET_APV and ch in noisy) else "tab:blue" for ch in range(128)]
        ax.bar(range(128), occupancy[apv], width=1.0, color=colors)
        ax.set_title(f"APV {apv}: {occupancy[apv].sum()} activations")
        ax.set_xlabel("channel")
        ax.set_ylabel("times active")
        ax.set_xlim(-1, 128)
    fig.suptitle(f"Detector 5: channels passing the ADC filter (peak > {ADC_FILTER}), all events "
                 f"(red = noisy APV {TARGET_APV} channels)")
    fig.tight_layout()

    # the noisiest APV 10 events: ADC of every channel in every time bin
    shown = events[:N_EVENTS_TO_SHOW]
    fig2, axes2 = plt.subplots(2, 3, figsize=(16, 8))
    for ax, e in zip(axes2.flat, shown):
        image = np.zeros((N_TIME_BINS, 128))
        sel = (hits["event"] == e) & (hits["apv"] == TARGET_APV)
        image[:, hits["ch"][sel]] = hits["pulses"][sel].T
        im = ax.imshow(image, aspect="auto", origin="lower", cmap="viridis",
                       extent=[-0.5, 127.5, -0.5, N_TIME_BINS - 0.5])
        ax.set_title(f"event {e}: {per_event[e]} active channels")
        ax.set_xlabel("APV 10 channel")
        ax.set_ylabel("time bin")
        fig2.colorbar(im, ax=ax, label="ADC")
    for ax in list(axes2.flat)[len(shown):]:
        ax.axis("off")
    fig2.suptitle(f"Noisiest APV {TARGET_APV} events (channels read out in the event; others 0)")
    fig2.tight_layout()
    plt.show()


def main():
    if len(sys.argv) != 2:
        print("usage: python3 apv10_noise.py <root filepath>")
        return

    hits = load_hits(sys.argv[1])
    occupancy = activation_recap(hits)
    noisy = noisy_channels(hits, occupancy)
    events, per_event = noisy_events(hits)
    draw(hits, occupancy, noisy, events, per_event)


if __name__ == "__main__":
    main()
