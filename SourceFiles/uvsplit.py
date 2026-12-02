from collections import Counter, defaultdict
from enum import Enum

import statistics as stats
import uproot
import numpy as np
import matplotlib.pyplot as plt


class Direction(Enum):
    up_right = 0
    down_right = 1
    up_left = 2
    down_left = 3


adc_branches = [f"adc{i}" for i in range(15)]
branches = ["evtID", "strip", "detID", "planeID"] + adc_branches

apv_offset = 128


def pedestal_processing(filename, sigma_mult):
    file = uproot.open(filename)
    tree = file["THit"]
    df = tree.arrays(branches, library="np")

    event_amount = len(df["evtID"])
    strip_peak_adc_map: dict[int, list[int]] = {}

    for event in range(event_amount):
        adcs = [df[f"adc{i}"][event] for i in range(15)]
        strips = df["strip"][event]
        detids = df["detID"][event]
        det5idx = [i for i in range(len(detids)) if detids[i] == 5]
        det5strips = strips[det5idx]
        det5adcs = [[adcs[i][idx] for i in range(15)] for idx in det5idx]

        for det5strip, det5adc in zip(det5strips, det5adcs):
            strip_peak_adc_map.setdefault(det5strip, []).append(int(np.max(det5adc)))

    strip_dynamic_threshold: dict[int, float] = {}
    for key, peaks in strip_peak_adc_map.items():
        if len(peaks) < 2:
            continue
        sigma = stats.stdev(peaks)
        mean = stats.mean(peaks)
        strip_dynamic_threshold[key] = (sigma_mult * sigma) + mean

    return strip_dynamic_threshold


def get_apv(strip):
    return strip // 128


def local_strip_to_channel(local_strip):
    if local_strip < 64:
        return 127 - 2 * local_strip
    return 2 * (local_strip - 64)


def apv8_mapping(local_channel):
    if local_channel % 2 == 0:
        return local_channel // 2
    return (abs(local_channel - 128) // 2) + 64


def apv9_mapping(local_channel):
    if local_channel % 2 == 0:
        return local_channel // 2 + 64
    return abs(local_channel - 128) // 2


def apv12_mapping(local_channel):
    if local_channel % 2 == 0:
        return abs(local_channel - 126) // 2
    return ((local_channel - 1) // 2) + 64


def apv13_mapping(local_channel):
    if local_channel % 2 == 0:
        return (abs(local_channel - 126) // 2) + 64
    return ((local_channel - 1) // 2)


def map_local_channel(local_channel: int, apv: int) -> int:
    match apv:
        case 0 | 2:
            return apv8_mapping(local_channel)
        case 1:
            return apv9_mapping(local_channel)
        case 4 | 6:
            return apv12_mapping(local_channel)
        case 5:
            return apv13_mapping(local_channel)

    return local_channel


def get_direction(mapped_channel, apv):
    if apv < 4:
        if mapped_channel % 2 == 0:
            return Direction.up_right
        else:
            return Direction.down_right
    else:
        if mapped_channel % 2 == 0:
            return Direction.up_left
        else:
            return Direction.down_left


def map_strip_in_apv(strip):
    apv = get_apv(strip)
    local_strip = strip - (apv * apv_offset)
    raw_local_channel = local_strip_to_channel(local_strip)
    mapped_channel = map_local_channel(raw_local_channel, apv)
    direction = get_direction(mapped_channel, apv)

    return apv, mapped_channel, direction


def count_activations(filename, strip_dynamic_threshold):
    file = uproot.open(filename)
    tree = file["THit"]
    df = tree.arrays(branches, library="np")
    event_amount = len(df["evtID"])

    apv_counts = defaultdict(lambda: {d: Counter() for d in Direction})

    for event in range(event_amount):
        adcs = [df[f"adc{i}"][event] for i in range(15)]
        strips = df["strip"][event]
        detids = df["detID"][event]
        det5idx = [i for i in range(len(detids)) if detids[i] == 5]
        det5strips = strips[det5idx]
        det5adcs = [[adcs[i][idx] for i in range(15)] for idx in det5idx]

        for strip, adc in zip(det5strips, det5adcs):
            if np.max(adc) <= strip_dynamic_threshold.get(strip, np.inf):
                continue

            apv, mapped_channel, direction = map_strip_in_apv(strip)
            apv_counts[apv][direction][mapped_channel] += 1

    return apv_counts


def plot_uv_split(apv_counts):
    apvs = sorted(apv_counts)
    fig, axes = plt.subplots(len(apvs), 1, figsize=(12, 3 * len(apvs)),
                             sharex=True, squeeze=False)

    for ax, apv in zip(axes[:, 0], apvs):
        for direction, counts in apv_counts[apv].items():
            if not counts:
                continue

            channels = sorted(counts)
            ax.bar(channels, [counts[c] for c in channels], width=1.0, label=direction.name)

        ax.set_title(f"APV {apv}")
        ax.set_ylabel("activations")
        ax.legend()

    axes[-1, 0].set_xlabel("mapped strip (0-127)")
    fig.tight_layout()


if __name__ == "__main__":
    dynamic_threshold = pedestal_processing("RootFiles/goodpedsubped.root", 7.0)
    apv_counts = count_activations("RootFiles/gooddatasubped.root", dynamic_threshold)
    plot_uv_split(apv_counts)
    plt.show()
