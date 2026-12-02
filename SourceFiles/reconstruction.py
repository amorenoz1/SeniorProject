import csv
import uproot 
import statistics as stats
import numpy as np
import numpy.typing as npt
import matplotlib.pyplot as plt

from enum import Enum
from itertools import combinations
from collections import Counter

class Direction(Enum):
    up_right = 0
    down_right = 1
    up_left = 2
    down_left = 3

    def to_vector(self) -> npt.NDArray[np.int_]:
        match self:
            case Direction.up_right: 
                return up_right_u
            case Direction.up_left: 
                return up_left_v
            case Direction.down_right:
                return down_right_v
            case Direction.down_left:
                return down_left_u

adc_branches = [f"adc{i}" for i in range(15)]
branches = ["evtID", "strip", "detID", "planeID"] + adc_branches

apv_offset = 128

up_right_u = np.array([1, 1])
up_left_v = np.array([-1, 1])
down_right_v = np.array([1, -1])
down_left_u = np.array([-1, -1])

def collect_cluster_sizes(clustered_planes, cluster_sizes):
    for clusters in clustered_planes.values():
        for cluster in clusters:
            cluster_sizes[len(cluster)] += 1

def plot_cluster_sizes(cluster_sizes):
    sizes = sorted(cluster_sizes)
    counts = [cluster_sizes[s] for s in sizes]

    plt.figure()
    plt.bar(sizes, counts)
    plt.xticks(sizes)
    plt.xlabel("strips per cluster")
    plt.ylabel("number of clusters")
    plt.title("Cluster size distribution")

valid_direction_ls = {Direction.up_right, Direction.down_right}
valid_direction_rs = {Direction.up_left, Direction.down_left}
valid_direction_cross_down = {Direction.down_right, Direction.down_left}
valid_direction_cross_up= {Direction.up_right, Direction.up_left}
valid_directions = [valid_direction_ls, valid_direction_rs, valid_direction_cross_down, valid_direction_cross_up]

pitch = 0.8
total_strips = 384
bin_mm = 0.8
active_mm = total_strips * pitch
n_bins = int(round(active_mm / bin_mm))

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
            if det5strip not in strip_peak_adc_map.keys():
                peak_adc = [int(np.max(det5adc))]
                strip_peak_adc_map[det5strip] = peak_adc
            else:
                strip_peak_adc_map[det5strip].append(int(np.max(det5adc)))
                


    strip_dynamic_threshold: dict[int, float] = {}
    for key in strip_peak_adc_map.keys():
        sigma = stats.stdev(strip_peak_adc_map[key])
        mean = stats.mean(strip_peak_adc_map[key])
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


def mapping(strip):
    apv = get_apv(strip)
    local_strip = strip - (apv * apv_offset)
    raw_local_channel = local_strip_to_channel(local_strip) 
    mapped_channel = map_local_channel(raw_local_channel, apv)
    direction = get_direction(mapped_channel, apv)
    global_position = mapped_channel + (apv * apv_offset) if apv < 4 else mapped_channel + (apv - 4) * apv_offset

    return global_position, direction

def get_valid_strips_adcs(adcs, strips, strip_dynamic_threshold):
    strip_amount = len(strips)

    whitelist_adc_filter = []
    for idx in range(strip_amount):
        peak_adc = np.max(adcs[idx])
        strip = strips[idx]

        if peak_adc <= strip_dynamic_threshold[strip]:
            continue

        whitelist_adc_filter.append(idx)

    direction_set = set()
    for idx in whitelist_adc_filter:
        strip = strips[idx]
        _, direction = mapping(strip)
        direction_set.add(direction)
        
    intersects = False
    for valid_dirs in valid_directions:
        s = direction_set.intersection(valid_dirs)
        if len(s) >= 2: 
            intersects = True
            break

    if not intersects:
        return []

    valid_strips = [(strips[idx], adcs[idx]) for idx in whitelist_adc_filter]
    return valid_strips
    
def clustering(valid_activations):
    planes = {d: [] for d in (Direction.up_right, Direction.up_left,
                              Direction.down_right, Direction.down_left)}

    clustered_planes = {d: [] for d in planes}

    for strip, adc in valid_activations:
        mapped, direction = mapping(strip)
        planes[direction].append((mapped, np.max(adc)))

    for plane, hits in planes.items():
        curr_cluster = []
        for mapped, peak in sorted(hits):

            if curr_cluster and mapped - curr_cluster[-1][0] > 2:
                clustered_planes[plane].append(curr_cluster)
                curr_cluster = []

            curr_cluster.append((mapped, peak))

        if curr_cluster:
            clustered_planes[plane].append(curr_cluster)

    return clustered_planes

def build_xy_intersection(pa, pb, dir_a, dir_b):
    pa, pb = np.asarray(pa, float), np.asarray(pb, float)
    dir_a, dir_b = np.asarray(dir_a, float), np.asarray(dir_b, float)
    D = np.column_stack((dir_a, -dir_b))
    s, _ = np.linalg.solve(D, pb - pa)
    return pa + s * dir_a

def build_centroids(clustered_planes):
    planes_hits = {d: [] for d in (Direction.up_right, Direction.up_left,
                              Direction.down_right, Direction.down_left)}
    for plane, clusters in clustered_planes.items():
        for cluster in clusters:
            strips, peaks = zip(*cluster)
            strip_vec = np.asarray(strips)
            peak_vec = np.asarray(peaks)

            weighted_sum = np.dot(strip_vec, peak_vec)
            total_charge = np.sum(peak_vec)
            centroid = weighted_sum / total_charge if total_charge > 0 else np.mean(strip_vec)
            planes_hits[plane].append(centroid)
            
    return planes_hits

def line_origin(direction, centroid):
    x0 = 0 if direction.to_vector()[0] < 0 else total_strips
    return np.array([x0, centroid], dtype=float)

def build_reconstruction(grid, centroids):
    for pair in valid_directions:
        dir_a, dir_b = tuple(pair)

        for ca in centroids[dir_a]:
            pa = line_origin(dir_a, ca)

            for cb in centroids[dir_b]:
                pb = line_origin(dir_b, cb)
                xy_mm = build_xy_intersection(pa, pb, dir_a.to_vector(), dir_b.to_vector()) * pitch

                ix, iy = np.floor(xy_mm / bin_mm).astype(int)
                if 0 <= ix < n_bins and 0 <= iy < n_bins:
                    grid[iy, ix] += 1


def data_processing(filename, strip_dynamic_threshold):
    file = uproot.open(filename)
    tree = file["THit"]
    df = tree.arrays(branches, library="np")
    event_amount = len(df["evtID"])
    grid = np.zeros((n_bins, n_bins))
    cluster_sizes = Counter()

    for event in range(event_amount):
        adcs = [df[f"adc{i}"][event] for i in range(15)]
        strips = df["strip"][event]
        detids = df["detID"][event]
        det5idx = [i for i in range(len(detids)) if detids[i] == 5]
        det5strips = strips[det5idx]
        det5adcs = [[adcs[i][idx] for i in range(15)] for idx in det5idx]

        valid_activations = get_valid_strips_adcs(det5adcs, det5strips, strip_dynamic_threshold)

        if len(valid_activations) <= 0:
            continue

        clustered_planes = clustering(valid_activations)
        collect_cluster_sizes(clustered_planes, cluster_sizes)
        centroid_planes = build_centroids(clustered_planes)
        build_reconstruction(grid, centroid_planes)

    plt.figure()
    plt.imshow(grid, origin="lower", extent=(0.0, active_mm, 0.0, active_mm))
    plt.xlabel("x [mm]"); plt.ylabel("y [mm]")
    plt.colorbar(label="hits")

    plot_cluster_sizes(cluster_sizes)

    for size in sorted(cluster_sizes):
        print(f"size {size}: {cluster_sizes[size]} clusters")

    plt.show()


