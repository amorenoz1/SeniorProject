import numpy as np
from collections import deque

def centroid(cadcs, cstrips):
    weighted_sum = np.dot(cadcs, cstrips)
    total_weight = np.sum(cadcs)
    return weighted_sum/total_weight

def clustering(adcs, strips, cylindrical=False):
    n = len(strips)

    peak_adcs = [np.max(adcs[i]) for i in range(n)]
    strip_to_index = {strips[i]: i for i in range(n)}

    sorted_strips = sorted(strips)
    clusters = []
    current_cluster = []

    tol = 2 if cylindrical else 1

    for strip in sorted_strips:
        if len(current_cluster) <= 0:
            current_cluster.append(strip)

        elif strip - current_cluster[-1] != tol:
            clusters.append(current_cluster.copy())
            current_cluster = [strip]

        else:
            current_cluster.append(strip)

    clusters.append(current_cluster)
    results = []
    for cluster in clusters:
        cadcs_indices = [strip_to_index[strip] for strip in cluster]
        cadcs = [peak_adcs[idx] for idx in cadcs_indices]
        ccentroid =  centroid(cadcs, cluster)
        multiplicity = len(cluster)
        total_cluster_charge = np.max(cadcs)

        res = {
                "centroid": ccentroid,
                "multiplicity": multiplicity,
                "total_charge": total_cluster_charge
        }

        results.append(res)

    return results

def clustering_test():
    tstrips = [63, 62, 60, 61, 58, 49]
    tpadcs = [200, 100, 1000, 500, 900, 200]
    clusters = clustering(tpadcs, tstrips, False)

    for cluster in clusters:
        print(cluster)

    cstrips = [62, 64, 60, 76, 58, 49]
    cpadcs = [200, 100, 1000, 500, 900, 200]
    clusters = clustering(cpadcs, cstrips, True)

    for cluster in clusters:
        print(cluster)

