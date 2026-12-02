import sys
import uproot
import queue
import numpy as np
import numpy.typing as npt
import matplotlib.pyplot as plt

from threading import Thread, Lock
from enum import Enum
from itertools import combinations

# multithreading global constants
THREAD_POOL_SIZE: int = 4
EVENT_BATCH_SIZE: int = 2000
MAX_QUEUE_SIZE = 256
JOB_QUEUE = queue.Queue(MAX_QUEUE_SIZE)

# detector geometric information
LEFT_SIDE_XPOS: int = 0
RIGHT_SIDE_XPOS: int = 384

# program parameters
DETECTOR = 5
ADC_THRESHOLD = 0
PLANE_X = 0
PLANE_Y = 1

# apv information
APV_OFFSET: int = 128
APV_WHITELIST: list[int] = [0, 1, 2]

# root file useful branches
TREE_NAME = "THit"
BRANCHES: list[str] = ["evtID", "detID", "planeID", "strip"] + [f"adc{i}" for i in range(15)]

# matplotlib visualization variables
GRID = np.zeros((768, 768))
GRID_LOCK = Lock()
PLANAR_GRID = np.zeros((128, 128))

# mappings and directions
APV8_EVEN = lambda n: n // 2
APV8_ODD = lambda n: (abs(n - 128) // 2) + 64 
APV9_EVEN = lambda n: n // 2 + 64
APV9_ODD = lambda n: (abs(n - 128) // 2)
APV12_EVEN = lambda n: (abs(n  - 126) // 2)
APV12_ODD = lambda n: ((n - 1) // 2) + 64
APV13_EVEN = lambda n:(abs(n - 126) // 2) +64
APV13_ODD = lambda n: (n - 1) // 2

MAPPINGS = {
    (0, True) : APV8_EVEN,
    (0, False) : APV8_ODD,
    (1, True) : APV9_EVEN,
    (1, False) : APV9_ODD,
    (2, True) : APV8_EVEN,
    (2, False) : APV8_ODD,
    (4, True) : APV12_EVEN,
    (4, False) : APV12_ODD,
    (5, True) : APV13_EVEN,
    (5, False) : APV13_ODD,
    (6, True) : APV12_EVEN,
    (6, False) : APV12_ODD
}

class Direction(Enum):
    NULL = 0
    UP_RIGHT = 1
    UP_LEFT = 2
    DOWN_RIGHT = 3
    DOWN_LEFT = 4

UP_RIGHT = np.array([1, 1])
UP_LEFT = np.array([-1, 1])
DOWN_RIGHT = np.array([1, -1])
DOWN_LEFT = np.array([-1, -1])

def direction_to_enum(dir):
    if all(dir == UP_RIGHT): return Direction.UP_RIGHT
    if all(dir == UP_LEFT): return Direction.UP_LEFT
    if all(dir == DOWN_RIGHT): return Direction.DOWN_RIGHT
    if all(dir == DOWN_LEFT): return Direction.DOWN_LEFT
    return Direction.NULL

INTERSECTING_PAIRS = {(Direction.UP_RIGHT, Direction.DOWN_RIGHT), (Direction.UP_LEFT, Direction.DOWN_LEFT), (Direction.UP_RIGHT, Direction.UP_LEFT), (Direction.DOWN_RIGHT, Direction.DOWN_LEFT), 
                      (Direction.DOWN_RIGHT, Direction.UP_RIGHT), (Direction.DOWN_LEFT, Direction.UP_LEFT), (Direction.UP_LEFT, Direction.UP_RIGHT), (Direction.DOWN_LEFT, Direction.DOWN_RIGHT)}

def get_apv(strip: int) -> int:
    return strip // APV_OFFSET

def get_xy(apv_a: int, 
           apv_b: int, 
           mapped_strip_a: int, 
           mapped_strip_b: int, 
           dir_a: npt.NDArray[np.int32], 
           dir_b: npt.NDArray[np.int32]
) -> tuple[int, int]:

        D = np.array([
            [dir_a[0], -dir_b[0]],
            [dir_a[1], -dir_b[1]]
        ])

        xa = LEFT_SIDE_XPOS if apv_a < 4 else RIGHT_SIDE_XPOS
        xb = LEFT_SIDE_XPOS if apv_b < 4 else RIGHT_SIDE_XPOS
        ya = mapped_strip_a
        yb = mapped_strip_b

        p = np.array([xb - xa, yb - ya])

        s_t = np.linalg.solve(D, p)

        l1 = np.array([xa, ya]) + s_t[0] * dir_a 
        l2 = np.array([xb, yb]) + s_t[1] * dir_b 
        assert np.allclose(l1, l2)

        return (l1[0], l1[1])
     

def job_planar(df, start, end):
    for event in range(start, end):
        adcs = [df[f"adc{i}"][event] for i in range(15)]
        strips = df["strip"][event]
        dets = df["detID"][event]
        planes = df["planeID"][event]
        event_hit_amount = len(strips)

        det_indices = [i for i in range(event_hit_amount) if dets[i] == DETECTOR]

        if len(det_indices) <= 0:
            continue

        planes_x_indices = []
        planes_y_indices = []

        for x in det_indices:
            if planes[x] == PLANE_X:
                planes_x_indices.append(x)
            else:
                planes_y_indices.append(x)

        if len(planes_x_indices) <= 0 or len(planes_y_indices) <= 0:
            continue

        for i in planes_x_indices:
            for j in planes_y_indices:
                x = strips[i]
                y = strips[j]
                adcs_i = [adcs[k][i] for k in range(15)]
                adcs_j = [adcs[k][j] for k in range(15)]

                if sum(adcs_i) < ADC_THRESHOLD  and sum(adcs_j) < ADC_THRESHOLD:
                    continue

                adc_max = max(adcs_i + adcs_j)

                GRID_LOCK.acquire()
                PLANAR_GRID[x, y] += adc_max 
                GRID_LOCK.release()

# TODO

def check_bounds(xy):
    return  xy[0] >= 0 and xy[0] < 384 and xy[1] >= 0 and xy[1] < 384

def get_direction(global_mapping_y, apv):
    if apv < 4:
        if global_mapping_y % 2 == 0: return UP_RIGHT
        else: return DOWN_RIGHT
    elif apv >=4: 
        if global_mapping_y % 2 == 0: return UP_LEFT
        else: return DOWN_LEFT

    return DOWN_LEFT

def global_mapping_y(local_unmapped, apv):
    f = MAPPINGS[(apv, local_unmapped % 2 == 0)]
    local_mapped = f(local_unmapped)

    if apv < 4:
        return local_mapped + (apv * APV_OFFSET)
    return local_unmapped + ((apv * APV_OFFSET)) - (4 * APV_OFFSET)

def job_cylindrical(df, start, end):
    good_events = 0
    bad_events = 0
    good_strips = 0
    bad_strips = 0
    average_strips = 0
    total_strips = 0

    for event in range(start, end):
        adcs = [df[f"adc{i}"][event] for i in range(15)]
        strips = df["strip"][event]
        dets = df["detID"][event]
        planes = df["planeID"][event]
        event_hit_amount = len(strips)

        

        det_indices = [i for i in range(event_hit_amount) if dets[i] == DETECTOR]

        if len(det_indices) <= 0:
            bad_events += 1
            continue

        index_combinations = combinations(det_indices, 2)

        for i, j in index_combinations:

            adcs_i = [adcs[k][i] for k in range(15)]
            adcs_j = [adcs[k][j] for k in range(15)]

            if sum(adcs_i) < ADC_THRESHOLD  and sum(adcs_j) < ADC_THRESHOLD:
                continue

            strip_i = strips[i]
            strip_j = strips[j]
            apv_i = get_apv(strip_i)
            apv_j = get_apv(strip_j)
            local_unmapped_i = strip_i - (apv_i * APV_OFFSET)
            local_unmapped_j = strip_j - (apv_j * APV_OFFSET)
            y_i = global_mapping_y(local_unmapped_i, apv_i)
            y_j = global_mapping_y(local_unmapped_j, apv_j)
            dir_i = get_direction(y_i, apv_i)
            dir_j = get_direction(y_j, apv_j)

            if (direction_to_enum(dir_i), direction_to_enum(dir_j)) not in INTERSECTING_PAIRS:
                continue

            xy_pos = get_xy(apv_i, apv_j, y_i, y_j, dir_i, dir_j)

            if not check_bounds(xy_pos):
                bad_strips += 1
                continue

            adc_max = max(adcs_i + adcs_j)

            x = int(xy_pos[0] * 2)
            y = int(xy_pos[1] * 2)

            GRID_LOCK.acquire()
            GRID[y, x] += adc_max 
            GRID_LOCK.release()

    good_events = (end - start) - bad_events
    print(f"good_events: {good_events}, bad_events: {bad_events}, bad_strips: {bad_strips}")

def thread_loop():
    while True:
        current_job = JOB_QUEUE.get()
        print("Got new job!")

        try:
            if current_job is None:
                break

            f, args = current_job
            f(*args)
        finally:
            JOB_QUEUE.task_done()


def main():
    if len(sys.argv) != 2:
        print("usage: python left_side_det5.py <root file>")
        return

    filepath = sys.argv[1]
    file = uproot.open(filepath)
    tree = file[TREE_NAME]
    df = tree.arrays(BRANCHES, library="np")

    event_amount: int = len(df["evtID"])

    thread_pool: list[Thread] = [Thread(target=thread_loop) for _ in range(THREAD_POOL_SIZE)]
    for t in thread_pool:
        t.start()

    for k in range(0, event_amount, EVENT_BATCH_SIZE):
        print(k)

        start = k
        end = min(start + EVENT_BATCH_SIZE, event_amount)

        JOB_QUEUE.put((job_cylindrical, (df, start, end)))

    JOB_QUEUE.join()

    for _ in thread_pool:
        JOB_QUEUE.put(None)

    for t in thread_pool:
        t.join()

    plt.imshow(GRID, origin="lower")
    plt.show()

if __name__ == "__main__":
    main()
