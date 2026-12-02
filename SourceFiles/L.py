import uproot
import numpy as np
import matplotlib.pyplot as plt

def decode_det5_interleaved_continuous(apv_id, ch):
    if apv_id in [11, 15] or apv_id < 8 or apv_id > 15:
        return -1, -1

    # 1. Interleaving Math (Parity)
    if ch % 2 == 0:
        plane = 0 if (ch % 4 == 0) else 1  # U = 4n, V = 4n + 2
    else:
        plane = 0 if ((ch - 1) % 4 == 0) else 1  # U = 4n + 1, V = 4n + 3

    # 2. Continuous Physical Strip Index (0 to 767 active strips)
    # Block A: APVs 8, 9, 10 -> Strips 0 to 383
    if apv_id == 8:
        phys_strip = ch
    elif apv_id == 9:
        phys_strip = (192 + ch) if ch < 64 else (128 + (ch - 64))
    elif apv_id == 10:
        phys_strip = 256 + ch

    # Block B: APVs 12, 13, 14 -> Strips 384 to 767
    elif apv_id == 12:
        local_flip = (575 - ch) if ch < 64 else (639 - (ch - 64))
        phys_strip = local_flip - 128
    elif apv_id == 13:
        phys_strip = (767 - ch) - 128
    elif apv_id == 14:
        local_flip = (831 - ch) if ch < 64 else (895 - (ch - 64))
        phys_strip = local_flip - 128

    return phys_strip, plane

# --- DATA PROCESSING ---
file = uproot.open("RootFiles/jan26.root")
tree = file["THit"]

adc_cols = [f"adc{i}" for i in range(30)]
branches = ["evtID", "detID", "strip"] + adc_cols
data = tree.arrays(branches, entry_start=0, entry_stop=200000, library="np")

PITCH = 0.7  # mm
u_centroids, v_centroids = [], []
x_positions, y_positions = [], []

for i in range(len(data["evtID"])):
    dets = data["detID"][i]
    strips = data["strip"][i]
    
    if len(strips) == 0:
        continue

    adc_matrix = np.column_stack([data[col][i] for col in adc_cols])
    max_charges = np.max(adc_matrix, axis=1)
    peak_timebins = np.argmax(adc_matrix, axis=1)

    d5_mask = (
        (dets == 5) & 
        (strips >= 0) & (strips < 1024) & 
        (max_charges > 80) & 
        (peak_timebins >= 3) & (peak_timebins <= 22)
    )

    if not np.any(d5_mask):
        continue

    d5_strips = strips[d5_mask]
    d5_charges = max_charges[d5_mask]

    u_s, u_q, v_s, v_q = [], [], [], []

    for s, q in zip(d5_strips, d5_charges):
        apv_id = (s // 128) + 8
        local_ch = s % 128
        phys_strip, plane = decode_det5_interleaved_continuous(apv_id, local_ch)

        if phys_strip >= 0:
            if plane == 0:
                u_s.append(phys_strip)
                u_q.append(q)
            elif plane == 1:
                v_s.append(phys_strip)
                v_q.append(q)

    if len(u_s) > 0 and len(v_s) > 0:
        sum_uq, sum_vq = np.sum(u_q), np.sum(v_q)
        if sum_uq > 0 and sum_vq > 0:
            u_cent = np.sum(np.array(u_s) * np.array(u_q)) / sum_uq
            v_cent = np.sum(np.array(v_s) * np.array(v_q)) / sum_vq

            u_centroids.append(u_cent)
            v_centroids.append(v_cent)

            # Center relative to active domain (384 center)
            u_mm = (u_cent - 384.0) * PITCH
            v_mm = (v_cent - 384.0) * PITCH

            # 45-degree stereo rotation to physical X, Y
            x_val = (u_mm + v_mm) / np.sqrt(2)
            y_val = (v_mm - u_mm) / np.sqrt(2)

            x_positions.append(x_val)
            y_positions.append(y_val)

# --- PLOTTING ---
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Left Plot: U vs V Strip Correlation
h1 = axes[0].hist2d(u_centroids, v_centroids, bins=128, range=[[0, 768], [0, 768]], cmap='jet', vmin=1)
axes[0].set_title("Detector 5: Continuous U vs V Strip Correlation")
axes[0].set_xlabel("U Plane Strip Centroid (0-767)")
axes[0].set_ylabel("V Plane Strip Centroid (0-767)")
axes[0].grid(True)
fig.colorbar(h1[3], ax=axes[0], label="Counts")

# Right Plot: Fine-Binned Physical Fan Beam Profile
h2 = axes[1].hist2d(x_positions, y_positions, bins=[200, 80], range=[[-200, 200], [-30, 30]], cmap='jet', vmin=1)
axes[1].set_title("Detector 5: Continuous Fan Beam Profile (Fine Binned)")
axes[1].set_xlabel("x (mm)")
axes[1].set_ylabel("y (mm)")
axes[1].grid(True)
fig.colorbar(h2[3], ax=axes[1], label="Counts")

plt.tight_layout()
plt.savefig("det5_continuous_final.png", dpi=300)
plt.show()
