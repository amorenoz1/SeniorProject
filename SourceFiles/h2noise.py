import uproot
import numpy as np
import matplotlib.pyplot as plt

# --- 1. APV STRIP MAPPING ---
def get_strip_map():
    raw_to_local = np.zeros(1024, dtype=int)
    for apv_id in range(8, 16):
        raw_start = (apv_id - 8) * 128
        for ch in range(128):
            if ch % 2 == 0:
                phys = 64 + (ch // 2)
            else:
                phys = 63 - (ch // 2)
            
            if apv_id in [9, 12, 13]:
                phys = 127 - phys
                
            raw_to_local[raw_start + ch] = phys
            
    return raw_to_local

raw_to_local = get_strip_map()
apv_offsets = {8: 0, 9: 128, 10: 256, 12: 0, 13: 128, 14: 256}

# --- 2. DATA PROCESSING ---
file = uproot.open("RootFiles/jan26.root")
tree = file["THit"]

adc_cols = [f"adc{i}" for i in range(30)]
branches = ["evtID", "strip", "planeID", "detID"] + adc_cols
data = tree.arrays(branches, entry_start=0, entry_stop=50000, library="np")

# Hardware constants
PITCH = 0.7  # mm
N_STRIPS = 384
STRIP_CENTER = N_STRIPS / 2.0

u_centroids, v_centroids = [], []
x_coords, y_coords = [], []

for i in range(len(data["evtID"])):
    strips = data["strip"][i]
    planes = data["planeID"][i]
    detids = data["detID"][i]
    
    if len(strips) == 0:
        continue

    adc_matrix = np.column_stack([data[col][i] for col in adc_cols])
    max_charges = np.max(adc_matrix, axis=1)
    peak_timebins = np.argmax(adc_matrix, axis=1)

    # SWEET-SPOT CUTS:
    # 1. Balanced ADC cutoff (> 90) to eliminate hot-channel noise lines
    # 2. Maintained wider timing window (4 to 20) for full drift-charge collection
    valid_mask = (
        (strips >= 0) & (strips < 1024) & 
        (max_charges > 90) & 
        (peak_timebins >= 4) & (peak_timebins <= 20) &
        (detids == 5)
    )

    clean_strips = strips[valid_mask]
    clean_planes = planes[valid_mask]
    clean_charges = max_charges[valid_mask]

    if len(clean_strips) == 0:
        continue

    mapped_strips = []
    for s in clean_strips:
        apv_id = (s // 128) + 8
        if apv_id in apv_offsets:
            local_p = raw_to_local[s]
            # Mask known hot boundary channels on each APV edge
            if local_p <= 2 or local_p >= 125:
                mapped_strips.append(-1)
            else:
                mapped_strips.append(apv_offsets[apv_id] + local_p)
        else:
            mapped_strips.append(-1)
            
    mapped_strips = np.array(mapped_strips)

    valid_map = mapped_strips >= 0
    mapped_strips = mapped_strips[valid_map]
    clean_planes = clean_planes[valid_map]
    clean_charges = clean_charges[valid_map]

    u_mask = (clean_planes == 0)
    v_mask = (clean_planes == 1)

    u_s, u_q = mapped_strips[u_mask], clean_charges[u_mask]
    v_s, v_q = mapped_strips[v_mask], clean_charges[v_mask]

    if len(u_s) > 0 and len(v_s) > 0:
        u_cent = np.sum(u_s * u_q) / np.sum(u_q)
        v_cent = np.sum(v_s * v_q) / np.sum(v_q)

        u_centroids.append(u_cent)
        v_centroids.append(v_cent)

        # Coordinate mapping
        x_val = (u_cent - 150.0) * PITCH  # Map horizontal beam spread
        y_val = (v_cent - V_CENTER if 'V_CENTER' in locals() else v_cent - 192.0) * PITCH - 28.0

        x_coords.append(x_val)
        y_coords.append(y_val)

# --- 3. PLOTS ---
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Plot 1: U-V Correlation
h1 = axes[0].hist2d(u_centroids, v_centroids, bins=96, range=[[0, 384], [0, 384]], cmap='jet')
axes[0].set_xlabel('U Strip Centroid (0-383)')
axes[0].set_ylabel('V Strip Centroid (0-383)')
axes[0].set_title('Detector 5: Cleaned U-V Correlation')
axes[0].grid(True)
fig.colorbar(h1[3], ax=axes[0], label='Counts')

# Plot 2: Zoomed Beam Profile
h2 = axes[1].hist2d(x_coords, y_coords, bins=100, range=[[-50, 50], [-50, 50]], cmap='jet')
axes[1].set_xlabel('x (mm)')
axes[1].set_ylabel('y (mm)')
axes[1].set_title('μRWELL Detector 5: Cleaned Beam Profile')
axes[1].grid(True)
fig.colorbar(h2[3], ax=axes[1], label='Counts')

plt.tight_layout()
plt.savefig("detector5_cleaned_beam.png", dpi=300)
plt.show()
