import numpy as np

def strip_to_channel(strip):
    if strip < 64:
        return 127 - 2 * strip      # strips 0..63 came from odd channels
    return 2 * (strip - 64)         # strips 64..127 came from even channels

def get_direction_new(strip, apv):
    local_mapped = strip 
    if apv < 4 and local_mapped % 2 == 0:
        if local_mapped % 4 == 2: return "UP_RIGHT"
        if local_mapped % 4 == 0: return "DOWN_RIGHT"
    elif apv < 4 and local_mapped % 2 != 0:
        if local_mapped % 4 == 3: return "UP_RIGHT"
        if local_mapped % 4 == 1: return "DOWN_RIGHT"
    elif apv >= 4 and local_mapped % 2 == 0:
        if local_mapped % 4 == 2: return "UP_LEFT"
        if local_mapped % 4 == 0: return "DOWN_LEFT"
    elif apv >= 4 and local_mapped % 2 != 0:
        if local_mapped % 4 == 3: return "UP_LEFT"
        if local_mapped % 4 == 1: return "DOWN_LEFT"


strips = [i for i in range(128)]
apv = 0

for strip in strips:
    print(f"strip: {strip}, raw channel: {strip_to_channel(strip)}, direction: {get_direction_new(strip_to_channel(strip), apv)}" )
