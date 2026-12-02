adc_branches = [f"adc{i}" for i in range(15)]
branches = ["evtID", "strip", "planeID", "detID", "apvID"] + adc_branches
relevant_detectors = {0, 1, 2, 3, 5}   # good events need a hit on each of these (5 = detector 5)
trackers = {0, 1, 2, 3}

# a "good" cluster has between GOOD_MULT_RANGE[0] and GOOD_MULT_RANGE[1] strips (inclusive),
# on every detector: tracker event filter, leading clusters, and detector 5
GOOD_MULT_RANGE = (2, 10)
