"""DMN regions of interest, defined as MNI coordinates.

Coordinates follow the 11 DMN regions described by Andrews-Hanna et al. (2010,
Neuron): a midline "core" (aMPFC, PCC) plus a dorsal medial subsystem and a
medial temporal subsystem. Each coordinate becomes the centre of a small sphere
from which we average the fMRI signal.
"""

# (label, (x, y, z) in MNI space, subsystem)
DMN_SEEDS = [
    ("aMPFC", (-6, 52, -2), "core"),
    ("PCC", (-8, -56, 26), "core"),
    ("dMPFC", (0, 52, 26), "dorsal medial"),
    ("TPJ", (-54, -54, 28), "dorsal medial"),
    ("LTC", (-60, -24, -18), "dorsal medial"),
    ("TempP", (-50, 14, -40), "dorsal medial"),
    ("vMPFC", (0, 26, -18), "medial temporal"),
    ("pIPL", (-44, -74, 32), "medial temporal"),
    ("Rsp", (-14, -52, 8), "medial temporal"),
    ("PHC", (-28, -40, -12), "medial temporal"),
    ("HF", (-22, -20, -26), "medial temporal"),
]

LABELS = [s[0] for s in DMN_SEEDS]
COORDS = [s[1] for s in DMN_SEEDS]
SUBSYSTEMS = [s[2] for s in DMN_SEEDS]
