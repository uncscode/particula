"""Stable Buck mode codes shared by host planning and Warp kernels."""

# Mode 0 is constant pressure. Existing checkpoints use 1 for the switch.
BUCK_MODES = {"auto": 1, "liquid": 2, "ice": 3}
BUCK_PHASES = {mode: phase for phase, mode in BUCK_MODES.items()}
