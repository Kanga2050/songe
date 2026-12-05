"""Machine-specific thresholds, read from the environment (the service unit sets
them). Unset, each one keeps upstream's behaviour, so upstream's tests hold.

SONGE_SWAP_GROWTH_MIN_GB / SONGE_SWAP_GROWTH_FRACTION: swap growth a guarded
child may cause before it counts as distress (upstream: any growth). With
vm.swappiness=100 the kernel swaps cold pages of long jobs with GBs free.
SONGE_CHILD_PREDICTION_CAP_GB: cap on "a fresh interpreter child may need as
much as this process" (a 35B trainer pins ~10 GB; its converter needs ~1).
SONGE_PSI_CRITICAL_FLOOR / SONGE_PSI_WARN_FLOOR: PSI percent below which a
stall is never critical / warn (int8 experts streaming from disk stall 30%+).
SONGE_RAM_RESERVE_FRACTION: RAM a Deep Dream leaves free (upstream 0.10).
"""

import os

GB = 2**30


def number(name, default):
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


SWAP_GROWTH_MIN = number("SONGE_SWAP_GROWTH_MIN_GB", 0.0) * GB
SWAP_GROWTH_FRACTION = number("SONGE_SWAP_GROWTH_FRACTION", 0.0)
CHILD_PREDICTION_CAP = number("SONGE_CHILD_PREDICTION_CAP_GB", 0.0) * GB
PSI_CRITICAL_FLOOR = number("SONGE_PSI_CRITICAL_FLOOR", 0.0)
PSI_WARN_FLOOR = number("SONGE_PSI_WARN_FLOOR", 0.0)
RAM_RESERVE_FRACTION = number("SONGE_RAM_RESERVE_FRACTION", 0.10)
