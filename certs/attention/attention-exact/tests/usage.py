"""Linux high-water marks for the running image and its waited children."""
from pathlib import Path
from resource import RUSAGE_CHILDREN, getrusage


def peak_kib():
    # ru_maxrss for SELF can include a launcher that exec'ed this interpreter.
    # VmHWM starts with this image. CHILDREN includes terminated descendants.
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmHWM:'):
            return max(int(line.split()[1]), getrusage(RUSAGE_CHILDREN).ru_maxrss)
    raise ValueError('Linux VmHWM unavailable')
