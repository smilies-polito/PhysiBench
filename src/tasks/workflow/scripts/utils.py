import numpy as np
import os

LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs.txt")

def test_maboss_physicell_correlation(path):
    maboss_matrix = np.loadtxt(os.path.join(path, "distance_matrix_PhysiBoSS.csv"), delimiter=",")
    physicell_matrix = np.loadtxt(os.path.join(path, "distance_matrix_PhysiCell.csv"), delimiter=",")
    print(np.corrcoef(maboss_matrix.flatten(), physicell_matrix.flatten()))

def set_log_Path(path):
    global LOG_PATH
    LOG_PATH = path
    
def print_and_log(value):
    value = str(value)
    print(value)
    with open(LOG_PATH, "a") as f:
        f.write(value + "\n")

# Time window of the behavioural signature (phase 0 and phase 1).
# The paper states "final six recorded time points"; PHYSIBENCH_SIGNATURE_FRAMES
# allows trying other windows without touching the default: "6" (default),
# "all" (all saved frames), or an integer N (last N).
import os as _os
import numpy as _np

def signature_window(alive_per_frame):
    spec = _os.environ.get("PHYSIBENCH_SIGNATURE_FRAMES", "6").strip().lower()
    a = _np.asarray(alive_per_frame)
    if spec == "all":
        return a
    return a[-int(spec):]
