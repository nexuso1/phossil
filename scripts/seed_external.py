"""Start one external predictor's CLI in its own Python environment at seed 42."""
import random
import runpy
import sys
from pathlib import Path

import numpy as np
import torch


if __name__ == '__main__':
    family = sys.argv[1]
    sys.argv = sys.argv[2:]
    entry = Path(sys.argv[0]).resolve()
    sys.path[0] = str(entry.parent)
    if family == 'phosf3c':
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
    else:
        import keras
        keras.utils.set_random_seed(42)
    runpy.run_path(str(entry), run_name='__main__')
