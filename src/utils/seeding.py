import random
import numpy as np

def set_global_seed(seed: int):
    """Enforces absolute reproducibility by seeding all primary RNG backends."""
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    # Note: Gymnasium env.reset(seed=seed) must also be called in training loop.
