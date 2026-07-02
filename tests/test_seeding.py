import numpy as np
import random
from src.utils.seeding import set_global_seed

def test_seeding_reproducibility():
    # Set seed 42
    set_global_seed(42)
    val1_py = random.random()
    val1_np = np.random.rand()
    
    # Set seed 42 again
    set_global_seed(42)
    val2_py = random.random()
    val2_np = np.random.rand()
    
    assert val1_py == val2_py, "Python random seed failed reproducibility"
    assert val1_np == val2_np, "NumPy random seed failed reproducibility"
    
    # Set seed 100 (different seed)
    set_global_seed(100)
    val3_py = random.random()
    val3_np = np.random.rand()
    
    assert val1_py != val3_py, "Different seeds produced identical Python random values"
    assert val1_np != val3_np, "Different seeds produced identical NumPy random values"
