"""Initialize CPU pools before worker code can fork CUDA DataLoaders.

Only the protected worker's PYTHONPATH includes this directory. Python children
inherit it, so exec-based proxy trainers receive the same initialization as the
top-level search process. This does not initialize CUDA or change resource limits.
"""

import torch

# PyTorch 2.4.1 may first create a host-sized Caffe2 pool when DataLoader workers
# and pin-memory threads call set_num_threads. Initialize and shrink it before
# those concurrent forks/threads, including when OMP_NUM_THREADS is already 1.
torch.set_num_threads(1)
