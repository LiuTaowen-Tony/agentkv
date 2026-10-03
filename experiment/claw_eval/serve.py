"""Enable deterministic indexed writes in the server and its spawned workers.

AgentKV's prefill query ring wraps multiple input tokens onto the same slot.
Default CUDA index_put does not guarantee the final writer; deterministic mode
preserves ordered writes. Keep this at module scope for multiprocessing spawn.
"""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import torch

torch.use_deterministic_algorithms(True)

if __name__ == '__main__':
    from minisgl.server import launch_server

    launch_server()
