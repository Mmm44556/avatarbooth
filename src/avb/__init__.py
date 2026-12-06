"""avatarbooth: real-time AI avatar booth.

Importing this package must never import torch / streamdiffusion / tensorrt;
those are imported lazily inside the CUDA backend only.
"""

__version__ = "0.1.0"
