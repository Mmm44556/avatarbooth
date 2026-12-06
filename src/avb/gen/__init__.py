"""Generation: Generator interface and backends. Must not import avb.booth.

CUDA-only libraries (torch, streamdiffusion, tensorrt) are imported lazily
inside the backend that needs them, never at package import time.
"""
