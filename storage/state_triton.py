"""Optional Triton imports shared by the fixed state kernels."""
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None
