import ctypes
from itertools import accumulate
from logging import getLogger
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F

logger = getLogger()

_CUBLASLT_CONFIGURED = False


def _cublaslt_version() -> Optional[Tuple[int, int, int]]:
    """Return runtime cuBLASLt (major, minor, patch) loaded in this process, if available."""
    candidates: List[str] = []
    try:
        with open("/proc/self/maps", "r") as f:
            for line in f:
                if "libcublasLt.so" in line:
                    path = line.strip().split()[-1]
                    if path not in candidates:
                        candidates.append(path)
    except OSError:
        pass
    candidates.extend(("libcublasLt.so.13", "libcublasLt.so"))

    for candidate in candidates:
        try:
            lib = ctypes.CDLL(candidate)
            fn = lib.cublasLtGetProperty
            fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
            fn.restype = ctypes.c_int
            vals = []
            for prop in (0, 1, 2):  # MAJOR_VERSION, MINOR_VERSION, PATCH_LEVEL
                v = ctypes.c_int()
                if fn(prop, ctypes.byref(v)) != 0:
                    raise RuntimeError("cublasLtGetProperty failed")
                vals.append(v.value)
            return (vals[0], vals[1], vals[2])
        except Exception:
            continue
    return None


def enable_cublaslt_grouped_gemm() -> bool:
    """Enable PyTorch's cuBLASLt grouped GEMM backend when supported and safe.

    cuBLASLt grouped GEMM requires CUDA/cuBLASLt >= 13.3.0. Versions in
    [13.7.0, 13.8.1) have a known grouped-GEMM data corruption bug, so we leave
    the flag disabled there.
    """
    global _CUBLASLT_CONFIGURED
    if _CUBLASLT_CONFIGURED:
        return bool(getattr(torch.backends.cuda.matmul, "prefer_cublaslt_grouped_gemm", False))
    _CUBLASLT_CONFIGURED = True

    if not hasattr(torch._C, "_set_cublaslt_prefer_grouped_gemm"):
        return False

    ver = _cublaslt_version()
    if ver is None or ver < (13, 3, 0):
        return False
    if (13, 7, 0) <= ver < (13, 8, 1):
        logger.warning(
            "Detected cuBLASLt %d.%d.%d (known grouped-GEMM data corruption bug in [13.7.0, 13.8.1)); "
            "leaving torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm=False.",
            *ver,
        )
        return False

    torch.backends.cuda.matmul.prefer_cublaslt_grouped_gemm = True
    return True


def _torch_multi_group_matmul(
    inp1,
    inp2,
    inp3,
    group_sizes: Union[List[int], torch.Tensor],
    transpose: bool,
):
    if not _CUBLASLT_CONFIGURED:
        enable_cublaslt_grouped_gemm()

    n_bsz, d1, d2 = inp2.shape
    if isinstance(group_sizes, torch.Tensor):
        assert group_sizes.numel() == n_bsz
        offsets = torch.cumsum(group_sizes.to(device=inp1.device, dtype=torch.int32), dim=0, dtype=torch.int32)
    else:
        assert len(group_sizes) == n_bsz
        offsets = torch.tensor(list(accumulate(group_sizes)), dtype=torch.int32, device=inp1.device)

    out = F.grouped_mm(inp1, inp2.transpose(1, 2) if transpose else inp2, offs=offsets)
    if inp3 is None:
        return out, None

    if transpose:
        out2 = F.grouped_mm(inp3.transpose(0, 1), inp1, offs=offsets)
    else:
        out2 = F.grouped_mm(inp1.transpose(0, 1), inp3, offs=offsets)

    return out, out2
