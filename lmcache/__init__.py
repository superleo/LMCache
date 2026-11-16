# SPDX-License-Identifier: Apache-2.0

# First Party
from lmcache.v1.common.kv_format.detectors import vllm as _vllm_kv_detector
from lmcache.v1.common.logging import init_logger

# --------------------------
# Backend instance & Device detection
# --------------------------
from lmcache.v1.platform import torch_dev as torch_dev
from lmcache.v1.platform import torch_device_type as torch_device_type

# common cannot import platform. The shared vLLM detector reads this name
# to keep the 584-byte DSV4.1 geometry on MUSA only.
_vllm_kv_detector.torch_device_type = torch_device_type

try:
    # First Party
    from lmcache._version import __version__
except ImportError:
    __version__ = "unknown"

logger = init_logger(__name__)

__all__ = ["__version__", "torch_dev", "torch_device_type"]


try:
    # First Party
    from lmcache.v1.platform import resolve_device_ops

    device_ops = resolve_device_ops(torch_device_type)
    __all__.append("device_ops")
except Exception as exc:
    logger.warning(
        "No compute backend loaded; CLI-only mode (torch/numba not installed). "
        "Reason: %s",
        exc,
    )
