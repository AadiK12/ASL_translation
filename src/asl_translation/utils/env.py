"""Device, dtype, and environment resolution for the Phase 1 smoke test.

Kept dependency-light and import-safe: importing this module must not require a
GPU or trigger any model download.
"""

from __future__ import annotations

import importlib.util
import platform
from dataclasses import asdict, dataclass

import torch

VALID_DEVICES = ("auto", "cuda", "mps", "cpu")
VALID_DTYPES = ("auto", "float32", "float16", "bfloat16")

_DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


@dataclass
class EnvironmentInfo:
    """A snapshot of the runtime that is serialised into the smoke-test artifact."""

    platform: str
    python_version: str
    torch_version: str
    transformers_version: str | None
    torchcodec_available: bool
    cuda_available: bool
    mps_available: bool

    def to_dict(self) -> dict:
        return asdict(self)


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _transformers_version() -> str | None:
    try:
        import transformers  # noqa: PLC0415

        return transformers.__version__
    except Exception:
        return None


def probe_environment() -> EnvironmentInfo:
    """Collect backend availability and package versions without side effects."""
    return EnvironmentInfo(
        platform=platform.platform(),
        python_version=platform.python_version(),
        torch_version=torch.__version__,
        transformers_version=_transformers_version(),
        torchcodec_available=_module_available("torchcodec"),
        cuda_available=torch.cuda.is_available(),
        mps_available=bool(getattr(torch.backends, "mps", None))
        and torch.backends.mps.is_available(),
    )


def resolve_device(requested: str = "auto") -> str:
    """Resolve a concrete device string following the cuda -> mps -> cpu priority.

    ``auto`` picks the best available backend. An explicit request that is not
    available falls back to the priority order with the same logic, so the caller
    always receives a usable device.
    """
    if requested not in VALID_DEVICES:
        raise ValueError(f"device must be one of {VALID_DEVICES}, got {requested!r}")

    cuda = torch.cuda.is_available()
    mps = bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()

    if requested == "cuda" and cuda:
        return "cuda"
    if requested == "mps" and mps:
        return "mps"
    if requested == "cpu":
        return "cpu"

    # auto, or an explicit request whose backend is unavailable.
    if cuda:
        return "cuda"
    if mps:
        return "mps"
    return "cpu"


def resolve_dtype(requested: str, device: str) -> torch.dtype:
    """Resolve a torch dtype, with conservative per-device defaults for ``auto``.

    cuda  -> bfloat16 if supported else float16
    mps   -> float32 (MPS half-precision support is uneven)
    cpu   -> float32
    """
    if requested not in VALID_DTYPES:
        raise ValueError(f"dtype must be one of {VALID_DTYPES}, got {requested!r}")

    if requested != "auto":
        return _DTYPE_MAP[requested]

    if device == "cuda":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def safer_dtype(current: torch.dtype) -> torch.dtype | None:
    """Return a more conservative dtype to retry with, or ``None`` if already safest."""
    if current == torch.float32:
        return None
    return torch.float32


def dtype_to_str(dtype: torch.dtype) -> str:
    for name, value in _DTYPE_MAP.items():
        if value == dtype:
            return name
    return str(dtype).replace("torch.", "")
