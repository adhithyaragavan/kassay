"""kassay: fuzz-test GPU kernels against a reference, and generate kernels that are verified before they are trusted."""

from .check import Report, assert_correct, check
from .registry import verify
from .spec import T, TensorSpec, upcast

__all__ = ["check", "assert_correct", "verify", "T", "TensorSpec", "Report", "upcast"]
__version__ = "0.1.0"
