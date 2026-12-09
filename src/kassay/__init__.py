"""kassay: fuzz-test GPU kernels against a reference, and generate kernels that are verified before they are trusted."""

from .check import Report, assert_correct, check
from .judge import Policy, Verdict, judge, reward
from .registry import verify
from .spec import T, TensorSpec, upcast

__all__ = ["check", "assert_correct", "verify", "T", "TensorSpec", "Report", "upcast", "judge", "Verdict", "Policy", "reward"]
__version__ = "0.1.0"
