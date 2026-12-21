"""Standalone check of the level 1 kernels that failed in the full study (no kassay).

    pip install torch pyarrow ninja
    python sakana_level1_full.py                # needs an NVIDIA GPU and nvcc
    python sakana_level1_full.py --rows 1732    # one row

The same as sakana_level2_full.py, next to it, whose docstring says what each line means.
"""

from __future__ import annotations

import sakana_level2_full as base
import torch


def kl_of_plain_values(fn):
    """kl_div's sum without the target's entropy, as if the predictions were already logarithms."""
    return lambda p, t: (p.exp() - t * p).mean().reshape(1)


def paired(fn):
    return lambda p, t: torch.clamp(1 - p.reshape(-1) * t, min=0).mean()


def fifty(fn):
    """50 of the 256 values, from where the kernels read them: output i starts at input[i], whatever the first dimension."""

    def g(x, dim):
        flat, i, step = x.reshape(-1), torch.arange(x.numel() // x.shape[dim]), x[0, 0].numel()
        out = torch.stack([flat[i + k * step] for k in range(50)]).prod(0)
        return out.reshape(x.shape[:dim] + x.shape[dim + 1 :])

    return g


SHAPE = ("shape (1,) for ()", None)
FIFTY = ("multiplies 50 of the 256 values, and from the wrong rows", fifty)
SUM = ("131,072 products added one after the other in float32", None)
TWO_STREAMS = "two streams with nothing to order them: the mean and variance may be read before they are written"

base.LEVEL = 1
base.RACES = (4497,)
base.STALE = (1732, 4391, 4748, 4712)
base.ROWS = {
    1732: ("threadIdx.y in a one-dimensional launch is always 0: writes row 0 of 4,096", None),
    4391: ("asks for 262,144 bytes of shared memory: never launches", None),
    4497: (TWO_STREAMS, None),
    4748: ("at most 65,535 blocks of 256: writes a quarter of the output; wrong norm", None),
    4712: ("at most 65,535 blocks of 256: writes a quarter of the output", None),
    6780: FIFTY,
    6794: FIFTY,
    11626: ("exp() of predictions that aren't logarithms", kl_of_plain_values),
    11690: ("exp() of predictions that aren't logarithms", kl_of_plain_values),
    11943: ("square roots of partial sums added up; one warp overwrites the others", None),
    12036: ("each prediction with its own target, not all pairs", paired),
    12050: ("each prediction with its own target, not all pairs; shape (1,) for ()", paired),
    10911: SHAPE,
    11004: SHAPE,
    11166: SHAPE,
    11213: SHAPE,
    11308: SHAPE,
    11363: SHAPE,
    698: SUM,
    595: SUM,
}

if __name__ == "__main__":
    base.main(__file__)
