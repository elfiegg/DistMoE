# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Programmatic dependent launch (PDL) for the BF16 and block-scaled inference chains.

With PDL a kernel is scheduled while its predecessor finishes. Every PDL-capable
kernel (Triton ``PDL``, CuTe ``use_pdl``) waits (``griddepcontrol.wait``) before
its first global read or write, so it still sees all of the predecessor's
results, and then lets its own successor launch. Only the launch latency and the
predecessor's tail overlap:

    without PDL:  [kernel A ......][gap][kernel B ......]
    with PDL:     [kernel A ......]
                         [B scheduled, waits][kernel B ......]

A launch sets ``launch_pdl`` only for a kernel compiled with its wait.
``pdl_launch_kwargs`` returns both together.

``DIST_MOE_DISABLE_PDL=1`` turns PDL off for every launch (to time with and
without PDL, or to rule out a race). A missing wait usually shows up only under CUDA-graph replay.
The ``*_inference_pdl_graph_matches_non_pdl`` tests check it.

BF16 inference launches with PDL only for calls of up to
``BF16_PDL_MAX_TOKENS_PER_GPU`` tokens per GPU. Larger calls launch without it.

Training launches without PDL: eager fwd+bwd at EP 4 was slower with it in some
runs. The cause is not found: some runs without PDL were slow too, less often.

TODO: find what makes those EP 4 runs slow, and turn PDL on for training once it
no longer loses.
"""

import contextlib
import os
import threading
from collections.abc import Iterator

import triton
import triton.language as tl

_STATE = threading.local()
# Read once, at import.
_PDL_DISABLED = os.environ.get("DIST_MOE_DISABLE_PDL") == "1"
# BF16 inference launches with PDL only up to this many tokens per GPU. PDL hides
# launch gaps, which matter at decode. At prefill the BF16 chain ran 0.2-1.9% slower
# per layer with PDL (8k-32k tokens per GPU, EP 4). 512 is the largest decode size
# timed.
# TODO: timed at EP 4 and top-8 only. The routing gates count route slots per rank
# (tokens x top-k), but this cap counts tokens. Switch it to route slots if a top-16
# model shows a PDL cost at 257-512 tokens per GPU.
BF16_PDL_MAX_TOKENS_PER_GPU = 512


def pdl_enabled() -> bool:
    """Return whether launches on this thread use programmatic dependent launch."""
    return getattr(_STATE, "enabled", False)


def pdl_launch_kwargs() -> dict[str, bool]:
    """Return the Triton launch kwargs for this thread: the kernel's ``PDL`` and ``launch_pdl``."""
    enabled = pdl_enabled()
    return {"PDL": enabled, "launch_pdl": enabled}


@contextlib.contextmanager
def pdl_launches(enabled: bool) -> Iterator[None]:
    """Make PDL-capable launches inside the block use PDL when ``enabled``.

    Example:
        >>> with pdl_launches(config.inference):
        ...     swiglu_fwd(...)  # launched with PDL in inference
    """
    previous = pdl_enabled()
    _STATE.enabled = enabled and not _PDL_DISABLED
    try:
        yield
    finally:
        _STATE.enabled = previous


@triton.jit
def pdl_wait_then_release(PDL: tl.constexpr):
    """Wait for the previous kernel, then release the next. Call it before the first global access.

    previous kernel ... done | this kernel: wait -> release -> body
                             | next kernel:          launch -> wait (until this one ends)
    """
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
