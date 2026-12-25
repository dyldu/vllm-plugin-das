# SPDX-License-Identifier: Apache-2.0
"""Process-local glibc tuning for an admitted HY4 Flash PCP8 producer."""

import ctypes
import logging
import sys

from .pcp_host_memory import is_pcp8_producer

_LOG = logging.getLogger(__name__)
_MIB = 1024 * 1024
# glibc malloc.h. These options apply to future heap growth and trimming.
_M_TRIM_THRESHOLD = -1
_M_TOP_PAD = -2
_M_ARENA_MAX = -8


def _glibc():
    if sys.platform != "linux":
        return None
    try:
        libc = ctypes.CDLL("libc.so.6")
        process = ctypes.CDLL(None)
        # Skip non-glibc runtimes and processes with a replacement malloc.
        if (not hasattr(libc, "gnu_get_libc_version")
                or ctypes.cast(libc.malloc, ctypes.c_void_p).value
                != ctypes.cast(process.malloc, ctypes.c_void_p).value):
            return None
        libc.mallopt.argtypes = (ctypes.c_int, ctypes.c_int)
        libc.mallopt.restype = ctypes.c_int
        return libc
    except (AttributeError, OSError):
        return None


def tune_heap(config):
    """Run at worker creation, outside the request path and the parent."""
    if not is_pcp8_producer(config):
        return False
    libc = _glibc()
    if libc is None:
        return False
    # This only limits future arenas. glibc does not destroy existing
    # arenas or promise to reset a previously cached arena limit.
    if libc.mallopt(_M_ARENA_MAX, 1) != 1:
        _LOG.warning("glibc declined the PCP worker arena limit")
    pad = 16 * _MIB
    if (libc.mallopt(_M_TOP_PAD, pad) != 1
            or libc.mallopt(_M_TRIM_THRESHOLD, 2 * pad) != 1):
        _LOG.warning("glibc did not apply all PCP worker heap settings")
        return False
    return True
