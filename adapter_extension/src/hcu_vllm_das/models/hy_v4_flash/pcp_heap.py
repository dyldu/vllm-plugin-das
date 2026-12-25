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


def _single_arena(libc):
    """Check actual glibc heaps once. A late arena limit cannot remove old heaps."""
    try:
        stream = libc.open_memstream
        info = libc.malloc_info
        close = libc.fclose
        release = libc.free
    except AttributeError:
        return False
    ptr = ctypes.c_void_p
    size = ctypes.c_size_t
    stream.argtypes = (ctypes.POINTER(ptr), ctypes.POINTER(size))
    stream.restype = ptr
    info.argtypes = (ctypes.c_int, ptr)
    info.restype = ctypes.c_int
    close.argtypes = (ptr,)
    close.restype = ctypes.c_int
    release.argtypes = (ptr,)
    release.restype = None
    buffer, length = ptr(), size()
    handle = stream(ctypes.byref(buffer), ctypes.byref(length))
    if not handle:
        return False
    try:
        try:
            status = info(0, handle)
        finally:
            closed = close(handle)
        if status or closed or not buffer.value:
            return False
        snapshot = ctypes.string_at(buffer, length.value)
        return (snapshot.count(b"<heap ") == 1
                and b'<heap nr="0">' in snapshot and b"</malloc>" in snapshot)
    finally:
        if buffer.value:
            release(buffer)


def tune_heap(config):
    """Run at worker creation, outside the request path and the parent."""
    if not is_pcp8_producer(config):
        return False
    libc = _glibc()
    if libc is None:
        return False
    # This only limits future arenas. glibc does not destroy existing
    # arenas or promise to reset a previously cached arena limit.
    limited = libc.mallopt(_M_ARENA_MAX, 1) == 1
    if not limited:
        _LOG.warning("glibc declined the PCP worker arena limit")
    length = getattr(config.model_config, "max_model_len", 0) or 0
    # Avoid a large per-heap reserve if workers already have several heaps.
    reserve = limited and length >= 262144 and _single_arena(libc)
    pad = (256 if reserve else 16) * _MIB
    if (libc.mallopt(_M_TOP_PAD, pad) != 1
            or libc.mallopt(_M_TRIM_THRESHOLD, 2 * pad) != 1):
        _LOG.warning("glibc did not apply all PCP worker heap settings")
        return False
    return True
