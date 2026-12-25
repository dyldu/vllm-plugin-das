# SPDX-License-Identifier: Apache-2.0
"""Check worker-local glibc calls without changing the test runner."""

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock, call

import pytest

from hcu_vllm_das.models.hy_v4_flash import pcp_heap as heap


@pytest.mark.parametrize("single, pad", [(False, 16), (True, 256)])
def test_worker(monkeypatch, single, pad):
    libc = Mock()
    libc.mallopt.return_value = 1
    monkeypatch.setattr(heap, "_glibc", lambda: libc)
    probe = Mock(return_value=single)
    monkeypatch.setattr(heap, "_single_arena", probe)
    assert heap.tune_heap()
    probe.assert_called_once_with(libc)
    assert libc.mallopt.call_args_list == [
        call(-8, 1), call(-2, pad * 1024**2), call(-1, 2 * pad * 1024**2),
    ]


def test_missing_heap_statistics():
    assert not heap._single_arena(NS())
    libc = Mock()
    libc.open_memstream.return_value = None
    assert not heap._single_arena(libc)
    libc.malloc_info.assert_not_called()


def test_missing_or_incompatible_allocator(monkeypatch):
    monkeypatch.setattr(heap.ctypes, "CDLL", Mock(side_effect=OSError))
    assert not heap.tune_heap()
    monkeypatch.setattr(heap.ctypes, "CDLL", Mock(side_effect=[
        NS(gnu_get_libc_version=True, malloc=1), NS(malloc=2),
    ]))
    assert not heap.tune_heap()


def test_refused_arena_limit_keeps_padding(monkeypatch):
    libc = Mock()
    libc.mallopt.side_effect = [0, 1, 1]
    monkeypatch.setattr(heap, "_glibc", lambda: libc)
    assert heap.tune_heap()
    assert libc.mallopt.call_args_list == [
        call(-8, 1), call(-2, 16 * 1024**2), call(-1, 32 * 1024**2),
    ]


def test_refused_option(monkeypatch):
    libc = Mock()
    libc.mallopt.return_value = 0
    monkeypatch.setattr(heap, "_glibc", lambda: libc)
    assert not heap.tune_heap()


def test_real_heap_in_child():
    if heap._glibc() is None:
        pytest.skip("requires glibc with no malloc interposition")
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve())],
                   check=True, timeout=30)


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor
    import os

    second = heap._glibc()
    assert isinstance(heap._single_arena(second), bool)
    before = dict(os.environ)
    assert heap.tune_heap()
    assert dict(os.environ) == before

    def allocate(n):
        return sum(len(bytearray(n)) for _ in range(500))

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(allocate, range(8000, 8016))) == [
            n * 500 for n in range(8000, 8016)
        ]
    data = [bytearray(8192) for _ in range(6000)]
    assert sum(len(buf) for buf in data) == 8192 * 6000
    del data
