# SPDX-License-Identifier: Apache-2.0
"""Check worker eligibility and glibc calls without changing the test runner."""

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock, call

import pytest

from hcu_vllm_das.models.hy_v4_flash import pcp_heap as heap


def _producer():
    return NS(
        kv_transfer_config=NS(kv_role="kv_producer"),
        model_config=NS(max_model_len=262144),
        parallel_config=NS(tensor_parallel_size=1, prefill_context_parallel_size=8,
                           data_parallel_size=1, pipeline_parallel_size=1,
                           decode_context_parallel_size=1, enable_expert_parallel=True),
    )


def test_other_roles_and_topologies(monkeypatch):
    get_libc = Mock()
    monkeypatch.setattr(heap, "_glibc", get_libc)
    cfg = _producer()
    cfg.kv_transfer_config.kv_role = "kv_consumer"
    assert not heap.tune_heap(cfg)
    cfg = _producer()
    cfg.parallel_config.prefill_context_parallel_size = 4
    assert not heap.tune_heap(cfg)
    get_libc.assert_not_called()


@pytest.mark.parametrize("length, single, pad", [
    (None, True, 16), (61440, True, 16), (262143, True, 16),
    (262144, False, 16), (262144, True, 256), (524288, True, 256),
])
def test_producer(monkeypatch, length, single, pad):
    libc = Mock()
    libc.mallopt.return_value = 1
    monkeypatch.setattr(heap, "_glibc", lambda: libc)
    probe = Mock(return_value=single)
    monkeypatch.setattr(heap, "_single_arena", probe)
    config = _producer()
    config.model_config.max_model_len = length
    assert heap.tune_heap(config)
    assert probe.call_count == int((length or 0) >= 262144)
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
    assert not heap.tune_heap(_producer())
    monkeypatch.setattr(heap.ctypes, "CDLL", Mock(side_effect=[
        NS(gnu_get_libc_version=True, malloc=1), NS(malloc=2),
    ]))
    assert not heap.tune_heap(_producer())


def test_refused_arena_limit_keeps_padding(monkeypatch):
    libc = Mock()
    libc.mallopt.side_effect = [0, 1, 1]
    monkeypatch.setattr(heap, "_glibc", lambda: libc)
    assert heap.tune_heap(_producer())
    assert libc.mallopt.call_args_list == [
        call(-8, 1), call(-2, 16 * 1024**2), call(-1, 32 * 1024**2),
    ]


def test_refused_option(monkeypatch):
    libc = Mock()
    libc.mallopt.return_value = 0
    monkeypatch.setattr(heap, "_glibc", lambda: libc)
    assert not heap.tune_heap(_producer())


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
    assert heap.tune_heap(_producer())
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
