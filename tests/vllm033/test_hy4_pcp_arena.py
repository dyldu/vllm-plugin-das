# SPDX-License-Identifier: Apache-2.0
"""Exercise admission on CPU and the native hook in a disposable process."""

import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

_SOURCE = (Path(__file__).resolve().parents[2] /
           "adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/pcp_host_memory.py")
_spec = importlib.util.spec_from_file_location("pcp_host_memory", _SOURCE)
memory = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(memory)


def _producer():
    return NS(
        kv_transfer_config=NS(kv_role="kv_producer"),
        model_config=NS(max_model_len=262144),
        parallel_config=NS(tensor_parallel_size=1, prefill_context_parallel_size=8,
                           data_parallel_size=1, pipeline_parallel_size=1,
                           decode_context_parallel_size=1, enable_expert_parallel=True),
    )


@pytest.mark.parametrize("length, slots", [(None, 4), (61440, 4), (262143, 4),
                                           (262144, 96), (524288, 96)])
def test_automatic_reuse(monkeypatch, length, slots):
    helper = Mock()
    monkeypatch.setattr(memory, "_supported", lambda: True)
    monkeypatch.setattr(memory, "_arena", lambda: helper)
    config = _producer()
    config.model_config.max_model_len = length
    assert memory.configure_worker(config)
    helper.large_capacity.assert_called_once_with(slots)
    helper.enable.assert_called_once_with(True)
    helper.enable_large.assert_called_once_with(True)


def test_guarded_worker(monkeypatch):
    build = Mock()
    monkeypatch.setattr(memory, "_arena", build)
    monkeypatch.setattr(memory, "_supported", lambda: True)
    cfg = _producer()
    cfg.kv_transfer_config.kv_role = "kv_consumer"
    assert not memory.configure_worker(cfg)
    cfg.kv_transfer_config = None
    assert not memory.configure_worker(cfg)
    for field in ("prefill_context_parallel_size", "tensor_parallel_size",
                  "pipeline_parallel_size", "data_parallel_size",
                  "decode_context_parallel_size", "enable_expert_parallel"):
        cfg = _producer()
        setattr(cfg.parallel_config, field, False if field == "enable_expert_parallel" else 2)
        assert not memory.configure_worker(cfg)
    monkeypatch.setattr(memory, "_supported", lambda: False)
    assert not memory.configure_worker(_producer())
    build.assert_not_called()


@pytest.mark.parametrize("error", [
    FileNotFoundError(), ImportError(), RuntimeError(),
    subprocess.CalledProcessError(1, "cc"), subprocess.TimeoutExpired("cc", 30),
])
def test_unavailable_helper(monkeypatch, error):
    monkeypatch.setattr(memory, "_supported", lambda: True)
    monkeypatch.setattr(memory, "_arena", Mock(side_effect=error))
    assert not memory.configure_worker(_producer())


@pytest.mark.parametrize("slots", [4, 96])
def test_reuse_and_release_in_subprocess(slots):
    if (not memory._supported() or not shutil.which("cc")
            or not (Path(sysconfig.get_path("include")) / "Python.h").is_file()):
        pytest.skip("requires Linux CPython 3.12, C compiler and Python headers")
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), str(slots)],
                   timeout=90, check=True)


def _exercise():
    from concurrent.futures import ThreadPoolExecutor
    import os
    cache = memory._arena()
    assert memory._arena() is cache

    def frames(locals_count):
        # Large local arrays induce the interpreter to allocate a new stack chunk.
        fields = ''.join(f'  x{i} = i\n' for i in range(locals_count))
        namespace = {}
        exec('def probe(i, depth):\n if i == -1:\n'+fields+
             ' return probe(i+1, depth-1) if depth else i\n', namespace)
        return namespace['probe']

    small = frames(2150)
    large = frames(4200)
    assert not cache.stats()['enabled']
    assert cache.stats()['capacity1m'] == 4
    for bad in (0, -1, 97, True, 4., '96', None):
        try:
            cache.large_capacity(bad)
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError(bad)
    slots = int(sys.argv[1])
    cache.large_capacity(slots)
    assert cache.stats()['capacity1m'] == slots and cache.stats()['slots1m'] == 0
    for enabled in (False, True, False, True):
        cache.enable(enabled)
        before = cache.stats()
        for i in range(6000):
            assert small(i, 0) == i
        after = cache.stats()
        assert after['slots'] <= 8
        if enabled:
            assert after['alloc32']-before['alloc32'] >= 6000
            assert after['reused']-before['reused'] >= 5999
        else:
            assert after['slots'] == 0 and after['reused'] == before['reused']

    def mixed(offset):
        for i in range(220):
            depth = (i+offset) % 15
            assert small(i, depth) == large(i, depth) == i + depth
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(mixed, range(16)))
    assert cache.stats()['slots'] <= 8
    # Create and release object pools in a temporary wave of allocations.
    # Neither bank may supply a pointer to the other one.
    assert not cache.stats()['large_enabled']
    cache.enable_large(True)
    before = cache.stats()
    for trial in range(6):
        blocks = [bytearray(395) for _ in range(28000)]
        assert sum(x[0] for x in blocks) == 0
        for x in blocks:
            x[0] = trial + 1
        del blocks, x
        assert 0 < cache.stats()['slots1m'] <= slots
        assert mixed(trial)
    after = cache.stats()
    assert after['alloc1m'] > before['alloc1m']
    assert after['reused1m'] > before['reused1m']
    cache.enable_large(False)
    assert not cache.stats()['large_enabled'] and cache.stats()['slots1m'] == 0
    assert cache.stats()['enabled']
    cache.enable_large(True)
    blocks = [bytearray(395) for _ in range(20000)]
    del blocks
    assert 0 < cache.stats()['slots1m'] <= slots
    cache.large_capacity(slots)
    with pytest.raises(RuntimeError):
        cache.large_capacity(4 if slots == 96 else 96)
    # Approximate the transient integer lists used for three long prompts.
    for i in range(2):
        before = cache.stats()
        data = [list(range(1000, 257000)) for _ in range(6)]
        assert all(len(x) == 256000 and x[-1] == 256999 for x in data)
        del data
        after = cache.stats()
        assert 0 < after['slots1m'] <= slots
        if slots == 96:
            assert after['slots1m'] > 32
            if i:
                assert after['reused1m'] - before['reused1m'] >= 32
    cache.enable_large(False)
    assert cache.stats()['slots1m'] == 0
    cache.enable_large(True)
    child = os.fork()
    if child == 0:
        try:
            os._exit(0 if mixed(12) else 1)
        except BaseException:
            os._exit(1)
    assert os.waitpid(child, 0)[1] == 0
    cache.enable(False)
    assert not cache.stats()['enabled'] and cache.stats()['slots'] == 0
    assert cache.stats()['slots1m'] == 0
    print(cache.stats())


if __name__ == '__main__':
    _exercise()
