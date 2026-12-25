# SPDX-License-Identifier: Apache-2.0
"""Bounded CPython arena reuse inside an admitted Flash PCP worker."""

from functools import cache
import logging
from pathlib import Path
import sys

_LOG = logging.getLogger(__name__)


def is_pcp8_producer(config):
    # The factory has already checked the Flash model, V2, PCP and gfx936.
    p = config.parallel_config
    return (
        getattr(config.kv_transfer_config, "kv_role", None) == "kv_producer"
        and (p.tensor_parallel_size, p.prefill_context_parallel_size,
             p.data_parallel_size, p.pipeline_parallel_size,
             p.decode_context_parallel_size) == (1, 8, 1, 1, 1)
        and p.enable_expert_parallel
    )


def _supported():
    return (
        sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 12)
        and sys.platform == "linux" and sys.maxsize > 2**32
        and not hasattr(sys, "gettotalrefcount")
    )


@cache
def _arena():
    # Keep the wheel pure Python. Build once at worker startup in a private
    # directory, never in a request, the installed package or a shared cache.
    import importlib.util
    import shlex
    import subprocess
    import sysconfig
    import tempfile

    source = Path(__file__).resolve().parents[2] / "csrc/hy4_pcp_arena.c"
    name = "_hy4_pcp_arena"
    with tempfile.TemporaryDirectory(prefix="hy4-pcp-") as directory:
        target = Path(directory) / (name + sysconfig.get_config_var("EXT_SUFFIX"))
        cc = shlex.split(sysconfig.get_config_var("CC") or "cc")
        subprocess.run(
            [*cc, "-shared", "-fPIC", "-O2", "-std=c11",
             "-I" + sysconfig.get_path("include"), str(source), "-o", str(target)],
            check=True, capture_output=True, timeout=30,
        )
        spec = importlib.util.spec_from_file_location(name, target)
        if spec is None or spec.loader is None:
            raise ImportError("cannot load the PCP arena helper")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def configure_worker(config):
    """Called after cache initialization, only from FlashPCPModelRunner."""
    if not is_pcp8_producer(config) or not _supported():
        return False
    import subprocess

    try:
        helper = _arena()
        # Prefer a larger bank only for long contexts. The bound is a
        # retention ceiling, not an up-front allocation.
        length = getattr(config.model_config, "max_model_len", 0) or 0
        helper.large_capacity(96 if length >= 262144 else 4)
        helper.enable(True)
        helper.enable_large(True)
    except (ImportError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        _LOG.warning("Skipping PCP arena reuse (%s)", type(exc).__name__)
        return False
    return True
