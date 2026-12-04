# SPDX-License-Identifier: Apache-2.0
"""Framework-free startup selection for precomputed static LPLB."""
import os

STATIC_PROBS_ENV = 'VLLM_EXPERIMENTAL_LPLB_STATIC_PROBS'


def static_probs_path():
    """The path itself opts in, matching SGLang's static-probability entry."""
    value = os.environ.get(STATIC_PROBS_ENV)
    if not value:
        return None
    if not value.strip():
        raise ValueError(f'{STATIC_PROBS_ENV} must name a probability file')
    return os.path.abspath(os.path.expanduser(value))
