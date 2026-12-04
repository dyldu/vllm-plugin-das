#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Re-solve a SGLang physical-mass artifact for the actual runtime EP on CPU."""
from __future__ import annotations

import argparse
import json

from hcu_vllm_das.static_lplb_artifact import recompute_static_lplb_artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target-ep-size", required=True, type=int)
    parser.add_argument("--num-logical-experts", required=True, type=int)
    parser.add_argument("--source-ep-size", type=int)
    parser.add_argument("--model-name")
    args = parser.parse_args()
    artifact = recompute_static_lplb_artifact(
        args.input,
        args.output,
        target_ep_size=args.target_ep_size,
        num_logical_experts=args.num_logical_experts,
        source_ep_size=args.source_ep_size,
        model_name=args.model_name,
    )
    print(json.dumps({
        "artifact": artifact.source_path,
        "sha256": artifact.source_sha256,
        "ep_size": artifact.ep_size,
        "num_layers": artifact.num_layers,
        "num_physical_experts": artifact.num_physical_experts,
        "replica_width": artifact.replica_map.shape[-1],
    }))


if __name__ == "__main__":
    main()
