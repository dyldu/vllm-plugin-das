# SPDX-License-Identifier: Apache-2.0
"""No model, RPCs or HCU device required for the offline score check."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def scores(monkeypatch):
    path = (Path(__file__).resolve().parents[2]
            / "adapter_extension/tools/check_hy4_pcp_scores.py")
    spec = importlib.util.spec_from_file_location("audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reference = torch.tensor([[0., 1.], [2., 3.]])
    direct = Mock(return_value=reference)
    expanded = Mock(return_value=reference.clone())
    name = "hcu_vllm_das.models.hy_v4_flash."
    monkeypatch.setitem(sys.modules, name + "pcp_grouped_mqa", NS(grouped_logits=direct))
    monkeypatch.setitem(sys.modules, name + "pcp_mqa_expand", NS(expanded_logits=expanded))
    args = (reference, None, None, None, torch.tensor([1, 0]),
            torch.tensor([[11], [22], [33]]), 2)
    return module.audit_scores, args, direct, expanded


def test_same_bits_and_row_owners(scores):
    audit, args, direct, expanded = scores
    assert audit(*args) == dict(rows=2, width=2, requests=3, scores=4, mismatches=0)
    assert expanded.call_count == direct.call_count == 1
    assert expanded.call_args.args[-2] is args[-2]
    assert torch.equal(direct.call_args.args[-2], torch.tensor([[22], [11]]))


def test_signed_zero_and_single_bit(scores):
    audit, args, direct, expanded = scores
    expanded.return_value[0, 0] = -0.
    assert torch.equal(direct.return_value, expanded.return_value)
    assert audit(*args)["mismatches"] == 1
    expanded.return_value.view(torch.int32)[1, 0] ^= 1
    assert audit(*args)["mismatches"] == 2


@pytest.mark.parametrize("bad", [torch.zeros(2, 1), torch.zeros(2, 2).half()])
def test_contract(scores, bad):
    audit, args, direct, expanded = scores
    expanded.return_value = bad
    with pytest.raises(ValueError):
        audit(*args)


def test_no_graph_capture(scores, monkeypatch):
    audit, args, direct, expanded = scores
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="graph capture"):
        audit(NS(is_cuda=True), *args[1:])
    direct.assert_not_called()
    expanded.assert_not_called()
