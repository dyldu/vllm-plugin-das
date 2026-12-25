# SPDX-License-Identifier: Apache-2.0
"""Study single-group HY4 routing without registering a production router.

Top-k may return different IDs on ties. Keep the candidate in this test
until repeatability and model accuracy have been evaluated on the device.
"""

import pytest
import torch


def _route(logits, bias, *, grouped):
    raw = logits.sigmoid()
    adjusted = raw + bias.unsqueeze(0)
    if grouped:
        # Reference path: score one group, choose one, mask unselected experts.
        scores = adjusted.reshape(-1, 1, 512).topk(2).values.sum(dim=-1)
        chosen = scores.topk(1, sorted=False).indices
        live = torch.zeros_like(scores).scatter_(1, chosen, 1)
        adjusted = adjusted.masked_fill(~live.bool(), float("-inf"))
    ids = adjusted.topk(16, dim=-1, sorted=False).indices
    values = raw.gather(1, ids)
    weights = values / values.sum(dim=-1, keepdim=True) * 3.998
    return ids, weights


def _check(logits, bias, result):
    ids, weights = result
    assert ids.shape == weights.shape == (logits.shape[0], 16)
    ordered = ids.sort(dim=1).values
    assert torch.all(ordered[:, 1:] > ordered[:, :-1])
    raw = logits.sigmoid()
    adjusted = raw + bias
    selected = adjusted.gather(1, ids)
    rest = adjusted.scatter(1, ids, float("-inf"))
    assert torch.all(selected.amin(1) >= rest.amax(1))
    values = raw.gather(1, ids)
    torch.testing.assert_close(weights, values / values.sum(1, keepdim=True) * 3.998)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("rows", [1, 16, 128, 1024])
def test_single_group_candidate(device, rows, record_property):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires a device")
    generator = torch.Generator().manual_seed(124)
    logits = torch.randn((rows, 512), generator=generator).to(device)
    # Use a well-separated selection boundary for the exact-set check.
    bias = torch.zeros(512, device=device)
    bias[::32] = 2
    reference = _route(logits, bias, grouped=True)
    candidate = _route(logits, bias, grouped=False)
    for result in (reference, candidate):
        _check(logits, bias, result)
    left, right = reference[0], candidate[0]
    assert torch.equal(left.sort(dim=1).values, right.sort(dim=1).values)
    record_property("identical_order", torch.equal(left, right))

    # Check the tie contract separately. Do not infer bitwise equivalence
    # from matching values when more than 16 experts share the cutoff.
    logits.zero_()
    bias.zero_()
    runs = [_route(logits, bias, grouped=flag) for flag in (True, True, False)]
    for result in runs:
        _check(logits, bias, result)
    groups = [result[0].sort(dim=1).values for result in runs]
    record_property("repeat_tie_set_equal", torch.equal(groups[0], groups[1]))
    record_property("candidate_tie_set_equal", torch.equal(groups[0], groups[2]))


def test_tied_scores_can_hide_a_different_expert_set():
    # Both selections satisfy top-k. Different experts can emit different
    # model values even with equal routing weights.
    logits = torch.zeros(1, 512)
    bias = torch.zeros(512)
    weights = torch.full((1, 16), 3.998 / 16)
    first = torch.arange(16).reshape(1, -1)
    last = first + 496
    _check(logits, bias, (first, weights))
    _check(logits, bias, (last, weights))
    assert not torch.equal(first, last)
