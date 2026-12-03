"""Representative reward restoration is an exact gather, not reward arithmetic."""
import pytest
import torch
from model.runtime.route_dedup import restore_route_costs


def reference(selected, reward, first, compact):
    batch, _, length = selected.shape
    routes = first.size(1)
    table = selected.new_empty(batch * routes, length)
    table[torch.arange(batch) * routes] = selected[:, 0]
    if reward is not None and reward.size(0):
        table[compact[:reward.size(0)]] = reward[:, 0]
    inverse = (first + torch.arange(batch)[:, None] * routes).flatten()
    return table.index_select(0, inverse).reshape(batch, routes, length)


@pytest.mark.parametrize('empty', [False, True])
def test_exact_restore_bits_noncontiguous_and_dummy_entries(empty):
    first = torch.tensor([[0, 0, 2], [0, 1, 1]])
    compact = torch.tensor([2, 4, 0, 0])
    # Include NaN payloads, signed zero, infinity and ordinary values.
    raw = torch.tensor([0x7FC00001, -2147483648, 0x7F800000, 1065353216], dtype=torch.int32)
    selected = raw.view(torch.float32).repeat(2, 1, 3)[:, :, ::2]
    reward = selected.flip(0).transpose(0, 1).contiguous().transpose(0, 1)
    if empty:
        first.zero_(); reward = None
    state = torch.get_rng_state().clone()
    actual = restore_route_costs(selected, reward, first, compact)
    expected = reference(selected, reward, first, compact)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert torch.equal(torch.get_rng_state(), state)
    assert actual.is_contiguous() and not actual.requires_grad


def test_zero_reward_rows_matches_absent_reward():
    selected = torch.randn(2, 1, 11)
    first = torch.zeros(2, 3, dtype=torch.long);compact = torch.zeros(4, dtype=torch.long)
    actual = restore_route_costs(selected, selected.new_empty(0, 1, 11), first, compact)
    assert torch.equal(actual, selected.expand(2, 3, 11))


@pytest.mark.parametrize('dtype,bits,values', [
    (torch.float16, torch.int16, [0x7e01, -32768, 0x7c00, 0x3c00]),
    (torch.bfloat16, torch.int16, [0x7fc1, -32768, 0x7f80, 0x3f80]),
    (torch.float64, torch.int64, [0x7ff8000000000001, -9223372036854775808, 0x7ff0000000000000, 0x3ff0000000000000]),
])
def test_other_floating_dtypes_preserve_payloads(dtype, bits, values):
    selected=torch.tensor(values,dtype=bits).view(dtype).reshape(1,1,4)
    reward=selected.flip(-1)
    first=torch.tensor([[0,1,1]])
    compact=torch.tensor([1,0])
    actual=restore_route_costs(selected,reward,first,compact)
    expected=torch.cat([selected,reward,reward],dim=1)
    assert torch.equal(actual.view(bits),expected.view(bits))
