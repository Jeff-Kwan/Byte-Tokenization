"""Fused channel-wise softmax over completed intervals, with shared-route gradients."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["N"])
def _forward(Logits, Values, Ends, Output, Logsumexp, N, T: tl.constexpr,
             D: tl.constexpr, G: tl.constexpr, R: tl.constexpr,
             BN: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr):
    route = tl.program_id(0)
    slots = tl.program_id(1) * BN + tl.arange(0, BN)
    channels = tl.arange(0, BD)
    start = tl.load(Ends + route * (N + 1) + slots, slots < N, 0).to(tl.int32)
    end = tl.load(Ends + route * (N + 1) + slots + 1, slots < N, 0).to(tl.int32)
    native = route // G * R + (route % G if R != 1 else 0)
    maximum = tl.full((BN, BD), -float("inf"), tl.float32)
    denominator = tl.zeros((BN, BD), tl.float32)
    numerator = tl.zeros((BN, BD), tl.float32)
    width = tl.max(end - start, 0)
    for offset in range(0, width, BT):
        times = start[:, None] + offset + tl.arange(0, BT)[None, :]
        mask = (slots[:, None, None] < N) & (times[:, :, None] < end[:, None, None]) & (channels[None, None, :] < D)
        address = (native * T + times[:, :, None]) * D + channels[None, None, :]
        logits = tl.load(Logits + address, mask, -float("inf")).to(tl.float32)
        values = tl.load(Values + address, mask, 0).to(tl.float32)
        next_maximum = tl.maximum(maximum, tl.max(logits, 1))
        scale = tl.where(next_maximum != -float("inf"), tl.exp(maximum - next_maximum), 0.)
        weights = tl.where(mask, tl.exp(logits - next_maximum[:, None, :]), 0.)
        denominator = denominator * scale + tl.sum(weights, 1)
        numerator = numerator * scale + tl.sum(weights * values, 1)
        maximum = next_maximum
    destination = (route * N + slots[:, None]) * D + channels[None, :]
    valid = (slots[:, None] < N) & (channels[None, :] < D)
    result = numerator / tl.maximum(denominator, 1.)
    logsumexp = maximum + tl.log(tl.maximum(denominator, 1.))
    tl.store(Output + destination, result, valid)
    tl.store(Logsumexp + destination, logsumexp, valid)


@triton.jit(do_not_specialize=["N"])
def _backward(Logits, Values, Ends, Output, Logsumexp, Grad, DLogits, DValues,
              N, T: tl.constexpr, D: tl.constexpr, G: tl.constexpr, R: tl.constexpr,
              BT: tl.constexpr, BD: tl.constexpr):
    native = tl.program_id(0)
    batch = native // R
    times = tl.program_id(1) * BT + tl.arange(0, BT)
    channels = tl.arange(0, BD)
    address = (native * T + times[:, None]) * D + channels[None, :]
    valid = (times[:, None] < T) & (channels[None, :] < D)
    logits = tl.load(Logits + address, valid, 0).to(tl.float32)
    values = tl.load(Values + address, valid, 0).to(tl.float32)
    dlogits = tl.zeros((BT, BD), tl.float32)
    dvalues = tl.zeros((BT, BD), tl.float32)
    # Shared fine states receive the sum of each route's gradient. Each thread
    # owns its input token/channel, so this needs neither atomics nor BGTD buffers.
    for group in range(G if R == 1 else 1):
        route = batch * G + (group if R == 1 else native % R)
        lower = tl.zeros((BT,), tl.int32)
        upper = tl.full((BT,), N, tl.int32)
        while tl.sum((lower < upper).to(tl.int32), 0) > 0:
            middle = (lower + upper) // 2
            end = tl.load(Ends + route * (N + 1) + middle + 1,
                          (middle < N) & (times < T), 2147483647).to(tl.int32)
            right = (lower < upper) & (end <= times)
            left = (lower < upper) & ~right
            lower = tl.where(right, middle + 1, lower)
            upper = tl.where(left, middle, upper)
        slot = lower
        completed = valid & (slot[:, None] < N)
        destination = (route * N + slot[:, None]) * D + channels[None, :]
        result = tl.load(Output + destination, completed, 0).to(tl.float32)
        logsumexp = tl.load(Logsumexp + destination, completed, 0).to(tl.float32)
        grad = tl.load(Grad + destination, completed, 0).to(tl.float32)
        probability = tl.where(completed, tl.exp(logits - logsumexp), 0.)
        contribution = probability * grad
        dvalues += contribution
        dlogits += contribution * (values - result)
    tl.store(DLogits + address, dlogits, valid)
    tl.store(DValues + address, dvalues, valid)


class _IntervalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, values, ends):
        logits, values, ends = logits.contiguous(), values.contiguous(), ends.contiguous()
        batch, groups, offsets = ends.shape
        count = offsets - 1
        native_routes, length, dim = values.shape[1:]
        output = torch.empty((batch, groups, count, dim), dtype=torch.float32, device=values.device)
        logsumexp = torch.empty_like(output)
        if count:
            _forward[(batch * groups, triton.cdiv(count, 16))](
                logits, values, ends, output, logsumexp, count,
                length, dim, groups, native_routes, 16, 4, triton.next_power_of_2(dim), num_warps=4)
        ctx.save_for_backward(logits, values, ends, output, logsumexp)
        return output

    @staticmethod
    def backward(ctx, grad):
        logits, values, ends, output, logsumexp = ctx.saved_tensors
        batch, groups, offsets = ends.shape
        count = offsets - 1
        native_routes, length, dim = values.shape[1:]
        dlogits, dvalues = torch.empty_like(logits), torch.empty_like(values)
        if count and length:
            _backward[(batch * native_routes, triton.cdiv(length, 32))](
                logits, values, ends, output, logsumexp, grad.contiguous(), dlogits, dvalues,
                count, length, dim, groups, native_routes, 32, triton.next_power_of_2(dim), num_warps=4)
        else:
            dlogits.zero_()
            dvalues.zero_()
        return dlogits, dvalues, None


def supports_fused_interval_attention(logits, values, ends):
    """The native fallback handles other dtypes, dimensions, and tensor layouts."""
    return (logits.is_cuda and values.is_cuda and ends.is_cuda
            and logits.shape == values.shape and logits.ndim == 4 and ends.ndim == 3
            and logits.dtype == values.dtype and values.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and ends.dtype in (torch.int32, torch.int64) and 0 < values.size(-1) <= 128
            and values.size(0) == ends.size(0) and values.size(1) in (1, ends.size(1)))


def fused_interval_attention(logits, values, ends):
    """Apply stable interval softmax; caller selects the fallback when unsupported."""
    return _IntervalAttention.apply(logits, values, ends)
