"""Tiled next-token loss for BF16 CUDA logits. Set DUAL_FAST_LOSS=0 to force PyTorch.

Forward reads the logits in vocabulary tiles and keeps FP32 statistics per
row. Backward rereads the BF16 logits, computes softmax in FP32, and writes
the final BF16 gradient. No [tokens, vocabulary] FP32 buffers are needed.
The optional path checks loss and gradient against PyTorch before first use.
"""

import os
import warnings

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
except (ImportError, OSError, RuntimeError):
    triton = None


_TILE = 4096
_ENABLED = os.getenv("DUAL_FAST_LOSS", "1") != "0"
_CHECKED = {}


if triton is not None:

    @triton.jit
    def _partial(X, Max, Sum, V: tl.constexpr, TILES: tl.constexpr, TILE: tl.constexpr):
        pid = tl.program_id(0)
        row = pid // TILES
        col = (pid % TILES) * TILE + tl.arange(0, TILE)
        # 64k-token microbatches at 50,304 logits exceed signed 32-bit offsets.
        x = tl.load(
            X + row.to(tl.int64) * V + col, mask=col < V, other=-float("inf")
        ).to(tl.float32)
        m = tl.max(x, axis=0)
        # A tile can consist entirely of masked-out logits.
        safe = tl.where(m == -float("inf"), 0.0, m)
        s = tl.sum(tl.exp(x - safe), axis=0)
        tl.store(Max + pid, m)
        tl.store(Sum + pid, s)

    @triton.jit
    def _gradient(
        X,
        Y,
        Max,
        LogSum,
        Scale,
        DX,
        V: tl.constexpr,
        TILES: tl.constexpr,
        TILE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row = pid // TILES
        col = (pid % TILES) * TILE + tl.arange(0, TILE)
        off = row.to(tl.int64) * V + col
        x = tl.load(X + off, mask=col < V, other=-float("inf")).to(tl.float32)
        y = tl.load(Y + row)
        p = tl.exp((x - tl.load(Max + row)) - tl.load(LogSum + row))
        dx = (p - (col == y).to(tl.float32)) * tl.load(Scale)
        tl.store(DX + off, tl.where(y == -100, 0.0, dx), mask=col < V)


class _TiledCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        rows, vocab = x.shape
        tiles = triton.cdiv(vocab, _TILE)
        maxima = torch.empty((rows, tiles), dtype=torch.float32, device=x.device)
        sums = torch.empty_like(maxima)
        _partial[(rows * tiles,)](x, maxima, sums, vocab, tiles, _TILE, num_warps=4)
        # The second reduction is small (13 columns at V=50,304). Keep max
        # and log-sum separate for accuracy under large constant offsets.
        peak = maxima.amax(dim=1)
        logsum = (sums * (maxima - peak[:, None]).exp()).sum(dim=1).log()
        valid = y != -100
        label = y.masked_fill(~valid, 0)
        chosen = x.gather(1, label[:, None]).squeeze(1).float()
        count = valid.sum(dtype=torch.float32)
        ctx.save_for_backward(x, y, peak, logsum, count)
        # As in F.cross_entropy, the all-ignored mean is NaN, with zero grad.
        return (logsum - (chosen - peak)).masked_fill(~valid, 0).sum() / count

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, y, peak, logsum, count = ctx.saved_tensors
        rows, vocab = x.shape
        tiles = triton.cdiv(vocab, _TILE)
        scale = grad_out.float() / count.clamp_min(1)
        dx = torch.empty_like(x)
        _gradient[(rows * tiles,)](
            x, y, peak, logsum, scale, dx, vocab, tiles, _TILE, num_warps=4
        )
        return dx, None


def _check(device, vocab):
    """Compile both kernels and verify the actual device/dtype/vocab specialization."""
    with torch.enable_grad(), torch.autocast(device_type=device.type, enabled=False):
        rng = torch.Generator(device=device).manual_seed(938)
        x = torch.randn(
            7, vocab, generator=rng, device=device, dtype=torch.float32
        ).bfloat16()
        x[0].add_(128)
        x.requires_grad_()
        y = torch.tensor(
            [0, 1, -100, vocab - 1, vocab // 2, 0, vocab - 1], device=device
        )
        expected = F.cross_entropy(x.float(), y)
        actual = _TiledCE.apply(x, y)
        (ref,) = torch.autograd.grad(expected * 0.125, x)
        (got,) = torch.autograd.grad(actual * 0.125, x)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-5)
        torch.testing.assert_close(got.float(), ref.float(), rtol=0.01, atol=1e-9)
        if torch.count_nonzero(got[2]).item():
            raise AssertionError("Ignored row has nonzero gradient")


def _ready(device, vocab):
    key = (device, vocab)
    if key not in _CHECKED:
        try:
            _check(device, vocab)
            _CHECKED[key] = True
        except Exception as exc:  # noqa: BLE001 - Triton compiler errors vary by release
            _CHECKED[key] = False
            warnings.warn(
                f"Tiled cross-entropy check failed ({type(exc).__name__}). Using PyTorch."
            )
    return _CHECKED[key]


def training_loss(logits, targets):
    """Mean CE on [N,V] logits and [N] int64 labels, ignoring -100. First-order training."""
    if (
        _ENABLED
        and triton is not None
        and logits.is_cuda
        and logits.dtype == torch.bfloat16
        and logits.ndim == 2
        and logits.shape[1] >= 2
        and 0 < logits.shape[0] * triton.cdiv(logits.shape[1], _TILE) < 2**31
        and logits.is_contiguous()
        and targets.dtype == torch.long
        and targets.is_contiguous()
        and targets.shape == (logits.shape[0],)
        and targets.device == logits.device
        and torch.is_grad_enabled()
        and logits.requires_grad
    ):
        with torch.cuda.device(logits.device):
            if _ready(logits.device, logits.shape[1]):
                with torch.autocast(device_type="cuda", enabled=False):
                    return _TiledCE.apply(logits, targets)
    return F.cross_entropy(logits, targets, ignore_index=-100)
