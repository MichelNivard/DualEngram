"""Optional sparse BF16 RowRMS kernels. DUAL_FAST_ROWS=0 forces PyTorch.

Uncoalesced COO rows accumulate in FP32 before the optimizer computes
one second moment per distinct ID. No sorting, variable-size allocation
or host readback on the training path. Atomic summation order may vary.
The scratch buffer is shared across tables on the same CUDA stream and
does not enter checkpoints. The only persisted statistic is state['v'].
"""

import os
import warnings

import torch

try:
    import triton
    import triton.language as tl
except (ImportError, OSError, RuntimeError):
    triton = None

_ENABLED = os.getenv("DUAL_FAST_ROWS", "1") != "0"
_CHECKED = {}
_BUFFERS = {}


if triton is not None:

    @triton.jit
    def _accumulate(Ids, Values, Sums, Owners, WIDTH: tl.constexpr):
        i = tl.program_id(0)
        row = tl.load(Ids + i).to(tl.int32)
        d = tl.arange(0, WIDTH)
        grad = tl.load(Values + i * WIDTH + d).to(tl.float32)
        tl.atomic_add(Sums + row * WIDTH + d, grad, sem="relaxed")
        # Arbitrary winner per row, assigned even for cancelling gradients.
        tl.atomic_xchg(Owners + row, i, sem="relaxed")

    @triton.jit
    def _update(Ids, P, V, Sums, Owners, LR, Alpha, Eps, WIDTH: tl.constexpr):
        i = tl.program_id(0)
        row = tl.load(Ids + i).to(tl.int32)
        if tl.load(Owners + row) == i:
            off = row * WIDTH + tl.arange(0, WIDTH)
            g = tl.load(Sums + off)
            old = tl.load(V + row)
            p = tl.load(P + off).to(tl.float32)
            energy = tl.sum(g * g, axis=0) / WIDTH
            new = tl.where(old == 0.0, energy, old + Alpha * (energy - old))
            tl.store(V + row, new)
            tl.store(P + off, p - LR * g / (tl.sqrt(new) + Eps))
            tl.store(Sums + off, 0.0)


def _scratch(p):
    # Reuse the largest allocation across both the token and expert tables.
    # Clearing happens inside _update. The owner array need not be zeroed.
    key = (p.device, torch.cuda.current_stream(p.device).cuda_stream)
    pair = _BUFFERS.get(key)
    if pair is None or pair[0].numel() < p.numel() or pair[1].numel() < p.size(0):
        pair = (
            torch.zeros(p.numel(), device=p.device, dtype=torch.float32),
            torch.empty(p.size(0), device=p.device, dtype=torch.int32),
        )
        _BUFFERS[key] = pair
    return pair


def _run(p, v, ids, values, scratch, lr, beta, eps):
    width = p.shape[1]
    grid = (ids.numel(),)
    # One program per nonzero. Read/write the final row exactly once.
    _accumulate[grid](ids, values, *scratch, width, num_warps=4 if width >= 512 else 1)
    _update[grid](
        ids,
        p,
        v,
        *scratch,
        lr,
        1.0 - beta,
        eps,
        width,
        num_warps=2 if width >= 512 else 1,
    )


@torch.no_grad()
def _check(device, width):
    """Check duplicates, padding-free row zero, small gradients and reuse."""
    rng = torch.Generator(device=device).manual_seed(519)
    p = (torch.randn(11, width, device=device, generator=rng) * 0.04).bfloat16()
    v = torch.zeros(len(p), device=device, dtype=torch.float32)
    sums = torch.zeros_like(p, dtype=torch.float32)
    owner = torch.empty(len(p), device=device, dtype=torch.int32)
    for scale in (1e-7, 0.5):
        ids = torch.tensor([5, 0, 7, 1, 10, 5, 1, 0, 1, 5, 5], device=device)
        values = (
            torch.randn(len(ids), width, generator=rng, device=device) * scale
        ).bfloat16()
        if scale > 0.1:
            values[7] = -values[1]
        grad = (
            torch.sparse_coo_tensor(
                ids[None], values, size=p.shape, check_invariants=True
            )
            .float()
            .coalesce()
        )
        idx, g = grad.indices()[0], grad.values()
        old = v[idx]
        energy = g.square().mean(dim=1)
        new = torch.where(old == 0, energy, old.lerp(energy, 0.05))
        ref_v = v.clone().index_copy_(0, idx, new)
        rows = p[idx].float()
        rows.addcdiv_(g, (new.sqrt() + 1e-8)[:, None], value=-0.0015)
        ref_p = p.clone().index_copy_(0, idx, rows.bfloat16())
        _run(p, v, ids, values, (sums, owner), 0.0015, 0.95, 1e-8)
        torch.testing.assert_close(v, ref_v, rtol=3e-5, atol=1e-22)
        torch.testing.assert_close(p.float(), ref_p.float(), rtol=0.008, atol=3e-8)
        torch.testing.assert_close(sums, torch.zeros_like(sums))


def _ready(device, width):
    key = (device, width)
    if key not in _CHECKED:
        try:
            _check(device, width)
            _CHECKED[key] = True
        except Exception as exc:  # noqa: BLE001 - catch version-specific Triton failures
            _CHECKED[key] = False
            warnings.warn(f"RowRMS check failed ({exc!r}). Using PyTorch.")
    return _CHECKED[key]


@torch.no_grad()
def step_fast(p, state, group):
    """Try a CUDA RowRMS step on a sparse embedding gradient, else return False."""
    grad = p.grad
    if (
        not _ENABLED
        or triton is None
        or not p.is_cuda
        or p.dtype != torch.bfloat16
        or p.ndim != 2
        or not p.is_contiguous()
        or p.size(1) not in (128, 256, 512)
        or p.numel() >= 2**31
        or grad is None
        or not grad.is_sparse
        or grad.sparse_dim() != 1
        or not 0 < grad._nnz() * p.size(1) < 2**31
        or torch.are_deterministic_algorithms_enabled()
    ):
        return False
    v = state.get("v")
    if v is not None and (
        v.device != p.device
        or v.dtype != torch.float32
        or not v.is_contiguous()
        or v.shape != (p.shape[0],)
    ):
        return False
    with torch.cuda.device(p.device), torch.autocast(device_type="cuda", enabled=False):
        if not _ready(p.device, p.size(1)):
            return False
        try:
            scratch = _scratch(p)
        except torch.cuda.OutOfMemoryError:
            _CHECKED[(p.device, p.size(1))] = False
            warnings.warn("RowRMS scratch unavailable. Using PyTorch.")
            return False
        if v is None:
            v = state["v"] = torch.zeros(
                p.size(0), dtype=torch.float32, device=p.device
            )
        # Input IDs come from nn.Embedding's sparse COO backward. Like that
        # operation they are expected to be valid indices into this table.
        _run(
            p,
            v,
            grad._indices()[0].contiguous(),
            grad._values().contiguous(),
            scratch,
            group["lr"],
            group["beta"],
            group["eps"],
        )
        return True
