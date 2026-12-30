"""Optional partial CUDA graph capture for the fixed-shape fast memory layer.

Capture covers only the forward/backward pair. Each microbatch must run its
backward before the next forward, as in train.py. No graph state is serialized.
"""

import copy
import math
import types

import torch


def _error(a, b):
    """Relative L2 difference, allowing BF16 atomic update ordering differences."""
    return (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-8)


def _own_grad(gradient):
    # Avoid aliasing between the graph replay buffer and accumulated .grad.
    return gradient.clone()


def graph_fast(module, batch, context, width):
    """Capture a training graph only after checking two representative backward passes.

    Call outside autocast in training mode after final parameter placement. All
    sample tensors are private and generated with a dedicated RNG. Failed checks
    leave the caller's forward and gradients intact. Evaluation always runs eager.
    """
    params = tuple(module.parameters())
    if (
        not params
        or not params[0].is_cuda
        or not module.training
        or not torch.is_grad_enabled()
        or context <= module.chunk
        or width != module.qv.in_features
        or batch < 1
    ):
        return False

    device = params[0].device
    old_grads = [p.grad for p in params]
    handles = []
    installed = False
    try:
        # A shallow module copy shares the exact slow parameters and child
        # projections but the graph helper patches only the copy's forward.
        candidate = copy.copy(module)
        candidate.__dict__.pop("forward", None)
        shape = (batch, context, width)
        rng = torch.Generator(device=device).manual_seed(10517)

        def sample():
            return torch.randn(
                shape, dtype=torch.bfloat16, device=device, generator=rng
            )

        ids = torch.zeros((batch, context), dtype=torch.int32, device=device)
        ids[:, 0] = module.bos
        ids[::2, context // 3] = module.bos
        ids[1::2, context // 2] = module.bos
        inputs = [
            (sample().requires_grad_(), ids, sample()),
            (sample().requires_grad_(), ids.roll(17, dims=1), sample()),
        ]

        def run(layer):
            for p in params:
                p.grad = None
            checks = []
            for x, tokens, grad_out in inputs:
                x.grad = None
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    y = layer(x, tokens)
                # Compare the memory residual separately from the identity path.
                checks.append(y.detach().float() - x.detach().float())
                y.backward(grad_out)
                checks.append(x.grad.float() - grad_out.float())
            checks.extend(p.grad.detach().clone() for p in params)
            return checks

        ref = run(candidate)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            torch.cuda.make_graphed_callables(
                candidate, (sample().requires_grad_(), ids.clone()), num_warmup_iters=2
            )
        # Graph replay returns detached views of the same static gradient
        # buffers. Never let autograd steal them for .grad on the first step.
        if not getattr(module.forward, "_owns_replay_grads", False):
            for p in params:
                handles.append(p.register_hook(_own_grad))
        actual = run(candidate)
        errors = torch.stack([_error(a, b) for a, b in zip(actual, ref)])
        worst = errors.max().item()
        if not math.isfinite(worst) or worst > 0.05:
            print(f"Fast graph rejected: relative errors {errors.tolist()}", flush=True)
            return False

        def forward(self, x, ids):
            if (
                self.training
                and torch.is_grad_enabled()
                and x.requires_grad
                and x.shape == shape
                and x.dtype == torch.bfloat16
                and ids.shape == shape[:2]
                and x.device == device
                and ids.device == device
                and torch.is_autocast_enabled()
                and torch.get_autocast_dtype("cuda") == torch.bfloat16
            ):
                return candidate(x, ids)
            return type(self).forward(self, x, ids)

        forward._owns_replay_grads = True
        module.forward = types.MethodType(forward, module)
        installed = True
        print(
            f"Fast graph verified for {shape}, max relative error {worst:.5g}",
            flush=True,
        )
        return True
    except (RuntimeError, ValueError, TypeError, AssertionError, AttributeError) as exc:
        print(
            f"Fast graph unavailable ({type(exc).__name__}): {str(exc)[:260]}",
            flush=True,
        )
        return False
    finally:
        if not installed:
            for handle in handles:
                handle.remove()
        for p, grad in zip(params, old_grads):
            p.grad = grad
