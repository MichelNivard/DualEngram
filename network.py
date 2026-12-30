"""One-GPU causal LM, with independently switchable token and sentence Engrams.

Original implementation following methods in
  https://github.com/KellerJordan/modded-nanogpt (RoPE, QK norm, ReLU²,
  signed hashed suffixes and a zero-first-moment row-wise optimizer)
  https://github.com/KellerJordan/Muon (Newton–Schulz matrix updates)
  https://github.com/MichelNivard/RichPLM-Speedrun-HF (batched, split Q/K/V
  Muon, momentum ramp and separate learning rates).

Build the model in float32 and run forward under BF16 autocast on a GPU.
Both optional sparse tables stay in BF16. For a CUDA run,
construct inside 'with torch.device("cuda"):' to skip a large host allocation.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    vocab: int = 50304
    context: int = 1024
    width: int = 704
    depth: int = 11
    heads: int = 11
    bos: int = 50256
    token: bool = True
    sentence: bool = True
    sentence_dim: int = 256
    buckets: int = 5242880  # per order, 2 orders
    token_dim: int = 128
    learned_rows: int = 0  # live sentence content rows, excluding padding
    token_layer: int = 1  # 1-based position, before that block's attention
    layer_e: bool = False
    expert_side: int = 1560
    expert_dim: int = 256
    fast_side: int = 128
    fast_dim: int = 128
    fast_chunk: int = 128
    expert_balance: float = 0.0

    def __post_init__(self):
        if self.token_layer not in (1, 2) or self.token_layer > self.depth:
            raise ValueError("Token memory is supported at block 1 or 2")
        if self.token_layer == 2 and (not self.token or self.sentence):
            raise ValueError("Layer 2 requires a token model without a sentence bank")
        if self.layer_e and (self.token_layer != 2 or self.depth < 8):
            raise ValueError("Model E needs layer-2 token memory and at least 8 blocks")
        if not 0 <= self.expert_balance <= 1 or (
            self.expert_balance and not self.layer_e
        ):
            raise ValueError("Expert balancing requires Model E and a rate in [0, 1]")
        if type(self.learned_rows) is not int or self.learned_rows < 0:
            raise ValueError("learned_rows must be a nonnegative integer")
        if self.learned_rows and not self.sentence:
            raise ValueError("Learned sentence contents require sentence=True")
        if (
            min(
                self.width,
                self.depth,
                self.heads,
                self.context,
                self.vocab,
                self.buckets,
                self.token_dim,
                self.sentence_dim,
            )
            < 1
        ):
            raise ValueError("All model dimensions must be positive")
        if self.width % (2 * self.heads):
            raise ValueError("Each head needs an even number of features for RoPE")


def suffixes(ids, bos, buckets):
    """Signed bigram and trigram row indices, never crossing a document boundary."""
    x = ids.long()
    prior = F.pad(x, (2, 0), value=bos)
    p, pp = prior[:, 1:-1], prior[:, :-2]
    two = (x != bos) & (p != bos)
    three = two & (pp != bos)
    h2 = (p * 1000003 + x) & 0x7FFFFFFF
    h3 = (pp * 1000033 + h2 * 1000037) & 0x7FFFFFFF
    h = torch.stack((h2, h3), -1)
    # Mix high-order bits into the slot. Compute a separate hash for signs.
    h = (h ^ (h >> 16)) * 0x45D9F3B
    h = (h ^ (h >> 16)) % buckets
    row = torch.stack(((1 + h[..., 0]) * two, (1 + buckets + h[..., 1]) * three), -1)
    a = x * 65537 + p * 100153
    b = x * 104729 + p * 99991 + pp * 524287
    s = torch.stack((a, b), -1)
    return row, (s ^ (s >> 9) ^ (s >> 18)) & 255


def norm(x, eps=1e-6):
    return F.rms_norm(x, (x.shape[-1],), eps=eps)


def rotate(x, cs, sn):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cs - b * sn, b * cs + a * sn), dim=-1)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = c.heads
        w = c.width
        self.qkv = nn.Linear(w, 3 * w, bias=False)
        self.out = nn.Linear(w, w, bias=False)
        self.up = nn.Linear(w, 4 * w, bias=False)
        self.down = nn.Linear(4 * w, w, bias=False)
        for layer in (self.qkv, self.up):
            nn.init.normal_(layer.weight, std=0.8 / math.sqrt(w))
        for layer in (self.out, self.down):
            nn.init.normal_(
                layer.weight, std=1 / math.sqrt(2 * c.depth * layer.in_features)
            )

    def forward(self, x, cs, sn):
        batch, time, dim = x.shape
        q, k, v = self.qkv(norm(x)).view(batch, time, 3, self.heads, -1).unbind(2)
        q = rotate(norm(q).to(v.dtype), cs, sn)
        k = rotate(norm(k).to(v.dtype), cs, sn)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        x = x + self.out(y.transpose(1, 2).reshape(batch, time, dim))
        return x + self.down(F.relu(self.up(norm(x))).square())


class Gate(nn.Module):
    def __init__(self, dim, width):
        super().__init__()
        self.value = nn.Linear(dim, width, bias=False)
        self.gate = nn.Linear(width, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -1.5)

    def forward(self, x, feat):
        y = self.value(norm(feat, eps=1e-5))
        return x + self.gate(norm(x)).sigmoid() * y


def _empty_slots(rows, dim, device):
    """Zero-initialized memory with no RNG draw, including padding at row zero."""
    if device.type == "cpu" and not torch.cuda.is_available() and rows * dim >= 2**27:
        # Large CPU smoke tests can use OS demand-zero pages. The BF16
        # view shares storage and only touched pages need physical RAM.
        import numpy as np

        w = torch.from_numpy(np.zeros((rows, dim), dtype=np.uint16)).view(
            torch.bfloat16
        )
    else:
        w = torch.zeros(rows, dim, dtype=torch.bfloat16, device=device)
    return nn.Embedding(rows, dim, padding_idx=0, sparse=True, _weight=w)


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = c = cfg
        self.word = nn.Embedding(c.vocab, c.width)
        nn.init.normal_(self.word.weight, std=0.008)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.depth))
        dim = c.width // c.heads
        theta = 10000.0 ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        angles = torch.outer(torch.arange(c.context, dtype=torch.float32), theta)
        self.register_buffer("cos", angles.cos()[None, :, None], persistent=False)
        self.register_buffer("sin", angles.sin()[None, :, None], persistent=False)
        # Match core and gate initializations, irrespective of active arms.
        tok_gate = Gate(2 * c.token_dim, c.width)
        sent_gate = Gate(c.sentence_dim, c.width)
        if c.sentence:
            self.sentence_gate = sent_gate
        if c.token:
            self.token_gate = tok_gate
            self.slots = _empty_slots(
                2 * c.buckets + 1, c.token_dim, self.word.weight.device
            )
            signs = (
                torch.randint(0, 2, (256, c.token_dim), dtype=torch.int8)
                .mul_(2)
                .sub_(1)
            )
            self.register_buffer("signs", signs.bfloat16())
        if c.learned_rows:
            self.sentence_slots = _empty_slots(
                c.learned_rows + 1, c.sentence_dim, self.word.weight.device
            )
        if c.layer_e:
            from expert_memory import ExpertMemory
            from fast_memory import FastMemory

            self.expert = ExpertMemory(
                c.width,
                slots_side=c.expert_side,
                dim=c.expert_dim,
                topk=8,
                balance_rate=c.expert_balance,
            )
            self.fast = FastMemory(
                c.width,
                slots_side=c.fast_side,
                dim=c.fast_dim,
                topk=8,
                chunk=c.fast_chunk,
                bos=c.bos,
            )
        self._block_fn = None

    def compile_dense(self, **kwargs):
        """Compile a reusable block only. Keep state_dict names and sparse grads intact."""
        self._block_fn = torch.compile(Block.forward, **kwargs)
        return self

    def dense_parameters(self):
        for name, p in self.named_parameters():
            if name not in (
                "slots.weight",
                "sentence_slots.weight",
                "expert.slots.weight",
            ):
                yield p

    def _read_sentence_slots(self, rows, weights):
        """Map one-based global addresses to one differentiable vector per query."""
        if not self.cfg.learned_rows:
            raise ValueError("A sentence read plan requires learned_rows > 0")
        if rows.ndim != 2 or rows.shape != weights.shape:
            raise ValueError(
                "Sentence rows and weights must have matching [N, K] shapes"
            )
        # Route zero-weight neighbors to padding, keeping them out of sparse
        # gradients and the per-row optimizer state even for all-zero plans.
        values = self.sentence_slots(rows.masked_fill(weights == 0, 0))
        return (values.float() * weights.float().unsqueeze(-1)).sum(dim=1)

    def forward(
        self,
        ids,
        sentence=None,
        indices=None,
        targets=None,
        *,
        last_only=False,
        mode="next",
    ):
        """ids [B,T]. Sentence features [B,T,D] or [N,D] with indices [B,T].

        With learned_rows > 0, sentence can instead be a pair of [N,K]
        matrices (global table row IDs and mixture weights). Row 0 is padding.
        The local indices select queries in [0,N). Indices of -1 or all-zero
        vectors mean no prior sentence. Other indices must be causal. Targets
        are pre-shifted next tokens, -100 to ignore. Returns logits [B,T,V]
        or scalar mean cross-entropy.
        Set last_only for [B,1,V] generation logits without the full readout.
        """
        if ids.size(1) > self.cfg.context:
            raise ValueError("Input exceeds configured context")
        dtype = (
            torch.get_autocast_dtype(ids.device.type)
            if torch.is_autocast_enabled(ids.device.type)
            else self.word.weight.dtype
        )
        x = norm(self.word(ids.long())).to(dtype)
        if self.cfg.token:
            row, sign = suffixes(ids, self.cfg.bos, self.cfg.buckets)
            tok = self.slots(row) * self.signs[sign]
            if self.cfg.token_layer == 1:
                x = self.token_gate(x, tok.flatten(-2).to(dtype))
        cs, sn = (
            self.cos[:, : ids.size(1)].to(dtype),
            self.sin[:, : ids.size(1)].to(dtype),
        )
        run = self._block_fn or Block.forward
        x = run(self.blocks[0], x, cs, sn)
        if self.cfg.token_layer == 2:
            x = self.token_gate(x, tok.flatten(-2).to(dtype))
        if self.cfg.layer_e and mode not in ("next", "off", "no_fast", "no_expert"):
            raise ValueError("Unsupported memory mode for Model E")
        if self.cfg.sentence and isinstance(sentence, tuple):
            sentence = self._read_sentence_slots(*sentence)
        if self.cfg.sentence and sentence is not None and sentence.numel():
            if indices is not None:
                # Never interpret a document's -1 sentinel as the final row.
                sentence = sentence[indices.long().clamp_min(0)]
                sentence.masked_fill_(indices.unsqueeze(-1) < 0, 0)
            x = self.sentence_gate(x, sentence.to(dtype))
        for i in range(1, self.cfg.depth):
            if self.cfg.layer_e:
                if i in (3, 7) and mode in ("next", "no_fast"):
                    x = self.expert(x, (i - 3) // 4)
                if i == 6 and mode in ("next", "no_expert"):
                    x = self.fast(x, ids)
            x = run(self.blocks[i], x, cs, sn)
        if last_only:
            if targets is not None:
                raise ValueError("last_only is for generation, omit targets")
            x = x[:, -1:]
        logits = F.linear(norm(x), self.word.weight)
        if targets is None:
            return logits
        from fast_loss import training_loss

        return training_loss(logits.flatten(0, 1), targets.reshape(-1).long())


def orthogonalize(matrices, steps):
    """Batched quintic Newton–Schulz. Form the smaller Gram matrix."""
    flip = matrices.size(-1) < matrices.size(-2)
    x = matrices.mT if flip else matrices
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        g = torch.bmm(x, x.mT)
        poly = torch.baddbmm(g, g, g, alpha=2.0315, beta=-4.775)
        x = torch.baddbmm(x, poly, x, beta=3.4445)
    return x.mT if flip else x


class MatrixMuon(torch.optim.Optimizer):
    """One buffer per matrix group. Q, K and V are independently orthogonalized."""

    def __init__(self, blocks, lr, weight_decay, steps=5):
        groups = [
            {
                "params": [getattr(b, attr).weight for b in blocks],
                "qkv": (attr == "qkv"),
                "iteration": 0,
            }
            for attr in ("qkv", "out", "up", "down")
        ]
        super().__init__(
            groups, {"lr": lr, "weight_decay": weight_decay, "steps": steps}
        )

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            ps = group["params"]
            if all(p.grad is None for p in ps):
                continue
            if any(p.grad is None for p in ps):
                raise ValueError("Muon groups require gradients for every block")
            lr = group["lr"]
            mu = 0.85 + 0.10 * min(group["iteration"] / 300.0, 1.0)
            group["iteration"] += 1
            dtype = torch.bfloat16 if ps[0].is_cuda else torch.float32
            grad = torch.stack([p.grad for p in ps]).to(dtype)
            state = self.state[ps[0]]
            if "momentum" not in state:
                state["momentum"] = torch.zeros_like(grad)
            # Optimizer.load_state_dict may have cast the buffer to the param dtype.
            avg = state["momentum"] = state["momentum"].to(dtype)
            avg.lerp_(grad, 1.0 - mu)
            grad.lerp_(avg, mu)
            mats = (
                grad.reshape(-1, grad.size(-1), grad.size(-1)) if group["qkv"] else grad
            )
            scale = math.sqrt(max(1, mats.size(-2) / mats.size(-1)))
            direction = orthogonalize(mats, group["steps"]).reshape_as(grad)
            torch._foreach_mul_(ps, 1 - lr * group["weight_decay"])
            torch._foreach_add_(ps, list(direction.unbind(0)), alpha=-lr * scale)


class RowRMS(torch.optim.Optimizer):
    """Sparse update with a single FP32 EMA of mean squared gradient per row.

    Statistics advance on touches only. The first observation initializes the
    moment. No momentum or weight decay is applied to an absent row.
    """

    def __init__(self, weight, lr, beta=0.95, eps=1e-8):
        super().__init__([weight], {"lr": lr, "beta": beta, "eps": eps})
        self.use_fast = False
        self.fast_active = False

    @torch.no_grad()
    def step(self):
        group = self.param_groups[0]
        (p,) = group["params"]
        if p.grad is None:
            return
        if not p.grad.is_sparse:
            raise RuntimeError("Memory table gradients must stay sparse")
        if self.use_fast and p.is_cuda:
            from fast_rows import step_fast

            self.fast_active = step_fast(p, self.state[p], group)
            if self.fast_active:
                return
        # Sum duplicate indices before computing the per-row second moment.
        g = p.grad.float().coalesce()
        idx = g.indices()[0]
        grad = g.values()
        state = self.state[p]
        if "v" not in state:
            state["v"] = torch.zeros(p.size(0), dtype=torch.float32, device=p.device)
        v = state["v"]
        old = v.index_select(0, idx)
        energy = grad.square().mean(dim=1)
        new = torch.where(old == 0, energy, old.lerp(energy, 1 - group["beta"]))
        v.index_copy_(0, idx, new)
        rows = p.index_select(0, idx).float()
        rows.addcdiv_(grad, new.sqrt().add_(group["eps"])[:, None], value=-group["lr"])
        p.index_copy_(0, idx, rows.to(p.dtype))

    def load_state_dict(self, state_dict):
        # The parent casts floating point state to BF16 for this parameter.
        # Restore the original second moment without that loss of precision.
        super().load_state_dict(state_dict)
        (group,) = self.param_groups
        (p,) = group["params"]
        saved = state_dict["state"].get(state_dict["param_groups"][0]["params"][0], {})
        if "v" in saved:
            self.state[p]["v"] = saved["v"].to(
                device=p.device, dtype=torch.float32, copy=True
            )


def build_optimizers(
    model, muon_lr=0.012, adam_lr=0.003, token_lr=0.003, weight_decay=0.01
):
    """Step all optimizers after backward. Multiply each initial_lr by the schedule."""
    muon = MatrixMuon(model.blocks, muon_lr, weight_decay)
    aux = [
        p
        for name, p in model.named_parameters()
        if (
            name.startswith(("token_gate.", "sentence_gate.", "expert.", "fast."))
            and name != "expert.slots.weight"
        )
    ]
    groups = [{"params": [model.word.weight], "lr": adam_lr}]
    if aux:
        groups.append({"params": aux, "lr": adam_lr * 0.3})
    adam = torch.optim.AdamW(
        groups,
        betas=(0.9, 0.95),
        weight_decay=weight_decay,
        fused=model.word.weight.is_cuda,
    )
    opts = [muon, adam]
    if model.cfg.token:
        opts.append(RowRMS(model.slots.weight, token_lr))
    if model.cfg.learned_rows:
        opts.append(RowRMS(model.sentence_slots.weight, token_lr))
    if model.cfg.layer_e:
        opts.append(RowRMS(model.expert.slots.weight, token_lr * 0.5))
    for opt in opts:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    return opts
