"""Batched FP32 decoding for all DualEngram arms, within one context.

Load the file-backed weights with generate.load_model(path, device="cpu").
Pass that model and bank to generate_batch. Prompts have the same length and
start with GPT-2 BOS. To couple runs, reuse the same [batch, steps] array of
independent uniform draws. An EOT in one row cannot shift the other streams.
"""

import math
from copy import copy

import numpy as np
import torch
from torch.nn import functional as F

from corpus import BOS, VOCAB_SIZE, CorpusEncoder
from network import norm, rotate, suffixes


def _ids(tokens):
    x = torch.as_tensor(tokens)
    if (
        x.device.type != "cpu"
        or x.is_floating_point()
        or x.is_complex()
        or x.dtype == torch.bool
    ):
        raise ValueError("Expected integer GPT-2 IDs on CPU")
    x = x.long()
    if not x.numel() or x.min() < 0 or x.max() >= VOCAB_SIZE:
        raise ValueError("Expected nonempty, valid GPT-2 IDs")
    return x


def _prompt(tokens):
    ids = _ids(tokens)
    if ids.ndim != 2 or (ids[:, 0] != BOS).any() or (ids[:, 1:] == BOS).any():
        raise ValueError("Expected [B,P] prompts with a single initial BOS in each row")
    return ids


def _block(block, x, cs, sn, start, cache):
    """Match network.Block, writing the new keys and values only once."""
    batch, time, dim = x.shape
    end = start + time
    q, k, v = block.qkv(norm(x)).view(batch, time, 3, block.heads, -1).unbind(2)
    q = rotate(norm(q), cs, sn).transpose(1, 2)
    keys, values = cache
    keys[:, :, start:end] = rotate(norm(k), cs, sn).transpose(1, 2)
    values[:, :, start:end] = v.transpose(1, 2)
    # A single incremental query is at the *end* of its key sequence.
    # A causal SDPA mask would align it to the first position instead.
    y = F.scaled_dot_product_attention(
        q, keys[:, :, :end], values[:, :, :end], is_causal=(start == 0)
    )
    x = x + block.out(y.transpose(1, 2).reshape(batch, time, dim))
    return x + block.down(F.relu(block.up(norm(x))).square())


class CachedDecoder:
    """One batch. Call prefill once, then step with one observed token per row.

    Both methods return raw next-token logits [B, model.cfg.vocab]. A finished
    row must continue feeding BOS as padding. Ignore its subsequent logits.
    """

    def __init__(
        self,
        model,
        bank,
        *,
        capacity=None,
        mode="next",
        encoder=None,
        potion_dir=None,
        neighbors=8,
        probes=8,
        memory_temperature=0.07,
    ):
        c = model.cfg
        self.device = model.word.weight.device
        if (
            self.device.type not in ("cpu", "cuda")
            or model.word.weight.dtype != torch.float32
        ):
            raise ValueError(
                "Cached decoding requires FP32 dense weights on CPU or CUDA"
            )
        if c.bos != BOS or c.vocab < VOCAB_SIZE:
            raise ValueError("Expected a GPT-2 model")
        limit = min(1024, c.context)
        self.capacity = limit if capacity is None else capacity
        if not 1 <= self.capacity <= limit:
            raise ValueError(
                f"Requested length exceeds the context limit of {limit} tokens"
            )
        if mode not in ("next", "off"):
            raise ValueError("Expected mode next or off")
        self.model = model
        self.mode = mode
        self.position = 0
        self.encoder = None
        if c.sentence and mode == "next":
            if bank is None or bank.device != self.device or bank.dim != c.sentence_dim:
                raise ValueError(
                    "Sentence mode requires a compatible bank on the model device"
                )
            if c.learned_rows and c.learned_rows != len(bank):
                raise ValueError("Learned sentence table and bank row counts differ")
            self.encoder = encoder if encoder is not None else CorpusEncoder(potion_dir)
            # Convert only the small routing index once. The much larger mapped
            # key and value tensors stay shared in their original precision.
            self.bank = copy(bank)
            if self.device.type == "cpu":
                self.bank.centers = bank.centers.float()
            self.options = {
                "k": neighbors,
                "probes": probes,
                "temperature": memory_temperature,
            }

    def _read(self, embeddings):
        if self.model.cfg.learned_rows:
            rows, weights = self.bank.route(embeddings, **self.options)
            return self.model._read_sentence_slots(rows, weights)
        return self.bank.lookup(embeddings, **self.options)

    def _prefill_memory(self, prompts):
        # Flattening preserves one BOS per document. CorpusEncoder resets the
        # query index there and exposes each read on its closing token.
        batch = self.encoder.encode_tokens(prompts.flatten().numpy())
        self.starts = np.ones(len(prompts), dtype=np.int64)
        rows, ends = np.nonzero(batch.boundaries.reshape(prompts.shape))
        np.maximum.at(self.starts, rows, ends + 1)
        self.current = torch.zeros(
            len(prompts), self.model.cfg.sentence_dim, device=self.device
        )
        if not len(batch.embeddings):
            return None
        values = self._read(batch.embeddings)
        idx = torch.from_numpy(batch.sentence_ids).view_as(prompts).to(self.device)
        features = values[idx.clamp_min(0)]
        features.masked_fill_(idx.unsqueeze(-1) < 0, 0)
        self.current.copy_(features[:, -1])
        return features

    def _advance_memory(self, token):
        close = np.flatnonzero(self.encoder.is_boundary[token.numpy()])
        if len(close):
            # Preserve sampled token boundaries. Decode only newly completed
            # spans, even if they started midway through the original prompt.
            end = self.position + 1
            stream = []
            for row in close:
                stream.append(BOS)
                stream.extend(self.tokens[row, self.starts[row] : end].tolist())
            batch = self.encoder.encode_tokens(stream)
            self.current.index_copy_(
                0,
                torch.as_tensor(close, device=self.device),
                self._read(batch.embeddings),
            )
            self.starts[close] = end
        self.current.masked_fill_(self.finished[:, None].to(self.device), 0)
        return self.current[:, None]

    def _forward(self, ids, sentence):
        m = self.model
        start = self.position
        end = start + ids.size(1)
        if m.cfg.layer_e:
            # Reconstruct the document-specific writes in causal chunk order.
            self.position = end
            return m(
                self.tokens[:, :end].to(self.device), last_only=True, mode=self.mode
            )[:, -1]
        x = norm(m.word(ids.to(self.device)))
        if m.cfg.token:
            # Suffix hashes need at most two preceding tokens, including
            # across the boundary between the prompt and the first sample.
            history = self.tokens[:, max(0, start - 2) : end]
            rows, signs = suffixes(history.to(self.device), BOS, m.cfg.buckets)
            n = ids.size(1)
            tok = m.slots(rows[:, -n:]) * m.signs[signs[:, -n:]]
            if m.cfg.token_layer == 1:
                x = m.token_gate(x, tok.flatten(-2).float())
        cs, sn = m.cos[:, start:end], m.sin[:, start:end]
        for i, block in enumerate(m.blocks):
            if m.cfg.token_layer == 2 and i == 1:
                x = m.token_gate(x, tok.flatten(-2).float())
            x = _block(block, x, cs, sn, start, self.cache[i])
            if i == 0 and sentence is not None:
                x = m.sentence_gate(x, sentence)
        self.position = end
        return F.linear(norm(x[:, -1]), m.word.weight)

    @torch.inference_mode()
    def prefill(self, prompts):
        ids = _prompt(prompts)
        b, p = ids.shape
        if self.position or p > self.capacity:
            raise ValueError(
                "Prefill requires a fresh decoder with sufficient capacity"
            )
        c = self.model.cfg
        self.tokens = torch.empty((b, self.capacity), dtype=torch.long)
        self.tokens[:, :p] = ids
        self.finished = torch.zeros(b, dtype=torch.bool)
        self.cache = torch.empty(
            (c.depth, 2, b, c.heads, self.capacity, c.width // c.heads),
            dtype=torch.float32,
            device=self.device,
        )
        sentence = self._prefill_memory(ids) if self.encoder is not None else None
        return self._forward(ids, sentence)

    @torch.inference_mode()
    def step(self, tokens):
        if not 0 < self.position < self.capacity:
            raise ValueError("Call prefill first and stay within the context limit")
        token = _ids(tokens)
        if token.shape != self.finished.shape or (self.finished & (token != BOS)).any():
            raise ValueError("Expected [B] IDs with BOS padding after EOT")
        self.finished |= token == BOS
        self.tokens[:, self.position] = token
        sentence = self._advance_memory(token) if self.encoder is not None else None
        return self._forward(token[:, None], sentence)


def _sample(logits, temperature, top_k, uniform):
    scores = logits[:, :VOCAB_SIZE]
    if temperature == 0:
        return scores.argmax(dim=1).cpu()
    if top_k:
        scores, ids = scores.topk(min(top_k, VOCAB_SIZE), dim=1, sorted=True)
    else:
        scores, ids = scores.sort(dim=1, descending=True)
    # Inverse CDF in descending score order. FP64 for the short cumulative
    # sum keeps draws near 1 from falling beyond the last bin.
    cdf = (scores.double() / temperature).softmax(dim=1).cumsum(dim=1)
    cdf[:, -1] = 1
    rank = (cdf <= uniform[:, None].to(cdf.device)).sum(dim=1, keepdim=True)
    return ids.gather(1, rank).squeeze(1).cpu()


@torch.inference_mode()
def generate_batch(
    model,
    bank,
    prompts,
    *,
    max_new_tokens=80,
    mode="next",
    temperature=0.8,
    top_k=40,
    uniforms=None,
    seed=17,
    encoder=None,
    potion_dir=None,
    neighbors=8,
    probes=8,
    memory_temperature=0.07,
):
    """Return only the generated IDs as a [B,T] CPU LongTensor.

    The [B,P] prompt includes BOS, P + T must fit one context, and every
    token from EOT onward is 50256. Temperature zero gives greedy decoding.
    For matched sampling pass uniforms[b,t] in [0,1) for every row and step.
    """
    if max_new_tokens < 0 or top_k < 0 or not 0 <= temperature < math.inf:
        raise ValueError("Invalid generation settings")
    prompts = _prompt(prompts)
    b, p = prompts.shape
    shape = (b, max_new_tokens)
    decoder = CachedDecoder(
        model,
        bank,
        capacity=p + max_new_tokens,
        mode=mode,
        encoder=encoder,
        potion_dir=potion_dir,
        neighbors=neighbors,
        probes=probes,
        memory_temperature=memory_temperature,
    )
    if uniforms is None:
        uniforms = torch.rand(shape, generator=torch.Generator().manual_seed(seed))
    else:
        uniforms = torch.as_tensor(uniforms, device="cpu", dtype=torch.float64)
        if uniforms.shape != shape or not ((uniforms >= 0) & (uniforms < 1)).all():
            raise ValueError("Expected [B,T] uniforms in [0,1)")
    result = torch.full(shape, BOS, dtype=torch.long)
    if not max_new_tokens:
        return result
    logits = decoder.prefill(prompts)
    for t in range(max_new_tokens):
        token = _sample(logits, temperature, top_k, uniforms[:, t])
        token.masked_fill_(decoder.finished, BOS)
        result[:, t] = token
        if t + 1 == max_new_tokens or (token == BOS).all():
            break
        logits = decoder.step(token)
    return result
