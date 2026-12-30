"""Short setup-only H200 benchmark. No uploads, persistent checkpoints or final scores."""

import gc
import math
import time

import torch

from corpus import CorpusEncoder, batches
from network import Config, Model, RowRMS, build_optimizers
from train import Packed, log


def benchmark(data, b, full, fused, graph):
    torch.manual_seed(17)
    with torch.device("cuda"):
        model = Model(Config(sentence=False, token_layer=2, layer_e=full))
    torch.cuda.reset_peak_memory_stats()
    opts = build_optimizers(model)
    tables = [op for op in opts if isinstance(op, RowRMS)]
    for op in tables:
        op.use_fast = fused
    dense = list(model.dense_parameters())
    model.compile_dense(dynamic=False)
    graphed = False

    def step(i):
        model.zero_grad(set_to_none=True)
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["initial_lr"] * min(1, (i + 1) / 6)
        ids, y = data[i % len(data)]
        total = 0.0
        for start in range(0, 128, b):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(ids[start : start + b], targets=y[start : start + b]) * (
                    b / 128.0
                )
            loss.backward()
            total = total + loss.detach()
        grad = torch.nn.utils.clip_grad_norm_(dense, 1.0, foreach=True)
        for o in opts:
            o.step()
        return total, grad

    # Matched real inputs at all batch sizes, including the same initial update.
    measures = []
    for i in range(6):
        val, _grad = step(i)
        measures.append(round(val.item(), 6))

    def run(start):
        torch.cuda.synchronize()
        then = time.perf_counter()
        for i in range(start, start + 12):
            val, grad = step(i)
        torch.cuda.synchronize()
        secs = time.perf_counter() - then
        assert math.isfinite(val.item()) and math.isfinite(grad.item())
        log(
            stage="speed",
            model="E" if full else "L2",
            batch=b,
            fused=[o.fast_active for o in tables],
            graph=graphed,
            token_rate=round(131072 * 12 / secs),
            ms=round(1000 * secs / 12, 1),
            peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
            start_loss=measures[:3],
            loss=round(val.item(), 5),
            grad=round(grad.item(), 4),
        )

    run(6)
    if graph and full:
        from graph_fast import graph_fast

        model.zero_grad(set_to_none=True)
        graphed = graph_fast(model.fast, b, 1024, 704)
        if graphed:
            step(18)
            run(19)
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                x = data[0][0][:16]
                out = model(x, last_only=True)
                assert torch.isfinite(out).all()
            log(stage="eval_graph_bypass", ok=True)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    enc = CorpusEncoder(plain=True)
    source = batches(
        split="train",
        encoder=enc,
        target_tokens=524288,
        workers=4,
        prefetch=True,
        streaming=True,
        seed=91,
    )
    data = []
    chunks = []
    for part in source:
        for x, y, *_ in Packed(part, None, "next", "cuda").chunks(16, 1024):
            chunks.append((x, y))
            if len(chunks) == 8:
                data.append(tuple(torch.cat(group) for group in zip(*chunks)))
                chunks.clear()
        if len(data) >= 20:
            break
    source.close()
    log(stage="inputs", steps=len(data), name=torch.cuda.get_device_name())
    for full in [True, False]:
        for b, fused in [(16, False), (16, True), (32, True), (64, True), (128, True)]:
            if b == 128 and not full:
                continue
            try:
                benchmark(data, b, full, fused, graph=full and fused and b <= 64)
            except torch.cuda.OutOfMemoryError:
                log(stage="oom", batch=b)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
