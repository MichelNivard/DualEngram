# Layer-2 token memory and Model E

We compare two new models trained from scratch on FineWeb-Edu. The gate combining hidden states with signed bigram and trigram embeddings sits after block 1, just before the attention operation of block 2. This gives it a contextual query. The original [eight models](README.md) with a token table applied that gate at the input.

| Block, counted from 1 | [Token L2](https://huggingface.co/MichelNivard/DualEngram-100M-Token-L2) | [Model E](https://huggingface.co/MichelNivard/DualEngram-100M-Token-E) |
| --- | --- | --- |
| 2 | Token gate | Identical token gate |
| 4 and 8 | Standard block | Independent routers read eight rows each from one shared expert table |
| 7 | Standard block | Fast-weight product-key memory before attention |
| Other blocks | Standard block | Standard block |

### Persistent and writable memory

Both new branches add a gated residual before the specified block. Full causal attention and dense feed-forward layers stay in all 11 blocks. No sentence bank or Wikipedia index is used. Each model starts from the same random initialization of common parameters, including the bigram and trigram gate.

- **Persistent experts.** The 1,560 × 1,560 grid has 2,433,600 trainable entries. Each contains a pair of 256-dimensional BF16 vectors. A learned 128-dimensional query addresses a pair of normalized subkey tables. We select the exact top eight by additive product-key score. Each selected entry applies a single SiLU neuron in a 256-dimensional projected space. The residual is projected back to width 704. This combines [product-key retrieval](https://arxiv.org/abs/1907.05242) with a small expert as in [UltraMemV2](https://arxiv.org/abs/2508.18756). It is a hybrid with a shared table and two readers. Each read is contextual. The table changes on optimizer steps.
- **Fast memory.** We adapt [FwPKM](https://arxiv.org/abs/2601.00671) with 128 × 128 slots, 128 channels and top-eight retrieval. The value table starts at zero in each 1,024-token window. For every complete 128-token chunk, earlier positions predict the next observed hidden value within that chunk. Gated reconstruction errors update local values and a marginal usage entropy objective updates subkeys. Updates are visible only to later chunks. A document boundary resets the table and restores the initial subkeys. The underlying causal attention still spans the packed window, as for the control. The local updates use explicit gradient formulas. Slow weights learn through the language model objective. Generation replays the current window to reconstruct the same state.
- **Size.** The persistent table alone contains 1,246,003,200 values (2.492 GB). Temporary values add 4.19 MB per active stream on CUDA, about 537 MB across 128 sequences. The persistent table alone approximates the old 2.56 GB sentence bank. Routers, FP32 subkeys, activations, gradients and optimizer state cost additional memory. Temporary writes are absent from the checkpoint.

### Matched training

Each model trains for 19,200 optimizer steps of 131,072 tokens, giving 2,516,582,400 tokens. The schedule depends only on completed updates. Both runs use the same seed (17), common starting weights, pinned FineWeb-Edu split and document order. The first two time-scheduled trials stopped before their first weight upload. Both models restart from scratch. Historical metrics from those trials are excluded.

| Phase | Updates | Cumulative training tokens |
| --- | ---: | ---: |
| Linear warmup | 180 | 23,592,960 |
| Peak learning rates | 12,300 | 1,635,778,560 |
| Cosine decay to 10% of peak | 6,720 | 2,516,582,400 |

Muon handles the transformer matrices. Fused AdamW updates the other dense weights. RowRMS updates sparse token and expert rows at peak rates of 0.003 and 0.0015. The public metrics include training source and input digests. The running training digest covers all consumed groups of 16 × 1,024 inputs plus the last target of each group, as little-endian uint16. Compare it at the **same training step**. Expert coverage counts distinct rows receiving a nonzero squared gradient at least once.

The 7,200-second job timeout includes setup and uploads. Training has a safety cutoff at 6,840 seconds to reserve six minutes for final evaluation and publication. A run that stops early cannot contribute to the final matched comparison. We evaluate a 131,072-token prefix every 100,663,296 training tokens, at step 25, and at the start of cooldown. The final evaluation spans 1,048,576 tokens. These runs use one seed per condition.

The final Model E checkpoint is scored in four modes. `next` enables both branches. `no_fast` bypasses temporary memory. `no_expert` bypasses both expert reads. `off` bypasses both additions. All four keep the layer-2 token engram active. A change at inference measures reliance on a branch for this trained model. The separately trained control measures their joint effect at equal training tokens.

### H200 setup measurements

The original loop used eight microbatches of 16 sequences. We still pack the documents in groups of 16 but concatenate those eight groups before the forward pass. Both runs use compiled transformer blocks, a tiled cross-entropy kernel with 64-bit logit offsets, and a fused sparse row update with FP32 gradient accumulation. The latter is checked on the GPU against PyTorch before first use. BF16 rounding and the order of atomic sums can change the optimization trajectory.

| Model E setting | Tokens per second | Peak allocated GPU memory |
| --- | ---: | ---: |
| 16 sequences, original row update | 309,915 | 17.75 GB |
| 16 sequences, fused update | 327,609 | 23.16 GB |
| 64 sequences, fused update | 412,497 | 49.57 GB |
| 64 sequences, fused update and graph replay | 417,168 | 49.57 GB |
| 128 sequences, fused update | 425,161 | 84.16 GB |

[The benchmark](bench_layer2.py) times 12 updates on device-resident batches after warmup. Graph replay was measured later in each trial, only up to 64 sequences. We used the fastest tested configuration without graph replay in both runs. These short measurements exclude data loading, checkpointing and evaluation.

### Reproduce

Install PyTorch for the target device and the [evaluation requirements](evaluation.txt). Generate from the public models with [generate.py](generate.py). The E decoder recomputes the window at each step. The comparison command reads public metrics with no GPU.

```bash
python -m pip install -r evaluation.txt
python -m unittest -v test_layer2 test_fast_memory test_expert_memory test_compare_e test_fast_rows test_graph_fast
python train.py --arm token --layer2 --smoke --fixture --out smoke-l2
python train.py --arm token --model-e --smoke --fixture --out smoke-e
python compare_e.py --out results
python exposure_e.py --out results
python generate.py --model MichelNivard/DualEngram-100M-Token-E --prompt "The rain had stopped." --max-new-tokens 40
```

For a new experiment use fresh public model repositories belonging to the authenticated user. Each command is a dry run unless given `--submit`, which launches one billed job.

```bash
python launch.py --arm token --layer2 --repo OWNER/PROJECT-Token-L2 --steps 19200 --micro-batch 128 --fused-rows
python launch.py --arm token --model-e --repo OWNER/PROJECT-Token-E --steps 19200 --micro-batch 128 --fused-rows
```
