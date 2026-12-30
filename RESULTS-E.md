# DualEngram · Token layer 2 and Model E

Both models use the same token Engram in block 2. Model E adds shared persistent experts and fast document memory. The scores below come from one run per model.

The training plan starts at step 0 and targets 19,200 updates of 131,072 tokens each (2,516,582,400 training tokens). The step schedule uses a 180-step linear warmup, a plateau through 65% of training and a cosine cooldown toward 10% of the peak rate over the last 35%.

| Model | Report | Training tokens | Elapsed seconds | Budget seconds | Tokens/s | Peak GB |
|---|---|---:|---:|---:|---:|---:|
| [Token L2](https://huggingface.co/MichelNivard/DualEngram-100M-Token-L2) | Final | 2,516,582,400 | 4,133.5 | 7,200 | 608,830 | 74.29 |
| [Model E](https://huggingface.co/MichelNivard/DualEngram-100M-Token-E) | Final | 2,516,582,400 | 6,004.6 | 7,200 | 419,106 | 83.87 |

Throughput includes setup and validation. Peak GB measures GPU memory allocated by PyTorch.

Model E reports 2,210,887 distinct expert rows with a nonzero optimizer moment.

Negative log likelihood (NLL) is in nats per token. First NLL covers tokens immediately after sentence boundaries. Negative ΔNLL and ΔPPL favor Model E over Token L2 on the same held-out prefix.

## Latest shared interim evaluation

| Model | Train tokens | Eval tokens | NLL | ΔNLL | PPL | ΔPPL | Accuracy | First NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Token L2 | 2,415,919,104 | 131,072 | 2.99762 | — | 20.038 | — | 42.01% | 3.18323 |
| Model E | 2,415,919,104 | 131,072 | 2.99912 | +0.00150 | 20.068 | +0.15% | 42.13% | 3.18641 |

Matched 26 evaluations exactly by training tokens and held-out length. Both runs use the same warmup and cooldown at the same token counts.

## Final checkpoints

| Model | Train tokens | Eval tokens | NLL | ΔNLL | PPL | ΔPPL | Accuracy | First NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Token L2 | 2,516,582,400 | 1,048,576 | 3.04242 | — | 20.956 | — | 41.55% | 3.35233 |
| Model E | 2,516,582,400 | 1,048,576 | 3.04233 | -0.00008 | 20.954 | -0.01% | 41.62% | 3.35540 |

Both models reached 2,516,582,400 training tokens and were evaluated on 1,048,576 held-out tokens. Model E minus Token L2 gives -0.00008 nats per token and -0.002 perplexity (-0.01%). Top-1 accuracy changed by +0.079 percentage points.

## Model E with memories disabled

Here ΔPPL is relative to the full Model E checkpoint. Token memory stays on. Changes measure reliance at inference with fixed weights.

| Model | Train tokens | Eval tokens | NLL | ΔNLL | PPL | ΔPPL | Accuracy | First NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fast memory disabled | 2,516,582,400 | 1,048,576 | 3.04407 | +0.00174 | 20.991 | +0.17% | 41.56% | 3.35851 |
| Persistent experts disabled | 2,516,582,400 | 1,048,576 | 3.07051 | +0.02818 | 21.553 | +2.86% | 41.31% | 3.37102 |
| Both additions disabled | 2,516,582,400 | 1,048,576 | 3.07199 | +0.02966 | 21.585 | +3.01% | 41.26% | 3.37441 |

![Interim validation loss by training tokens and time](comparison-e.png)

[All measurements and comparisons](comparison-e.csv)
