# Validation loss at equal training tokens

At 2,415,919,104 tokens, Model E scored 2.99912 vs. 2.99762 for Token L2 (+0.15% perplexity).

Both models target 2,516,582,400 training tokens. They share a 180-step warmup and a cosine cooldown over the final 35% of steps. The rate column gives the learning rate as a fraction of its peak.

Each pair uses the same 131,072 validation tokens. Differences are Model E minus Token L2. Negative values favor Model E. The figure omits warmup. Each model has one training run.

![Loss and perplexity differences at equal training tokens](equal-tokens.png)

| Training tokens | Phase | L2 loss | E loss | Δ loss | Δ PPL | Rate |
|---:|:---|---:|---:|---:|---:|---:|
| 3,276,800 | warmup | 8.71769 | 8.67181 | -0.04588 | -4.48% | 0.1389 |
| 100,663,296 | plateau | 3.81874 | 3.82019 | +0.00144 | +0.14% | 1.0000 |
| 201,326,592 | plateau | 3.58677 | 3.58471 | -0.00206 | -0.21% | 1.0000 |
| 301,989,888 | plateau | 3.48018 | 3.48257 | +0.00239 | +0.24% | 1.0000 |
| 402,653,184 | plateau | 3.41122 | 3.41318 | +0.00196 | +0.20% | 1.0000 |
| 503,316,480 | plateau | 3.37685 | 3.37586 | -0.00099 | -0.10% | 1.0000 |
| 603,979,776 | plateau | 3.33229 | 3.33704 | +0.00475 | +0.48% | 1.0000 |
| 704,643,072 | plateau | 3.30442 | 3.30268 | -0.00174 | -0.17% | 1.0000 |
| 805,306,368 | plateau | 3.28507 | 3.28430 | -0.00077 | -0.08% | 1.0000 |
| 905,969,664 | plateau | 3.26858 | 3.27056 | +0.00198 | +0.20% | 1.0000 |
| 1,006,632,960 | plateau | 3.26469 | 3.26402 | -0.00067 | -0.07% | 1.0000 |
| 1,107,296,256 | plateau | 3.25027 | 3.25032 | +0.00004 | +0.00% | 1.0000 |
| 1,207,959,552 | plateau | 3.23703 | 3.23530 | -0.00173 | -0.17% | 1.0000 |
| 1,308,622,848 | plateau | 3.22416 | 3.22375 | -0.00042 | -0.04% | 1.0000 |
| 1,409,286,144 | plateau | 3.22106 | 3.21890 | -0.00216 | -0.22% | 1.0000 |
| 1,509,949,440 | plateau | 3.20959 | 3.20813 | -0.00146 | -0.15% | 1.0000 |
| 1,610,612,736 | plateau | 3.21047 | 3.20435 | -0.00613 | -0.61% | 1.0000 |
| 1,635,778,560 | plateau | 3.20217 | 3.20190 | -0.00027 | -0.03% | 1.0000 |
| 1,711,276,032 | cooldown | 3.19726 | 3.19442 | -0.00284 | -0.28% | 0.9838 |
| 1,811,939,328 | cooldown | 3.17636 | 3.17656 | +0.00020 | +0.02% | 0.9142 |
| 1,912,602,624 | cooldown | 3.14891 | 3.14904 | +0.00012 | +0.01% | 0.7981 |
| 2,013,265,920 | cooldown | 3.11909 | 3.11498 | -0.00411 | -0.41% | 0.6503 |
| 2,113,929,216 | cooldown | 3.08026 | 3.08039 | +0.00014 | +0.01% | 0.4898 |
| 2,214,592,512 | cooldown | 3.05026 | 3.05075 | +0.00049 | +0.05% | 0.3369 |
| 2,315,255,808 | cooldown | 3.01938 | 3.02081 | +0.00143 | +0.14% | 0.2113 |
| 2,415,919,104 | cooldown | 2.99762 | 2.99912 | +0.00150 | +0.15% | 0.1288 |

[Numeric results](equal-tokens.csv) · [Final scores and ablations](RESULTS-E.md) · [Model details](MODEL-E.md)
