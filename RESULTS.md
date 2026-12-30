# DualEngram · eight-model comparison

Lower perplexity (PPL) and negative log likelihood (NLL, nats) are better. First NLL covers the first token after a detected sentence boundary within a document. ΔPPL is 100 × (row PPL / control PPL − 1). Negative values favor the row. The last column compares learned values with frozen means on the same address index.

Sentence models use sentence memory alone. Both models also use token memory. Mean and sampled models read frozen successors. Learned models train values at fixed addresses. The Token only control keeps its token table active in off mode.

## Latest matched interim evaluation

Each interim comparison requires the same training token count and held-out prefix length across all eight runs. The learning-rate schedule depends on time, so rates can differ at equal exposure. These single runs give descriptive differences.

| Model | Train tokens | Eval tokens | Starts | NLL | PPL | First NLL | Control | ΔPPL | vs mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Plain | 3,422,552,064 | 131,072 | 5,986 | 3.13453 | 22.978 | 3.25857 | — | — | — |
| Token only | 3,422,552,064 | 131,072 | 5,986 | 3.01293 | 20.347 | 3.18523 | Plain | -11.45% | — |
| Mean sentence | 3,422,552,064 | 131,072 | 5,986 | 3.10046 | 22.208 | 3.23887 | Plain | -3.35% | — |
| Mean both | 3,422,552,064 | 131,072 | 5,986 | 2.97518 | 19.593 | 3.17718 | Token only | -3.70% | — |
| Sampled sentence | 3,422,552,064 | 131,072 | 5,986 | 3.10016 | 22.202 | 3.22780 | Plain | -3.38% | — |
| Sampled both | 3,422,552,064 | 131,072 | 5,986 | 2.97381 | 19.566 | 3.16525 | Token only | -3.84% | — |
| Learned sentence | 3,422,552,064 | 131,072 | 5,986 | 3.06844 | 21.508 | 3.21047 | Plain | -6.40% | -3.15% |
| Learned both | 3,422,552,064 | 131,072 | 5,986 | 2.96219 | 19.340 | 3.15959 | Token only | -4.95% | -1.29% |

## Final evaluations

Final training exposures can differ under a time budget. Percentages compare only equal held-out prefix lengths. The CSV gives the exact exposure of each reference.

| Model | Train tokens | Eval tokens | Starts | NLL | PPL | First NLL | Control | ΔPPL | vs mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Plain | 4,081,582,080 | 1,048,576 | 45,054 | 3.08319 | 21.828 | 3.37514 | — | — | — |
| Token only | 3,894,280,192 | 1,048,576 | 45,054 | 3.00663 | 20.219 | 3.33870 | Plain | -7.37% | — |
| Mean sentence | 3,877,371,904 | 1,048,576 | 45,054 | 3.08887 | 21.952 | 3.37949 | Plain | +0.57% | — |
| Mean both | 3,720,609,792 | 1,048,576 | 45,054 | 3.00183 | 20.122 | 3.33124 | Token only | -0.48% | — |
| Sampled sentence | 3,895,590,912 | 1,048,576 | 45,054 | 3.08451 | 21.857 | 3.36529 | Plain | +0.13% | — |
| Sampled both | 3,676,307,456 | 1,048,576 | 45,054 | 3.00518 | 20.190 | 3.33512 | Token only | -0.14% | — |
| Learned sentence | 3,730,702,336 | 1,048,576 | 45,054 | 3.08397 | 21.845 | 3.37036 | Plain | +0.08% | -0.49% |
| Learned both | 3,525,050,368 | 1,048,576 | 45,054 | 3.01236 | 20.335 | 3.33602 | Token only | +0.58% | +1.06% |

## Final sentence-memory interventions

Each ΔPPL compares the changed read with that same checkpoint’s normal next read. Off bypasses sentence retrieval. Shuffled permutes values. Key reads addresses and mean reads page averages. Dual models keep token memory active.

| Model | Train tokens | Eval tokens | Starts | NLL | PPL | First NLL | Read | ΔPPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Mean sentence | 3,877,371,904 | 1,048,576 | 45,054 | 3.09372 | 22.059 | 3.39083 | off | +0.49% |
| Mean sentence | 3,877,371,904 | 1,048,576 | 45,054 | 3.09620 | 22.114 | 3.39668 | shuffled | +0.74% |
| Mean sentence | 3,877,371,904 | 1,048,576 | 45,054 | 3.09005 | 21.978 | 3.39209 | key | +0.12% |
| Mean sentence | 3,877,371,904 | 1,048,576 | 45,054 | 3.08965 | 21.969 | 3.38209 | mean | +0.08% |
| Mean both | 3,720,609,792 | 1,048,576 | 45,054 | 3.00704 | 20.227 | 3.33658 | off | +0.52% |
| Mean both | 3,720,609,792 | 1,048,576 | 45,054 | 3.00770 | 20.241 | 3.33611 | shuffled | +0.59% |
| Mean both | 3,720,609,792 | 1,048,576 | 45,054 | 3.00216 | 20.129 | 3.33243 | key | +0.03% |
| Mean both | 3,720,609,792 | 1,048,576 | 45,054 | 3.00240 | 20.134 | 3.33178 | mean | +0.06% |
| Sampled sentence | 3,895,590,912 | 1,048,576 | 45,054 | 3.08813 | 21.936 | 3.37124 | off | +0.36% |
| Sampled sentence | 3,895,590,912 | 1,048,576 | 45,054 | 3.09006 | 21.978 | 3.37678 | shuffled | +0.56% |
| Sampled sentence | 3,895,590,912 | 1,048,576 | 45,054 | 3.08419 | 21.850 | 3.37152 | key | -0.03% |
| Sampled sentence | 3,895,590,912 | 1,048,576 | 45,054 | 3.08493 | 21.866 | 3.36763 | mean | +0.04% |
| Sampled both | 3,676,307,456 | 1,048,576 | 45,054 | 3.00969 | 20.281 | 3.33903 | off | +0.45% |
| Sampled both | 3,676,307,456 | 1,048,576 | 45,054 | 3.01001 | 20.288 | 3.33780 | shuffled | +0.48% |
| Sampled both | 3,676,307,456 | 1,048,576 | 45,054 | 3.00460 | 20.178 | 3.33520 | key | -0.06% |
| Sampled both | 3,676,307,456 | 1,048,576 | 45,054 | 3.00537 | 20.194 | 3.33610 | mean | +0.02% |
| Learned sentence | 3,730,702,336 | 1,048,576 | 45,054 | 3.09179 | 22.017 | 3.39562 | off | +0.79% |
| Learned sentence | 3,730,702,336 | 1,048,576 | 45,054 | 3.09517 | 22.091 | 3.41230 | shuffled | +1.13% |
| Learned both | 3,525,050,368 | 1,048,576 | 45,054 | 3.01828 | 20.456 | 3.34966 | off | +0.59% |
| Learned both | 3,525,050,368 | 1,048,576 | 45,054 | 3.01986 | 20.488 | 3.35616 | shuffled | +0.75% |

## All matched interim perplexities

| Train tokens | Eval tokens | Plain | Token only | Mean sentence | Mean both | Sampled sentence | Sampled both | Learned sentence | Learned both |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3,276,800 | 131,072 | 6187.053 | 6011.873 | 6225.517 | 6048.869 | 6225.479 | 6048.767 | 6050.542 | 5888.289 |
| 100,663,296 | 131,072 | 48.902 | 46.109 | 48.756 | 45.938 | 48.837 | 46.131 | 48.921 | 46.046 |
| 201,326,592 | 131,072 | 38.672 | 36.223 | 38.410 | 36.131 | 38.435 | 36.159 | 38.552 | 36.069 |
| 301,989,888 | 131,072 | 34.961 | 32.629 | 34.726 | 32.575 | 34.778 | 32.592 | 34.794 | 32.451 |
| 402,653,184 | 131,072 | 32.638 | 30.385 | 32.471 | 30.407 | 32.577 | 30.350 | 32.544 | 30.326 |
| 503,316,480 | 131,072 | 31.537 | 29.322 | 31.488 | 29.216 | 31.554 | 29.164 | 31.470 | 29.188 |
| 603,979,776 | 131,072 | 30.303 | 28.090 | 30.265 | 28.005 | 30.308 | 27.994 | 30.165 | 27.938 |
| 704,643,072 | 131,072 | 29.456 | 27.231 | 29.461 | 27.168 | 29.505 | 27.193 | 29.429 | 27.171 |
| 805,306,368 | 131,072 | 28.940 | 26.706 | 28.941 | 26.637 | 28.894 | 26.602 | 28.927 | 26.651 |
| 905,969,664 | 131,072 | 28.661 | 26.430 | 28.618 | 26.315 | 28.658 | 26.311 | 28.611 | 26.422 |
| 1,006,632,960 | 131,072 | 28.423 | 26.236 | 28.447 | 26.072 | 28.437 | 26.129 | 28.328 | 26.129 |
| 1,107,296,256 | 131,072 | 28.093 | 25.793 | 28.055 | 25.577 | 27.997 | 25.757 | 27.956 | 25.759 |
| 1,207,959,552 | 131,072 | 27.789 | 25.548 | 27.790 | 25.387 | 27.793 | 25.456 | 27.702 | 25.428 |
| 1,308,622,848 | 131,072 | 27.417 | 25.225 | 27.531 | 25.039 | 27.425 | 25.144 | 27.305 | 25.192 |
| 1,409,286,144 | 131,072 | 27.421 | 25.192 | 27.453 | 24.974 | 27.392 | 25.145 | 27.202 | 25.085 |
| 1,509,949,440 | 131,072 | 27.153 | 24.970 | 27.158 | 24.633 | 27.110 | 24.716 | 26.937 | 24.789 |
| 1,610,612,736 | 131,072 | 27.160 | 24.973 | 27.139 | 24.670 | 27.164 | 24.790 | 26.878 | 24.880 |
| 1,711,276,032 | 131,072 | 26.914 | 24.744 | 26.934 | 24.483 | 26.863 | 24.572 | 26.737 | 24.703 |
| 1,811,939,328 | 131,072 | 26.582 | 24.543 | 26.689 | 24.241 | 26.503 | 24.347 | 26.435 | 24.499 |
| 1,912,602,624 | 131,072 | 26.486 | 24.273 | 26.531 | 24.038 | 26.374 | 24.044 | 26.203 | 24.202 |
| 2,013,265,920 | 131,072 | 26.231 | 24.049 | 26.316 | 23.851 | 26.174 | 23.938 | 26.094 | 24.046 |
| 2,113,929,216 | 131,072 | 26.076 | 23.950 | 26.188 | 23.765 | 26.044 | 23.859 | 25.908 | 23.998 |
| 2,214,592,512 | 131,072 | 26.115 | 24.025 | 26.389 | 23.716 | 26.168 | 23.809 | 26.003 | 23.936 |
| 2,315,255,808 | 131,072 | 25.935 | 23.730 | 26.065 | 23.531 | 25.924 | 23.660 | 25.847 | 23.730 |
| 2,415,919,104 | 131,072 | 25.702 | 23.475 | 25.924 | 23.347 | 25.662 | 23.417 | 25.583 | 23.433 |
| 2,516,582,400 | 131,072 | 25.741 | 23.418 | 25.949 | 23.259 | 25.664 | 23.370 | 25.632 | 23.235 |
| 2,617,245,696 | 131,072 | 25.626 | 23.433 | 25.841 | 23.033 | 25.649 | 23.188 | 25.361 | 22.913 |
| 2,717,908,992 | 131,072 | 25.619 | 23.260 | 25.630 | 22.717 | 25.474 | 22.871 | 25.017 | 22.455 |
| 2,818,572,288 | 131,072 | 25.479 | 23.004 | 25.346 | 22.362 | 25.179 | 22.390 | 24.604 | 21.982 |
| 2,919,235,584 | 131,072 | 25.130 | 22.606 | 24.792 | 21.864 | 24.716 | 21.866 | 24.054 | 21.362 |
| 3,019,898,880 | 131,072 | 24.881 | 22.344 | 24.464 | 21.426 | 24.302 | 21.393 | 23.607 | 20.827 |
| 3,120,562,176 | 131,072 | 24.622 | 21.874 | 24.055 | 21.051 | 23.991 | 20.958 | 23.150 | 20.451 |
| 3,221,225,472 | 131,072 | 24.044 | 21.325 | 23.363 | 20.479 | 23.305 | 20.407 | 22.475 | 19.935 |
| 3,321,888,768 | 131,072 | 23.519 | 20.806 | 22.811 | 20.020 | 22.721 | 19.941 | 21.959 | 19.598 |
| 3,422,552,064 | 131,072 | 22.978 | 20.347 | 22.208 | 19.593 | 22.202 | 19.566 | 21.508 | 19.340 |

## Report status

| Model | State | Reported training tokens | Elapsed seconds | Budget seconds |
| --- | --- | ---: | ---: | ---: |
| [Plain](https://huggingface.co/MichelNivard/DualEngram-100M-Plain) | Final | 4,081,582,080 | 6,841.1 | 7,200 |
| [Token only](https://huggingface.co/MichelNivard/DualEngram-100M-Token) | Final | 3,894,280,192 | 6,841.1 | 7,200 |
| [Mean sentence](https://huggingface.co/MichelNivard/DualEngram-100M-Sentence) | Final | 3,877,371,904 | 6,844.7 | 7,200 |
| [Mean both](https://huggingface.co/MichelNivard/DualEngram-100M-Both) | Final | 3,720,609,792 | 6,844.7 | 7,200 |
| [Sampled sentence](https://huggingface.co/MichelNivard/DualEngram-100M-Sentence-Sampled) | Final | 3,895,590,912 | 6,844.9 | 7,200 |
| [Sampled both](https://huggingface.co/MichelNivard/DualEngram-100M-Both-Sampled) | Final | 3,676,307,456 | 6,844.9 | 7,200 |
| [Learned sentence](https://huggingface.co/MichelNivard/DualEngram-100M-Sentence-Learned) | Final | 3,730,702,336 | 6,842.9 | 7,200 |
| [Learned both](https://huggingface.co/MichelNivard/DualEngram-100M-Both-Learned) | Final | 3,525,050,368 | 6,842.9 | 7,200 |
