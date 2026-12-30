# Are adjacent sentences as similar as in held-out web text?

Each model continued the same 48 article openings. The corresponding passage in the original article supplied the human comparison. We scored the first three complete sentences after the prompt and retained up to two adjacent pairs per continuation. The target is the observed distribution of human cosines. Both unusually low and unusually high scores can be a mismatch.

The table uses matched prompt and transition positions. The human reference row uses all available human pairs. If a model stops early, its own human mean and distribution use the smaller matched subset. The gap is model minus human. The 95% interval resamples whole prompts so the two pairs from one continuation stay together.

| Model | Pairs | 1 → 2 | 2 → 3 | Mean | Human mean | Gap [95% interval] | W1 ↓ | Swap median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Human | 96 | 0.277 | 0.305 | 0.291 | 0.291 | — | — | — |
| Plain | 95 | 0.422 | 0.457 | 0.439 | 0.289 | +0.150 [+0.074, +0.222] | 0.150 | 0.039 |
| Token only | 93 | 0.426 | 0.442 | 0.434 | 0.291 | +0.143 [+0.073, +0.208] | 0.143 | 0.040 |
| Mean sentence | 95 | 0.436 | 0.449 | 0.443 | 0.292 | +0.151 [+0.092, +0.212] | 0.151 | 0.040 |
| Mean both | 94 | 0.432 | 0.462 | 0.447 | 0.290 | +0.157 [+0.096, +0.217] | 0.157 | 0.040 |
| Sampled sentence | 95 | 0.452 | 0.415 | 0.434 | 0.290 | +0.144 [+0.081, +0.206] | 0.144 | 0.038 |
| Sampled both | 93 | 0.427 | 0.404 | 0.415 | 0.292 | +0.123 [+0.054, +0.193] | 0.123 | 0.040 |
| Learned sentence | 94 | 0.425 | 0.461 | 0.443 | 0.289 | +0.154 [+0.080, +0.228] | 0.154 | 0.043 |
| Learned both | 91 | 0.422 | 0.444 | 0.432 | 0.292 | +0.140 [+0.069, +0.213] | 0.140 | 0.040 |

**W1** is the one-dimensional Wasserstein distance in cosine units. For each model we sort its scores and the corresponding human scores, then average the absolute gaps at matching ranks. A lower distance indicates a closer distribution. Even two small samples from the same population usually differ. For scale, the swap column gives the median distance over 4,096 random exchanges of model and human labels within each prompt. Treat this as a sampling reference, with no adjustment for multiple comparisons.

## Spread and repetitions

| Model | Prompts | Pairs 1 → 2 / 2 → 3 | 10th percentile | Median | 90th percentile | Exact repeats | Cosine ≥ .95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Human | 48 | 48 / 48 | 0.041 | 0.283 | 0.565 | 0.0% | 0.0% |
| Plain | 48 | 48 / 47 | 0.153 | 0.429 | 0.713 | 0.0% | 0.0% |
| Token only | 47 | 47 / 46 | 0.173 | 0.429 | 0.705 | 0.0% | 1.1% |
| Mean sentence | 48 | 48 / 47 | 0.116 | 0.494 | 0.715 | 0.0% | 0.0% |
| Mean both | 48 | 48 / 46 | 0.171 | 0.463 | 0.714 | 0.0% | 2.1% |
| Sampled sentence | 48 | 48 / 47 | 0.146 | 0.444 | 0.714 | 0.0% | 0.0% |
| Sampled both | 47 | 47 / 46 | 0.167 | 0.395 | 0.689 | 0.0% | 0.0% |
| Learned sentence | 47 | 47 / 47 | 0.198 | 0.448 | 0.702 | 0.0% | 0.0% |
| Learned both | 47 | 47 / 44 | 0.152 | 0.437 | 0.671 | 0.0% | 1.1% |

## Method and limitations

We used 127 GPT-2 prompt tokens plus the start token, then sampled up to 256 additional tokens at temperature 0.8 from the 40 most likely tokens. We used the same random draws in probability-rank order across conditions. The human continuation supplied the next 256 tokens. We segmented the combined prompt and continuation with English pySBD, excluded any segment crossing the prompt boundary and kept punctuation-terminated segments containing at least one letter or digit. The first three eligible sentences supply pairs 1 → 2 and 2 → 3. We never compare the prompt with a continuation as part of this score.

We used cosine of normalized 256-dimensional Potion-base-8M sentence embeddings. The bank uses the same encoder, so check the independent word-based measures in the [topic test](TOPIC.md) too. Exact repeats ignore case and differences in whitespace. A cosine of at least 0.95 is a similarity flag and can occur without verbatim repetition. A close match in this one statistic cannot establish discourse coherence or factual accuracy. This pilot uses one completion per prompt per run.

See the [pilot figure](adjacent.png) and the [evaluation guide](EVALUATION.md). The [numeric input](adjacent-data.json) omits all text. The [table data](adjacent.csv) include model revisions and the matching human quantiles.
