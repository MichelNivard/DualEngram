# Does the continuation follow the same article?

Each model sees only sentence 1. We compare generated sentence 2 with the article’s actual sentence 2, generated 3 with actual 3 and generated 4 with actual 4. Each comparison uses cosine similarity of normalized Potion-base-8M sentence embeddings. The [adjacent-sentence analysis](DISTRIBUTIONS.md) instead compares successive sentences within each text.

The first table follows a fixed group of complete passages for each model. Change is fourth minus second, so a less negative value means less loss of similarity to the observed continuation. A model starting from a low match may have little left to lose. Check the fourth sentence itself too.

| Model | Complete prompts | Sentence 2 | Sentence 3 | Sentence 4 | Change |
|---|---:|---:|---:|---:|---:|
| Plain | 879 | 0.2909 | 0.2640 | 0.2431 | -0.0478 |
| Token only | 894 | 0.2948 | 0.2578 | 0.2440 | -0.0508 |
| Mean sentence | 875 | 0.2863 | 0.2551 | 0.2419 | -0.0444 |
| Mean both | 906 | 0.2847 | 0.2605 | 0.2480 | -0.0367 |
| Sampled sentence | 892 | 0.2802 | 0.2480 | 0.2430 | -0.0372 |
| Sampled both | 894 | 0.2929 | 0.2608 | 0.2494 | -0.0435 |
| Learned sentence | 874 | 0.2875 | 0.2525 | 0.2443 | -0.0432 |
| Learned both | 890 | 0.2881 | 0.2614 | 0.2464 | -0.0417 |

## Model minus control on the same passages

For each comparison we require all three sentences from both models. Positive differences favor the row model. The change column subtracts the control’s change from the model’s change. Brackets give 95% percentile intervals over 4,096 paired resamples of prompt IDs. They condition on a single training run per model and are unadjusted for multiple comparisons.

| Model | Control | Pairs | Second | Third | Fourth [95% interval] | Difference in change [95% interval] |
|---|---|---:|---:|---:|---:|---:|
| Token only | Plain | 785 | +0.0059 | -0.0059 | -0.0004 [-0.0128, +0.0123] | -0.0062 [-0.0226, +0.0104] |
| Mean sentence | Plain | 763 | +0.0004 | -0.0117 | +0.0021 [-0.0102, +0.0143] | +0.0016 [-0.0145, +0.0182] |
| Mean both | Token only | 805 | -0.0114 | +0.0050 | +0.0050 [-0.0066, +0.0166] | +0.0165 [+0.0014, +0.0318] |
| Sampled sentence | Plain | 775 | -0.0029 | -0.0067 | +0.0038 [-0.0085, +0.0161] | +0.0067 [-0.0096, +0.0234] |
| Sampled both | Token only | 796 | -0.0034 | -0.0006 | +0.0099 [-0.0017, +0.0211] | +0.0134 [-0.0029, +0.0293] |
| Learned sentence | Plain | 774 | -0.0020 | -0.0096 | +0.0026 [-0.0102, +0.0150] | +0.0047 [-0.0117, +0.0212] |
| Learned both | Token only | 789 | -0.0044 | +0.0010 | +0.0060 [-0.0059, +0.0178] | +0.0104 [-0.0052, +0.0262] |

## Average effect of adding a sentence bank

This exploratory summary gives each of the six comparisons equal weight. The controls are shared. We therefore resample the 1,024 prompt IDs jointly across all eight models and recompute each paired mean before averaging. We use 100,000 resamples for this summary because the lower bound for change is close to zero. A positive change means less loss of similarity. The last row checks whether requiring complete earlier sentences affects the endpoint.

| Paired comparison | Mean difference | 95% prompt bootstrap interval |
|---|---:|---:|
| Sentence 2 | -0.0040 | [-0.0106, +0.0027] |
| Sentence 3 | -0.0038 | [-0.0100, +0.0024] |
| Sentence 4 | +0.0049 | [-0.0020, +0.0118] |
| Change from 2 to 4 | +0.0089 | [-0.0002, +0.0180] |
| Sentence 4, including passages missing an earlier score | +0.0020 | [-0.0046, +0.0087] |

![All models on 449 common passages](alignment.png)

The figure uses only passages complete for all eight models. This keeps the prompt mix the same across curves and selects examples where all eight models produced enough valid sentences. The [CSV](alignment.csv) also gives available-case means, complete-case means, shared-panel means and intervals for every control comparison.

## Interpretation

The actual article is one plausible continuation. A model can remain on topic while making different choices about order or detail. This is a measure of agreement with a specific text, with no claim that a high score establishes coherence, uniqueness or factual accuracy. The frozen encoder pools subword embeddings and is also used in the sentence banks.

For a comparison with unrelated articles, the other columns in the CSV average each generated sentence’s cosine with the same-position human sentences in all 1,023 other documents. The prompt and human_prompt columns compare generated and human sentences with the opening sentence. The [numeric input](alignment.json) contains no text. To reproduce, run `python alignment_report.py --data alignment.json --out .` and `python plot_alignment.py --data alignment.json --out alignment.png`. To score the original private generations again, run `python alignment.py` first, using the [evaluation guide](EVALUATION.md).
