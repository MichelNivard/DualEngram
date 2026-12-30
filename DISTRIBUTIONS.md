# How similar are adjacent sentences?

Sentence 1 is the prompt in each of 1,024 held-out FineWeb-Edu examples. The human reference follows the original document. Each model generates sentences 2, 3 and 4. We measure cosine similarity between adjacent Potion embeddings.

The first transition measures how closely the first generated sentence relates to the prompt. Later transitions measure how closely successive generated sentences relate to one another. A model can reproduce this distribution while drifting away from the original subject.

Each model row uses prompts with both a generated and a human score at that position. The human row uses all available reference scores. Different completion rates can change which prompts contribute. P10 and P90 are the 10th and 90th percentiles.

The second table for each transition gives the matched human mean. A positive mean gap indicates higher similarity in the generated text. Wasserstein distance (W1) is the average absolute gap between the two sorted samples. Smaller values indicate a closer distributional match. Swap is the median W1 after randomly exchanging the generated and human labels within each prompt.

ΔW1 subtracts the control’s W1 from the model’s W1. Both distances are recalculated using only the joint prompts available for the model, control and human. A negative difference favors the model. The bracketed ranges are 95% prompt bootstrap intervals.

## Sentences 1→2

[Scatterplots](scatter.png) · [Histograms](histograms.png) · [Quantile plots](quantiles.png)

| Source | Pairs | Mean | P10 | Median | P90 | ≥ 0.95 | Exact repeats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Human reference | 1,024 | 0.3721 | 0.1368 | 0.3727 | 0.5968 | 0.3% | 3/1,024 (0.3%) |
| Plain | 968 | 0.4332 | 0.1762 | 0.4341 | 0.6697 | 0.3% | 3/968 (0.3%) |
| Token only | 972 | 0.4287 | 0.1739 | 0.4346 | 0.6800 | 0.6% | 4/972 (0.4%) |
| Mean sentence | 971 | 0.4341 | 0.1821 | 0.4346 | 0.6746 | 0.3% | 2/971 (0.2%) |
| Mean both | 980 | 0.4233 | 0.1619 | 0.4295 | 0.6678 | 0.4% | 1/980 (0.1%) |
| Sampled sentence | 973 | 0.4134 | 0.1536 | 0.4168 | 0.6549 | 0.5% | 4/973 (0.4%) |
| Sampled both | 977 | 0.4364 | 0.1809 | 0.4409 | 0.6805 | 0.5% | 4/977 (0.4%) |
| Learned sentence | 968 | 0.4352 | 0.1880 | 0.4432 | 0.6787 | 0.1% | 1/968 (0.1%) |
| Learned both | 972 | 0.4242 | 0.1870 | 0.4222 | 0.6713 | 0.2% | 0/972 (0.0%) |

| Model | Matched human mean | Mean gap | W1 | Swap | Control | Joint n | ΔW1 |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Plain | 0.3731 | +0.0600 [0.0458, 0.0752] | 0.0602 [0.0463, 0.0754] | 0.0093 | — | — | — |
| Token only | 0.3738 | +0.0549 [0.0413, 0.0694] | 0.0553 [0.0423, 0.0699] | 0.0094 | Plain | 927 | -0.0042 [-0.0181, 0.0102] |
| Mean sentence | 0.3731 | +0.0609 [0.0463, 0.0761] | 0.0612 [0.0471, 0.0767] | 0.0093 | Plain | 922 | -0.0015 [-0.0152, 0.0134] |
| Mean both | 0.3752 | +0.0482 [0.0338, 0.0627] | 0.0484 [0.0349, 0.0632] | 0.0092 | Token only | 935 | -0.0097 [-0.0225, 0.0034] |
| Sampled sentence | 0.3718 | +0.0416 [0.0272, 0.0561] | 0.0416 [0.0279, 0.0561] | 0.0092 | Plain | 930 | -0.0170 [-0.0310, -0.0037] |
| Sampled both | 0.3727 | +0.0637 [0.0497, 0.0782] | 0.0638 [0.0502, 0.0784] | 0.0090 | Token only | 938 | +0.0030 [-0.0104, 0.0166] |
| Learned sentence | 0.3736 | +0.0615 [0.0478, 0.0753] | 0.0621 [0.0488, 0.0759] | 0.0089 | Plain | 923 | +0.0011 [-0.0127, 0.0149] |
| Learned both | 0.3723 | +0.0519 [0.0392, 0.0650] | 0.0522 [0.0399, 0.0654] | 0.0091 | Token only | 935 | -0.0050 [-0.0185, 0.0087] |

## Sentences 2→3

[Scatterplots](scatter-23.png) · [Histograms](histograms-23.png) · [Quantile plots](quantiles-23.png)

| Source | Pairs | Mean | P10 | Median | P90 | ≥ 0.95 | Exact repeats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Human reference | 1,024 | 0.3424 | 0.1248 | 0.3395 | 0.5660 | 0.0% | 0/1,024 (0.0%) |
| Plain | 931 | 0.4491 | 0.1837 | 0.4538 | 0.7064 | 0.6% | 1/931 (0.1%) |
| Token only | 933 | 0.4263 | 0.1555 | 0.4273 | 0.6894 | 0.8% | 5/933 (0.5%) |
| Mean sentence | 923 | 0.4514 | 0.1852 | 0.4579 | 0.7132 | 0.5% | 2/923 (0.2%) |
| Mean both | 940 | 0.4454 | 0.1776 | 0.4447 | 0.7172 | 0.4% | 0/940 (0.0%) |
| Sampled sentence | 929 | 0.4386 | 0.1790 | 0.4289 | 0.6866 | 0.6% | 2/929 (0.2%) |
| Sampled both | 939 | 0.4483 | 0.1829 | 0.4480 | 0.7151 | 1.1% | 3/939 (0.3%) |
| Learned sentence | 916 | 0.4530 | 0.1830 | 0.4522 | 0.7102 | 0.4% | 1/916 (0.1%) |
| Learned both | 930 | 0.4476 | 0.1908 | 0.4410 | 0.7203 | 1.2% | 3/930 (0.3%) |

| Model | Matched human mean | Mean gap | W1 | Swap | Control | Joint n | ΔW1 |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Plain | 0.3435 | +0.1056 [0.0903, 0.1225] | 0.1056 [0.0906, 0.1226] | 0.0103 | — | — | — |
| Token only | 0.3399 | +0.0864 [0.0699, 0.1030] | 0.0866 [0.0704, 0.1031] | 0.0101 | Plain | 859 | -0.0216 [-0.0383, -0.0045] |
| Mean sentence | 0.3410 | +0.1103 [0.0937, 0.1267] | 0.1105 [0.0938, 0.1270] | 0.0106 | Plain | 850 | -0.0005 [-0.0172, 0.0171] |
| Mean both | 0.3386 | +0.1069 [0.0906, 0.1230] | 0.1069 [0.0908, 0.1231] | 0.0102 | Token only | 864 | +0.0167 [-0.0012, 0.0332] |
| Sampled sentence | 0.3388 | +0.0998 [0.0840, 0.1157] | 0.0999 [0.0841, 0.1158] | 0.0101 | Plain | 855 | -0.0087 [-0.0266, 0.0087] |
| Sampled both | 0.3420 | +0.1063 [0.0889, 0.1225] | 0.1063 [0.0889, 0.1225] | 0.0104 | Token only | 872 | +0.0202 [0.0024, 0.0377] |
| Learned sentence | 0.3419 | +0.1110 [0.0949, 0.1275] | 0.1113 [0.0954, 0.1279] | 0.0104 | Plain | 851 | +0.0033 [-0.0147, 0.0213] |
| Learned both | 0.3441 | +0.1036 [0.0877, 0.1197] | 0.1036 [0.0878, 0.1197] | 0.0104 | Token only | 857 | +0.0171 [-0.0002, 0.0348] |

## Sentences 3→4

[Scatterplots](scatter-34.png) · [Histograms](histograms-34.png) · [Quantile plots](quantiles-34.png)

| Source | Pairs | Mean | P10 | Median | P90 | ≥ 0.95 | Exact repeats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Human reference | 1,024 | 0.3456 | 0.1068 | 0.3406 | 0.5750 | 0.0% | 0/1,024 (0.0%) |
| Plain | 903 | 0.4673 | 0.1890 | 0.4738 | 0.7378 | 0.6% | 1/903 (0.1%) |
| Token only | 919 | 0.4443 | 0.1665 | 0.4379 | 0.7222 | 0.9% | 4/919 (0.4%) |
| Mean sentence | 900 | 0.4696 | 0.1960 | 0.4650 | 0.7487 | 0.7% | 2/900 (0.2%) |
| Mean both | 930 | 0.4640 | 0.1901 | 0.4664 | 0.7370 | 0.5% | 0/930 (0.0%) |
| Sampled sentence | 917 | 0.4703 | 0.1808 | 0.4774 | 0.7478 | 1.0% | 1/917 (0.1%) |
| Sampled both | 919 | 0.4676 | 0.1884 | 0.4625 | 0.7455 | 1.6% | 5/919 (0.5%) |
| Learned sentence | 901 | 0.4565 | 0.1946 | 0.4477 | 0.7293 | 1.0% | 1/901 (0.1%) |
| Learned both | 910 | 0.4599 | 0.2038 | 0.4574 | 0.7156 | 0.8% | 4/910 (0.4%) |

| Model | Matched human mean | Mean gap | W1 | Swap | Control | Joint n | ΔW1 |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Plain | 0.3464 | +0.1209 [0.1039, 0.1370] | 0.1210 [0.1044, 0.1371] | 0.0108 | — | — | — |
| Token only | 0.3470 | +0.0973 [0.0806, 0.1141] | 0.0973 [0.0810, 0.1141] | 0.0108 | Plain | 819 | -0.0207 [-0.0401, -0.0012] |
| Mean sentence | 0.3447 | +0.1249 [0.1083, 0.1422] | 0.1249 [0.1083, 0.1422] | 0.0112 | Plain | 799 | +0.0009 [-0.0183, 0.0202] |
| Mean both | 0.3452 | +0.1187 [0.1020, 0.1357] | 0.1187 [0.1021, 0.1358] | 0.0106 | Token only | 842 | +0.0140 [-0.0036, 0.0327] |
| Sampled sentence | 0.3429 | +0.1274 [0.1102, 0.1448] | 0.1274 [0.1102, 0.1448] | 0.0109 | Plain | 812 | +0.0037 [-0.0153, 0.0227] |
| Sampled both | 0.3461 | +0.1215 [0.1025, 0.1389] | 0.1215 [0.1027, 0.1390] | 0.0109 | Token only | 831 | +0.0206 [0.0018, 0.0389] |
| Learned sentence | 0.3430 | +0.1135 [0.0958, 0.1305] | 0.1135 [0.0958, 0.1305] | 0.0107 | Plain | 806 | -0.0017 [-0.0201, 0.0174] |
| Learned both | 0.3448 | +0.1151 [0.0978, 0.1325] | 0.1151 [0.0978, 0.1325] | 0.0109 | Token only | 822 | +0.0155 [-0.0035, 0.0356] |

## Interpretation and uncertainty

An exact repeat matches the preceding sentence after Unicode case folding, trimming outer whitespace and collapsing internal whitespace. Punctuation counts. Very high similarity can reflect repetition. This test cannot establish writing quality. Automated sentence boundaries can also introduce errors.

Each transition uses 2,048 paired bootstrap samples of prompt IDs and 2,048 independent sets of label swaps with seed 7. The intervals are percentile ranges for this prompt sample and these checkpoints. They do not account for different training runs or adjust for multiple comparisons.

Finite samples can have positive W1 even when drawn from the same distribution. Resampling can push W1 above the observed estimate, especially near zero. A W1 interval above zero alone does not demonstrate a difference. The swap value gives a reference scale under exchangeable labels. The [full numerical summary](distribution-summary.csv) includes the 95th percentile of swapped W1 and both distances on each joint set of prompts.

## Sensitivity to incomplete continuations

Each column uses only the prompts with a valid pair in the corpus and in all eight models at that transition. The entries are W1 in cosine units. This stricter sample holds the prompt mix constant across models but may favor easier passages.

| Model | 1→2 | 2→3 | 3→4 |
| --- | ---: | ---: | ---: |
| Prompts | 771 | 596 | 491 |
| Plain | 0.0629 | 0.1065 | 0.1122 |
| Token only | 0.0573 | 0.0854 | 0.0968 |
| Mean sentence | 0.0640 | 0.1005 | 0.1162 |
| Mean both | 0.0495 | 0.1008 | 0.1042 |
| Sampled sentence | 0.0397 | 0.0970 | 0.1221 |
| Sampled both | 0.0612 | 0.0922 | 0.1166 |
| Learned sentence | 0.0630 | 0.1091 | 0.1168 |
| Learned both | 0.0574 | 0.1144 | 0.1216 |
