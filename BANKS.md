# How much does the sentence bank know?

We matched two ways of compressing **one billion** within-document transitions into the same set of addresses. The mean bank uses every observation to calculate a centroid and an average successor. The sampled bank stores one uniformly selected sentence pair per occupied cell. Sampling happens separately in every cell, so dense cells cannot crowd rare cells out of the bank.

## Coverage

Of 2,500,000 product-quantizer cells, 2,499,763 were occupied (99.9905%). The banks share the same 237 empty cells. Each populated cell contributes 256 key coordinates and 256 successor coordinates in FP16. Together they occupy 2,559,757,312 bytes per bank. The complete files, including counts and search indexes, occupy 2.585 GB for the means and 2.586 GB for the sampled pairs.

| Transitions per occupied cell | Count |
| --- | ---: |
| 5th percentile | 57 |
| 25th percentile | 128 |
| Median | 219 |
| Mean | 400.04 |
| 75th percentile | 385 |
| 95th percentile | 1,040 |
| 99th percentile | 2,651 |
| Maximum | 6,068,130 |

Only 293 cells contain a single transition. The largest 25,000 cells account for 21.50% of the transitions. The mean cosine between two addresses assigned to the same cell was 0.261. For the corresponding successors it was 0.092. These estimates give equal weight to each non-singleton cell and use sums accumulated from FP16 shard means. See the [merge summary](summary.json).

## Eight neighbors on held-out text

The probe takes the first 20,000 valid adjacent sentence pairs from held-out FineWeb-Edu documents. It uses the same punctuation and GPT-2 token alignment as the language model. The first sentence queries the bank. The next sentence supplies a target for scoring only.

The search examines the top eight routing pages and returns eight rows. The numbers below are mean cosines. The two pairwise rows average all 28 distinct pairs among the eight retrieved items. The weighted blend uses softmax over address cosines at temperature 0.07.

| Compared embeddings | Sampled pair | Cluster mean |
| --- | ---: | ---: |
| Query and closest address | 0.659 | 0.667 |
| Query and eighth address | 0.563 | 0.604 |
| Query and each of the eight addresses | 0.595 | 0.626 |
| Query and weighted address blend | 0.783 | 0.712 |
| Pairwise addresses | 0.530 | 0.759 |
| Pairwise stored successors | 0.137 | 0.851 |
| True next sentence and top row’s successor | 0.155 | 0.337 |
| True next sentence and unweighted successor blend | 0.280 | 0.347 |
| **True next sentence and weighted successor blend** | **0.270** | **0.351** |
| True next sentence and shuffled successor blend | 0.120 | 0.220 |
| True next sentence and global successor average | 0.233 | 0.233 |
| True next sentence and query itself | 0.287 | 0.287 |

The mean bank gave a closer weighted prediction on **80.43%** of queries. Subtracting the same global mean from predictions and targets gave 0.275 cosine for the mean bank and 0.193 for sampled pairs. Simply reusing the query gave 0.248 with this centering. Both the addresses and the values differ across banks, so this comparison cannot isolate the effect of averaging values alone.

High similarity between stored means can reflect the common component left after averaging many different continuations. A high address match can also reflect formulaic text. Among sampled addresses, 5.24% of top results had cosine at least 0.999. The encoder pools subword vectors and discards word order, so this threshold cannot establish literal duplication. The document split blocks exact text overlap but near-duplicates can remain.

Predicting an embedding and lowering next-token loss are different tasks. A useful embedding may summarize information the decoder can already infer from context. Compare the language models at matched training exposure and also check how loss changes when retrieval is disabled on each trained checkpoint.

## Reproduce the probe

Run from the root of this repository with the training dependencies installed. These commands use the original bank revisions and download about 5.2 GB of banks in total. The language model weights are unnecessary.

```bash
M=344419cfdc2b31d51193aa35f52b54dcd46e3080
S=9f3669e54ac72dbba7be625ca874d380f7b0f40d
python probe.py --mean-revision "$M" --sampled-revision "$S" --pairs 20000 --output replication.json
python neighbors.py --model MichelNivard/DualEngram-100M-Sentence --revision "$M" --out mean-check.json
python neighbors.py --model MichelNivard/DualEngram-100M-Sentence-Sampled --revision "$S" --out sampled-check.json
```

See the [paired comparison](probe.json), [mean-bank rank statistics](mean-neighbors.json) and [sampled-bank rank statistics](sampled-neighbors.json). The paired comparison uses a common centering vector. Each single-bank report centers using its own successor average. Those reports also give percentiles and results excluding near-exact matches.
