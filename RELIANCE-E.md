# When does Model E use the extra memory?

These checks measure the effect of removing a trained branch at inference. The [training comparison](RESULTS-E.md) measures the effect of adding both branches during training. A model can rely on a branch even when another model trained without it predicts just as well.

![Model E branch removal and current expert usage](reliance-e.png)

## Removing memory from Model E

The table gives the percentage change in perplexity relative to the intact model at that checkpoint. Positive numbers mean switching the branch off made predictions worse. The token table remains on throughout. Each row uses the same 128 held-out windows of 1,024 tokens and CPU inference with FP32 arithmetic and BF16 parameter tables. The H200 final evaluation uses a larger prefix and different arithmetic.

| Training tokens¹ | Full NLL | Experts removed | Fast memory removed | Both removed |
|---:|---:|---:|---:|---:|
| [373,555,200](https://huggingface.co/MichelNivard/DualEngram-100M-Token-E/tree/a5df6571e0ab48b0ba6ab1bfd759716c01221abc) | 3.42574 | +0.435% | +0.299% | +0.730% |
| [878,182,400](https://huggingface.co/MichelNivard/DualEngram-100M-Token-E/tree/5dc0c056a3b0916dacf27d8a8a399e5e8b6bd580) | 3.27037 | +0.968% | +0.253% | +1.201% |
| [1,389,363,200](https://huggingface.co/MichelNivard/DualEngram-100M-Token-E/tree/b15d07a931d5fad3ed849016ecea5c119eaddf7a) | 3.21835 | +1.244% | +0.228% | +1.461% |

¹ The number is the last logged update at or before each weight save. Intermediate snapshots can be up to 49 updates (6.42M tokens) later. The final count is exact. Each link points to a commit that saved weights.

We ran the CPU interventions on snapshots before cooldown and traced routing on all snapshots. The [final interventions](RESULTS-E.md) used the H200 on 1,048,576 tokens. Use the --ablate-all option for additional CPU interventions.

## Which rows get read?

Each layer selects eight of 2,433,600 rows per position, giving 1,048,576 selections per layer. Distinct counts include a row once regardless of frequency. Effective rows are exp(entropy) of selection frequencies, the size of an equally used set with the same entropy. Under independent uniform top-eight selections across positions, about 851,906 distinct rows would be expected. This is a scale reference. Useful specialization can legitimately produce nonuniform counts.

| Training tokens | Layer | Distinct rows | Effective rows | Mean gate |
|---:|---:|---:|---:|---:|
| [373,555,200](https://huggingface.co/MichelNivard/DualEngram-100M-Token-E/tree/a5df6571e0ab48b0ba6ab1bfd759716c01221abc) | 4 | 256 | 35.4 | 0.0042 |
| [373,555,200](https://huggingface.co/MichelNivard/DualEngram-100M-Token-E/tree/a5df6571e0ab48b0ba6ab1bfd759716c01221abc) | 8 | 1,429 | 69.8 | 0.3014 |
| [878,182,400](https://huggingface.co/MichelNivard/DualEngram-100M-Token-E/tree/5dc0c056a3b0916dacf27d8a8a399e5e8b6bd580) | 4 | 303 | 28.6 | 0.0269 |
| [878,182,400](https://huggingface.co/MichelNivard/DualEngram-100M-Token-E/tree/5dc0c056a3b0916dacf27d8a8a399e5e8b6bd580) | 8 | 1,361 | 49.5 | 0.5645 |
| [1,389,363,200](https://huggingface.co/MichelNivard/DualEngram-100M-Token-E/tree/b15d07a931d5fad3ed849016ecea5c119eaddf7a) | 4 | 258 | 39.2 | 0.0626 |
| [1,389,363,200](https://huggingface.co/MichelNivard/DualEngram-100M-Token-E/tree/b15d07a931d5fad3ed849016ecea5c119eaddf7a) | 8 | 1,225 | 50.3 | 0.6202 |
| [1,893,990,400](https://huggingface.co/MichelNivard/DualEngram-100M-Token-E/tree/e1b51536a38f7d4eb65ecd34ca4986a80ce787cc) | 4 | 409 | 48.1 | 0.0875 |
| [1,893,990,400](https://huggingface.co/MichelNivard/DualEngram-100M-Token-E/tree/e1b51536a38f7d4eb65ecd34ca4986a80ce787cc) | 8 | 676 | 45.8 | 0.7105 |
| [2,405,171,200](https://huggingface.co/MichelNivard/DualEngram-100M-Token-E/tree/d16ee919a35c30fb84e24311c948fc41e4248f72) | 4 | 450 | 48.8 | 0.0604 |
| [2,405,171,200](https://huggingface.co/MichelNivard/DualEngram-100M-Token-E/tree/d16ee919a35c30fb84e24311c948fc41e4248f72) | 8 | 353 | 42.9 | 0.6876 |
| [2,516,582,400](https://huggingface.co/MichelNivard/DualEngram-100M-Token-E/tree/7a8b7d4b2e9f1deac16e673a4df2d88a5e25692d) | 4 | 482 | 51.7 | 0.0622 |
| [2,516,582,400](https://huggingface.co/MichelNivard/DualEngram-100M-Token-E/tree/7a8b7d4b2e9f1deac16e673a4df2d88a5e25692d) | 8 | 344 | 43.6 | 0.6664 |

The training log counts any row that ever accumulated a nonzero second moment. That cumulative count can stay high even after the set of rows selected at inference has shrunk. Gate means measure a scalar multiplier. They do not measure branch output magnitude.

## Do similar documents use the same experts?

Across 151 documents or document fragments we match different documents on the same last one, two or three input tokens. We exclude suffixes crossing a window or document boundary. We compare documents by TF-IDF cosine over the available text, removing every occurrence of the matched token IDs. This is an offline proxy for topic and can also reflect style and wording. Full document text never enters the router.

Within each matching suffix type, compare the top and bottom fifths of document pairs by similarity. Keep ties and exclude overlapping tails. For each tail average the fraction of eight selected rows in common across occurrence pairs. Give each suffix type equal weight. The differences are in percentage points. The observations reuse documents and positions, so they cannot be treated as independent samples. This test measures co-selection at a checkpoint and cannot establish how often training examples revisited a topic.

| Training tokens | Layer | Match | Types | Low similarity | High similarity | Difference |
|---:|---:|---|---:|---:|---:|---:|
| 373,555,200 | 4 | token | 4,365 | 73.00% | 74.43% | +1.43 |
| 373,555,200 | 4 | bigram | 3,963 | 82.41% | 83.15% | +0.73 |
| 373,555,200 | 4 | trigram | 1,074 | 85.64% | 86.09% | +0.44 |
| 373,555,200 | 8 | token | 4,365 | 61.06% | 62.47% | +1.41 |
| 373,555,200 | 8 | bigram | 3,963 | 75.96% | 76.83% | +0.87 |
| 373,555,200 | 8 | trigram | 1,074 | 80.48% | 81.44% | +0.96 |
| 878,182,400 | 4 | token | 4,365 | 74.18% | 74.99% | +0.81 |
| 878,182,400 | 4 | bigram | 3,963 | 84.82% | 85.21% | +0.39 |
| 878,182,400 | 4 | trigram | 1,074 | 88.70% | 88.57% | -0.14 |
| 878,182,400 | 8 | token | 4,365 | 70.32% | 70.88% | +0.56 |
| 878,182,400 | 8 | bigram | 3,963 | 79.14% | 79.82% | +0.69 |
| 878,182,400 | 8 | trigram | 1,074 | 82.21% | 82.37% | +0.16 |
| 1,389,363,200 | 4 | token | 4,365 | 68.58% | 69.41% | +0.83 |
| 1,389,363,200 | 4 | bigram | 3,963 | 79.27% | 80.04% | +0.77 |
| 1,389,363,200 | 4 | trigram | 1,074 | 83.92% | 84.17% | +0.25 |
| 1,389,363,200 | 8 | token | 4,365 | 69.14% | 69.87% | +0.73 |
| 1,389,363,200 | 8 | bigram | 3,963 | 77.95% | 79.04% | +1.10 |
| 1,389,363,200 | 8 | trigram | 1,074 | 80.14% | 81.42% | +1.27 |
| 1,893,990,400 | 4 | token | 4,365 | 64.92% | 66.10% | +1.19 |
| 1,893,990,400 | 4 | bigram | 3,963 | 78.33% | 79.24% | +0.91 |
| 1,893,990,400 | 4 | trigram | 1,074 | 84.29% | 84.38% | +0.09 |
| 1,893,990,400 | 8 | token | 4,365 | 70.19% | 70.78% | +0.59 |
| 1,893,990,400 | 8 | bigram | 3,963 | 79.04% | 79.79% | +0.75 |
| 1,893,990,400 | 8 | trigram | 1,074 | 80.88% | 81.90% | +1.02 |
| 2,405,171,200 | 4 | token | 4,365 | 65.64% | 66.59% | +0.96 |
| 2,405,171,200 | 4 | bigram | 3,963 | 78.20% | 79.37% | +1.17 |
| 2,405,171,200 | 4 | trigram | 1,074 | 83.80% | 84.53% | +0.74 |
| 2,405,171,200 | 8 | token | 4,365 | 72.11% | 72.67% | +0.56 |
| 2,405,171,200 | 8 | bigram | 3,963 | 79.73% | 80.78% | +1.05 |
| 2,405,171,200 | 8 | trigram | 1,074 | 81.56% | 82.89% | +1.33 |
| 2,516,582,400 | 4 | token | 4,365 | 64.59% | 65.77% | +1.18 |
| 2,516,582,400 | 4 | bigram | 3,963 | 77.50% | 78.71% | +1.21 |
| 2,516,582,400 | 4 | trigram | 1,074 | 83.18% | 83.92% | +0.73 |
| 2,516,582,400 | 8 | token | 4,365 | 71.89% | 72.56% | +0.68 |
| 2,516,582,400 | 8 | bigram | 3,963 | 79.71% | 80.64% | +0.93 |
| 2,516,582,400 | 8 | trigram | 1,074 | 81.52% | 82.63% | +1.12 |

## Can feedback spread out the selections?

This is a routing experiment with the final model’s saved queries. It does not evaluate loss. Each layer’s queries come from an unchanged forward pass. We adjust only selection biases on a copy of that reader. We use 256 consecutive groups of 256 queries for adjustment (65,536 positions), skip one 1,024-token window containing a document boundary, then freeze the biases and compare both selectors on the same last 64,512 positions.

The feedback rate is 0.02. The small update groups are for a mechanical check and differ from the 131,072-token optimizer batch. Retained is the mean fraction of the original eight selections still present. A small retained fraction underlines why a retrofit cannot establish a predictive benefit.

| Layer | Original distinct | Adjusted distinct | Original effective | Adjusted effective | Retained |
|---:|---:|---:|---:|---:|---:|
| 4 | 410 | 208,141 | 51.2 | 130,631.3 | 0.081% |
| 8 | 273 | 287,720 | 43.0 | 212,832.4 | 0.015% |

The [aggregates](reliance-e.json) include paired window counts, gate means and document similarities. Use [reliance_e.py](reliance_e.py) with a linked commit SHA to repeat the CPU evaluation and [route_reuse.py](route_reuse.py) for the calculation. The warmup and cooldown comparison is in [the matched curves](EQUAL-TOKENS.md).
