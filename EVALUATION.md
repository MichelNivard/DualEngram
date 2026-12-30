# Evaluation guide

[Training results](RESULTS.md) · [One-sentence prompts](DISTRIBUTIONS.md) · [Topic retention](TOPIC.md) · [Longer-prompt sentence pairs](ADJACENT.md) · [Memory probes](BANKS.md)

## Three questions about generation

A model can drift from an article's subject while giving each sentence a strong connection to the last. It can also keep repeating itself. We examine the distribution of local similarities, the match to the [actual continuation](ALIGNMENT.md) and whether late passages still identify their original prompt.

### One complete sentence as a prompt

We drew 205 seeded row groups from FineWeb-Edu 10BT files 001–005. Exact document hashes put 1,994 documents in the held-out split. In each we looked for the first run of four eligible consecutive sentences. This gave 1,887 passages and 1,885 distinct opening sentences. After shuffling we kept 1,024 distinct prompts. The panel is weighted toward punctuated prose near the start of documents. Exact-document splitting does not exclude near-duplicates across the corpus.

English pySBD 0.3.4 supplies the sentence boundaries. Each reference sentence must contain a letter, have terminal punctuation and fit within 200 GPT-2 tokens. The first must have 4–99 tokens before adding the start token. That first sentence alone is the prompt. The generation job receives only the prompt token IDs and their lengths. It does not get the subsequent corpus sentences.

| Transition | Human pair | Model pair | What it measures |
|---|---|---|---|
| 1→2 | Prompt and actual second sentence | Prompt and first generated sentence | How closely the continuation follows the prompt |
| 2→3 | Actual second and third sentences | First and second generated sentences | How the model continues its own text |
| 3→4 | Actual third and fourth sentences | Second and third generated sentences | Whether the local pattern persists |

Each of the eight final checkpoints generates once per prompt, to the end-of-text token or 256 new tokens. We use FP32 dense decoding, temperature 0.8, the top 40 tokens and shared inverse-CDF draws indexed by prompt and generated token offset, with seed 7919. Sorting prompts by length changes neither the prompt content nor the assigned draws. The model's retrieval trigger remains its training-time punctuation rule. Decoding can differ slightly across hardware and numerical kernels.

We segment the generated continuation separately because the prompt is a complete sentence. For analysis we use its first three spans in order. A span without a letter or terminal punctuation, an invalid embedding or an unavailable span leaves a missing score for each affected transition. We never move a later sentence across such a gap. Generated sentences have no individual length filter beyond the 256-token generation budget. Each model's reference distribution uses the same prompt indices and ordinal transition as its available scores. The number of valid pairs matters because early stopping and formatting can select a different subset of prompts.

The encoder is the same frozen Potion-base-8M model used to address memory. It pools subword embeddings and loses word order. All scoring uses the full sentence embedding normalized to unit length. The target is the observed distribution of human cosines, including its tails. W1, in cosine units, is the mean absolute difference between the two sorted samples. The [report](DISTRIBUTIONS.md) explains the paired comparisons and uncertainty estimates. Each figure uses the matching human scores for that panel. Scatterplots use actual pairs and give Pearson correlations. A low correlation is possible even for a well-calibrated generator because the observed corpus continuation is only one possible continuation. Histograms and Q–Q plots focus on the distribution.

| Transition | Paired scores | Histogram | Quantile comparison |
|---|---|---|---|
| 1→2 | [Scatterplots](scatter.png) | [Histograms](histograms.png) | [Q–Q plots](quantiles.png) |
| 2→3 | [Scatterplots](scatter-23.png) | [Histograms](histograms-23.png) | [Q–Q plots](quantiles-23.png) |
| 3→4 | [Scatterplots](scatter-34.png) | [Histograms](histograms-34.png) | [Q–Q plots](quantiles-34.png) |

### Direct comparison with the original continuation

We reuse the same 1,024 prompts and eight sets of sampled continuations. For positions 2, 3 and 4 we compare the embedding of each generated sentence with the article’s actual sentence at that position. The scoring script checks the hashes of the generated token IDs and verifies the adjacent cosines and missing positions against the earlier analysis.

We compare each sentence-only model with plain and each dual model with token-only, requiring all three scores in both models. Each paired change compares the fourth-minus-second difference between the two models. We also check the fourth sentence alone, including passages missing an earlier score. The joint bootstrap preserves shared prompts and controls across all six contrasts. Its intervals reflect variation across prompts with these particular models and generations. The [figure](alignment.png) shows the subset of prompts complete for all eight models. The [report](ALIGNMENT.md) gives the larger paired analyses.

### Longer prompts and topic retention

For a separate [48-prompt pilot](TOPIC.md), we take the start token and first 127 tokens in a document from another held-out file. We use four windows of 64 tokens in the following 256 tokens. The model generates under the same sampling settings. We score each window against the original prompt and 47 unrelated prompts. A lexical measure complements the shared embedding model. We also evaluate each sentence model with the sentence branch disabled, keeping weights fixed.

The [adjacent-sentence pilot](ADJACENT.md) uses these same longer prompts. A prompt may end mid-sentence. We skip the span crossing that boundary, then number the first three complete continuation sentences from 1. In that pilot, both transitions are internal to the continuation. Its prompt length, article position and filtering differ from the 1,024-prompt analysis. Keep the two samples separate.

## Reproduction

Use Python 3.12 with PyTorch installed for your device. Install the evaluation dependencies once. These commands refresh summary files in the current directory. The training metrics are public. The [checkpoint manifest](checkpoints.json) identifies the exact snapshots used for generation and records file hashes.

```bash
python -m pip install -r evaluation.txt
python eight.py --out .
python plot_eight.py --out comparison.png
python topic_report.py --data topic-data.json --out .
python plot_adjacent.py --data adjacent-data.json --out adjacent.png
python distribution_report.py --data distributions.json --out .
python alignment_report.py --data alignment.json --out .
python plot_alignment.py --data alignment.json --out alignment.png
python plot_distributions.py --data distributions.json --out . --pair 0
for pair in 1 2
do
  suffix=$((pair+1))$((pair+2))
  python plot_distributions.py --data distributions.json --out figures --pair "$pair"
  for plot in scatter histograms quantiles
  do
    mv "figures/$plot.png" "$plot-$suffix.png"
  done
done
```

To regenerate the large panel with a local CUDA GPU, run the following first. The Hub cache may need tens of GB. The input archives and sampled token IDs are reversible and should stay private. The public JSON files contain numeric diagnostics and identifiers only.

```bash
python distribution_prompts.py
python distribution_eval.py
python distribution_score.py
python alignment.py
```

To use Hugging Face Jobs, create a private bucket under your own username, run `python distribution_prompts.py` and replace the local inference command with `python launch_eval.py --bucket OWNER/BUCKET`. This prints a dry run. Add `--submit` for one billed H200 run limited to 30 minutes. Use the same command with `--fetch` after completion, then run `python distribution_score.py` followed by `python alignment.py`. Each submission needs a fresh prefix.

For the smaller panel, the following commands use CPU decoding and the same final checkpoint revisions.

```bash
python topic_prompts.py
for model in plain token mean-sentence mean-both sampled-sentence sampled-both learned-sentence learned-both
do
  python topic_eval.py --model "$model"
  case "$model" in
    plain|token) continue ;;
  esac
  python topic_eval.py --model "$model" --mode off
done
python topic_report.py --local topic --out .
python adjacent_report.py --local topic --out .
```

Finally, run the summary commands again to update the figures. Different BLAS, attention or retrieval kernels may affect a few sampled tokens and change later continuations. All uncertainty estimates condition on one training seed per model and one completion per prompt.
