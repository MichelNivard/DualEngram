# DualEngram 100M

**[Layer-2 token memory and Model E](MODEL-E.md)** · Both models trained on the same 2,516,582,400 tokens with a shared cooldown. Final held-out loss was 3.042416 for Token L2 and 3.042332 for Model E. Turning off Model E’s persistent experts raised its perplexity by 2.86%. The separately trained control matched it within 0.01%. This follow-up uses a later token gate than the original eight models below.

[Equal-token curves](EQUAL-TOKENS.md) · [Final scores](RESULTS-E.md) · [Expert routing and branch removal](RELIANCE-E.md) · [Checkpoint revisions](checkpoints-e.json)

Which information helps a small language model predict the next token? We test three types of sentence memory against a decoder without sentence memory. The bank can return the average continuation of similar sentences, one real continuation, or a vector learned directly from the language modeling loss. We train each version with and without a separate memory for local token sequences. All eight models share a 101M-parameter decoder architecture, starting seed, text order and held-out examples.

[Hugging Face collection](https://huggingface.co/collections/MichelNivard/dualengram-100m) · [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) · [Sentence encoder](https://huggingface.co/minishlab/potion-base-8M)

| Sentence memory | No token memory | With token memory |
| --- | --- | --- |
| None | [Plain](https://huggingface.co/MichelNivard/DualEngram-100M-Plain) | [Token](https://huggingface.co/MichelNivard/DualEngram-100M-Token) |
| Mean key and mean successor per cluster | [Sentence](https://huggingface.co/MichelNivard/DualEngram-100M-Sentence) | [Both](https://huggingface.co/MichelNivard/DualEngram-100M-Both) |
| One real sentence and its successor per cluster | [Sentence-Sampled](https://huggingface.co/MichelNivard/DualEngram-100M-Sentence-Sampled) | [Both-Sampled](https://huggingface.co/MichelNivard/DualEngram-100M-Both-Sampled) |
| Mean key and learned value | [Sentence-Learned](https://huggingface.co/MichelNivard/DualEngram-100M-Sentence-Learned) | [Both-Learned](https://huggingface.co/MichelNivard/DualEngram-100M-Both-Learned) |

## What changed at the same time budget?

**Token memory produced the largest improvement.** It reduced final perplexity from 21.828 to 20.219. Adding the mean sentence bank to token memory reduced it a further 0.48%, to 20.122. None of the three sentence-only models beat plain at the end of the run. This comparison uses the same 1,048,576 validation tokens, including 45,054 targets immediately after detected sentence boundaries.

| Model | Training tokens | Validation loss | Perplexity | Top-1 accuracy | PPL change |
|---|---:|---:|---:|---:|---:|
| Plain | 4.082B | 3.08319 | 21.828 | 40.93% | – |
| Mean sentence | 3.877B | 3.08887 | 21.952 | 40.85% | +0.57% |
| Sampled sentence | 3.896B | 3.08451 | 21.857 | 40.89% | +0.13% |
| Learned sentence | 3.731B | 3.08397 | 21.845 | 40.85% | +0.08% |
| Token only | 3.894B | 3.00663 | 20.219 | 42.01% | −7.37% |
| Token + mean | 3.721B | 3.00183 | **20.122** | **42.05%** | −0.48% |
| Token + sampled | 3.676B | 3.00518 | 20.190 | 42.00% | −0.14% |
| Token + learned | 3.525B | 3.01236 | 20.335 | 41.92% | +0.58% |

The reference is plain for single-memory models and token-only for dual models. Loss is mean negative log likelihood in nats. The eight runs use one seed each. Small rankings may change across seeds.

![Validation loss and change relative to matched controls](comparison.png)

**Why do the later curves look so different?** The learning rate decays over the final 35% of the time budget. Slower models enter this phase after fewer tokens. At the last shared checkpoint of 3.423B tokens, learned sentence-only had 6.40% lower perplexity than plain. By the end, plain had trained on another 659M tokens and learned sentence-only on another 308M. Their final scores differed by just 0.08%. Equal token counts during cooldown mix memory effects with different points in the learning-rate schedule. The larger final evaluation also contains more documents. Compare models within the same evaluation.

**Did the models use sentence memory?** Switching it off after training raised perplexity by 0.36–0.79%. The four frozen models changed by at most 0.12% in either direction when we replaced successors with the retrieved keys. These interventions show reliance on the extra input. They leave open how much storing the specific successor contributes over a representation of recent context. A separately trained key-only control would test that question more directly.

[All checkpoints and interventions](RESULTS.md) · [Loss data](comparison.csv) · [Model revisions and checksums](checkpoints.json) · [Reproduction guide](EVALUATION.md)

## Do adjacent sentences resemble the corpus?

Using 1,024 held-out prompts, **all eight models generated adjacent sentences with higher average cosine similarity than in the source documents**. We use 256-dimensional Potion embeddings. The reference for each example consists of the actual next three sentences. The prompt is sentence 1. Sentence 2 is the first generated sentence or its counterpart in the corpus. W1 measures the distance between two distributions in cosine units. Smaller values indicate a closer match.

| Model | W1 for 1→2 | W1 for 2→3 | W1 for 3→4 |
|---|---:|---:|---:|
| Plain | 0.0602 | 0.1056 | 0.1210 |
| Mean sentence | 0.0612 | 0.1105 | 0.1249 |
| Sampled sentence | **0.0416** | 0.0999 | 0.1274 |
| Learned sentence | 0.0621 | 0.1113 | 0.1135 |
| Token only | 0.0553 | **0.0866** | **0.0973** |
| Token + mean | 0.0484 | 0.1069 | 0.1187 |
| Token + sampled | 0.0638 | 0.1063 | 0.1215 |
| Token + learned | 0.0522 | 0.1036 | 0.1151 |

Sampled sentence-only came closest to the human distribution immediately after the prompt. Token-only came closest for both transitions between generated sentences. At 2→3 its mean was 0.426 versus 0.340 on the corresponding human pairs. For token + mean the figures were 0.445 and 0.339, with zero exact adjacent repeats in those 940 pairs. The shift extends across much of the distribution.

![First transition between two generated sentences compared with human sentences 2 and 3](histograms-23.png)

Each model uses all its scorable pairs, with a matching human reference. The same models had the smallest distances after restricting each transition to prompts scored for every model. Only 771, 596 and 491 prompts, respectively, met that stricter condition. These are exploratory findings from one training seed and one continuation per prompt at temperature 0.8 and top 40. Decoding choices, sentence segmentation and shared use of the bank encoder can affect the results.

[All nine plots and paired intervals](DISTRIBUTIONS.md) · [Numeric scores](distributions.json) · [Summary CSV](distribution-summary.csv) · [Longer-prompt topic test](TOPIC.md) · [Longer-prompt adjacent pairs](ADJACENT.md)

### How closely do the models follow the actual continuation?

We also compare each generated sentence directly with the article’s sentence at the same position. On matched passages, all six models with a sentence bank lose less similarity from sentence 2 to sentence 4 than their respective controls. The mean difference in change is +0.0089 cosine units (95% prompt bootstrap interval −0.0002 to +0.0180). The models with a sentence bank start 0.0040 lower on average and finish 0.0049 higher (−0.0020 to +0.0118). Including every available fourth sentence reduces that final difference to +0.0020. There is little evidence that any bank reliably improves the match by sentence 4.

The figure uses the 449 prompts with three valid sentences from every model. The comparisons above use the larger set of complete passages shared by each pair of models. A coherent continuation can take a different direction from the original author.

![Cosine with the actual sentence at each position](alignment.png)

[Paired comparisons and intervals](ALIGNMENT.md) · [Numeric scores](alignment.json) · [Summary CSV](alignment.csv)

### Does the topic persist over a longer passage?

In the independent 48-prompt pilot we removed copied and repeated four-token spans, then compared how well the first and last 64-token windows identified the original prompt by vocabulary. All six changes relative to the separately trained controls had paired 95% intervals including zero. Within the learned sentence-only checkpoint, enabling sentence reads improved this change by 0.0252 on 37 complete pairs (95% interval 0.0022 to 0.0488). It was the only one of six on/off comparisons with an interval excluding zero. This exploratory result needs replication.

## The billion-transition experiment

**[Bank coverage and eight-neighbor diagnostics](BANKS.md)** · The two fixed banks cover 2,499,763 occupied cells from one billion transitions. On 20,000 held-out queries the mean bank predicts the next embedding with cosine 0.351, compared with 0.270 for the sampled bank. The language model experiments measure how much this information improves next-token prediction.

1. Hash exact document text with a fixed seed. Reserve 30% for memory, 69% for language modeling and 1% for testing. Use the same rule across the 350BT reference sample and the 10BT language modeling sample so repeated documents stay on one side. Near-duplicates can still cross splits.
2. Extract adjacent sentences within a document. The reference parser closes a sentence at a run of periods, question marks or exclamation points. Encode both sides with frozen Model2Vec Potion-base-8M, a fast pool of subword vectors yielding 256-dimensional unit embeddings. It loses word order. Discard pairs containing a zero embedding.
3. Fit a shared product quantizer on 400,000 reference keys from a reserved file. Apply PCA with partial whitening and distribute axes across four subspaces. Fit spherical k-means with mild occupancy balancing in each. The four assignments select one of **50 × 50 × 50 × 20 = 2,500,000** cells. This approximates a large clustering and makes assigning a billion sentences practical. Only the current sentence determines cell membership.
4. Split the remaining files across 16 workers. Each processes exactly 62,500,000 valid transitions. Accumulate FP32 key and successor sums and exact counts. Store partial means in FP16. Merge by count and normalize the final mean key for cosine search. Keep the mean successor magnitude. The reference corpus need not fit in memory.
5. In parallel give every pair an independent 64-bit random priority and retain the largest in each cell. The winning key and its original successor stay together. This gives one uniformly sampled real pair per occupied cell, including rare cells. Use the identical occupied cells in the two banks. The target averages 400 transitions per possible address, with variable support. Empty cells receive no rows.

The bank contains up to 1.28 billion frozen FP16 scalar values (2.56 GB) plus counts and an index. The sampled bank keeps one pair per cell. Its support indicates how many pairs competed for the row. The mean bank summarizes every pair. In both cases each retrieved row gets a cosine-based weight. Counts also weight the global and page means.

## Decoder and retrieval

- Use 11 blocks at width 704, 11 heads, 1,024-token windows, rotary embeddings, QK normalization, squared ReLU, tied output weights and BF16 autocast. Batched Muon handles the block matrices with independent Q, K and V updates. Fused AdamW handles embeddings and gates.
- For lookup, cluster the **stored keys** into pages of at most 256 rows with another spherical k-means index. Probe eight pages, rerank their keys by cosine and blend the best eight successors at temperature 0.07. Center this vector and gate it into the residual stream after block one. The index is separate from the product quantizer used to construct the banks.
- A GPT-2 token containing a period, exclamation point or question mark closes a sentence immediately. This can split decimals and abbreviations. The resulting read first affects logits predicting the following token. The next document resets memory. Packed causal attention can see earlier documents in its window. Sentence memory can carry information from earlier in the same document beyond the window.
- The token-only and dual models use signed hashed bigram and trigram lookups with 5,242,880 rows per order and 128 BF16 channels. The input gate mixes their concatenation with the token embedding. A sparse optimizer combines duplicate indices and updates one second moment per touched row. This is a simplified n-gram Engram. Its table, including a fixed padding row, has 1,342,177,408 elements (2.68 GB). The plain backbone has 100,835,328 trainable parameters. Each memory gate adds 180,929 dense parameters.

## Learning the values

The learned models search the exact same fixed addresses as the mean models. They cache only the top eight row IDs and cosine-based weights for each sentence. Every forward pass gathers **live trainable values** with those IDs, forms the weighted sum and applies the same gate after the first Transformer block. The successor embeddings in the shared bank file are unused. The sentence encoder and address routing remain frozen.

There are 2,499,763 active rows × 256 BF16 coordinates = **639,939,328 trainable values** (1.28 GB), plus one fixed padding row. Each vector starts at zero. Gradients from the next-token loss update the participating rows through the sparse RowRMS optimizer. Identical row IDs are combined before the update. A sentence read becomes available only when the model has seen its closing punctuation. No target sentence embedding is required during optimization.

## Run and compare

Use Python 3.12 and install PyTorch for your device. The Hub models contain `model.safetensors`, `config.json` and, for the six models with sentence memory, `bank.pt`. The [evaluation guide](EVALUATION.md) covers the plots and both generation experiments.

```bash
python -m pip install -r requirements.txt
python generate.py --model MichelNivard/DualEngram-100M-Sentence --prompt "It began to rain." --max-new-tokens 64
python generate.py --model MichelNivard/DualEngram-100M-Both-Sampled --prompt "It began to rain." --max-new-tokens 64
python generate.py --model MichelNivard/DualEngram-100M-Sentence-Learned --prompt "It began to rain." --max-new-tokens 64
python eight.py --out results
```

The six models with sentence memory train with `--read next`. For the learned models this selects the trained vectors. At inference, `--mode off` zeros the sentence branch and `shuffled` permutes value rows. The four frozen banks additionally support `key` to read the addresses and `mean` to approximate the search. The diagnostic `--mode mean` uses coarse page means and skips reranking. This last approximation is independent of the two bank designs. These interventions measure reliance on sentence memory with fixed weights. The independently trained Plain and Token controls omit sentence memory throughout, including the sentence encoder.

The H200 time limit includes environment setup and publication. The loop reserves six minutes for evaluation and the last upload. Training uses 131,072 tokens per step across eight microbatches. Intermediate validation uses a fixed 131,072-token prefix at step 25 and then every 100,663,296 training tokens. Final evaluation uses 1,048,576 tokens per retrieval mode, including separate losses on the first token following sentence boundaries. Compare the latest common intermediate evaluation for equal training exposure. The timed final checkpoints can have different token counts and the learning rate decays with elapsed time. Each condition uses one seed.

### Run details

Each successful training job used one H200 and the same cutoff of 6,840 seconds from process startup, including setup and periodic uploads. Three earlier attempts exited during setup before any optimization. The successful mean dual run had a 7,080-second outer timeout and the others had 7,200 seconds. All finished within the available upload time. The eight successful jobs ran for about 15.25 GPU-hours combined. The 1,024-prompt generation job took a further 148 seconds on one H200. The smaller generation pilot ran on CPU.

## Reproduce training

For a CPU check, install the evaluation dependencies too. The fixture downloads the tokenizer and encoder. The real smoke test reads a small sample of FineWeb-Edu. The CPU tests use small banks.

```bash
python -m pip install -r evaluation.txt
python -m unittest -v
python train.py --arm both --smoke --fixture --out smoke
python train.py --arm sentence --smoke --out real-data-smoke
```

For a full experiment, sign in with `hf auth login`, create a private staging bucket and eight empty public model repositories. Replace `OWNER` and the names below. Commands are dry runs until you append `--submit` to each job. Wait for each stage to complete before starting the next. The fit, worker and reduction jobs use CPU Upgrade. Temporary shards require about 83 GB of staging space. Keep the codebook and final aggregate for reproducibility.

```bash
B=OWNER/dualengram-staging
python prepare_jobs.py fit --bucket "$B"
for i in {0..15}
do
  python prepare_jobs.py shard --bucket "$B" --index "$i"
done
python prepare_jobs.py merge --bucket "$B"
```

Each command below starts one billed H200 job when submitted. The learned models use the mean bank. Each frozen dual model reuses its matched sentence model’s bank once both `bank.pt` and `metrics.json` are available. The launcher pins that model revision and passes the Hugging Face credential as a Jobs secret. Inference checkpoints omit optimizer state.

```bash
python launch.py --arm plain --repo OWNER/PROJECT-Plain
python launch.py --arm token --repo OWNER/PROJECT-Token
python launch.py --arm sentence --strategy mean --reference-bucket "$B" --repo OWNER/PROJECT-Sentence
python launch.py --arm sentence --strategy sampled --reference-bucket "$B" --repo OWNER/PROJECT-Sentence-Sampled
python launch.py --arm both --strategy mean --bank-repo OWNER/PROJECT-Sentence --repo OWNER/PROJECT-Both
python launch.py --arm both --strategy sampled --bank-repo OWNER/PROJECT-Sentence-Sampled --repo OWNER/PROJECT-Both-Sampled
python launch.py --arm sentence --learned --bank-repo OWNER/PROJECT-Sentence --repo OWNER/PROJECT-Sentence-Learned
python launch.py --arm both --learned --bank-repo OWNER/PROJECT-Sentence --repo OWNER/PROJECT-Both-Learned
```

## Origins and scope

The suggestion to cluster sentence addresses and store embeddings of what followed came from Alarming-Ad8154 in [this discussion](https://www.reddit.com/r/LocalLLaMA/s/umNKUeyHLx) about [Birdshot](https://github.com/mapestree/birdshot). The design draws on [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt), [Muon](https://github.com/KellerJordan/Muon) and [RichPLM-Speedrun-HF](https://github.com/MichelNivard/RichPLM-Speedrun-HF). See [Model2Vec](https://github.com/MinishLab/model2vec) for the frozen encoder. The training corpus is English educational web text. These are experimental base models for text completion, with no instruction tuning.
