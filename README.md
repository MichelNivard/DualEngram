# DualEngram 100M

Which information helps a small language model predict the next token? We test three types of sentence memory against a decoder without sentence memory. The bank can return the average continuation of similar sentences, one real continuation, or a vector learned directly from the language modeling loss. We train each version with and without a separate memory for local token sequences. All eight models share a 101M-parameter decoder architecture, starting seed, text order and held-out examples.

[Hugging Face collection](https://huggingface.co/collections/MichelNivard/dualengram-100m) · [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) · [Sentence encoder](https://huggingface.co/minishlab/potion-base-8M)

| Sentence memory | No token memory | With token memory |
| --- | --- | --- |
| None | [Plain](https://huggingface.co/MichelNivard/DualEngram-100M-Plain) | [Token](https://huggingface.co/MichelNivard/DualEngram-100M-Token) |
| Mean key and mean successor per cluster | [Sentence](https://huggingface.co/MichelNivard/DualEngram-100M-Sentence) | [Both](https://huggingface.co/MichelNivard/DualEngram-100M-Both) |
| One real sentence and its successor per cluster | [Sentence-Sampled](https://huggingface.co/MichelNivard/DualEngram-100M-Sentence-Sampled) | [Both-Sampled](https://huggingface.co/MichelNivard/DualEngram-100M-Both-Sampled) |
| Mean key and learned value | [Sentence-Learned](https://huggingface.co/MichelNivard/DualEngram-100M-Sentence-Learned) | [Both-Learned](https://huggingface.co/MichelNivard/DualEngram-100M-Both-Learned) |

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

Use Python 3.12 and install PyTorch for your device, then run these commands once the Hub models contain `model.safetensors`, `config.json` and, for the six models with sentence memory, `bank.pt`.

```bash
python -m pip install -r requirements.txt
python generate.py --model MichelNivard/DualEngram-100M-Sentence --prompt "It began to rain." --max-new-tokens 64
python generate.py --model MichelNivard/DualEngram-100M-Both-Sampled --prompt "It began to rain." --max-new-tokens 64
python generate.py --model MichelNivard/DualEngram-100M-Sentence-Learned --prompt "It began to rain." --max-new-tokens 64
python compare.py --plain --token --csv frozen-comparison.csv
```

The six models with sentence memory train with `--read next`. For the learned models this selects the trained vectors. At inference, `--mode off` zeros the sentence branch and `shuffled` permutes value rows. The four frozen banks additionally support `key` to read the addresses and `mean` to approximate the search. The diagnostic `--mode mean` uses coarse page means and skips reranking. This last approximation is independent of the two bank designs. These interventions measure reliance on sentence memory with fixed weights. The independently trained Plain and Token controls omit sentence memory throughout, including the sentence encoder.

The H200 time limit includes environment setup and publication. The loop reserves six minutes for evaluation and the last upload. Training uses 131,072 tokens per step across eight microbatches. Intermediate validation uses a fixed 131,072-token prefix at step 25 and then every 100,663,296 training tokens. Final evaluation uses 1,048,576 tokens per retrieval mode, including separate losses on the first token following sentence boundaries. Compare the latest common intermediate evaluation for equal training exposure. The timed final checkpoints can have different token counts and the learning rate decays with elapsed time. Each condition uses one seed.

## Reproduce training

Run locally for a CPU check. The fixture still downloads the tokenizer and encoder. The real smoke test reads a small sample of FineWeb-Edu. The CPU tests use small banks.

```bash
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
