# DualEngram 100M

Do embeddings of *what came next* help a small language model? These two decoder-only Transformers share a frozen sentence bank and a 101M-parameter trunk. The second model also learns a large token Engram. Both predict the next GPT-2 token on [FineWeb-Edu sample-10BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu).

[Hugging Face collection](https://huggingface.co/collections/MichelNivard/dualengram-100m) · [Sentence](https://huggingface.co/MichelNivard/DualEngram-100M-Sentence) · [Both](https://huggingface.co/MichelNivard/DualEngram-100M-Both)

| Component | Sentence | Both |
| --- | ---: | ---: |
| Dense trainable parameters | 101,016,257 | 101,197,186 |
| Frozen sentence transitions | 2,500,000 | 2,500,000 |
| FP16 sentence pairs, excluding index | 2.56 GB | 2.56 GB |
| Learned token table, BF16 | — | 2.68 GB |
| Context | 1,024 | 1,024 |

The numbers in the table are architectural sizes. Check the model cards and metrics for completed training steps. The Hub repositories receive their banks first, interim inference checkpoints during training and final weights after evaluation.

## Memory and learning

- Within each reference document, store the normalized [Potion](https://huggingface.co/minishlab/potion-base-8M) vector of each completed sentence as a key and the vector of its immediate successor as its value. This encoder pools subword vectors into 256 dimensions and loses word order.
- Use spherical k-means to group similar addresses into pages of at most 256 entries. At each sentence boundary, search eight pages and softmax the eight most similar keys at temperature 0.07. Center the weighted successor vector and gate it into the residual stream after block one. Pages accelerate retrieval while preserving individual successors.
- A GPT-2 token containing a period, exclamation point or question mark ends a sentence immediately. This causal rule can split decimals and abbreviations. The read from a completed sentence first affects the logits predicting the following token. The next document resets memory.
- The dual model also hashes observed bigrams and trigrams into separate tables with 5,242,880 rows each and 128 BF16 channels. Signed reads pass through a learned residual gate. The sparse optimizer combines duplicate rows and keeps one second moment per row. This is a lightweight hashed n-gram Engram implementation.
- Both models use 11 blocks, width 704, 11 heads, rotary embeddings, QK normalization, squared ReLU, tied output weights and BF16 autocast. Batched Muon handles the block matrices with separate Q, K and V updates. AdamW handles embeddings and gates.
- Exact text hashing assigns documents to memory (30%), training (69%) and evaluation (1%). Each run consumes a prefix of each split. Attention operates on fixed token windows packed with document delimiters. Neither sentence pairs nor token memory addresses cross document boundaries. Attention can see earlier documents in the same window. We do not exclude near-duplicates across splits.

## Use a checkpoint

Install an appropriate PyTorch build first. The training image is NVIDIA PyTorch 25.06. The CPU tests used PyTorch 2.16. Use a checkpoint once its repository contains `config.json`, `model.safetensors` and `bank.pt`.

```bash
python -m pip install -r requirements.txt
python generate.py --model MichelNivard/DualEngram-100M-Sentence --prompt "It began to rain." --max-new-tokens 64
python generate.py --model MichelNivard/DualEngram-100M-Both --prompt "It began to rain." --max-new-tokens 64
```

Set `--mode off`, `--mode shuffled` or `--mode key` to replace the successor read by zero, unrelated values or the addresses themselves. These are inference interventions with fixed weights. They measure reliance on a branch. Training a separate control answers a different question.

## Tests and training

```bash
python -m unittest -v
python train.py --arm both --smoke --fixture --out smoke
python train.py --arm sentence --smoke --out real-data-smoke
```

The first smoke run uses small artificial stories with real tokenization and Potion. The second streams real FineWeb-Edu. Both use a small CPU model and local outputs. The pretrained encoder and GPT-2 tokenizer are downloaded once.

For a paid run, sign in with `hf auth login`, create empty public model repositories under your own account, then review the dry runs below. Add `--submit` for one H200 job per command. Use the second command after the first bank has uploaded. It pins the reference repository commit. The launcher passes the HF token as a Jobs secret.

```bash
python launch.py --arm sentence --repo OWNER/PROJECT-Sentence --seconds 7200
python launch.py --arm both --repo OWNER/PROJECT-Both --bank-repo OWNER/PROJECT-Sentence --seconds 7200
```

The two-hour timeout includes setup, training and publication. The training loop reserves six minutes for evaluation and the last upload. The 131,072-token global batch uses eight microbatches. Intermediate validation uses a fixed 131,072-token prefix, with matched step counts every 100,663,296 training tokens. Final evaluation uses 1,048,576 tokens per memory mode. Timed runs can process different token totals. Use equal-step intermediate evaluations for token-matched comparisons. Checkpoints contain inference weights, not optimizer state.

## Origins

The idea of grouping sentence addresses and retrieving what followed came from Alarming-Ad8154 in [this discussion](https://www.reddit.com/r/LocalLLaMA/s/umNKUeyHLx) about [Birdshot](https://github.com/mapestree/birdshot). The architecture and optimization draw on [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt), [Muon](https://github.com/KellerJordan/Muon) and [RichPLM-Speedrun-HF](https://github.com/MichelNivard/RichPLM-Speedrun-HF). See [Model2Vec](https://github.com/MinishLab/model2vec) for the frozen encoder. The training corpus is English educational web text. These are research models for completion, with no instruction tuning.
