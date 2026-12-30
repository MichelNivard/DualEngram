# Does sentence memory keep a continuation on topic?

These results cover 8 of 8 models and 6 of 6 memory-off runs. Each model continued the same 48 held-out FineWeb-Edu openings. Early means tokens 1–64 of the continuation. Late means tokens 193–256.

## Change in prompt-specific vocabulary

The primary score measures how much more a block shares words with its own prompt than with the other 47 prompts. It discounts common words and removes copied or repeated four-token spans. A higher score means a closer link to the original prompt.

Change is late minus early. Each gap is the row model minus its control on prompts where both reached 256 tokens. A positive change gap means the score rose more or fell less. Check the late gap too, since a model that starts low can lose less.

Sentence-only models use Plain as their control. Models with both memories use Token only as their control.

Every available interval for the effect of sentence memory on change includes zero. These prompts leave the direction of that effect uncertain.

| Model | Compared with | Pairs | Early gap | Late gap [95% CI] | Change gap [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: |
| Token only | Plain | 34 | -0.0041 | -0.0079 [-0.0321, 0.0182] | -0.0038 [-0.0352, 0.0299] |
| Mean sentence | Plain | 33 | +0.0138 | +0.0101 [-0.0221, 0.0431] | -0.0037 [-0.0473, 0.0373] |
| Mean both | Token only | 38 | +0.0167 | +0.0166 [-0.0078, 0.0409] | -0.0001 [-0.0340, 0.0324] |
| Sampled sentence | Plain | 36 | -0.0125 | +0.0044 [-0.0173, 0.0255] | +0.0169 [-0.0159, 0.0487] |
| Sampled both | Token only | 36 | -0.0057 | +0.0223 [0.0044, 0.0409] | +0.0280 [-0.0027, 0.0583] |
| Learned sentence | Plain | 36 | -0.0024 | +0.0189 [-0.0049, 0.0409] | +0.0213 [-0.0084, 0.0507] |
| Learned both | Token only | 36 | +0.0031 | +0.0116 [-0.0121, 0.0339] | +0.0085 [-0.0282, 0.0432] |

## Early and late scores

The human reference is the next 256 tokens of each source document. The panel required that much text, so all human continuations reach the end. Each row uses its own completed continuations. Different completion rates can change which prompts contribute to each row.

| Source | Reached 256 | Early | Late [95% CI] | Change [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Human reference | 48/48 (100.0%) | 0.0965 | 0.0548 [0.0429, 0.0680] | -0.0416 [-0.0588, -0.0245] |
| Plain | 38/48 (79.2%) | 0.1130 | 0.0619 [0.0469, 0.0788] | -0.0511 [-0.0729, -0.0287] |
| Token only | 41/48 (85.4%) | 0.1024 | 0.0523 [0.0371, 0.0686] | -0.0500 [-0.0744, -0.0236] |
| Mean sentence | 41/48 (85.4%) | 0.1142 | 0.0723 [0.0528, 0.0943] | -0.0419 [-0.0656, -0.0168] |
| Mean both | 43/48 (89.6%) | 0.1216 | 0.0681 [0.0519, 0.0857] | -0.0534 [-0.0746, -0.0330] |
| Sampled sentence | 46/48 (95.8%) | 0.0972 | 0.0618 [0.0498, 0.0745] | -0.0354 [-0.0531, -0.0178] |
| Sampled both | 42/48 (87.5%) | 0.1048 | 0.0689 [0.0536, 0.0848] | -0.0360 [-0.0539, -0.0174] |
| Learned sentence | 45/48 (93.8%) | 0.1105 | 0.0799 [0.0655, 0.0945] | -0.0306 [-0.0490, -0.0135] |
| Learned both | 42/48 (87.5%) | 0.1094 | 0.0582 [0.0429, 0.0752] | -0.0512 [-0.0740, -0.0256] |

## Switching off sentence reads at generation time

These paired gaps subtract the score with sentence reads disabled from the score with reads enabled in the same checkpoint. Token memory stays active in dual models.

Of the 6 intervals for the change in prompt specificity, 1 fell above zero, 0 fell below and 5 included zero. An interval spanning zero leaves the direction uncertain.

| Model | Compared with | Pairs | Early gap | Late gap [95% CI] | Change gap [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: |
| Mean sentence | Same model off | 35 | +0.0195 | +0.0049 [-0.0176, 0.0275] | -0.0146 [-0.0419, 0.0129] |
| Mean both | Same model off | 38 | +0.0086 | +0.0012 [-0.0208, 0.0229] | -0.0073 [-0.0330, 0.0172] |
| Sampled sentence | Same model off | 42 | -0.0037 | -0.0039 [-0.0176, 0.0103] | -0.0002 [-0.0263, 0.0262] |
| Sampled both | Same model off | 38 | -0.0006 | +0.0008 [-0.0193, 0.0198] | +0.0014 [-0.0253, 0.0271] |
| Learned sentence | Same model off | 37 | -0.0051 | +0.0201 [0.0022, 0.0390] | +0.0252 [0.0022, 0.0488] |
| Learned both | Same model off | 39 | +0.0083 | +0.0004 [-0.0181, 0.0221] | -0.0079 [-0.0344, 0.0224] |

## Meaning, repetition and copying

The secondary score uses Potion embeddings. The margin is cosine similarity to the correct prompt minus the mean similarity to the other prompts. Top 1 is the share of blocks that rank their own prompt first, with ties split evenly. Chance is 2.1%. These measures can reward copying, and Potion also supplies the models’ sentence addresses.

Repeat and copy are shares of late four-token sequences found earlier in the continuation or in the prompt, respectively. All columns use completed continuations.

| Source | Early margin | Late margin | Early top 1 | Late top 1 | Late repeat | Late copy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Human reference | 0.4139 | 0.3118 | 91.7% | 66.7% | 2.0% | 0.7% |
| Plain | 0.4755 | 0.4218 | 94.7% | 78.9% | 14.1% | 1.8% |
| Token only | 0.4691 | 0.3892 | 92.7% | 82.9% | 18.5% | 2.0% |
| Mean sentence | 0.4626 | 0.4007 | 85.4% | 70.7% | 16.0% | 1.7% |
| Mean both | 0.4677 | 0.3994 | 95.3% | 83.7% | 17.5% | 1.1% |
| Sampled sentence | 0.4440 | 0.3904 | 87.0% | 82.6% | 13.9% | 2.0% |
| Sampled both | 0.4674 | 0.4205 | 90.5% | 85.7% | 19.0% | 2.1% |
| Learned sentence | 0.4575 | 0.4256 | 91.1% | 86.7% | 16.6% | 2.4% |
| Learned both | 0.4675 | 0.3952 | 97.6% | 81.0% | 25.7% | 1.2% |

## How to read the test

Each prompt has a start marker and 127 GPT-2 tokens. We sampled one continuation per prompt with seed 7919, temperature 0.8 and top 40. Models share the same random draws at each position. An end marker censors any incomplete block.

The primary metric uses binary word TF-IDF fitted only on the prompts. It subtracts the mean distractor cosine from the correct cosine and keeps the original block norm after masking copied and repeated spans. It is independent of the Potion encoder. Paraphrasing can reduce word overlap even when the subject stays the same.

The 95% intervals resample prompts 4,096 times with paired differences computed first. They describe uncertainty across these prompts for one seed and fixed checkpoints. They have no correction for multiple comparisons. This test cannot establish writing quality or consistency across training runs.

[All four blocks and paired estimates](topic-summary.csv) include model-minus-human differences. [Numeric scores](topic-data.json) reproduce the tables without prompt text.
