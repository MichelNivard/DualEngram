"""Generate from a local model directory or Hugging Face model repository.

Only reads config.json, model.safetensors and optionally the weights-only bank.
Sentence retrieval is incremental. This reference decoder replays the current
Transformer context at each step and projects only the final position.
"""

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file

from bank import SentenceBank
from corpus import BOS, VOCAB_SIZE, CorpusEncoder
from network import Config, Model


def load_model(source, device="cpu", mode="next", revision=None):
    """Load model weights and optionally the bank. Pin downloads to the same snapshot."""
    root = Path(source).expanduser()
    if not root.is_dir():
        from huggingface_hub import hf_hub_download

        config = hf_hub_download(source, "config.json", revision=revision)
        root = Path(config).parent
        revision = root.name  # Hub cache path is snapshots/<resolved commit>.

        def fetch(name):
            return hf_hub_download(source, name, revision=revision)
    else:

        def fetch(name):
            return str(root / name)

    cfg = Config(**json.loads((root / "config.json").read_text(encoding="utf-8")))
    if cfg.bos != BOS or cfg.vocab < VOCAB_SIZE:
        raise ValueError("This decoder requires the GPT-2 vocabulary")
    device = torch.device(device)
    with torch.device(device):
        model = Model(cfg)
    # Keep CPU inference file-backed, including the large sparse token table.
    # On a GPU copy into the parameters already allocated on that device.
    weights = load_file(fetch("model.safetensors"), device="cpu")
    model.load_state_dict(weights, strict=True, assign=device.type == "cpu")
    bank = None
    if cfg.sentence and mode != "off":
        if device.type == "cpu":
            from probe import mapped_bank

            bank = mapped_bank(Path(fetch("bank.pt")))
        else:
            bank = SentenceBank.load(fetch("bank.pt"), device=device)
        if cfg.sentence_dim != bank.dim:
            raise ValueError("Sentence dimension differs between model and bank")
        if cfg.learned_rows and cfg.learned_rows != len(bank):
            raise ValueError("Learned sentence table and address count differ")
    return model.eval(), bank


class History:
    """One append-only stream. Re-encode just the newly completed sentence."""

    def __init__(
        self,
        encoder,
        bank,
        prompt,
        mode="next",
        neighbors=8,
        probes=8,
        memory_temperature=0.07,
        learned=False,
    ):
        self.encoder = encoder
        self.bank = bank
        self.learned = learned
        self.retrieve = bank.route if learned else bank.lookup
        self.options = {
            "mode": mode,
            "k": neighbors,
            "probes": probes,
            "temperature": memory_temperature,
        }
        batch = encoder.encode_prompt(prompt)
        self.ids = batch.tokens.tolist()
        self.index = batch.sentence_ids.tolist()
        self.values = self.retrieve(batch.embeddings, **self.options)
        self.start = 1
        for i in range(len(self.ids) - 1, 0, -1):
            if batch.boundaries[i]:
                self.start = i + 1
                break

    def append(self, token):
        if token == BOS:
            raise ValueError("Stop decoding at EOT")
        self.ids.append(token)
        if self.encoder.is_boundary[token]:
            batch = self.encoder.encode_tokens([BOS] + self.ids[self.start :])
            row = self.retrieve(batch.embeddings, **self.options)
            if self.learned:
                self.values = tuple(torch.cat([a, b]) for a, b in zip(self.values, row))
            else:
                self.values = torch.cat([self.values, row], dim=0)
            self.start = len(self.ids)
        self.index.append(len(self.values[0] if self.learned else self.values) - 1)


def sample(logits, temperature, top_k, rng):
    scores = logits[:VOCAB_SIZE].float()  # Never emit padded vocabulary rows.
    if temperature == 0:
        return int(scores.argmax())
    if top_k:
        scores, ids = scores.topk(min(top_k, scores.numel()))
    sampled = torch.multinomial((scores / temperature).softmax(-1), 1, generator=rng)
    return int(ids[sampled].item() if top_k else sampled.item())


@torch.inference_mode()
def generate(
    model,
    bank,
    prompt,
    *,
    max_new_tokens=80,
    mode="next",
    temperature=0.8,
    top_k=40,
    seed=17,
    neighbors=8,
    probes=8,
    memory_temperature=0.07,
    potion_dir=None,
    encoder=None,
):
    """Return prompt and generated continuation together. Greedy if temperature is zero."""
    import tiktoken

    if max_new_tokens < 0 or top_k < 0 or not 0 <= temperature < math.inf:
        raise ValueError("Invalid generation settings")
    device = model.word.weight.device
    rng = torch.Generator(device=device).manual_seed(seed)
    codec = tiktoken.get_encoding("gpt2")
    history = None
    learned = model.cfg.learned_rows > 0
    if learned and mode not in ("next", "off", "shuffled"):
        raise ValueError("Learned values support next, off and shuffled modes")
    if model.cfg.sentence and mode != "off":
        if bank is None:
            raise ValueError("This model requires bank.pt unless mode is off")
        encoder = encoder if encoder is not None else CorpusEncoder(potion_dir)
        history = History(
            encoder,
            bank,
            prompt,
            mode,
            neighbors,
            probes,
            memory_temperature,
            learned=learned,
        )
        ids = history.ids
    else:
        ids = [BOS] + codec.encode_ordinary(prompt)
    n = model.cfg.context
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for _ in range(max_new_tokens):
        x = torch.tensor([ids[-n:]], device=device)
        features, positions = None, None
        if history is not None and (not learned or len(history.values[0])):
            features = history.values
            positions = torch.tensor([history.index[-n:]], device=device)
        with torch.autocast(
            device_type=device.type, enabled=bf16, dtype=torch.bfloat16
        ):
            logits = model(x, features, positions, last_only=True, mode=mode)[0, -1]
        token = sample(logits, temperature, top_k, rng)
        if token == BOS:
            break
        if history is None:
            ids.append(token)
        else:
            history.append(token)
    return codec.decode(ids[1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Local model directory or HF repo ID"
    )
    parser.add_argument("--revision", help="Optional Hub revision or commit SHA")
    parser.add_argument("--prompt", required=True)
    parser.add_argument(
        "--mode",
        choices=["next", "key", "shuffled", "off", "mean", "no_fast", "no_expert"],
        default="next",
    )
    parser.add_argument("--temperature", type=float, default=0.8, help="0 for greedy")
    parser.add_argument(
        "--top-k", type=int, default=40, help="0 for the full valid vocabulary"
    )
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--neighbors", type=int, default=8)
    parser.add_argument("--probes", type=int, default=8)
    parser.add_argument("--memory-temperature", type=float, default=0.07)
    parser.add_argument("--potion-dir", type=Path)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = vars(parser.parse_args())
    model, bank = load_model(
        args.pop("model"), args.pop("device"), args["mode"], args.pop("revision")
    )
    print(generate(model, bank, **args))


if __name__ == "__main__":
    main()
