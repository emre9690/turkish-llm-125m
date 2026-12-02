import argparse
import hashlib
from pathlib import Path

import torch
from tokenizers import Tokenizer

from corpus import EOS
from model import GPT, GPTConfig


@torch.inference_mode()
def sample(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if hashlib.sha256(args.tokenizer.read_bytes()).hexdigest() != state["tokenizer_sha256"]:
        raise ValueError("Tokenizer does not match the checkpoint")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    eos = tokenizer.token_to_id(EOS)
    cfg = GPTConfig(**state["config"])
    model = GPT(cfg).to(device).eval()
    model.load_state_dict(state["model"])
    del state
    ids = tokenizer.encode(args.prompt, add_special_tokens=False).ids or [eos]
    for _ in range(args.max_new_tokens):
        context = torch.tensor([ids[-cfg.context:]], device=device)
        logits = model(context).float() / args.temperature
        if args.top_k:
            values, indices = torch.topk(logits, min(args.top_k, cfg.vocab_size))
            draw = torch.multinomial(values.softmax(-1), 1)
            token = indices.gather(-1, draw).item()
        else:
            token = torch.multinomial(logits.softmax(-1), 1).item()
        if token == eos:
            break
        ids.append(token)
    print(tokenizer.decode(ids))


def main():
    parser = argparse.ArgumentParser(description="Generate Turkish text from a training checkpoint")
    parser.add_argument("prompt")
    parser.add_argument("--tokenizer", type=Path, default=Path("artifacts/tokenizer.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/ckpt.pt"))
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50, help="Set to 0 to sample from all tokens")
    args = parser.parse_args()
    if not args.temperature > 0 or min(args.top_k, args.max_new_tokens) < 0:
        parser.error("Temperature must be positive; token limits must be nonnegative")
    sample(args)


if __name__ == "__main__":
    main()
