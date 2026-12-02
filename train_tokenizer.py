import argparse
from itertools import islice
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from corpus import EOS, UNK, add_source_args, batches, document_split, documents


def train(args):
    def sample():
        remaining = args.max_bytes
        for document in islice(documents(args), args.max_docs):
            if document_split(document, args.val_fraction) == "val":
                continue
            encoded = document.encode("utf-8")
            if len(encoded) >= remaining:
                yield encoded[:remaining].decode("utf-8", errors="ignore")
                return
            yield document
            remaining -= len(encoded)

    tokenizer = Tokenizer(models.BPE(unk_token=UNK))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size, min_frequency=2, special_tokens=[EOS, UNK],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(batches(sample(), 128), trainer=trainer)
    if tokenizer.get_vocab_size() <= 258:
        raise ValueError("No BPE merges learned; provide more training text")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(args.output))
    print(f"Saved {tokenizer.get_vocab_size():,} tokens to {args.output}")


def main():
    parser = argparse.ArgumentParser(description="Train a case-preserving byte-level BPE tokenizer")
    add_source_args(parser)
    parser.add_argument("--output", type=Path, default=Path("artifacts/tokenizer.json"))
    parser.add_argument("--vocab-size", type=int, default=50_304)
    parser.add_argument("--max-docs", type=int, default=50_000)
    parser.add_argument("--max-bytes", type=int, default=48 * 1024**2)
    parser.add_argument("--val-fraction", type=float, default=0.01)
    args = parser.parse_args()
    if not 259 <= args.vocab_size <= 65_536 or min(args.max_docs, args.max_bytes) < 1:
        parser.error("use a vocabulary of 259–65536 and positive sample limits")
    if not 0 < args.val_fraction < 1:
        parser.error("val-fraction must be between 0 and 1")
    train(args)


if __name__ == "__main__":
    main()
