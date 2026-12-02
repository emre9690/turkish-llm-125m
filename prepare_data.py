import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from corpus import EOS, add_source_args, batches, document_split, documents


class ShardWriter:
    def __init__(self, output, split, target, shard_size):
        self.output, self.split = output, split
        self.target, self.shard_size = target, shard_size
        self.total = self.offset = 0
        self.file = None
        self.shards = []

    def close(self):
        if self.file is not None:
            self.file.close()
            self.shards.append({"file": self.path.name, "tokens": self.offset,
                                "sha256": self.digest.hexdigest()})
            self.file = None

    def write(self, ids):
        ids = np.asarray(ids, dtype="<u2")[:self.target - self.total]
        while ids.size:
            if self.file is None:
                self.path = self.output / f"{self.split}-{len(self.shards):05d}.bin"
                self.file = self.path.open("wb")
                self.digest = hashlib.sha256()
                self.offset = 0
            count = min(ids.size, self.shard_size - self.offset)
            ids[:count].tofile(self.file)
            self.digest.update(ids[:count])
            self.offset += count
            self.total += count
            ids = ids[count:]
            if self.offset == self.shard_size:
                self.close()


def prepare(args):
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    eos = tokenizer.token_to_id(EOS)
    if eos is None or max(tokenizer.get_vocab().values()) > 65_535:
        raise ValueError("Tokenizer must contain EOS and use uint16 token IDs")
    args.output.mkdir(parents=True, exist_ok=False)
    writers = {
        "train": ShardWriter(args.output, "train", args.tokens, args.shard_tokens),
        "val": ShardWriter(args.output, "val", args.val_tokens, args.shard_tokens),
    }

    def selected_documents():
        for document in documents(args):
            if all(w.total == w.target for w in writers.values()):
                return
            split = document_split(document, args.val_fraction)
            if writers[split].total < writers[split].target:
                yield split, document

    try:
        for batch in batches(selected_documents(), 64):
            for (split, _), encoded in zip(batch, tokenizer.encode_batch(
                [doc for _, doc in batch], add_special_tokens=False
            )):
                writers[split].write(encoded.ids + [eos])
    finally:
        for writer in writers.values():
            writer.close()

    counts = {split: writer.total for split, writer in writers.items()}
    if any(writer.total != writer.target for writer in writers.values()):
        raise ValueError(f"Corpus exhausted: wrote {counts}; lower the targets or use more text. "
                         "Retry with a fresh output directory.")
    manifest = {
        "dtype": "<u2",
        "tokenizer_sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
        "vocab_size": tokenizer.get_vocab_size(),
        "splits": {split: writer.shards for split, writer in writers.items()},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {counts['train']:,} train and {counts['val']:,} validation tokens to {args.output}")


def main():
    parser = argparse.ArgumentParser(description="Stream and pack documents into uint16 shards")
    add_source_args(parser)
    parser.add_argument("--tokenizer", type=Path, default=Path("artifacts/tokenizer.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--tokens", type=int, default=2_500_000_000)
    parser.add_argument("--val-tokens", type=int, default=1_000_000)
    parser.add_argument("--val-fraction", type=float, default=0.01)
    parser.add_argument("--shard-tokens", type=int, default=10_000_000)
    args = parser.parse_args()
    if min(args.tokens, args.val_tokens, args.shard_tokens) < 1 or not 0 < args.val_fraction < 1:
        parser.error("token counts must be positive and val-fraction must be between 0 and 1")
    prepare(args)


if __name__ == "__main__":
    main()
