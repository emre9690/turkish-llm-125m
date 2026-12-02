import hashlib
import json
from itertools import accumulate

import numpy as np
import torch


class ShardData:
    def __init__(self, path):
        self.path = path
        raw = (path / "manifest.json").read_bytes()
        self.fingerprint = hashlib.sha256(raw).hexdigest()
        manifest = json.loads(raw)
        if manifest["dtype"] != "<u2":
            raise ValueError("Expected little-endian uint16 shards")
        self.tokenizer_sha256 = manifest["tokenizer_sha256"]
        self.vocab_size = manifest["vocab_size"]
        self.splits = manifest["splits"]

    def batches(self, split, context, batch_size, seed):
        entries = self.splits[split].copy()
        np.random.default_rng(seed).shuffle(entries)
        return Batches(self.path, entries, context, batch_size)


class Batches:
    def __init__(self, path, entries, context, batch_size):
        self.context, self.batch_size = context, batch_size
        self.maps, counts = [], []
        for entry in entries:
            file = path / entry["file"]
            if file.stat().st_size != entry["tokens"] * 2:
                raise ValueError(f"Wrong shard size: {file}")
            count = (entry["tokens"] - 1) // context
            if count > 0:
                self.maps.append(np.memmap(file, mode="r", dtype="<u2"))
                counts.append(count)
        self.ends = np.array(list(accumulate(counts)), dtype=np.int64)
        self.num_sequences = sum(counts)
        if not self.num_sequences:
            raise ValueError("No shard contains a full sequence; use shorter context or larger shards")

    def batch(self, index, device):
        seq = (index * self.batch_size + np.arange(self.batch_size)) % self.num_sequences
        shard_ids = np.searchsorted(self.ends, seq, side="right")
        tokens = np.empty((self.batch_size, self.context + 1), dtype=np.int64)
        for row, (sequence, shard) in enumerate(zip(seq, shard_ids)):
            start = (sequence - (self.ends[shard - 1] if shard else 0)) * self.context
            tokens[row] = self.maps[shard][start:start + self.context + 1]
        batch = torch.from_numpy(tokens)
        if device.type == "cuda":
            batch = batch.pin_memory().to(device, non_blocking=True)
        return batch[:, :-1].contiguous(), batch[:, 1:].contiguous()
