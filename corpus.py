import hashlib
from itertools import islice
from pathlib import Path

FINEWEB = "HuggingFaceFW/fineweb-2"
EOS = "<|endoftext|>"
UNK = "<|unk|>"


def add_source_args(parser):
    parser.add_argument("--text-file", type=Path, help="UTF-8 text, one document per nonblank line")
    parser.add_argument("--dataset", default=FINEWEB)
    parser.add_argument("--dataset-config", help="Defaults to tur_Latn for FineWeb-2")
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument("--dataset-revision", help="Hugging Face commit hash for reproducibility")
    parser.add_argument("--text-column", default="text")


def documents(args):
    if args.text_file:
        with args.text_file.open(encoding="utf-8") as source:
            for line in source:
                text = line.rstrip("\r\n")
                if text.strip():
                    yield text
        return

    from datasets import load_dataset

    config = args.dataset_config or ("tur_Latn" if args.dataset == FINEWEB else None)
    dataset = load_dataset(args.dataset, config, split=args.dataset_split,
                           revision=args.dataset_revision, streaming=True)
    for record in dataset:
        text = record[args.text_column]
        if isinstance(text, str) and text.strip():
            yield text


def batches(source, size):
    source = iter(source)
    while batch := list(islice(source, size)):
        yield batch


def document_split(document, val_fraction):
    digest = hashlib.blake2b(document.encode("utf-8"), digest_size=8).digest()
    return "val" if int.from_bytes(digest, "big") < val_fraction * 2**64 else "train"
