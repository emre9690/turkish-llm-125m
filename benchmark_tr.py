import argparse
import io
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen


MODELS = {
    "eozer1/turkish-llm-125m": "93c286e6b24e0bcaeb47155b43e8cc7348c93010",
    "ytu-ce-cosmos/turkish-gpt2": "683453f58f3615e597c2608c710b82ed96b74f90",
    "hakanbogan/gpt2-turkish-cased": "ed8c4022931b47c8675eba981a5404f39307dff2",
    "openai-community/gpt2": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
}
CASED_GPT2 = "hakanbogan/gpt2-turkish-cased"
LETTERS = "ABCD"
DATASETS = {
    "xcopa": (
        "https://huggingface.co/datasets/cambridgeltl/xcopa/resolve/"
        "042f78955ba48e6404616762fa6e05e839c3907a/tr/test-00000-of-00001.parquet"
    ),
    "xnli": (
        "https://huggingface.co/datasets/facebook/xnli/resolve/"
        "b8dd5d7af51114dbda02c0e3f6133f332186418e/tr/test-00000-of-00001.parquet"
    ),
    "belebele": (
        "https://huggingface.co/datasets/facebook/belebele/resolve/"
        "c8e56b6fb6e58e7000e648ffb8828375ac7c059b/data/tur_Latn.jsonl"
    ),
    "boun": (
        "https://raw.githubusercontent.com/UniversalDependencies/UD_Turkish-BOUN/"
        "09521f40c90904df85524b8e0b43afba6e4c7823/tr_boun-ud-test.conllu"
    ),
}


@dataclass(frozen=True)
class Question:
    prompt: str
    num_choices: int
    label: int


def choices_prompt(question, choices, answer_prefix):
    options = "\n".join(f"{letter}: {choice}" for letter, choice in zip(LETTERS, choices))
    return f"{question}\n{options}\n{answer_prefix}"


def xcopa_question(row):
    question = {
        "cause": "Bunun en olası nedeni nedir?",
        "effect": "Bunun en olası sonucu nedir?",
    }[row["question"]]
    choices = (row["choice1"], row["choice2"])
    return Question(
        choices_prompt(f'{row["premise"]}\n{question}', choices, "Cevap:"),
        len(choices),
        row["label"],
    )


def xnli_question(row):
    question = (
        f'Öncül: {row["premise"]}\nHipotez: {row["hypothesis"]}\n'
        "Öncül, hipotezi destekliyor mu yoksa hipotezle çelişiyor mu?"
    )
    choices = ("Destekliyor", "Ne destekliyor ne de çelişiyor", "Çelişiyor")
    return Question(choices_prompt(question, choices, "Cevap:"), len(choices), row["label"])


def belebele_question(row):
    question = f'P: {row["flores_passage"]}\nQ: {row["question"].strip()}'
    choices = tuple(row[f"mc_answer{i}"] for i in range(1, 5))
    return Question(
        choices_prompt(question, choices, "Answer:"), len(choices), int(row["correct_answer_num"]) - 1
    )


def boun_sentences(conllu):
    return [line.removeprefix("# text = ") for line in conllu.splitlines() if line.startswith("# text = ")]


def load_inputs(limit, seed):
    from pyarrow import parquet

    data = {}
    for name, url in DATASETS.items():
        with urlopen(url, timeout=60) as response:
            raw = response.read()
        if name in ("xcopa", "xnli"):
            rows = parquet.read_table(io.BytesIO(raw)).to_pylist()
        elif name == "belebele":
            rows = [json.loads(line) for line in raw.splitlines()]
        else:
            rows = boun_sentences(raw.decode("utf-8"))
        data[name] = [rows[i] for i in sorted(random.Random(seed).sample(range(len(rows)), min(limit, len(rows))))]
    builders = {"xcopa": xcopa_question, "xnli": xnli_question, "belebele": belebele_question}
    return {name: [build(row) for row in data[name]] for name, build in builders.items()}, data["boun"]


def score_choices(lm, questions):
    from lm_eval.api.instance import Instance

    requests = [
        Instance("loglikelihood", None, (item.prompt, f" {letter}"), i)
        for item in questions
        for i, letter in enumerate(LETTERS[:item.num_choices])
    ]
    scores = iter(score for score, _ in lm.loglikelihood(requests, disable_tqdm=True))
    correct = tied = 0
    for item in questions:
        options = [next(scores) for _ in range(item.num_choices)]
        best = max(options)
        winners = [i for i, score in enumerate(options) if score == best]
        correct += winners[0] == item.label
        tied += len(winners) > 1
    return {
        "correct": correct,
        "n": len(questions),
        "accuracy": correct / len(questions),
        "chance": sum(1 / item.num_choices for item in questions) / len(questions),
        "ties": tied,
    }


def score_text(lm, sentences):
    from lm_eval.api.instance import Instance

    for sentence in sentences:
        tokens = lm.tok_encode(sentence, add_special_tokens=False)
        if lm.tokenizer.decode(tokens, clean_up_tokenization_spaces=False) != sentence:
            raise ValueError("Bits per byte requires lossless tokenization on this text")
    requests = [Instance("loglikelihood_rolling", None, (sentence,), i) for i, sentence in enumerate(sentences)]
    n_bytes = sum(len(sentence.encode("utf-8")) for sentence in sentences)
    nats = -math.fsum(lm.loglikelihood_rolling(requests, disable_tqdm=True))
    bpb = nats / (math.log(2) * n_bytes)
    return {"n": len(sentences), "bytes": n_bytes, "bits_per_byte": bpb, "byte_perplexity": 2**bpb}


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description="Score base LMs on Turkish test sets with zero-shot log likelihood.")
    parser.add_argument("--model", action="append", choices=MODELS, help="repeat to select models; defaults to all four")
    parser.add_argument("--model-dir", type=Path, help="use downloaded snapshots at DIR/model-id/revision")
    parser.add_argument("--limit", type=positive_int, default=256, help="maximum examples per test set")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=positive_int, default=4)
    parser.add_argument("--batch-size", type=positive_int, default=8)
    args = parser.parse_args()

    import torch
    from lm_eval.models.huggingface import HFLM

    torch.set_num_threads(args.threads)
    questions, sentences = load_inputs(args.limit, args.seed)
    for model in args.model or MODELS:
        revision = MODELS[model]
        pretrained = str((args.model_dir / model / revision).resolve()) if args.model_dir else model
        # The cased checkpoint retains both tied weights in its PyTorch file.
        # Its declared BOS is out of range; the vocabulary has a native <s> at ID 0.
        cased = model == CASED_GPT2
        lm = HFLM(
            pretrained=pretrained, revision=revision, device="cpu", dtype="float32",
            batch_size=args.batch_size, use_safetensors=not cased,
            prefix_token_id=0 if cased else None,
        )
        result = {
            "model": model,
            "revision": revision,
            "parameters": sum(p.numel() for p in lm.model.parameters()),
            "seed": args.seed,
            "limit": args.limit,
            "tasks": {name: score_choices(lm, items) for name, items in questions.items()},
            "boun": score_text(lm, sentences),
        }
        print(json.dumps(result), flush=True)
        del lm


if __name__ == "__main__":
    main()
