# Turkish base-model benchmark

This evaluates the public, non-instruction-tuned checkpoint
[eozer1/turkish-llm-125m](https://huggingface.co/eozer1/turkish-llm-125m)
against two Turkish GPT-2 base models of similar size and an English GPT-2
reference. This is a model-quality benchmark, separate from the training-speed
benchmark in the [training guide](docs/training.md).

## Results

| Model | Parameters | XCOPA ↑ | XNLI ↑ | Belebele ↑ | BOUN bits/byte ↓ | BOUN byte perplexity ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform random choice | — | 50.0% | 33.3% | 25.0% | — | — |
| **[Turkish LLM 125M](https://huggingface.co/eozer1/turkish-llm-125m)** | 124.5M | **48.8%** | **33.2%** | **22.7%** | **1.336** | **2.52** |
| [Cosmos Turkish GPT-2](https://huggingface.co/ytu-ce-cosmos/turkish-gpt2) | 124.4M | 50.8% | 31.2% | 23.8% | 214.133† | 2.89 × 10⁶⁴† |
| [GPT-2 Turkish Cased](https://huggingface.co/hakanbogan/gpt2-turkish-cased) | 124.4M | 51.2% | 34.4% | 28.1% | 1.539 | 2.91 |
| [GPT-2 (English)](https://huggingface.co/openai-community/gpt2) | 124.4M | 48.0% | 33.6% | 21.1% | 3.746 | 13.4 |

Turkish LLM 125M scored near chance on all three multiple-choice subsets.
It used 13% fewer bits per byte than GPT-2 Turkish Cased on the same BOUN
sentences and also scored lower (better) than English GPT-2.
† See the Cosmos checkpoint caveat below.

## Protocol

- [XCOPA](https://huggingface.co/datasets/cambridgeltl/xcopa) Turkish test:
  choose the most plausible cause or effect (two options).
- [XNLI](https://huggingface.co/datasets/facebook/xnli) Turkish test: classify
  the hypothesis relative to the premise (entailment, neutral, contradiction).
- [Belebele](https://huggingface.co/datasets/facebook/belebele) `tur_Latn` test:
  choose the answer to a passage-based question (four options).
- [UD Turkish BOUN](https://github.com/UniversalDependencies/UD_Turkish-BOUN)
  test: predict benchmark sentences independently. Sum the negative log
  probabilities in bits and divide by the total number of UTF-8 bytes;
  byte perplexity is `2 ** bits_per_byte`. The scoring starts each sentence
  with the model's BOS token (EOS if BOS is unavailable), does not score a
  trailing EOS, and checks that tokenization preserves the original text.

Each dataset uses 256 rows sampled without replacement from its test split
with seed 42. All four models see exactly the same rows and text. There are
no demonstrations, generated answers, or tuned prompts. The predicted answer
is the letter continuation (such as `" A"`) with the highest conditional log
likelihood; ties go to the earliest option. XCOPA and XNLI use fixed Turkish
prompts. Belebele uses the [lm-evaluation-harness
template](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.11/lm_eval/tasks/belebele/_default_template_yaml).
The scorer uses the harness's Transformers backend for conditional and rolling
log likelihood. Model and dataset revisions are pinned in
[`benchmark_tr.py`](benchmark_tr.py).

These are deterministic subset scores, not published full-test leaderboard
scores. Small differences should not be read as decisive. Test splits were
not used to tune this evaluation; overlap with any model's pretraining
corpus was not audited. BOUN measures sentence-level likelihood on that
corpus, not document-level perplexity on FineWeb-2. Token-level perplexities
are not compared because tokenizers differ.

The cased model (formerly `redrussianarmy/gpt2-turkish-cased`) uses its
pinned PyTorch weights rather than the safetensors export, which fails to
load with this Transformers version. Its tokenizer declares a BOS ID
outside the embedding table, so BOUN uses its native vocabulary's `<s>`
token (ID 0). The other models use their pinned safetensors weights.

The Cosmos BOUN score is an outlier: on checked sentences, its published
safetensors model put nearly all the first-token probability on repeating
its BOS token, contributing about 12,300 nats of loss before the rest of
each sentence. Its alternative PyTorch file contains different weights.
The table reports the safetensors result as measured, not a general
estimate of Cosmos's text quality.

## Reproduce

In a fresh Python 3.10 environment:

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'transformers==4.57.6' 'lm_eval[hf]==0.4.11'
python benchmark_tr.py > results.jsonl
```

This runs on CPU in float32 with four Torch threads and batch size eight;
it prints one JSON row per model, including exact correct counts. The first
run needs about 2 GB for the model weights. To use already-downloaded
Hugging Face snapshots, pass `--model-dir` with a directory containing
`<organization>/<model>/<revision>/` subdirectories.
