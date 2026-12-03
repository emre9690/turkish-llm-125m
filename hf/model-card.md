---
language:
- tr
library_name: transformers
pipeline_tag: text-generation
datasets:
- HuggingFaceFW/fineweb-2
tags:
- gpt2
- base-model
---

# Turkish LLM 125M

A 125M-parameter causal language model trained from scratch on 2.5 billion
Turkish Latin-script (`tur_Latn`) tokens from [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2).
Final validation loss: **4.4713**. It uses a case-preserving byte-level BPE
tokenizer and has a 1,024-token context. The weights are provided in safetensors
and load with the standard Transformers GPT-2 implementation.

This is a **base model**, not an instruction-tuned model or chatbot. Give it the
beginning of a Turkish sentence or passage to continue. The writing can sound
fluent but may drift off-topic, repeat, or make up facts.

Training code: [emre9690/turkish-llm-125m](https://github.com/emre9690/turkish-llm-125m).
See the [dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)
for data provenance and licensing information.

## Turkish benchmark

Zero-shot option log likelihood, with 256 examples per Turkish test set sampled
with seed 42. BOUN measures sentence-level bits per UTF-8 byte (lower is better).

| Model | XCOPA ↑ | XNLI ↑ | Belebele ↑ | BOUN bits/byte ↓ |
| --- | ---: | ---: | ---: | ---: |
| Uniform random choice | 50.0% | 33.3% | 25.0% | — |
| **Turkish LLM 125M** | **48.8%** | **33.2%** | **22.7%** | **1.336** |
| [Cosmos Turkish GPT-2](https://huggingface.co/ytu-ce-cosmos/turkish-gpt2) | 50.8% | 31.2% | 23.8% | 214.133† |
| [GPT-2 Turkish Cased](https://huggingface.co/hakanbogan/gpt2-turkish-cased) | 51.2% | 34.4% | 28.1% | 1.539 |
| [GPT-2 (English)](https://huggingface.co/openai-community/gpt2) | 48.0% | 33.6% | 21.1% | 3.746 |

Turkish LLM 125M scored near chance on these multiple-choice subsets but had
lower BOUN bits per byte than Turkish Cased and English GPT-2. Pretraining
overlap was not audited. † Cosmos's published safetensors model strongly
preferred to repeat its BOS token at sentence start, inflating its BOUN score.
