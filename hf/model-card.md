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
