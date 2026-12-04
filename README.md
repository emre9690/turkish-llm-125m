# Turkish LLM 125M

A Turkish text-completion model trained from scratch on a single GPU, from tokenizer training through browser inference.

[Try the browser demo](https://huggingface.co/spaces/eozer1/turkish-llm-125m-demo) ·
[Download the model](https://huggingface.co/eozer1/turkish-llm-125m) ·
[Read the benchmark](EVAL.md)

## Run 2 results

| Metric | Result |
| --- | --- |
| Parameters | 124.5M (124,475,904) |
| Training data | 2.5B tokens from [FineWeb-2 Turkish (`tur_Latn`)](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/viewer/tur_Latn) |
| Optimizer updates | 38,145 |
| Final validation loss | 4.4713 |
| Training throughput | ~43,500 tokens/s on one NVIDIA A10G (`g5.xlarge`, BF16) |
| Training time / total AWS cost | ~18.4 hours / ~$24 |

![Run 2 training and validation loss versus tokens processed](docs/assets/run2_loss.png)

Validation loss reached 4.4713 nats per token after 2.5B training tokens.

On the Turkish BOUN sentence benchmark, the model used **1.336 bits per UTF-8 byte**
versus 1.539 for GPT-2 Turkish Cased on the same sample. It scored near chance on
the XCOPA, XNLI and Belebele subsets. The [evaluation notes](EVAL.md) cover the
protocol and caveats, including unaudited overlap with the training data.

## Try it locally

The [live demo](https://huggingface.co/spaces/eozer1/turkish-llm-125m-demo)
runs quantized ONNX weights in the browser. To sample from the full checkpoint
in a Python environment with PyTorch and Transformers:

```sh
python -m pip install 'torch>=2.6,<3' 'transformers==4.57.3'
```

```python
from transformers import pipeline

complete = pipeline("text-generation", model="eozer1/turkish-llm-125m", device=-1)
result = complete("İstanbul'da bir sabah", max_new_tokens=50, do_sample=True,
                  temperature=0.8, top_k=50)
print(result[0]["generated_text"])
```

This is a base model, not a chatbot. Give it the beginning of a Turkish passage
rather than an instruction. It can repeat itself, drift off topic or make up
facts. The context window is 1,024 tokens.

## Design

- **Model:** A GPT-2-style decoder with 12 layers, 12 attention heads, width 768,
  and tied input and output embeddings.
- **Data:** A 50,304-token byte-level BPE preserves case, including Turkish
  `İ/I/ı/i`. A stable document hash selects validation documents before tokenizer
  training and packing. Packed `uint16` shards store the 2.5B training tokens
  in roughly 5 GB.
- **Single-GPU run:** PyTorch scaled dot-product attention, BF16, and gradient
  accumulation (8 sequences per microbatch × 8 microbatches) give
  65,536 tokens per optimizer update without holding the whole batch in memory.
- **Export:** The Transformers export checks that its logits match the training
  model. The browser demo uses a quantized ONNX export with a key/value cache.

## AWS run controls

The [AWS launcher](aws/README.md) converts a dollar cap into a runtime deadline
using EC2 and storage pricing. A systemd timer and an independent EventBridge
Scheduler watchdog enforce the cutoff; an advisory AWS Budget can alert on
spend. These controls do not guarantee a final bill.

Logs and checkpoints sync to a private S3 prefix. A replacement instance can
restore the same data, tokenizer and latest uploaded checkpoint, but it keeps
the original deadline.

One lesson: an atomic rename makes the local checkpoint safe to open, but
doesn't guarantee that an upload will read the same version throughout. The
uploader pins the file descriptor so an in-flight upload keeps reading the
same inode even when training writes the next checkpoint.

## Repository guide

| Files | Purpose |
| --- | --- |
| `corpus.py`, `train_tokenizer.py`, `prepare_data.py`, `batch_data.py` | Stream documents, train the tokenizer, and pack and load shards |
| `model.py`, `train.py`, `sample.py` | Define, train, resume and sample the PyTorch model |
| [`aws/`](aws/) | Provision, monitor, resume and tear down GPU runs |
| [`hf/`](hf/) | Export and publish the checkpoint and demos |
| [`benchmark_tr.py`](benchmark_tr.py), [`EVAL.md`](EVAL.md) | Reproduce and interpret the Turkish model comparison |

See the [training guide](docs/training.md) for setup, a throughput benchmark,
and local checkpoint examples. From the repository root, install
`requirements.txt` and run `python -m unittest -v` for offline checks.

The repository code is [MIT licensed](LICENSE). See the
[FineWeb-2 dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)
for the training data's provenance and terms.
