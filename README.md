# Turkish LLM 125M

Train a Turkish base (text-completion) model from scratch on one GPU. The GPT has
12 layers, 12 heads, width 768 and context 1,024. With a 50,304-token vocabulary
and tied input/output embeddings it has 124,475,904 trainable parameters.
This repository ships the pipeline, not pretrained weights or a chat model.

## AWS setup

1. Check **Service Quotas → Amazon EC2** in the region where you will train.
   Check **Running On-Demand G and VT instances** or the separate **All G and VT
   Spot Instance Requests** quota if you plan to use Spot. These quotas are in
   vCPUs, not GPUs: a quota of 4 vCPUs can cover one `g5.xlarge` or one
   `g4dn.xlarge`, subject to availability.
2. Prefer a `g5.xlarge` (one 24 GB A10G) for full training; a `g4dn.xlarge`
   (one 16 GB T4) is suitable for a pilot or a slower full run. Launch an AWS
   **Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu)** or an equivalent
   AMI with a compatible NVIDIA driver. Use persistent EBS storage (e.g. 50 GB
   gp3 with delete-on-termination disabled for the volume holding artifacts).
   The default packed data alone occupies 5 GB; allow space for the environment,
   checkpoint, temporary checkpoint, and download/cache overhead.
3. Connect to the instance and set up the environment. The wheel below needs
   a driver compatible with CUDA 12.4; if your AMI already supplies a working
   CUDA PyTorch ≥2.6 environment, use it instead.

```sh
nvidia-smi
git clone https://github.com/emre9690/turkish-llm-125m.git
cd turkish-llm-125m
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.cuda.get_device_name())'
```

## Data and tokenizer

The default source is [FineWeb-2, Turkish Latin
(`tur_Latn`)](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2).
Check the dataset card, license and redistributed artifacts' requirements
before use. To pick another Hugging Face source, use the same
`--dataset`, `--dataset-config`, `--dataset-split`, `--text-column`, and
optionally `--dataset-revision` on both commands. A local UTF-8 file (one
document per line) works with `--text-file PATH` instead.

```sh
python train_tokenizer.py
python prepare_data.py
```

The tokenizer preserves case and round-trips Turkish text, including İ/I/ı/i.
The scripts apply the same stable document hash split (default 1% validation);
keep `--val-fraction` consistent when changing it. Data preparation streams
2.5 billion train tokens plus 1 million validation tokens by default, appending
end-of-text separators and writing little-endian uint16 shards and a manifest.
For a pilot, use e.g. `python prepare_data.py --tokens 5000000 --val-tokens 100000
--output artifacts/pilot`, and add `--data artifacts/pilot` to the benchmark.
Use a fresh output directory for each preparation attempt and more input text or
smaller targets if the stream runs out. Pin the dataset revision to repeat a run.

## Benchmark, train and sample

```sh
# Steady-state speed with full model dimensions and real training updates:
python train.py --device cuda --benchmark-warmup 5 --benchmark-steps 20

# Full run:
python train.py --device cuda

# If interrupted, remount the same data and checkpoint and repeat the original
# training command with --resume (without --stop-after, if you used it):
python train.py --device cuda --resume

python sample.py "İstanbul'da bir sabah"
```

Precision defaults to native BF16 on A10G and FP16 with gradient scaling on
T4. Default training uses microbatches of 4 and gradient accumulation of 16;
if CUDA runs out of memory, try `--batch-size 2 --grad-accum 32` on a **new**
run and benchmark with those same settings. The default schedule is roughly one
pass over the complete context windows in the train shards. `--compile` is
optional (allow for its startup costs), as is `--wandb-project NAME` after
installing `wandb` and authenticating.

The benchmark does not save weights. It reports measured training tokens/s and
the projected time for the schedule implied by its data or `--steps`. If
using small pilot data, estimate full-run time yourself as
`2,500,000,000 / tokens_per_second / 3600` hours. For example:

| Planning scenario (not measured) | Required sustained throughput | 2.5B tokens |
| --- | ---: | ---: |
| A10G at 46–58k tokens/s | 46–58k tokens/s | 12–15 h |
| T4 at 19–29k tokens/s | 19–29k tokens/s | 24–37 h |

Treat these as throughput scenarios, not a runtime promise. The benchmark and
training ETA exclude data preparation, setup, evaluation, checkpoint I/O, and
Spot downtime. A 10k tokens/s result would instead mean about 69 hours of
training alone.

Training periodically atomically replaces `artifacts/ckpt.pt` with model and
optimizer state, including the FP16 scaler. Ctrl-C or SIGTERM requests a
checkpoint after the current optimizer update. Spot can still terminate without
a clean shutdown; keep the checkpoint, data and tokenizer on persistent
storage. Keep model dimensions, data, batch/accumulation settings and LR
schedule unchanged when resuming.

## CPU smoke test

After installing `requirements.txt` with a CPU build of PyTorch, run
`python -m unittest -v`. It trains a tiny tokenizer and model on local Turkish
text, checks Turkish round-tripping and checkpoint/resume, generates a sample,
and checks the benchmark mode without downloading a dataset.
