import argparse
from contextlib import nullcontext
from dataclasses import asdict
import math
from pathlib import Path
import signal
from time import perf_counter

import torch

from batch_data import ShardData
from model import GPT, GPTConfig


def learning_rate(step, steps, warmup, peak):
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup - 1)
    return peak * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)


def precision_for(device, precision):
    if precision == "auto":
        if device.type == "cpu":
            return "fp32"
        return "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"
    if device.type == "cpu" and precision != "fp32":
        raise ValueError("Use fp32 for CPU training")
    if precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("This GPU does not support native BF16; use fp16")
    return precision


def save_checkpoint(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train(args):
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type not in {"cuda", "cpu"} or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Choose cpu or a CUDA device with a working NVIDIA driver")
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else 0)
    precision = precision_for(device, args.precision)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision)

    def autocast():
        return torch.autocast("cuda", dtype=dtype) if dtype else nullcontext()

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    dataset = ShardData(args.data)
    cfg = GPTConfig(dataset.vocab_size, args.context, args.layers, args.width, args.heads)
    train_data = dataset.batches("train", args.context, args.batch_size, args.seed)
    val_data = None if args.benchmark_steps else dataset.batches(
        "val", args.context, args.batch_size, args.seed
    )
    tokens_per_step = args.context * args.batch_size * args.grad_accum
    steps = args.steps or math.ceil(train_data.num_sequences * args.context / tokens_per_step)
    warmup = min(args.warmup_steps, max(0, steps - 1))
    schedule = {
        "steps": steps, "warmup": warmup, "lr": args.lr,
        "batch_size": args.batch_size, "grad_accum": args.grad_accum, "seed": args.seed,
    }
    torch.manual_seed(args.seed)
    base_model = GPT(cfg).to(device)
    decay, no_decay = [], []
    for param in base_model.parameters():
        (decay if param.ndim >= 2 else no_decay).append(param)
    optimizer = torch.optim.AdamW(
        [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), fused=device.type == "cuda",
    )
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    start_step = 0
    if args.resume:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if (state["config"] != asdict(cfg) or state["schedule"] != schedule
                or state["data_fingerprint"] != dataset.fingerprint):
            raise ValueError("Resume requires the same model, data and schedule")
        base_model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scaler.is_enabled() and state["scaler"]:
            scaler.load_state_dict(state["scaler"])
        start_step = state["step"]
        del state
        print(f"Resuming at step {start_step:,}", flush=True)

    model = torch.compile(base_model) if args.compile else base_model
    run = None
    if args.wandb_project:
        import wandb
        run = wandb.init(project=args.wandb_project, config={**asdict(cfg), **schedule})
    stopping = False

    def request_stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    def checkpoint(step):
        save_checkpoint(args.checkpoint, {
            "config": asdict(cfg), "model": base_model.state_dict(),
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "step": step, "schedule": schedule, "data_fingerprint": dataset.fingerprint,
            "tokenizer_sha256": dataset.tokenizer_sha256,
        })
        print(f"Saved checkpoint at step {step:,} to {args.checkpoint}", flush=True)

    @torch.no_grad()
    def validation_loss():
        model.eval()
        val_steps = min(args.eval_steps, math.ceil(val_data.num_sequences / args.batch_size))
        losses = []
        for i in range(val_steps):
            x, y = val_data.batch(i, device)
            with autocast():
                losses.append(model(x, y))
        model.train()
        return torch.stack(losses).mean().item()

    total = args.benchmark_warmup + args.benchmark_steps if args.benchmark_steps else steps
    end = min(total, args.stop_after) if args.stop_after else total
    print(f"{sum(p.numel() for p in base_model.parameters()):,} parameters | "
          f"{device} {precision} | {tokens_per_step:,} tokens/update | {steps:,} full-run updates",
          flush=True)
    losses = torch.zeros((), device=device)
    synchronize()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    last_log = start_step
    for step in range(start_step, end):
        lr = learning_rate(min(step, steps - 1), steps, warmup, args.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        for micro in range(args.grad_accum):
            x, y = train_data.batch(step * args.grad_accum + micro, device)
            with autocast():
                loss = model(x, y) / args.grad_accum
            losses += loss.detach()
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        done = step + 1
        if args.benchmark_steps:
            if done == args.benchmark_warmup:
                synchronize()
                started = perf_counter()
            if stopping or done == end:
                if done > args.benchmark_warmup:
                    synchronize()
                    rate = (done - args.benchmark_warmup) * tokens_per_step / (perf_counter() - started)
                    projected = steps * tokens_per_step / rate / 3600
                    print(f"Benchmark: {rate:,.0f} tokens/s | projected full run: "
                          f"{projected:.2f} h (training only)", flush=True)
                break
            continue

        should_save = stopping or done == end or done % args.save_every == 0
        should_eval = done == end or done % args.eval_every == 0
        if should_save or should_eval or done % args.log_every == 0:
            synchronize()
            updates = done - last_log
            rate = updates * tokens_per_step / (perf_counter() - started)
            eta = (steps - done) * tokens_per_step / rate / 3600
            mean_loss = losses.item() / updates
            print(f"step {done:,}/{steps:,} | loss {mean_loss:.4f} | {rate:,.0f} tokens/s | "
                  f"ETA {eta:.2f} h (training only)", flush=True)
            metrics = {"loss": mean_loss, "tokens_per_second": rate, "lr": lr}
            if should_save:
                checkpoint(done)
            if should_eval and not stopping:
                metrics["val_loss"] = validation_loss()
                print(f"step {done:,} | val loss {metrics['val_loss']:.4f}", flush=True)
            if run:
                run.log(metrics, step=done)
            losses.zero_()
            last_log, started = done, perf_counter()
        if stopping:
            if not should_save:
                checkpoint(done)
            break
    if run:
        run.finish()
    if device.type == "cuda":
        allocated = torch.cuda.max_memory_allocated(device) / 1024**3
        reserved = torch.cuda.max_memory_reserved(device) / 1024**3
        print(f"CUDA peak: {allocated:.2f} GiB allocated | {reserved:.2f} GiB reserved", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train a single-device GPT language model")
    parser.add_argument("--data", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/ckpt.pt"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--wandb-project")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--steps", type=int, help="Defaults to one pass through the prepared train shards")
    parser.add_argument("--stop-after", type=int, help="Checkpoint and stop at this absolute step")
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-steps", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--benchmark-steps", type=int, default=0, help="Time this many updates, saving nothing")
    parser.add_argument("--benchmark-warmup", type=int, default=5, help="Untimed benchmark updates")
    args = parser.parse_args()
    if min(args.context, args.layers, args.width, args.heads, args.batch_size, args.grad_accum,
           args.log_every, args.eval_every, args.eval_steps, args.save_every) < 1 or (
        (args.steps is not None and args.steps < 1) or (args.stop_after is not None and args.stop_after < 1)
        or min(args.warmup_steps, args.benchmark_steps, args.benchmark_warmup, args.seed) < 0
        or not args.lr > 0 or not math.isfinite(args.lr)
    ):
        parser.error("Invalid model, timing or training settings")
    if args.benchmark_steps and (args.resume or args.stop_after):
        parser.error("Benchmarks cannot be combined with --resume or --stop-after")
    train(args)


if __name__ == "__main__":
    main()
